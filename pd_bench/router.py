"""Minimal HTTP router for the experiments, one code path for both setups.

* ``--mode colocated --workers URL...``: plain load balancing over N
  non-disaggregated replicas (the baseline).
* ``--mode pd --prefill URL@BOOTSTRAP_PORT... --decode URL...``: SGLang PD
  disaggregation. Each request goes to one prefill and one decode server at
  the same time with the same (bootstrap_host, bootstrap_port, bootstrap_room);
  the two servers pair up through the prefill server's bootstrap service and
  move the KV between them; the client gets the decode server's stream.

Why not sgl-router: it is a separate (Rust) package that is not installed on
the dev box, and owning the router lets the experiments change P/D selection
and flow control, which is one of the things under study. The baseline uses
this same router so neither side gets a different proxy.

Policies: ``rr`` (round robin), ``least`` (fewest outstanding requests; for
prefill servers, fewest outstanding prompt characters, a cheap proxy for
prefill work).
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import random
from urllib.parse import urlparse

import aiohttp
from aiohttp import web


class Pool:
    def __init__(self, urls, policy):
        self.urls = urls
        self.policy = policy
        self.load = {u: 0 for u in urls}
        self._rr = itertools.cycle(urls)

    def pick(self):
        if self.policy == "rr" or len(self.urls) == 1:
            return next(self._rr)
        m = min(self.load.values())
        return random.choice([u for u in self.urls if self.load[u] == m])


class Router:
    def __init__(self, a):
        self.mode = a.mode
        if a.mode == "colocated":
            self.workers = Pool(a.workers, a.policy)
            self.all_urls = list(a.workers)
        else:
            self.bootstrap = {}
            purls = []
            for spec in a.prefill:
                url, _, port = spec.rpartition("@")
                purls.append(url)
                self.bootstrap[url] = int(port)
            self.prefill = Pool(purls, a.policy)
            self.decode = Pool(a.decode, a.policy)
            self.all_urls = purls + list(a.decode)
        self.session: aiohttp.ClientSession | None = None

    async def start(self, app):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                             connector=aiohttp.TCPConnector(limit=0))

    async def stop(self, app):
        await self.session.close()

    # ---------------------------------------------------------------- proxy
    async def _stream_back(self, request, resp: aiohttp.ClientResponse):
        out = web.StreamResponse(status=resp.status, headers={"Content-Type": resp.headers.get(
            "Content-Type", "application/json")})
        await out.prepare(request)
        async for chunk in resp.content.iter_any():
            await out.write(chunk)
        await out.write_eof()
        return out

    async def generate(self, request):
        body = await request.json()
        if self.mode == "colocated":
            u = self.workers.pick()
            self.workers.load[u] += 1
            try:
                async with self.session.post(u + "/generate", json=body) as resp:
                    return await self._stream_back(request, resp)
            finally:
                self.workers.load[u] -= 1

        p, d = self.prefill.pick(), self.decode.pick()
        cost = max(1, len(body.get("text") or "") or len(body.get("input_ids") or []))
        self.prefill.load[p] += cost
        self.decode.load[d] += 1
        room = random.getrandbits(62)
        extra = {"bootstrap_host": urlparse(p).hostname, "bootstrap_port": self.bootstrap[p],
                 "bootstrap_room": room}
        pbody = {**body, **extra, "stream": False}
        dbody = {**body, **extra}

        async def run_prefill():
            try:
                async with self.session.post(p + "/generate", json=pbody) as r:
                    await r.read()
            finally:
                self.prefill.load[p] -= cost

        ptask = asyncio.create_task(run_prefill())
        try:
            async with self.session.post(d + "/generate", json=dbody) as resp:
                return await self._stream_back(request, resp)
        finally:
            self.decode.load[d] -= 1
            await ptask

    async def broadcast(self, request):
        path = request.path
        rs = []
        for u in self.all_urls:
            async with self.session.request(request.method, u + path) as r:
                rs.append(r.status)
        return web.Response(status=200 if all(s == 200 for s in rs) else 500)

    async def first(self, request):
        async with self.session.get(self.all_urls[-1] + request.path) as r:
            return web.Response(status=r.status, body=await r.read(), content_type="application/json")

    async def health(self, request):
        return web.Response(text="ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["colocated", "pd"], required=True)
    ap.add_argument("--workers", nargs="*", default=[])
    ap.add_argument("--prefill", nargs="*", default=[], help="URL@bootstrap_port")
    ap.add_argument("--decode", nargs="*", default=[])
    ap.add_argument("--policy", choices=["rr", "least"], default="least")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    a = ap.parse_args()
    r = Router(a)
    app = web.Application(client_max_size=64 << 20)
    app.on_startup.append(r.start)
    app.on_cleanup.append(r.stop)
    app.router.add_post("/generate", r.generate)
    app.router.add_route("*", "/flush_cache", r.broadcast)
    app.router.add_get("/v1/models", r.first)
    app.router.add_get("/get_model_info", r.first)
    app.router.add_get("/get_server_info", r.first)
    app.router.add_get("/health", r.health)
    web.run_app(app, host=a.host, port=a.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
