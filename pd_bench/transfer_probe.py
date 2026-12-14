"""KV-transfer latency probe: TTFT of isolated requests (one in flight at a
time) over a range of prompt lengths.

In SGLang PD the client sees its first token only after the decode server
has received the KV, so on an idle system
    TTFT_pd(L) - TTFT_colocated(L)  ~=  KV transfer + PD bookkeeping
for a prompt of L tokens. Run it against a colocated server and against a PD
router with the same model and chunk size, then diff the two JSON files with
--compare.

    python pd_bench/transfer_probe.py --url http://127.0.0.1:30000 --out pd.json
    python pd_bench/transfer_probe.py --compare coloc.json pd.json [more.json ...]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics as st
import time

import aiohttp


async def ttft(session, url, ids):
    body = {"input_ids": ids, "stream": True,
            "sampling_params": {"temperature": 0, "max_new_tokens": 2, "ignore_eos": True}}
    t0 = time.perf_counter()
    first = None
    async with session.post(url + "/generate", json=body) as r:
        r.raise_for_status()
        async for line in r.content:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            # A failed KV transfer streams an error event, not a token: never
            # count that as a (fast) first token.
            if b'"error"' in line or b"KVTransferError" in line or b'"abort"' in line:
                raise RuntimeError(f"request failed: {line[:300]!r}")
            if first is None:
                first = time.perf_counter() - t0
    if first is None:
        raise RuntimeError("no token streamed")
    return first


async def probe(a):
    rng = random.Random(a.seed)
    out = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
        await ttft(s, a.url, [rng.randrange(1000, 30000) for _ in range(256)])  # warm-up
        for L in [int(x) for x in a.lens.split(",")]:
            xs = []
            for _ in range(a.reps):
                ids = [rng.randrange(1000, 30000) for _ in range(L)]  # fresh: no prefix hits
                xs.append(await ttft(s, a.url, ids) * 1e3)
            out[L] = xs
            print(f"L={L:6d}  TTFT median {st.median(xs):8.1f} ms  (min {min(xs):.1f}, max {max(xs):.1f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--lens", default="512,1024,2048,4096,8192")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs="+", help="baseline.json then setups to diff against it")
    a = ap.parse_args()
    if a.compare:
        base = {int(k): v for k, v in json.load(open(a.compare[0]))["ttft_ms"].items()}
        print("extra TTFT over baseline (median ms), " + a.compare[0])
        for f in a.compare[1:]:
            d = json.load(open(f))
            row = {int(k): st.median(v) - st.median(base[int(k)]) for k, v in d["ttft_ms"].items()
                   if int(k) in base}
            print(f"  {d.get('label', f):40s} " + "  ".join(f"{k}:{v:8.1f}" for k, v in sorted(row.items())))
        return
    res = asyncio.run(probe(a))
    if a.out:
        json.dump({"label": a.out, "url": a.url, "ttft_ms": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
