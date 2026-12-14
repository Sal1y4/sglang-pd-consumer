"""Greedy outputs of a PD deployment must equal those of a plain server.

    python pd_bench/check_equivalence.py --url http://127.0.0.1:30000 --save ref.json
    python pd_bench/check_equivalence.py --url http://127.0.0.1:30000 --compare ref.json

Prompts are random token ids (fixed seed) of mixed lengths, including ones
longer than the chunk size so multi-chunk KV sends are covered, and lengths
that are not page multiples. ``--mode serial`` sends one request at a time:
then both setups run the same batch shapes, so any token difference can only
come from the KV transfer. ``--mode concurrent`` sends them all at once; a
difference there can also come from batch-size-dependent kernel numerics,
so the report gives the first diverging position to tell the two apart.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random

import aiohttp


def make_prompts(n, seed, lens):
    rng = random.Random(seed)
    return [[rng.randrange(1000, 30000) for _ in range(lens[i % len(lens)])] for i in range(n)]


async def one(session, url, ids, max_new):
    body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": max_new,
                                                  "ignore_eos": True}}
    async with session.post(url + "/generate", json=body) as r:
        r.raise_for_status()
        out = await r.json()
    return out["output_ids"]


async def run(a):
    lens = [int(x) for x in a.lens.split(",")]
    prompts = make_prompts(a.n, a.seed, lens)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        if a.mode == "serial":
            outs = [await one(s, a.url, p, a.max_new) for p in prompts]
        else:
            outs = await asyncio.gather(*[one(s, a.url, p, a.max_new) for p in prompts])
    return prompts, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--lens", default="17,100,511,1000,2049,3000,4100,6000")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["serial", "concurrent"], default="serial")
    ap.add_argument("--save")
    ap.add_argument("--compare")
    a = ap.parse_args()
    prompts, outs = asyncio.run(run(a))
    if a.save:
        json.dump({"args": vars(a), "outputs": outs}, open(a.save, "w"))
        print(f"saved {len(outs)} outputs to {a.save}")
    if a.compare:
        ref = json.load(open(a.compare))["outputs"]
        bad = 0
        for i, (x, y, p) in enumerate(zip(outs, ref, prompts)):
            if x != y:
                bad += 1
                k = next(j for j in range(min(len(x), len(y))) if x[j] != y[j]) if any(
                    u != v for u, v in zip(x, y)) else min(len(x), len(y))
                print(f"  request {i} (prompt {len(p)} tokens): first difference at output token {k}")
        n_tok = sum(len(x) for x in ref)
        print(f"{a.mode}: {len(ref) - bad}/{len(ref)} requests identical ({n_tok} reference tokens)")
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
