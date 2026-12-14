"""Summarize bench_serving JSONL results (run with --output-details).

    python pd_bench/summarize.py results/coloc2 results/pd_1p1d --slo-ttft 2000 --slo-tpot 50

For each run (one rate, one seed) it recomputes from the per-request data:
TTFT / ITL / TPOT P50 and P99, request throughput, and goodput = requests
per second whose TTFT <= slo_ttft AND TPOT <= slo_tpot (TPOT = mean ITL of
the request; a failed request is never good). Seeds of the same (dir, rate)
are aggregated as mean and sample std. Prints a markdown table and writes
summary.json next to each directory.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st

import numpy as np


def run_metrics(d: dict, slo_ttft_ms: float, slo_tpot_ms: float) -> dict:
    ttft = np.array([t if t is not None else np.nan for t in d["ttfts"]], dtype=float) * 1e3
    errors = d.get("errors") or [""] * len(ttft)
    ok = np.array([not e for e in errors]) & ~np.isnan(ttft) & (ttft > 0)
    itls = [np.asarray(x, dtype=float) * 1e3 for x in d["itls"]]
    tpot = np.array([x.mean() if len(x) else 0.0 for x in itls])
    all_itl = np.concatenate([x for x, g in zip(itls, ok) if g and len(x)]) if ok.any() else np.array([0.0])
    dur = d["duration"]
    good = ok & (ttft <= slo_ttft_ms) & (tpot <= slo_tpot_ms)
    t_ok = ttft[ok]
    return {
        "completed": int(ok.sum()), "failed": int((~ok).sum()), "duration_s": dur,
        "req_per_s": ok.sum() / dur, "goodput": good.sum() / dur, "slo_attainment": good.mean(),
        "ttft_p50": float(np.percentile(t_ok, 50)), "ttft_p99": float(np.percentile(t_ok, 99)),
        "tpot_p50": float(np.percentile(tpot[ok], 50)), "tpot_p99": float(np.percentile(tpot[ok], 99)),
        "itl_p50": float(np.percentile(all_itl, 50)), "itl_p99": float(np.percentile(all_itl, 99)),
        "itl_max": float(all_itl.max()),
    }


def load_dir(path, slo_ttft, slo_tpot):
    runs = {}
    for f in sorted(glob.glob(os.path.join(path, "rate*_seed*.jsonl"))):
        m = re.search(r"rate([\d.]+)_seed(\d+)", os.path.basename(f))
        rate, seed = float(m.group(1)), int(m.group(2))
        with open(f) as fh:
            lines = [json.loads(x) for x in fh if x.strip()]
        if not lines:
            continue
        runs.setdefault(rate, {})[seed] = run_metrics(lines[-1], slo_ttft, slo_tpot)
    return runs


def agg(vals):
    vals = list(vals)
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


KEYS = ["req_per_s", "goodput", "slo_attainment", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99",
        "itl_p50", "itl_p99"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--slo-ttft", type=float, required=True, help="ms")
    ap.add_argument("--slo-tpot", type=float, required=True, help="ms")
    a = ap.parse_args()
    print(f"SLO: TTFT <= {a.slo_ttft:g} ms, TPOT <= {a.slo_tpot:g} ms; mean ± std over seeds\n")
    hdr = ["setup", "rate", "seeds", "req/s", "goodput", "SLO %", "TTFT p50", "TTFT p99", "TPOT p50",
           "TPOT p99", "ITL p50", "ITL p99", "failed"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for d in a.dirs:
        runs = load_dir(d, a.slo_ttft, a.slo_tpot)
        out = {}
        for rate in sorted(runs):
            seeds = runs[rate]
            row = {k: agg(s[k] for s in seeds.values()) for k in KEYS}
            row["failed"] = sum(s["failed"] for s in seeds.values())
            row["seeds"] = sorted(seeds)
            out[rate] = {"aggregate": row, "per_seed": seeds}

            def f(k, scale=1.0, nd=0):
                m, s = row[k]
                return f"{m * scale:.{nd}f} ± {s * scale:.{nd}f}"
            print(f"| {os.path.basename(d.rstrip('/'))} | {rate:g} | {len(seeds)} | {f('req_per_s', nd=2)} | "
                  f"{f('goodput', nd=2)} | {f('slo_attainment', 100)} | {f('ttft_p50')} | {f('ttft_p99')} | "
                  f"{f('tpot_p50', nd=1)} | {f('tpot_p99', nd=1)} | {f('itl_p50', nd=1)} | {f('itl_p99', nd=1)} | "
                  f"{row['failed']} |")
        with open(os.path.join(d, "summary.json"), "w") as fh:
            json.dump({"slo_ttft_ms": a.slo_ttft, "slo_tpot_ms": a.slo_tpot,
                       "rates": {str(k): v for k, v in out.items()}}, fh, indent=1)


if __name__ == "__main__":
    main()
