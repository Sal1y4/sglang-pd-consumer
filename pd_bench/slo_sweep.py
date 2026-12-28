"""Goodput under several SLO tiers, recomputed from the per-request JSONL.

    python pd_bench/slo_sweep.py RESULTS_DIR [--out slo_sweep.md]

Same definitions as summarize.py: a request is good when it did not fail,
TTFT <= tier TTFT and TPOT (mean ITL of the request) <= tier TPOT; goodput =
good requests / run duration. Each (setup, rate) is the mean ± sample std over
its seeds.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st

import numpy as np

TPOTS = [15, 20, 25, 30]
TTFTS = [1000, 2000]
GROUPS = [
    ("1 GPU, colocated", ["b1_default", "b1_mixed512", "b1_mixed2048"]),
    ("2 GPUs: 2 colocated vs 1P1D (Qwen3-4B)", ["c2_default", "c2_mixed512", "pd11_tcp", "pd11_slice4m", "pd11_hs"]),
    ("4 GPUs: 4 colocated vs xPyD (Qwen3-4B, hoststage)", ["x4_coloc_mixed512", "x4_pd1p3d", "x4_pd2p2d", "x4_pd3p1d"]),
    ("2 GPUs: Qwen3-8B, FP8 KV", ["c2_8b_fp8_mixed512", "pd11_8b_fp8_hs"]),
    ("p8: packed copies on/off", ["p8_c2_default", "p8_pd11_hs_pack0", "p8_pd11_hs_packauto",
                                  "p8_x4_coloc_mixed512", "p8_x4_pd2p2d_pack0", "p8_x4_pd2p2d_packauto"]),
]


def per_request(d):
    ttft = np.array([t if t is not None else np.nan for t in d["ttfts"]], dtype=float) * 1e3
    errors = d.get("errors") or [""] * len(ttft)
    ok = np.array([not e for e in errors]) & ~np.isnan(ttft) & (ttft > 0)
    tpot = np.array([np.mean(x) * 1e3 if len(x) else 0.0 for x in d["itls"]])
    return ttft, tpot, ok, d["duration"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args()
    lines = [f"Goodput (req/s) by SLO tier; TPOT = mean ITL per request; mean ± std over seeds. "
             f"Columns: TPOT limit (ms); rows per TTFT limit.\n"]
    for title, setups in GROUPS:
        for ttft_lim in TTFTS:
            lines.append(f"\n### {title}, TTFT <= {ttft_lim / 1000:g} s\n")
            lines.append("| setup | rate | " + " | ".join(f"TPOT <= {t}" for t in TPOTS) + " |")
            lines.append("|---|---|" + "---|" * len(TPOTS))
            for s in setups:
                runs = {}
                for f in sorted(glob.glob(os.path.join(a.root, s, "rate*_seed*.jsonl"))):
                    rate = float(re.search(r"rate([\d.]+)_seed", f).group(1))
                    with open(f) as fh:
                        rec = [json.loads(x) for x in fh if x.strip()]
                    if rec:
                        runs.setdefault(rate, []).append(per_request(rec[-1]))
                for rate in sorted(runs):
                    cells = []
                    for tl in TPOTS:
                        g = [((ok & (tt <= ttft_lim) & (tp <= tl)).sum() / dur) for tt, tp, ok, dur in runs[rate]]
                        m, sd = st.mean(g), (st.stdev(g) if len(g) > 1 else 0.0)
                        cells.append(f"{m:.2f} ± {sd:.2f}")
                    lines.append(f"| {s} | {rate:g} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
