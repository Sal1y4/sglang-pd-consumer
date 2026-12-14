"""Summarize the prefill-side KV send log (SGLANG_PD_XFER_LOG_DIR, see
sglang/srt/disaggregation/mooncake/xfer_log.py), one row per run directory.

    python pd_bench/transfer_stats.py pd_bench/results/xfer

Columns:
  sends            engine calls (batch_transfer_sync)
  blocks/send      median number of (src, dst, len) blocks per call
  block p10/p50    block size in bytes, median over calls of the per-call p10 / p50:
                   small blocks here mean a fragmented KV pool (per-block overhead)
  send GB/s        bytes / time inside the engine, summed over calls: the path's
                   real throughput, independent of overlap with compute
  exposed ms       last chunk: send end - enqueue (= prefill compute end), p50/p90:
                   the part of the transfer that TTFT actually waits for
  queue ms         last chunk: send start - enqueue, p50: waiting behind other sends
"""

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def load(d):
    recs = []
    for f in glob.glob(os.path.join(d, "**", "xfer-*.jsonl"), recursive=True):
        with open(f) as fh:
            recs += [json.loads(line) for line in fh if line.strip()]
    return recs


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def summarize(recs):
    blk = [r for r in recs if r["k"] == "blk"]
    enq = {(r["room"]): r["t"] for r in recs if r["k"] == "enq" and r["last"]}
    last = [r for r in recs if r["k"] == "chunk" and r["last"] and r["ret"] == 0 and r["room"] in enq]
    exposed = [(r["t1"] - enq[r["room"]]) * 1e3 for r in last]
    queue = [(r["t0"] - enq[r["room"]]) * 1e3 for r in last]
    nbytes = sum(r["bytes"] for r in blk)
    secs = sum(r["dt"] for r in blk)
    return {
        "sends": len(blk),
        "blocks/send": pct([r["n"] for r in blk], 50),
        "block p10": pct([r["p10"] for r in blk], 50),
        "block p50": pct([r["p50"] for r in blk], 50),
        "send GB/s": nbytes / secs / 1e9 if secs else float("nan"),
        "reqs": len(last),
        "exposed p50": pct(exposed, 50),
        "exposed p90": pct(exposed, 90),
        "queue p50": pct(queue, 50),
    }


def main():
    root = sys.argv[1]
    runs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)) or [root]
    cols = ["sends", "blocks/send", "block p10", "block p50", "send GB/s", "reqs",
            "exposed p50", "exposed p90", "queue p50"]
    print("| run | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for d in runs:
        recs = load(d)
        if not recs:
            continue
        s = summarize(recs)
        cells = [f"{s[c]:.0f}" if c in ("sends", "reqs", "block p10", "block p50", "blocks/send")
                 else f"{s[c]:.1f}" for c in cols]
        print(f"| {os.path.basename(d)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
