"""Opt-in timing log for PD KV sends (prefill side), for splitting TTFT.

Set SGLANG_PD_XFER_LOG_DIR to a directory; each prefill process appends JSON
lines to xfer-<pid>.jsonl:
  {"k": "enq",   "room", "last", "t"}            chunk handed to the transfer queue
                                                  (= its prefill compute finished)
  {"k": "chunk", "room", "last", "tokens", "t0", "t1", "ret"}
                                                  one chunk's KV send, start/end
  {"k": "blk",   "n", "bytes", "p10", "p50", "p90", "dt"}
                                                  one engine call: block count and
                                                  block-size percentiles (bytes)
Times are time.time() (comparable across processes). Off when the variable
is unset: every hook is a single attribute check.
"""

import json
import os
import threading
import time

import numpy as np

_DIR = os.environ.get("SGLANG_PD_XFER_LOG_DIR")
enabled = bool(_DIR)
_lock = threading.Lock()
_f = None


def _write(rec):
    global _f
    with _lock:
        if _f is None:
            os.makedirs(_DIR, exist_ok=True)
            _f = open(os.path.join(_DIR, f"xfer-{os.getpid()}.jsonl"), "a", buffering=1)
        _f.write(json.dumps(rec) + "\n")


def enq(room, last):
    _write({"k": "enq", "room": int(room), "last": bool(last), "t": time.time()})


def chunk(room, last, tokens, t0, t1, ret):
    _write({"k": "chunk", "room": int(room), "last": bool(last), "tokens": int(tokens),
            "t0": t0, "t1": t1, "ret": int(ret)})


def blocks(lengths, dt):
    a = np.asarray(lengths)
    p10, p50, p90 = (np.percentile(a, [10, 50, 90]).tolist() if a.size else (0, 0, 0))
    _write({"k": "blk", "n": int(a.size), "bytes": int(a.sum()), "p10": p10, "p50": p50,
            "p90": p90, "dt": dt})
