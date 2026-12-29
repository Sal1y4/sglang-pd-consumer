"""3-way x 3-seed 1P1D E2E benchmark on a single RTX 5070 (Qwen3-0.6B, page_size=1).

Compares:
  1. hoststage_unpacked : SGLANG_HOSTSTAGE_PACK=0, DIRECT=0, host_receive_threshold=1
  2. hoststage_pack     : SGLANG_HOSTSTAGE_PACK=auto, DIRECT=0, host_receive_threshold=1
  3. hostfirst_direct   : SGLANG_HOSTSTAGE_PACK=auto, DIRECT=1 (DMA>=256KiB),
                          chunked restore=1024, host_receive_threshold=0

Caveat: Prefill and Decode share one GPU (RTX 5070); results show single-GPU trends
and contention behavior only, not multi-GPU production throughput.

Saves sanitized per-request JSONL (metrics only, no text/PII) and summary.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

MODEL = "Qwen/Qwen3-0.6B"
PYTHON = os.environ.get("SGLANG_PYTHON", sys.executable)
SGLANG_PYTHONPATH = os.environ.get("SGLANG_PYTHONPATH", "")
REPO_ROOT = Path(__file__).resolve().parents[1]

PREFILL_PORT = 31000
DECODE_PORT = 31001
BOOTSTRAP_PORT = 31998
LB_PORT = 31800


def _free_ports(*ports: int) -> None:
    for port in ports:
        subprocess.run(
            ["fuser", "-k", f"{port}/tcp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _wait_ready(url: str, timeout_s: float = 180.0, procs: list = ()) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for p in procs:
            if p.poll() is not None:
                raise RuntimeError(f"Process pid={p.pid} exited early ({p.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for {url}")


def _terminate_procs(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                p.terminate()
    deadline = time.time() + 10.0
    for p in procs:
        rem = max(0.1, deadline - time.time())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                p.kill()
            p.wait(timeout=5)
    time.sleep(1.5)


def _launch_cluster(cfg_name: str, cfg: dict[str, Any], log_dir: Path) -> list[subprocess.Popen]:
    _free_ports(PREFILL_PORT, DECODE_PORT, BOOTSTRAP_PORT, LB_PORT)
    time.sleep(0.5)

    base_env = os.environ.copy()
    if SGLANG_PYTHONPATH:
        base_env["PYTHONPATH"] = SGLANG_PYTHONPATH
    base_env["SGLANG_MOONCAKE_TRANSFER_ENGINE"] = "hoststage"
    base_env["SGLANG_HOSTSTAGE_PACK"] = cfg["pack"]
    base_env["SGLANG_HOSTSTAGE_DIRECT"] = cfg["direct"]
    base_env["SGLANG_HOSTSTAGE_DIRECT_DMA_KB"] = "256"
    base_env["SGLANG_DISAGG_HOST_RESTORE_CHUNK_TOKENS"] = str(cfg["restore_chunk"])
    base_env["SGLANG_HOSTSTAGE_VERIFY"] = "0"
    base_env["SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"] = "1"
    base_env["HF_HUB_OFFLINE"] = "1"

    p_cmd = [
        PYTHON, "-m", "sglang.launch_server",
        "--model-path", MODEL,
        "--disaggregation-mode", "prefill",
        "--disaggregation-transfer-backend", "mooncake",
        "--disaggregation-bootstrap-port", str(BOOTSTRAP_PORT),
        "--host", "127.0.0.1",
        "--port", str(PREFILL_PORT),
        "--page-size", "1",
        "--attention-backend", "triton",
        "--context-length", "4096",
        "--mem-fraction-static", "0.35",
        "--disable-radix-cache",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--log-level", "warning",
    ]
    d_cmd = [
        PYTHON, "-m", "sglang.launch_server",
        "--model-path", MODEL,
        "--disaggregation-mode", "decode",
        "--disaggregation-transfer-backend", "mooncake",
        "--host", "127.0.0.1",
        "--port", str(DECODE_PORT),
        "--page-size", "1",
        "--attention-backend", "triton",
        "--context-length", "4096",
        "--mem-fraction-static", "0.35",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--disable-overlap-schedule",
        "--disaggregation-decode-host-receive-threshold", str(cfg["host_threshold"]),
        "--hicache-size", "2",
        "--log-level", "warning",
    ]

    lb_cmd = [
        PYTHON,
        str(REPO_ROOT / "pd_bench" / "router.py"),
        "--mode", "pd",
        "--prefill", f"http://127.0.0.1:{PREFILL_PORT}@{BOOTSTRAP_PORT}",
        "--decode", f"http://127.0.0.1:{DECODE_PORT}",
        "--port", str(LB_PORT),
    ]

    procs: list[subprocess.Popen] = []
    try:
        for name, cmd, health_url in [
            ("prefill", p_cmd, f"http://127.0.0.1:{PREFILL_PORT}/health"),
            ("decode", d_cmd, f"http://127.0.0.1:{DECODE_PORT}/health"),
            ("lb", lb_cmd, f"http://127.0.0.1:{LB_PORT}/health"),
        ]:
            lf = open(log_dir / f"{cfg_name}_{name}.log", "w")
            p = subprocess.Popen(
                cmd,
                env=base_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            procs.append(p)
            _wait_ready(health_url, procs=procs)
    except Exception:
        _terminate_procs(procs)
        raise
    return procs


def _make_workload(seed: int, num_reqs: int, rate: float) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    t = 0.0
    reqs = []
    for i in range(num_reqs):
        if i > 0:
            t += rng.expovariate(rate)
        prompt_len = rng.randint(512, 2048)
        out_len = rng.randint(64, 192)
        # Unique token sequence per request to avoid any prefix reuse
        input_ids = [100 + ((seed * 997 + i * 31 + j) % 20000) for j in range(prompt_len)]
        reqs.append(
            {
                "req_id": i,
                "arrival_s": t,
                "prompt_len": prompt_len,
                "max_tokens": out_len,
                "input_ids": input_ids,
            }
        )
    return reqs


async def _send_one(
    session: aiohttp.ClientSession,
    req: dict[str, Any],
    start_wall: float,
) -> dict[str, Any]:
    delay = req["arrival_s"] - (time.perf_counter() - start_wall)
    if delay > 0:
        await asyncio.sleep(delay)

    payload = {
        "input_ids": req["input_ids"],
        "sampling_params": {
            "max_new_tokens": req["max_tokens"],
            "temperature": 0.0,
            "ignore_eos": True,
        },
        "stream": True,
    }
    t_send = time.perf_counter()
    first_ts: float | None = None
    last_ts: float | None = None
    itls_ms: list[float] = []
    chunks = 0
    ok = False
    err_msg = ""
    try:
        async with session.post(
            f"http://127.0.0.1:{LB_PORT}/generate",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            if resp.status != 200:
                err_msg = f"HTTP {resp.status}"
            else:
                prev_len = 0
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        ok = True
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if "error" in obj:
                        err_msg = str(obj["error"])[:120]
                        break
                    meta = obj.get("meta_info") or {}
                    comp_toks = meta.get("completion_tokens", 0)
                    now = time.perf_counter()
                    if comp_toks > prev_len:
                        if first_ts is None:
                            first_ts = now
                        elif last_ts is not None:
                            # Divide evenly if SSE coalesced multiple tokens
                            dt_ms = (now - last_ts) * 1000.0
                            delta_tok = comp_toks - prev_len
                            if delta_tok == 1:
                                itls_ms.append(dt_ms)
                            else:
                                itls_ms.extend([dt_ms / delta_tok] * delta_tok)
                        last_ts = now
                        prev_len = comp_toks
                        chunks += 1
                if not err_msg and first_ts is not None:
                    ok = True
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"[:120]

    t_end = time.perf_counter()
    ttft_ms = (first_ts - t_send) * 1000.0 if first_ts is not None else None
    tpot_ms = (
        (t_end - first_ts) * 1000.0 / max(1, len(itls_ms))
        if first_ts is not None and itls_ms
        else None
    )
    return {
        "req_id": req["req_id"],
        "prompt_len": req["prompt_len"],
        "max_tokens": req["max_tokens"],
        "ok": ok,
        "error": err_msg,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "max_itl_ms": round(max(itls_ms), 2) if itls_ms else None,
        "p99_itl_ms": round(_pct(itls_ms, 99), 2) if itls_ms else None,
        "e2e_ms": round((t_end - t_send) * 1000.0, 2),
        "n_itl": len(itls_ms),
    }


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


async def _run_seed(seed: int, num_reqs: int, rate: float) -> tuple[list[dict], dict]:
    reqs = _make_workload(seed, num_reqs, rate)
    connector = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=connector) as session:
        t0 = time.perf_counter()
        tasks = [asyncio.create_task(_send_one(session, r, t0)) for r in reqs]
        records = await asyncio.gather(*tasks)
        elapsed_s = time.perf_counter() - t0

    ok_recs = [r for r in records if r["ok"] and r["ttft_ms"] is not None]
    ttfts = [r["ttft_ms"] for r in ok_recs]
    tpots = [r["tpot_ms"] for r in ok_recs if r["tpot_ms"] is not None]
    max_itls = [r["max_itl_ms"] for r in ok_recs if r["max_itl_ms"] is not None]
    p99_itls = [r["p99_itl_ms"] for r in ok_recs if r["p99_itl_ms"] is not None]

    gp_strict = sum(
        1 for r in ok_recs if r["ttft_ms"] <= 1000.0 and (r["tpot_ms"] or 999) <= 20.0
    ) / elapsed_s
    gp_relaxed = sum(
        1 for r in ok_recs if r["ttft_ms"] <= 2000.0 and (r["tpot_ms"] or 999) <= 30.0
    ) / elapsed_s

    summary = {
        "seed": seed,
        "completed": len(ok_recs),
        "total": len(records),
        "elapsed_s": round(elapsed_s, 2),
        "throughput_rps": round(len(ok_recs) / elapsed_s, 3),
        "goodput_1s_20ms_rps": round(gp_strict, 3),
        "goodput_2s_30ms_rps": round(gp_relaxed, 3),
        "ttft_p50_ms": round(_pct(ttfts, 50), 2),
        "ttft_p99_ms": round(_pct(ttfts, 99), 2),
        "tpot_p50_ms": round(_pct(tpots, 50), 2),
        "tpot_p99_ms": round(_pct(tpots, 99), 2),
        "itl_p99_med_ms": round(statistics.median(p99_itls), 2) if p99_itls else 0.0,
        "max_itl_ms": round(max(max_itls), 2) if max_itls else 0.0,
    }
    return records, summary


async def _warmup() -> None:
    connector = aiohttp.TCPConnector(limit=8)
    async with aiohttp.ClientSession(connector=connector) as session:
        for i in range(2):
            r = {
                "req_id": -1 - i,
                "arrival_s": 0.0,
                "prompt_len": 256,
                "max_tokens": 32,
                "input_ids": [500 + j for j in range(256)],
            }
            res = await _send_one(session, r, time.perf_counter())
            if not res["ok"]:
                raise RuntimeError(f"Warmup failed: {res}")


def _agg(seed_summaries: list[dict], key: str) -> dict:
    vals = [s[key] for s in seed_summaries]
    return {
        "trials": vals,
        "median": round(statistics.median(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-reqs", type=int, default=24)
    parser.add_argument("--rate", type=float, default=2.0)
    parser.add_argument("--seeds", type=str, default="1,2,3")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "results" / "rtx5070" / "e2e_1p1d_3way"),
    )
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("/tmp/e2e_3way_5070_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    configs = {
        "hoststage_unpacked": {
            "pack": "0",
            "direct": "0",
            "host_threshold": 1.0,
            "restore_chunk": 0,
        },
        "hoststage_pack": {
            "pack": "auto",
            "direct": "0",
            "host_threshold": 1.0,
            "restore_chunk": 0,
        },
        "hostfirst_direct": {
            "pack": "auto",
            "direct": "1",
            "host_threshold": 0.0,
            "restore_chunk": 1024,
        },
    }

    overall: dict[str, Any] = {
        "hardware": "Single NVIDIA GeForce RTX 5070 (P+D co-located on 1 GPU, WSL2)",
        "caveat": (
            "Prefill and Decode share one GPU; numbers measure single-GPU "
            "functional/trend behavior under shared-GPU contention, not "
            "multi-GPU disaggregated throughput."
        ),
        "model": MODEL,
        "page_size": 1,
        "context_length": 4096,
        "hicache_size_gb": 2,
        "num_reqs_per_seed": args.num_reqs,
        "arrival_rate_rps": args.rate,
        "prompt_len_range": [512, 2048],
        "output_len_range": [64, 192],
        "seeds": seeds,
        "configs": {},
    }

    for cfg_name, cfg in configs.items():
        print(f"\n=== Running config: {cfg_name} ===", flush=True)
        procs = _launch_cluster(cfg_name, cfg, log_dir)
        try:
            asyncio.run(_warmup())
            seed_summaries = []
            for seed in seeds:
                records, summary = asyncio.run(_run_seed(seed, args.num_reqs, args.rate))
                seed_summaries.append(summary)
                jsonl_path = out_dir / f"{cfg_name}_seed{seed}.jsonl"
                with open(jsonl_path, "w") as f:
                    for rec in records:
                        f.write(json.dumps(rec) + "\n")
                print(
                    f"  seed={seed}: ok={summary['completed']}/{summary['total']} | "
                    f"TTFT p50={summary['ttft_p50_ms']:.1f} p99={summary['ttft_p99_ms']:.1f} ms | "
                    f"TPOT p50={summary['tpot_p50_ms']:.2f} p99={summary['tpot_p99_ms']:.2f} ms | "
                    f"max_ITL={summary['max_itl_ms']:.1f} ms | "
                    f"gp(1s/20ms)={summary['goodput_1s_20ms_rps']:.2f} "
                    f"gp(2s/30ms)={summary['goodput_2s_30ms_rps']:.2f} rps",
                    flush=True,
                )
            overall["configs"][cfg_name] = {
                "settings": cfg,
                "per_seed": seed_summaries,
                "aggregate": {
                    k: _agg(seed_summaries, k)
                    for k in (
                        "ttft_p50_ms",
                        "ttft_p99_ms",
                        "tpot_p50_ms",
                        "tpot_p99_ms",
                        "max_itl_ms",
                        "goodput_1s_20ms_rps",
                        "goodput_2s_30ms_rps",
                        "throughput_rps",
                    )
                },
            }
        finally:
            _terminate_procs(procs)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(overall, indent=2) + "\n")
    print(f"\nSaved complete summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
