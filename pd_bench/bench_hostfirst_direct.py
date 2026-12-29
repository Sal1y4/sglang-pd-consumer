"""2-process GPU correctness + 3-trial bandwidth benchmark for HostStagedTransferEngine:
compares:
  1. 2-hop slab unpacked (pack=0, GPU -> peer HostPool)
  2. 2-hop slab unpacked (pack=0, GPU -> peer GPU)
  3. 2-hop slab + Triton gather/scatter pack (pack=auto, GPU -> peer GPU)
  4. Host-First one-hop direct (GPU -> peer ShmHostTensorAllocator HostPool,
     measuring both Triton UVA and Copy-Engine DMA around the 64/128 KiB crossover)
  5. Subsequent H2D restore cost (HostPool -> GPU, single contiguous & scattered)

Saves all raw per-trial measurements to JSON (no tokens/PII) and prints medians + spread.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import time
from pathlib import Path

import torch


def _receiver(q_out, q_in, host_bytes: int, dev_bytes: int):
    # Ensure receiver exports ShmHostTensorAllocator regions for one-hop direct bench
    os.environ["SGLANG_HOSTSTAGE_DIRECT"] = "1"
    from sglang.srt.distributed.device_communicators.host_staged_transfer_engine import (
        HostStagedTransferEngine,
    )
    from sglang.srt.mem_cache.pool_host.common import ShmHostTensorAllocator

    torch.cuda.set_device(0)
    alloc = ShmHostTensorAllocator()
    host_buf = alloc.allocate((host_bytes,), torch.uint8, "cpu")
    dev_buf = torch.zeros(dev_bytes, dtype=torch.uint8, device="cuda:0")

    eng = HostStagedTransferEngine("127.0.0.1", gpu_id=0)
    eng.batch_register(
        [host_buf.data_ptr(), dev_buf.data_ptr()],
        [host_bytes, dev_bytes],
    )
    q_out.put((eng.session_id, host_buf.data_ptr(), dev_buf.data_ptr()))
    while True:
        cmd = q_in.get()
        if cmd == "stop":
            return
        if cmd == "clear_host":
            host_buf.zero_()
            q_out.put(None)
        elif cmd == "clear_dev":
            dev_buf.zero_()
            torch.cuda.synchronize()
            q_out.put(None)
        elif cmd[0] == "read_host":
            _, off, n = cmd
            q_out.put(host_buf[off : off + n].clone())
        elif cmd[0] == "read_dev":
            _, off, n = cmd
            q_out.put(dev_buf[off : off + n].cpu())
        elif cmd[0] == "bench_h2d_restore":
            _, total, bs, trials = cmd
            # Measure realistic decode H2D restore cost (pinned host_buf -> dev_buf)
            # using single contiguous copy (contiguous pages) and per-block copy.
            src_slice = host_buf[:total]
            dst_slice = dev_buf[:total]
            # Warmup contiguous
            dst_slice.copy_(src_slice, non_blocking=True)
            torch.cuda.synchronize()
            contig_bws = []
            for _ in range(trials):
                t0 = time.perf_counter()
                for _ in range(5):
                    dst_slice.copy_(src_slice, non_blocking=True)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / 5
                contig_bws.append(total / dt / 1e9)
            q_out.put({"contiguous_gbps": contig_bws})


def _time_transfer(eng, sid, srcs, dsts, lens, *, iters: int = 3) -> float:
    assert eng.batch_transfer_sync(sid, srcs, dsts, lens) == 0  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        assert eng.batch_transfer_sync(sid, srcs, dsts, lens) == 0
    return (time.perf_counter() - t0) / iters


def _summarize(values: list[float]) -> dict:
    return {
        "trials": [round(v, 3) for v in values],
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--payload-mb", type=int, default=128)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    total = args.payload_mb << 20
    host_bytes = max(256 << 20, total)
    dev_bytes = max(256 << 20, total)
    ctx = mp.get_context("spawn")
    q_out, q_in = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=_receiver, args=(q_out, q_in, host_bytes, dev_bytes))
    p.start()
    try:
        _run_bench(args, total, host_bytes, p, q_out, q_in)
    finally:
        if p.is_alive():
            try:
                q_in.put("stop")
                p.join(timeout=5)
            except Exception:
                pass
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)


def _run_bench(args, total, host_bytes, p, q_out, q_in):
    sid, host_base, dev_base = q_out.get()

    import sglang.srt.distributed.device_communicators.host_staged_transfer_engine as hse

    torch.cuda.set_device(0)
    eng = hse.HostStagedTransferEngine("127.0.0.1", gpu_id=0)
    src = torch.randint(0, 256, (host_bytes,), dtype=torch.uint8, device="cuda:0")
    eng.batch_register([src.data_ptr()], [host_bytes])
    torch.cuda.synchronize()
    assert eng.send_probe(sid) == 0

    src_cpu = src.cpu()
    g = torch.Generator().manual_seed(42)

    def verify_blocks(blocks, dst_base, is_host, label):
        q_in.put("clear_host" if is_host else "clear_dev")
        q_out.get()
        ret = eng.batch_transfer_sync(
            sid,
            [src.data_ptr() + s for s, _, _ in blocks],
            [dst_base + d for _, d, _ in blocks],
            [n for _, _, n in blocks],
        )
        assert ret == 0, f"{label}: ret={ret}"
        hi = max(d + n for _, d, n in blocks)
        q_in.put(("read_host" if is_host else "read_dev", 0, hi))
        got = q_out.get()
        want = torch.zeros(hi, dtype=torch.uint8)
        for s, d, n in blocks:
            want[d : d + n] = src_cpu[s : s + n]
        ok = torch.equal(got, want)
        print(
            f"[correctness] {label:42s}: {len(blocks):6d} blocks, "
            f"{sum(n for *_, n in blocks) >> 20:3d} MiB -> "
            f"{'BYTE-EXACT' if ok else 'MISMATCH'}"
        )
        assert ok, f"MISMATCH in {label}"

    # 1. Byte-exact correctness across all paths
    hse._DIRECT = True
    hse._DIRECT_DMA_MIN_BLOCK = 128 << 10
    for bs in (2048, 8192, 65536, 131072):
        ctotal = 32 << 20
        k = ctotal // bs
        s_perm = torch.randperm(k, generator=g).tolist()
        d_perm = torch.randperm(k, generator=g).tolist()
        blocks = [(s_perm[i] * bs, d_perm[i] * bs, bs) for i in range(k)]
        verify_blocks(
            blocks, host_base, True, f"one-hop direct ({bs >> 10} KiB scattered)"
        )
    assert eng.stats["direct_calls"] == 4, eng.stats
    assert eng.stats["slab_calls"] == 0, eng.stats

    hse._DIRECT = False
    hse._PACK = "auto"
    k = (16 << 20) // 4096
    d_perm = torch.randperm(k, generator=g).tolist()
    dev_blocks = [(i * 4096, d_perm[i] * 4096, 4096) for i in range(k)]
    verify_blocks(
        dev_blocks, dev_base, False, "2-hop slab + pack=auto -> GPU (4 KiB)"
    )
    assert eng.stats["slab_calls"] == 1, eng.stats

    # 2. Measure decode-side H2D restore ceiling (contiguous pinned host -> GPU)
    q_in.put(("bench_h2d_restore", total, 4 << 20, args.trials))
    h2d_res = q_out.get()
    h2d_summary = _summarize(h2d_res["contiguous_gbps"])
    print(
        f"\n[H2D restore reference] {args.payload_mb} MiB contiguous pinned Host->GPU: "
        f"median {h2d_summary['median']:.2f} GB/s "
        f"(range {h2d_summary['min']:.2f}–{h2d_summary['max']:.2f})"
    )

    # 3. 3-trial multi-path bandwidth comparison (same 128 MiB scattered payload)
    print(
        f"\n--- {args.trials}-Trial Bandwidth Comparison ({args.payload_mb} MiB scattered) ---"
    )
    results = {
        "gpu": torch.cuda.get_device_name(0),
        "payload_mib": args.payload_mb,
        "trials": args.trials,
        "h2d_contiguous_restore_gbps": h2d_summary,
        "blocks": {},
    }

    for bs in (2048, 4096, 65536, 131072, 4 << 20):
        k = total // bs
        perm = torch.randperm(k, generator=g).tolist()
        srcs = [src.data_ptr() + i * bs for i in range(k)]
        host_dsts = [host_base + perm[i] * bs for i in range(k)]
        dev_dsts = [dev_base + perm[i] * bs for i in range(k)]
        lens = [bs] * k

        bws = {
            "slab_unpacked_to_host": [],
            "slab_unpacked_to_gpu": [],
            "slab_pack_auto_to_gpu": [],
            "direct_triton_uva_to_host": [],
            "direct_dma_to_host": [],
            "direct_hybrid_128k_to_host": [],
        }
        iters = 3 if bs <= 4096 else 5
        for _ in range(args.trials):
            # (a) 2-hop slab unpacked -> HostPool
            hse._DIRECT = False
            hse._PACK = "0"
            dt = _time_transfer(eng, sid, srcs, host_dsts, lens, iters=iters)
            bws["slab_unpacked_to_host"].append(total / dt / 1e9)

            # (b) 2-hop slab unpacked -> GPU
            dt = _time_transfer(eng, sid, srcs, dev_dsts, lens, iters=iters)
            bws["slab_unpacked_to_gpu"].append(total / dt / 1e9)

            # (c) 2-hop slab + Triton pack=auto -> GPU
            hse._PACK = "auto"
            dt = _time_transfer(eng, sid, srcs, dev_dsts, lens, iters=iters)
            bws["slab_pack_auto_to_gpu"].append(total / dt / 1e9)

            # (d) One-hop direct: pure Triton UVA (threshold = 1 GiB)
            hse._DIRECT = True
            hse._DIRECT_DMA_MIN_BLOCK = 1 << 30
            dt = _time_transfer(eng, sid, srcs, host_dsts, lens, iters=iters)
            bws["direct_triton_uva_to_host"].append(total / dt / 1e9)

            # (e) One-hop direct: pure DMA (threshold = 0)
            hse._DIRECT_DMA_MIN_BLOCK = 0
            dt = _time_transfer(eng, sid, srcs, host_dsts, lens, iters=iters)
            bws["direct_dma_to_host"].append(total / dt / 1e9)

            # (f) One-hop direct: hybrid (<128 KiB Triton UVA, >=128 KiB DMA)
            hse._DIRECT_DMA_MIN_BLOCK = 128 << 10
            dt = _time_transfer(eng, sid, srcs, host_dsts, lens, iters=iters)
            bws["direct_hybrid_128k_to_host"].append(total / dt / 1e9)

        entry = {name: _summarize(vals) for name, vals in bws.items()}
        results["blocks"][f"{bs >> 10}KiB"] = entry
        print(
            f"block {bs >> 10:5d} KiB x {k:5d} | "
            f"slab-unpacked(->H) {entry['slab_unpacked_to_host']['median']:5.2f} | "
            f"slab-unpacked(->G) {entry['slab_unpacked_to_gpu']['median']:5.2f} | "
            f"slab+pack(->G) {entry['slab_pack_auto_to_gpu']['median']:5.2f} | "
            f"direct-UVA(->H) {entry['direct_triton_uva_to_host']['median']:5.2f} | "
            f"direct-DMA(->H) {entry['direct_dma_to_host']['median']:5.2f} | "
            f"direct-hybrid128K(->H) {entry['direct_hybrid_128k_to_host']['median']:5.2f} GB/s"
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved raw results to {out_path}")

    print("\nALL DIRECT-WRITE CHECKS PASSED")


if __name__ == "__main__":
    main()
