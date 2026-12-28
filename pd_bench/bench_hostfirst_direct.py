"""2-process GPU correctness + bandwidth test for HostStagedTransferEngine:
verifies both one-hop direct write into a peer ShmHostTensorAllocator host pool
and double-buffered slab fallback to a peer GPU buffer.
"""

from __future__ import annotations

import multiprocessing as mp
import time

import torch


def _receiver(q_out, q_in, host_bytes: int, dev_bytes: int):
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


def main():
    host_bytes = 256 << 20
    dev_bytes = 64 << 20
    ctx = mp.get_context("spawn")
    q_out, q_in = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=_receiver, args=(q_out, q_in, host_bytes, dev_bytes))
    p.start()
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
            f"[correctness] {label:38s}: {len(blocks):6d} blocks, "
            f"{sum(n for *_, n in blocks) >> 20:3d} MiB -> "
            f"{'BYTE-EXACT' if ok else 'MISMATCH'}"
        )
        assert ok, f"MISMATCH in {label}"

    # 1. One-hop direct write into peer ShmHostTensorAllocator host pool
    for bs in (2048, 8192, 131072):
        total = 32 << 20
        k = total // bs
        s_perm = torch.randperm(k, generator=g).tolist()
        d_perm = torch.randperm(k, generator=g).tolist()
        blocks = [(s_perm[i] * bs, d_perm[i] * bs, bs) for i in range(k)]
        verify_blocks(blocks, host_base, True, f"one-hop direct ({bs >> 10} KiB scattered)")

    assert eng.stats["direct_calls"] == 3, eng.stats
    assert eng.stats["slab_calls"] == 0, eng.stats

    # 2. Slab fallback to peer GPU device buffer (e.g. rebootstrap)
    k = (16 << 20) // 4096
    d_perm = torch.randperm(k, generator=g).tolist()
    dev_blocks = [(i * 4096, d_perm[i] * 4096, 4096) for i in range(k)]
    verify_blocks(dev_blocks, dev_base, False, "slab fallback -> GPU device (4 KiB)")
    assert eng.stats["slab_calls"] == 1, eng.stats

    # 3. Bandwidth comparison: One-Hop Direct Write vs 2-Hop Slab Path (128 MiB scattered)
    print("\n--- Bandwidth (128 MiB scattered -> Decode ShmHostPool) ---")
    for bs in (2048, 4096, 65536, 131072, 4 << 20):
        total = 128 << 20
        k = total // bs
        perm = torch.randperm(k, generator=g).tolist()
        srcs = [src.data_ptr() + i * bs for i in range(k)]
        dsts = [host_base + perm[i] * bs for i in range(k)]
        lens = [bs] * k

        # One-hop direct
        hse._DIRECT = True
        assert eng.batch_transfer_sync(sid, srcs, dsts, lens) == 0
        t0 = time.perf_counter()
        for _ in range(5):
            assert eng.batch_transfer_sync(sid, srcs, dsts, lens) == 0
        dt_direct = (time.perf_counter() - t0) / 5

        # 2-hop slab path
        hse._DIRECT = False
        assert eng.batch_transfer_sync(sid, srcs, dsts, lens) == 0
        t0 = time.perf_counter()
        for _ in range(3):
            assert eng.batch_transfer_sync(sid, srcs, dsts, lens) == 0
        dt_slab = (time.perf_counter() - t0) / 3

        bw_d = total / dt_direct / 1e9
        bw_s = total / dt_slab / 1e9
        print(
            f"block {bs >> 10:5d} KiB x {k:5d}: "
            f"one-hop direct {bw_d:6.2f} GB/s ({dt_direct * 1e3:5.2f} ms) | "
            f"2-hop slab {bw_s:6.2f} GB/s ({dt_slab * 1e3:6.2f} ms) | "
            f"{bw_d / bw_s:5.2f}x"
        )

    q_in.put("stop")
    p.join()
    print("\nALL DIRECT-WRITE CHECKS PASSED")


if __name__ == "__main__":
    main()
