"""Standalone check of HostStagedTransferEngine: two processes on this host,
sender GPU -> receiver GPU (or the same GPU), byte-exact compare of random
and of fragmented block lists, per-block and packed paths, then bandwidth.

    python pd_bench/test_hoststage_engine.py [--src-gpu 0 --dst-gpu 0]
"""

import argparse
import multiprocessing as mp
import time

import torch


def receiver(gpu, q_out, q_in, nbytes):
    from sglang.srt.distributed.device_communicators.host_staged_transfer_engine import (
        HostStagedTransferEngine,
    )

    torch.cuda.set_device(gpu)
    eng = HostStagedTransferEngine("127.0.0.1", gpu_id=gpu)
    buf = torch.zeros(nbytes, dtype=torch.uint8, device=f"cuda:{gpu}")
    eng.batch_register([buf.data_ptr()], [nbytes])  # as the PD connector does for its KV pool
    q_out.put((eng.session_id, buf.data_ptr()))
    while True:
        cmd = q_in.get()
        if cmd == "stop":
            return
        if cmd == "clear":
            buf.zero_()
            torch.cuda.synchronize()
            q_out.put(None)
            continue
        off, n = cmd
        q_out.put(buf[off:off + n].cpu())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-gpu", type=int, default=0)
    ap.add_argument("--dst-gpu", type=int, default=0)
    a = ap.parse_args()
    nbytes = 512 << 20
    ctx = mp.get_context("spawn")
    q_out, q_in = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=receiver, args=(a.dst_gpu, q_out, q_in, nbytes))
    p.start()
    sid, dst_base = q_out.get()

    import sglang.srt.distributed.device_communicators.host_staged_transfer_engine as hse

    torch.cuda.set_device(a.src_gpu)
    eng = hse.HostStagedTransferEngine("127.0.0.1", gpu_id=a.src_gpu)
    src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device=f"cuda:{a.src_gpu}")
    eng.batch_register([src.data_ptr()], [nbytes])
    torch.cuda.synchronize()
    assert eng.send_probe(sid) == 0

    def clear():
        q_in.put("clear")
        q_out.get()

    def check(blocks, label):
        """blocks: (src_off, dst_off, n). Reads the whole touched dst span back."""
        clear()
        ret = eng.batch_transfer_sync(sid, [src.data_ptr() + s for s, _, _ in blocks],
                                      [dst_base + d for _, d, _ in blocks], [n for _, _, n in blocks])
        assert ret == 0, ret
        hi = max(d + n for _, d, n in blocks)
        q_in.put((0, hi))
        got = q_out.get()
        want = torch.zeros(hi, dtype=torch.uint8)
        host = src.cpu()
        for s, d, n in blocks:
            want[d:d + n] = host[s:s + n]
        ok = torch.equal(got, want)
        print(f"correctness [{label}]: {len(blocks)} blocks, {sum(n for *_, n in blocks) >> 20} MiB, "
              f"{'byte-exact' if ok else 'MISMATCH'}")
        return ok

    g = torch.Generator().manual_seed(0)
    all_ok = True
    for mode in ["0", "1"]:
        hse._PACK = mode
        label = "packed" if mode == "1" else "per-block"
        # random disjoint blocks of random sizes (packed path: 8-byte aligned)
        cuts = sorted(set((torch.randint(0, (200 << 20) // 8, (4000,), generator=g) * 8).tolist()))
        blocks = [(cuts[i], cuts[i] + (1 << 20), cuts[i + 1] - cuts[i]) for i in range(0, len(cuts) - 1, 2)]
        all_ok &= check(blocks, f"{label}, random sizes")
        # fragmented KV: 2 KiB token slots scattered in both pools, 36 layers x K/V
        slot, layers, ntok = 2048, 72, 600
        for frag in [1, 4]:  # contiguous run length in slots
            src_slots = torch.randperm(3000 // frag, generator=g)[: ntok // frag] * frag
            dst_slots = torch.randperm(3000 // frag, generator=g)[: ntok // frag] * frag
            blocks = []
            for layer in range(layers):
                base = layer * 3000 * slot
                blocks += [(base + int(s) * slot, base + int(d) * slot, frag * slot)
                           for s, d in zip(src_slots, dst_slots)]
            all_ok &= check(blocks, f"{label}, fragmented {frag * 2} KiB blocks")
    # a block larger than a slab must still go (per-block path)
    hse._PACK = "auto"
    all_ok &= check([(0, 0, 80 << 20), (100 << 20, 90 << 20, 4096)], "auto, block > slab")

    for bs in [2 << 10, 4 << 10, 64 << 10, 1 << 20, 16 << 20]:
        total = 128 << 20
        k = total // bs
        perm = torch.randperm(k, generator=g).tolist()  # scattered, like a fragmented pool
        srcs = [src.data_ptr() + i * bs for i in range(k)]
        dsts = [dst_base + perm[i] * bs for i in range(k)]
        line = f"block {bs >> 10:6d} KiB x {k:6d}:"
        for mode in ["0", "1"]:
            hse._PACK = mode
            eng.batch_transfer_sync(sid, srcs, dsts, [bs] * k)
            t = time.perf_counter()
            for _ in range(3):
                eng.batch_transfer_sync(sid, srcs, dsts, [bs] * k)
            dt = (time.perf_counter() - t) / 3
            line += f"  {'packed' if mode == '1' else 'per-block'} {total / dt / 1e9:6.2f} GB/s"
        print(line)
    q_in.put("stop")
    p.join()
    print("ALL BYTE-EXACT" if all_ok else "SOME MISMATCH")


if __name__ == "__main__":
    main()
