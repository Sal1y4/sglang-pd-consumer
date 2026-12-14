"""Standalone check of HostStagedTransferEngine: two processes on this host,
sender GPU -> receiver GPU (or the same GPU), random block lists, byte-exact
compare, then bandwidth for a few block sizes.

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
    q_out.put((eng.session_id, buf.data_ptr()))
    while True:
        cmd = q_in.get()
        if cmd == "stop":
            return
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

    from sglang.srt.distributed.device_communicators.host_staged_transfer_engine import (
        HostStagedTransferEngine,
    )

    torch.cuda.set_device(a.src_gpu)
    eng = HostStagedTransferEngine("127.0.0.1", gpu_id=a.src_gpu)
    src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device=f"cuda:{a.src_gpu}")
    torch.cuda.synchronize()
    assert eng.send_probe(sid) == 0

    # correctness: 2000 random disjoint blocks, some larger than a slab
    g = torch.Generator().manual_seed(0)
    cuts = sorted(set(torch.randint(0, 200 << 20, (4000,), generator=g).tolist()))
    blocks = [(cuts[i], cuts[i + 1] - cuts[i]) for i in range(0, len(cuts) - 1, 2)]
    blocks.append((200 << 20, 80 << 20))  # one block > slab
    ret = eng.batch_transfer_sync(sid, [src.data_ptr() + o for o, _ in blocks],
                                  [dst_base + o for o, _ in blocks], [n for _, n in blocks])
    assert ret == 0, ret
    bad = 0
    for o, n in blocks[::50] + blocks[-1:]:
        q_in.put((o, n))
        got = q_out.get()
        bad += int(not torch.equal(got, src[o:o + n].cpu()))
    print(f"correctness: {len(blocks)} blocks, {sum(n for _, n in blocks) >> 20} MiB, mismatched checked blocks: {bad}")

    for bs in [4 << 10, 64 << 10, 1 << 20, 16 << 20]:
        total = 256 << 20
        k = total // bs
        srcs = [src.data_ptr() + i * bs for i in range(k)]
        dsts = [dst_base + i * bs for i in range(k)]
        eng.batch_transfer_sync(sid, srcs, dsts, [bs] * k)
        t = time.perf_counter()
        for _ in range(3):
            eng.batch_transfer_sync(sid, srcs, dsts, [bs] * k)
        dt = (time.perf_counter() - t) / 3
        print(f"block {bs >> 10:6d} KiB x {k:6d}: {total / dt / 1e9:6.2f} GB/s  ({dt * 1e3:.1f} ms / 256 MiB)")
    q_in.put("stop")
    p.join()


if __name__ == "__main__":
    main()
