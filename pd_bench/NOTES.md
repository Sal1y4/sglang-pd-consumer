# PD disaggregation on consumer GPUs (SGLang 1.0.0) — working notes

Branch `pd-consumer-gpu`, cut from the `v1.0.0` tag. Everything here is local; nothing is pushed.

## Setup decisions

- **Clean upstream.** The dev box's installed sglang carries a local HiCache (#50790) patch. These
  experiments import this worktree's `python/sglang` instead (PYTHONPATH overlay), so the patch never
  enters a measurement.
- **Own router (`router.py`) for both baseline and PD.** sgl-router is a separate Rust package; owning
  the router lets the experiments vary P/D selection and flow control, and using it for the
  baseline too keeps the proxy identical on both sides.
- **Workload.** bench_serving `random`: inputs uniform 512..4096 tokens, outputs 64..512 (one range
  ratio for both, a bench_serving limitation), ignore_eos, Poisson arrivals, 200 requests per run,
  3 seeds per rate, 32-request warm-up burst per server start (without it the first measured run
  showed 10x TTFT outliers from first-call compiles).
- **Goodput.** Requests/s that meet both TTFT ≤ SLO_TTFT and TPOT ≤ SLO_TPOT (TPOT = mean ITL of the
  request), recomputed from per-request data by `summarize.py`.
- **Decode retraction backup = `cpu_tensor`.** See finding F2.

## Findings

### F1. Colocated SGLang does not interleave prefill chunks with decode by default
`--chunked-prefill-size` alone does not bound decode stalls: with `enable_mixed_chunk=False`
(the default) the scheduler runs prefill batches back to back while any prefill is pending, so a
running decode waits for the *whole* prompt, chunk by chunk. Evidence (Qwen3-1.7B, RTX 5070, 2 req/s,
3 seeds): chunk 512 / 2048 / 4096 give ITL P99 193 / 185 / 184 ms, i.e. no effect; the same rate with
short prompts only (32..256 tokens) gives ITL P99 14.5 ms. The fair "chunked prefill" baseline is
therefore `--enable-mixed-chunk` (Sarathi-style piggybacking); both are reported.

### F2. A PD decode server fails to start on a box with < ~10 GiB host memory budget (upstream issue candidate)
In decode mode the retraction backup defaults to `host_pool`, which auto-sizes a HiCache host pool
after a fixed 10 GiB reserve. Under a cgroup memory limit (here an 8 GiB systemd scope; the same
happens in small containers) the budget is ≤ 0 and startup aborts with
"No host memory is left for HiCache after the 10 GiB reserve". Workaround:
`--disaggregation-decode-retraction-backup cpu_tensor`. Candidate fix: fall back to `cpu_tensor`
(or a minimum-size pool) with a warning when the auto-sized budget is empty, instead of failing.

### F3. Functional check: PD output equals colocated output (both backends)
`check_pd_function.sh`, Qwen3-0.6B, both servers on one RTX 5070, 24 prompts of 17..6000 tokens
(multi-chunk sends, lengths off page boundaries), greedy, 64 output tokens:
- serial (one request in flight): mooncake TCP 24/24, NIXL UCX 24/24 token-identical.
- concurrent: 17–18/24 identical for both backends, while the plain server against itself is 24/24.
  The differing requests are the same ones under both backends and one differs at output token 0,
  which the prefill server computes before any KV moves, so the cause is batch composition
  (PD's prefill server batches prompts differently), not the transfer. Confirmation attempted with
  `--enable-deterministic-inference` (needs chunk ≥ 4096): its reference is self-consistent 24/24,
  but the PD side then hit F5.

### F4. NIXL with UCX defaults crashes under concurrency when P and D share a GPU
Concurrent requests: bootstrap timeouts (300 s) on prefill, then the decode process dies with
`CUDA error: an illegal memory access`. With `UCX_TLS=tcp,cuda_copy,self` (host-staged, the path
consumer cards without P2P really use) the same check passes (serial 24/24, concurrent 18/24 as F3).
Likely UCX picks `cuda_ipc` for two processes on one device. Same-GPU is a debugging-only layout;
re-check default UCX on the 2-GPU box before calling it an upstream bug.

### F5. Mooncake TCP: a 4096-token chunk send fails ("Batch ... still busy", "Failed to send kv chunk")
Seen with chunk 4096 (deterministic mode). With page_size 1 every token is its own (layer, K/V)
block unless the allocator happens to give contiguous slots, so one chunk can become tens of
thousands of TCP slices. Being measured in experiment 2 (TTFT overhead vs length, page 1 vs 64).

### F6. Experiment 2: KV transfer cost per request (isolated requests, Qwen3-0.6B, chunk 2048, same GPU)
Extra TTFT of PD over colocated (median of 5, ms); colocated TTFT is 15 / 46 / 107 / 279 ms for 512 / 2048 / 4096 / 8192.

| transfer path | 512 | 2048 | 4096 | 8192 | 940 MB / extra TTFT (not a bandwidth) |
|---|---|---|---|---|---|
| mooncake TCP, default | +81 | +282 | +537 | +1065 | 0.9 |
| mooncake TCP, 8 I/O threads (+4 lanes) | | +286 | | +1116 | no change |
| mooncake TCP, MC_TCP_SLICE_SIZE=4 MiB | | +56 | | +118 | ~8 |
| NIXL UCX tcp+cuda_copy | +36 | +95 | +175 | +348 | 2.7 |
| NIXL UCX tcp+cuda_copy, RNDV frag 4 MiB | | +82 | | +245 | 3.8 |
| hoststage (this branch), decode no-overlap | +13 | +20 | +26 | +31 | (mostly hidden) |

(8192 tokens of Qwen3-0.6B KV = 28 layers x 2 x 8 heads x 128 x 2 B x 8192 = 940 MB.)
- page size 1 vs 64 makes no difference for any backend: fragmentation is not the cost.
- The mooncake cost is per-slice overhead of its TCP transport (default slice is small); more threads
  do nothing, bigger slices recover ~9x. NIXL/UCX over TCP is ~3x better than default mooncake.
- MC_FORCE_SHM looked free (+4 ms) because nothing was sent: the engine logs "using SHM transport
  only" and every send fails at once (prefill "Failed to send kv chunk", decode "Failed to get
  kvcache"). Likely cause: mooncake's SHM transport shares host segments through a shm file, and the
  KV pools are GPU memory, which cannot be shared that way. Discard.
- UCX_TLS=sm,... fails to create endpoints. UCX says why: "no active messages transport ...
  posix/sysv/memory - no peer failure handler, cuda_copy - no am bcopy". NIXL asks for endpoints with
  peer error handling, which the shared-memory transports do not implement, and cuda_copy cannot
  carry control messages, so no transport is left. Discard (would need UCX built with error-handling
  shm or NIXL without peer error mode).
- The last column is NOT a bandwidth: with chunked prefill each chunk's KV is sent while later chunks
  are computed, so extra TTFT is only the part of the transfer that is not hidden. Real send
  throughput comes from the connector log (transfer_stats.py), see F8.
- hoststage: sender cudaMemcpy D2H of each block into a shared pinned tmpfs slab (double-buffered,
  32 MiB), receiver H2D from the slab; control over ZMQ. Standalone: byte-exact, ~20 GB/s for
  >=1 MiB blocks but 0.3 GB/s for 4 KiB blocks (one cudaMemcpyAsync per block) -> batch copy kernel
  is the next step if real transfers turn out block-count bound.
- Columns with "decode no-overlap" pay that cost (F7): mooncake slice-4MiB is +118 with overlap,
  +321 without, so compare hoststage against the no-overlap rows when publishing.

### F7. Decode overlap scheduler + fast KV arrival -> illegal memory access (all fast paths)
Concurrent functional check crashes the decode server with `CUDA error: an illegal memory access`
(seen in mooncake readBody, in hoststage's receiver copy, in the scheduler's copy_done sync) for
mooncake slice 4 MiB, NIXL default UCX (F4) and hoststage, i.e. every path fast enough; slow default
mooncake TCP survives. `--disable-overlap-schedule` on decode removes it for all of them
(hoststage 19/24, slice4m 17/24 concurrent, the usual batch-numerics pattern; serial 24/24).
CUDA_LAUNCH_BLOCKING=1 on decode also hides it (20/24): a timing race, not a bad address
computation in the transfer. Before the crash hoststage saw one receiver copy stall >30 s.
Bisect (hoststage, same GPU): overlap on, decode CUDA graph off -> no crash (18/24 concurrent, 24/24
serial); overlap on, graph on, rerun -> crashes again (3 illegal-access lines, 1 receiver stall).
So it needs overlap scheduling AND CUDA graph replay: most likely a graph replay reads decode
metadata (seq_lens / req_to_token rows of a just-admitted request) that the overlap path updates on
another stream without the graph's stream waiting for it. Not chased further (time box): PD runs use
`--disable-overlap-schedule` on decode and the rental adds a colocated no-overlap control so that
cost is not booked as a PD effect.
Open: does it reproduce with P and D on different GPUs? The rental's p1 checks this first.

### F8. Re-measured with a fair baseline and the connector log (Qwen3-0.6B, same GPU, isolated requests)
Baseline is now colocated with `--disable-overlap-schedule` too, so both sides pay the same
scheduler cost (TTFT 45.5 / 287.2 ms at 2048 / 8192). hoststage slabs are memfd now (no /dev/shm).

| path | extra TTFT 2048 | extra TTFT 8192 | send throughput (bytes / time in engine) | exposed transfer p50 / p90 |
|---|---|---|---|---|
| mooncake TCP default | +286 | +1081 | 0.7 GB/s | 282 / 1057 ms |
| mooncake TCP slice 4 MiB | +97 | +328 | 1.8 GB/s | 103 / 315 ms |
| hoststage | +23 | +23 | 15.8 GB/s | 14 / 17 ms |

- "exposed" = last chunk's send end minus its enqueue (= end of prefill compute): the part of the
  transfer TTFT waits for. Earlier chunks are hidden behind later chunks' compute.
- The old "+118 ms for slice 4 MiB" was against an overlap baseline; against the fair one it is +328.
- Isolated requests send 56 blocks of 4 MiB per call (contiguous pages, merged per layer), so block
  size is not the limit here; under concurrency the KV pool fragments and the rental's
  transfer_stats.py output shows whether blocks shrink (then a gather kernel is worth adding).
- Standalone hoststage after the memfd switch: byte-exact, 4 KiB 0.30 / 64 KiB 4.0 / 1 MiB 17.6 /
  16 MiB 19.6 GB/s. Function check 24/24 serial, 19/24 concurrent (same batch-numerics pattern).

## Upstream PR candidates (report only, do not file)
- F2: decode retraction backup `host_pool` sizes HiCache from host RAM with a fixed 10 GiB reserve
  and fails on boxes / containers with less; fall back to `cpu_tensor` or size from the cgroup.
- F5/F6 (mooncake): TCP transport's default slice size makes it ~0.9 GB/s on one host; 4 MiB
  slices give ~9x. Either a bigger default for TCP or a doc line in SGLang's PD guide for
  RDMA-less setups. Needs the 2-GPU numbers first.
- F7 (SGLang decode): overlap scheduler + fast KV arrival -> illegal memory access. Only after it
  reproduces with P and D on separate GPUs and has a minimal repro; otherwise it may be a
  same-GPU artifact.
- hoststage engine itself: a same-host transfer engine for RDMA-less multi-GPU boxes. Larger
  change; worth an issue/RFC with the 2-GPU numbers rather than a cold PR.
