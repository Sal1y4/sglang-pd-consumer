# 实验报告：SGLang PD 分离的 Host-First KV 传输与调度优化

## 环境与方法

- **硬件**：Vast.ai 4×RTX 3090（PCIe 4.0 x16，每卡 D2H 约 22.4–23.3 GB/s、H2D 约 24.7–25.3 GB/s，卡间 `can_device_access_peer` 全为 `False`，PyTorch 单流跨卡 staged 拷贝实测 **11.3 GB/s**）。开发、功能验证、微基准与单卡端到端趋势验证在本地单张 RTX 5070（WSL2，PCIe D2H 38.9 / H2D 54.9 GB/s）完成。无 NVLink/P2P/RDMA 的数据中心卡（如 L40S/L4/A10）**预期适用，但尚未在对应硬件上实测验证**。
- **软件**：4×3090 压测基线为 SGLang 1.0.0、Mooncake TransferEngine 0.3.14（TCP）、NIXL 1.6.0；Host-First PD 与上游 PR 基于最新 SGLang `main`。
- **模型**：Qwen3-4B（4×3090 主实验），Qwen3-8B + FP8 KV（2 卡附加组），Qwen3-0.6B（单卡 5070 功能与趋势验证）。
- **负载**：4×3090 使用 `bench_serving` 随机数据集（`--random-input-len 4096 --random-output-len 512 --random-range-ratio 0.125`），实际输入在 **512–4096 token 均匀分布（均值 ~2350）**，输出在 **64–512 token 均匀分布（均值 ~290）**，泊松到达。长短 prompt 混合会放大不分离部署下 prefill 对 decode 的阻塞。请求速率按实测单卡饱和吞吐 C（1.67 req/s）取 0.4C、0.7C、0.9C 再乘以卡数，每个点 150 请求 × 2 种子。
- **SLO 与 Goodput**：默认基准为 `TTFT ≤ 1 s` 且 `TPOT ≤ 30 ms`（TPOT 为单请求平均 ITL），同时通过 [slo_sweep.py](../pd_bench/slo_sweep.py) 扫描 `TTFT ∈ {1s, 2s}` × `TPOT ∈ {15, 20, 25, 30} ms` 多档交互式 SLO。
- **公平对比**：真双卡验证确认 decode overlap 调度无崩溃，所有 4×3090 压测均保留相同调度器开关；不分离基线主动补充 `--enable-mixed-chunk`（chunk 512）以消除默认不交错偏置；两种部署共用同一路由器 `pd_bench/router.py`。

---

## 结果 1：KV 传输是核心瓶颈（单请求，P=GPU0，D=GPU1）

![KV Transfer Comparison](figures/kv_transfer_comparison.png)

PD 比不分离多出来的 TTFT（中位数，ms）：

| 传输路径 | 512 | 1024 | 2048 | 4096 | 8192 | 实测发送带宽 | 暴露延迟 p50 / p90 |
|---|---|---|---|---|---|---|---|
| Mooncake TCP（默认） | +88 | +110 | +195 | +192 | +360 | 1.1 GB/s | 175 / 340 ms |
| Mooncake TCP（4 MiB 切片） | +85 | +114 | +174 | +170 | +233 | 1.3 GB/s | 154 / 215 ms |
| **hoststage（双缓冲）** | **+31** | **+34** | **+39** | **+38** | **+45** | **12.7 GB/s** | **19 / 20 ms** |

- `hoststage` 实测发送带宽达 **12.7 GB/s（TCP 的 11.5×）**，且**高于 PyTorch 单流跨卡 staged 拷贝的 11.3 GB/s**——这直接来自双缓冲流水线将第 `i+1` 片的 D2H 与第 `i` 片的 H2D 重叠。
- 分块 prefill 时，前面 chunk 的传输与后续 chunk 的计算重叠，因此不能直接用“KV 字节数 / 额外 TTFT”算带宽，必须以连接器打点（`xfer_log.py`）的 `send GB/s` 与末 chunk 的 `exposed ms` 为准。

---

## 结果 2：2 卡与 4 卡多档 SLO 有效吞吐（Goodput）

![SLO-Tier Goodput on 4x3090](figures/slo_goodput_4x3090.png)

### 2 卡：1P1D 与 2 个不分离副本（Qwen3-4B，TTFT ≤ 1 s）

| 配置 | 速率 | Goodput (`TPOT≤30`) | Goodput (`TPOT≤20`) | TTFT p50 | TPOT p99 | ITL p99 |
|---|---|---|---|---|---|---|
| 不分离 ×2（default） | 1.3 | 1.29 | 0.97 | 402 ms | 27.7 ms | 82 ms |
| 不分离 ×2（mixed512） | 2.3 | 1.25 | 0.27 | 661 ms | 50.4 ms | 100 ms |
| 不分离 ×2（default） | 3.0 | 0.98 | 0.08 | 526 ms | 55.9 ms | 532 ms |
| PD，TCP | 1.3 | 0.31 | 0.31 | 1436 ms | 17.3 ms | 19 ms |
| PD，切片 4 MiB | 1.3 | 0.61 | 0.61 | 1267 ms | 17.5 ms | 20 ms |
| **PD，hoststage** | **1.3** | **1.13** | **1.13** | 590 ms | 17.2 ms | 20 ms |
| **PD，hoststage** | **2.3** | **1.00** | **0.97** | 1058 ms | 19.7 ms | 26 ms |
| **PD，hoststage** | **3.0** | **0.56** | **0.53** | 3310 ms | 20.6 ms | 28 ms |

- **传输路径决定 PD 能否工作**：在 1.3 req/s 下，`hoststage` goodput 是默认 TCP 的 **3.6×**；TCP 与切片版在负载下传输队列排队中位数高达 **5.0–6.7 秒**，而 `hoststage` 仅 **0.6 ms**。
- **SLO 松紧决定 PD 与不分离的胜负边界**：在宽松 SLO（`TPOT ≤ 30 ms`）下，1P1D 因只有单卡做 prefill，高负载 TTFT 排队导致 goodput 不如 2 副本不分离；但收紧至交互式体验要求的 **`TPOT ≤ 20 ms`（50 tok/s）** 后，2.3 req/s 下 1P1D `hoststage` goodput（**0.97**）反超不分离 `mixed512`（0.27）达 **3.6×**、反超 `default`（0.44）达 **2.2×**。

### 4 卡：xPyD 配比与紧 SLO 优势（Qwen3-4B，TTFT ≤ 1 s）

![Decode ITL CDF and xPyD](figures/decode_itl_tail_cdf.png)

| 配置 | Goodput `TPOT≤30` (2.7 / 4.7 / 6.0) | Goodput `TPOT≤20` (2.7 / 4.7 / 6.0) | ITL p99 (6.0 req/s) |
|---|---|---|---|
| 不分离 ×4（mixed512） | 2.46 / 2.65 / 1.65 | 2.03 / 0.86 / 0.28 | 102 ms |
| 1P3D | 0.97 / 0.07 / 0.06 | 0.97 / 0.07 / 0.06 | 17 ms |
| **2P2D（hoststage）** | **2.41 / 2.68 / 2.00** | **2.41 / 2.67 / 1.99** | **28 ms** |
| 3P1D | 2.09 / 0.98 / 0.58 | 1.42 / 0.10 / 0.06 | 34 ms |

- **紧 SLO 下显著优势（约 3.1×）**：在 `TTFT ≤ 1 s, TPOT ≤ 20 ms` 下，2P2D 在 4.7 req/s 达到 **2.67 vs 0.86（3.1×）**；在 6.0 req/s 下均值 1.99 vs 0.28（2 种子方差较大，详见下方配对分析）；放宽至 `TPOT ≤ 30 ms` 时 4.7 req/s 两边持平（2.68 vs 2.65），6.0 req/s 下 2P2D 高 21%（2.00 vs 1.65）；若放宽至 `TTFT ≤ 2 s, TPOT ≤ 20 ms`，4.7 req/s 下达 **3.42 vs 0.92（3.7×）**。
- **配对种子（Paired-Seed）统计说明**：`REPORT.md` 中高负载点（如 6.0 req/s）的 2 种子标准差较大（2P2D `2.00 ± 1.64` vs 不分离 `1.65 ± 1.72`），并非噪声，而是 150 请求短窗下泊松采样波动所致——`seed 2` 随机抽到的平均输入比 `seed 1` 长 9%（2495 vs 2286 token）且到达时间窗短 18%（等价 token 到达率高出约 30%），把两种系统同时推过饱和拐点。**按相同 seed 配对比较**，6.0 req/s 下 2P2D 在两个 seed 上均占优：
  - `seed 1`：`3.16 vs 2.87`（+10%，ITL p99：27.3 vs 96.4 ms）
  - `seed 2`：`0.85 vs 0.44`（+93%，ITL p99：28.7 vs 107.6 ms）
- **ITL CDF 的物理含义**：从原始逐 token ITL CDF 可见，即使开启 `--enable-mixed-chunk`（512），高负载下不分离基线仍有约 20% 的 decode step 落在 88–108 ms 平台（被 prefill 分块打断）；而 PD 将整条曲线锁在 20–28 ms 区间内。

---

## 结果 3：负载下的 KV 碎片化与 Triton 打包优化

- **4×3090 发现二次瓶颈**：单请求时每次发送 72 个 2 MiB 连续块，`hoststage` 达 12.7 GB/s；但高负载下 KV 池碎片化，块大小缩至 p10 2 KiB、p50 4 KiB，逐块 `cudaMemcpyAsync` 的 launch 开销主导，实际带宽掉到 **3.3 GB/s**（8B FP8 为 2.1 GB/s，3P1D 因汇聚叠加单线程接收掉到 1.4 GB/s）。作为印证，1P3D 时 decode 池较空、块更大（p50 344 KiB），带宽回到 **10.2 GB/s**。
  - **同载荷（固定 288 MiB）定量对照**：从 4×3090 原始 `xfer` 日志筛选单次传输恰好为 288 MiB 的调用，对比连续组（`block p50 > 4 KiB`）与碎片组（`block p50 ≤ 4 KiB`）：
    - `1P1D`：连续组（n=360，中位 144 块）中位耗时 **19.12 ms**；碎片组（n=85，中位 12,096 块）中位耗时 **153.85 ms（慢 8.0×）**。所有 ≥1 MiB 调用中，碎片组仅占 **18.9% 的传输字节**，却吃掉了 **67.5% 的累计引擎时间**。
    - `2P2D`：连续组（n=417，中位 72 块）中位耗时 **18.93 ms**；碎片组（n=48，中位 13,428 块）中位耗时 **184.31 ms（慢 9.7×）**。碎片组仅占 **9.6% 的传输字节**，却占用了 **53.1% 的累计引擎时间**。
- **Triton GPU Gather/Scatter 打包实现与验证**：已在 [host_staged_transfer_engine.py](../src/host_staged_transfer_engine.py) 中实现 `SGLANG_HOSTSTAGE_PACK=auto` 路径——当平均块低于 256 KiB 且两端均为显存时，sender 用 Triton kernel 将碎块聚合成连续 device staging buffer 后单次大 DMA 拷入共享 slab，receiver 单次拷入后 scatter 还原。
  - 在本地单卡 RTX 5070 碎片池负载（`exp_pack.sh`，中位块 2 KiB）下实测：发送带宽由 **1.5 GB/s 提升至 4.4 GB/s**，exposed 延迟 p90 由 **766.8 ms 降至 120.7 ms**，且通过 `test_hoststage_engine.py` 逐字节比对与 `SGLANG_HOSTSTAGE_VERIFY=1` CRC32 校验（4×3090 端到端 `p8` 脚本已就绪）。

---

## 结果 4：Qwen3-8B + FP8 KV（2 卡）

- FP8 将 KV 字节数减半，`hoststage` 额外 TTFT 从 49–58 ms 降至约 **47 ms**（TCP 下仍需 102–125 ms）。
- 负载下（1.2 req/s）：在 `TTFT ≤ 1 s, TPOT ≤ 30 ms` 下 1P1D goodput 为 **0.35 vs 0.19（1.9×）**；收紧至 `TPOT ≤ 25 ms` 后扩大至 **0.35 vs 0.04（8.6×）**（`TTFT ≤ 2 s, TPOT ≤ 25 ms` 下 **0.73 vs 0.10，7.5×**），TPOT p99 由 65 ms 降至 26 ms。

---

## 结果 5：基于 SGLang `main` 的 Host-First PD 演进（RTX 5070 实测）

![Host-First 3-Trial Microbenchmark and Single-GPU E2E](figures/hostfirst_direct_write_5070.png)

在无 P2P/RDMA 的消费卡场景下，KV 传输天然必经主机内存；进一步探索把解码端主机内存升级为正式的 KV 接收层（Host-First PD），在预填充排队期间不占 Decode GPU 显存，并省去中转 slab 的额外拷贝。**需要明确说明的代价**：KV 先写入 Decode 主机内存后，在真正参与 decode attention 之前仍需执行一次 H2D 还原拷贝回显存。

### 5.1 上游 PR（均已提交，尚未合并）

1. **PR #62633（已提交，[sgl-project/sglang#62633](https://github.com/sgl-project/sglang/pull/62633)，补丁 `patches/01-*`）**：
   - 修复小主机内存 / cgroup 容器下自动选择 `host_pool` 作为 decode retraction backup 导致启动失败的问题。
   - 经多轮复审与 Gloo 双进程验证，当预算不足或 cgroup 不可读时，所有 rank 通过 `all_reduce_launch_ranks` 一致降级为 **`none`**（避免静默落回无界 `cpu_tensor` 触发主机 OOM），并精确核算 MHA/非对称大页/draft 池映射长度与二次采样波动。
   - 验证：`pytest test/registered/kv_cache/test_hicache_auto_size.py` **15/15 通过**。
2. **PR #62634（已提交，[sgl-project/sglang#62634](https://github.com/sgl-project/sglang/pull/62634)，补丁 `patches/02-*`）**：
   - **社区前置工作说明**：SGLang 社区此前已有 Mooncake host destination 草案 [#45990](https://github.com/sgl-project/sglang/pull/45990)（因超时被 stale bot 关闭、未合并）以及 NIXL 后端的 [#51559](https://github.com/sgl-project/sglang/pull/51559)（在审），本工作并非“首创”，而是在最新 `main` 的 `wire/v2` 与 deferred-release 架构上补齐完整的 Mooncake 协议支持与生命周期安全。
   - 在严格保持 `tv1` 冻结的前提下新增 `mooncake/wire/v2.py`，双注册 GPU KV 与 Host KV 缓冲区，按请求 `KVTransferDestination` 选址；旧 `tv1` prefill、异构 TP、SWA/state 池或关闭 deferred-release 时自动回退 `DEVICE`（并保留 `AscendKVManager` 兼容），禁止静默写错目标。
   - 修复部分 `send_metadata` publish / 传输失败后导致的 host 页永久泄漏（按已成功发布的 `prefill_rank` 集合核对 ACK，`_rebind()` 重置追踪器，HOST 路径强制 `force_arm=True` 并在 `_do_release` 清理延迟追踪器）。
   - 验证：新增 **9** 项定向单测（`test_mooncake_host_destination.py`），核心 3 套件 **148/148** 通过（+ `test_mooncake_transfer_batching.py` 24 + `test_disaggregation_wire.py` 115），完整 7 个 disaggregation 相关套件（含 deferred release / connection pool / Ascend）**204/204** 通过。

### 5.2 同机 `P GPU → D Shared Host Pool` 一跳直写（3 轮微基准）

- **默认关闭**：`SGLANG_HOSTSTAGE_DIRECT` 默认为 **`0`**（不改变原有 `hoststage` 行为），设 `SGLANG_HOSTSTAGE_DIRECT=1` 开启。Decode 侧 `ShmHostTensorAllocator` 通过 Unix socket `SCM_RIGHTS` 导出 `memfd`，Prefill 侧 `mmap` 后执行 `cudaHostRegisterMapped` + `cudaHostGetDevicePointer`（兼容 WSL2/WDDM UVA 映射）直接写入对端 host 池；保留 2-hop slab 回退与超时隔离。
- **UVA vs DMA 交叉点与前期两次运行差异解释**：
  - 前期单次测试中曾出现 4 MiB 为 `18.24 vs 36.54 GB/s`、64 KiB 为 `18.29 vs 14.50 GB/s` 的差异，原因正是分发阈值不同：纯 Triton UVA 核在 64–128 KiB 稳定达到 ~18.2–18.4 GB/s，但在 4 MiB 处受限于 SM UVA 写吞吐停在 ~21.6 GB/s；硬件 Copy Engine `cudaMemcpyAsync` D2H 在 64–128 KiB 仍受 launch/映射开销拖累（中位 7.12 / 12.82 GB/s 且波动大），到 4 MiB 才跃升至 **34.3–34.8 GB/s**。因此当前实现将混合分发阈值设为 **`256 KiB`**（`SGLANG_HOSTSTAGE_DIRECT_DMA_KB=256`，`<256 KiB` 走 Triton UVA，`≥256 KiB` 走 Copy Engine DMA）。
- **RTX 5070 3 轮 128 MiB 离散块实测**（同一载荷、同脚本 [bench_hostfirst_direct.py](../pd_bench/bench_hostfirst_direct.py)，原始数据见 [results/rtx5070/microbench_direct_vs_pack.json](../results/rtx5070/microbench_direct_vs_pack.json)，所有路径均通过 100% 字节级校验）：

| 块大小（128 MiB） | Slab 逐块 (`→Host`) | Slab 逐块 (`→GPU`) | **Slab+Pack (`→GPU`)** | Direct UVA (`→Host*`) | Direct DMA (`→Host*`) | **Direct 混合 256K (`→Host*`)** |
|---|---|---|---|---|---|---|
| 2 KiB（65,536 块） | 0.33 (0.27–0.34) | 0.18 (0.17–0.21) | **3.89 (3.56–6.99)** | 10.92 (10.85–11.12) | 0.39 (0.34–0.43) | **10.92 (10.85–11.12)** |
| 4 KiB（32,768 块） | 0.69 (0.62–0.81) | 0.36 (0.21–0.39) | **10.92 (10.29–11.46)** | 12.04 (11.55–12.47) | 0.67 (0.64–0.69) | **12.04 (11.55–12.47)** |
| 64 KiB（2,048 块） | 4.32 (4.23–4.96) | 2.70 (1.82–3.38) | **15.48 (15.19–15.70)** | 18.18 (18.07–18.21) | 7.12 (4.99–12.56) | **18.18 (18.07–18.21)** |
| 128 KiB（1,024 块） | 5.58 (4.92–6.65) | 5.34 (4.73–7.06) | **16.09 (12.57–16.18)** | 18.35 (18.08–18.47) | 12.82 (11.43–20.13) | **18.35 (18.08–18.47)** |
| 4 MiB（32 块） | 10.32 (10.04–10.49) | 17.58 (17.38–17.73) | **17.49 (17.48–17.79)** | 21.62 (16.75–21.89) | 34.33 (34.27–34.53) | **34.33 (34.27–34.53)** |

- **测试条件与 H2D 还原代价说明**：
  - `Slab+Pack (→GPU)` 已经把数据完整搬入对端 **GPU 显存**（在 4 KiB 即可达 10.92 GB/s，64–128 KiB 达 15.5–16.1 GB/s）；`Direct (→Host*)` 仅写入对端 **Host 内存池**，解码前仍需把 KV 从 Host 拷回 Decode GPU。
  - 同脚本测得 128 MiB 连续 `ShmHostTensorAllocator` 缓冲区通过 PyTorch `.copy_()` 拷回 GPU 的中位带宽为 **9.76 GB/s**（`9.75–11.45`，因 PyTorch 未将 `cudaHostRegister` 的 mmap 内存识别为 `is_pinned()`；CUDA 原生锁页/JIT 路径可达 ~46–54 GB/s）。

### 5.3 有界分块 Restore 与 RTX 5070 三配置 × 3 种子端到端实验

- **机制与功能验证**：通过 `SGLANG_DISAGG_HOST_RESTORE_CHUNK_TOKENS=1024` 在活跃 decode 期间按 FIFO 分块还原（空闲时一次性还原），并保持 `retraction_backup` 非空直至末块提交以防止半恢复请求提前入批、abort 时先同步事件再释放 host 页。真实双进程 1P1D（`Qwen3-0.6B`，`page_size=64` 与 `page_size=1`）下串行 **8/8 与 colocated 基线逐 token 一致**，零 CRC 错配、零 host 池泄漏。
- **关于并发 8192-token ITL 尖峰**：早期单卡 5070 两组对照中，一组测得最大 ITL `23.31 → 15.31 ms`，另一组测得 `16.78 → 16.64 ms`（几乎无差别），受单卡 P+D 争抢影响方差大，因此**本报告不宣称分块还原已证实降低 ITL 尖峰**，仅确认输出一致与零泄漏。
- **单卡 5070 三配置 × 3 种子端到端对比**（脚本 [bench_e2e_3way_5070.py](../pd_bench/bench_e2e_3way_5070.py)，`Qwen3-0.6B`，`page_size=1`，`context_length=4096`，`hicache_size=2`，`--disable-decode-cuda-graph --disable-overlap-schedule`，泊松到达 2.0 req/s，每轮 24 请求，输入 512–2048 / 输出 64–192 token，全部 9 轮 216/216 请求成功；原始逐请求 JSONL 与汇总见 [results/rtx5070/e2e_1p1d_3way/summary.json](../results/rtx5070/e2e_1p1d_3way/summary.json)）：

| 配置（中位数，括号内为 3 seeds 范围） | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | TPOT p99 (ms) | Max ITL (ms) | Goodput `2s/30ms` (rps) |
|---|---|---|---|---|---|---|
| `hoststage_unpacked` (`pack=0`) | 151.4 (138.4–170.1) | 342.2 (302.7–1096.5) | 27.65 (26.70–27.68) | 28.76 (28.26–33.33) | 90.9 (66.7–427.1) | 1.36 (1.29–1.48) |
| `hoststage_pack` (`pack=auto`) | **136.0** (133.2–141.8) | 236.6 (192.4–441.9) | 26.32 (26.13–26.76) | 29.02 (27.19–30.37) | 125.2 (51.5–136.0) | 1.43 (1.24–1.49) |
| `hostfirst_direct` (`direct=1, chunk=1024`) | 143.2 (137.0–177.9) | **204.9** (203.6–340.8) | **23.86** (21.99–26.67) | **25.49** (23.23–29.02) | **61.3** (59.9–192.7) | **1.46** (1.36–1.55) |

- **单卡趋势解读与边界**：
  1. `hoststage_pack` 相比 `hoststage_unpacked` 在 TTFT p50（`-15.4 ms`）、TTFT p99（消除 seed 1 的 `1096.5 ms` 尾延迟）与最大 ITL 上界（`427.1 → 136.0 ms`）均有改善。
  2. `hostfirst_direct` 的 TTFT p50 比 `hoststage_pack` 略高 **+7.2 ms**（`143.2 vs 136.0 ms`），直接体现了 KV 落主机后再做 H2D 还原的代价；同时 3 颗 seed 的 TTFT p99、TPOT p50/p99 与 `2s/30ms` Goodput 均略有占优（按 seed 配对：`1.46/1.43/1.36`、`1.36/1.24/1.29`、`1.55/1.49/1.48`），但 seed 1 的 Max ITL 仍有 `192.7 ms`。
  3. **严格声明**：本组实验为单张 RTX 5070 上 P/D 共卡且关闭 CUDA Graph 与 overlap（因此所有配置 TPOT 均在 22–28 ms，更严的 `1s/20ms` 档三者 Goodput 均为 0），仅能用于端到端功能验证与单卡趋势参考，**不能等同于多卡生产吞吐结论**。

---

## 排错记录与上游问题线索

- **Mooncake TCP / SHM**：默认切片过小导致同机仅 ~1 GB/s；`MC_FORCE_SHM` 面向 host memory segment 而非 GPU KV pool，启用后所有发送立即失败。
- **NIXL / UCX**：同卡默认 UCX 并发触发 illegal memory access；容器内默认初始化超 60 s；`UCX_TLS=sm` 因共享内存传输不支持 NIXL 要求的对端错误处理而无法建链。
- **Decode Overlap + CUDA Graph 竞态（F7）**：同卡 P/D 共享 GPU 时，overlap 调度 + CUDA graph + 快速 KV 到达触发 `illegal memory access`；在 4×3090 真双卡（P=GPU0, D=GPU1）上未复现。
- **小内存/cgroup 容器 Decode 启动失败（F2，PR #62633 已提交，见 `patches/01-*`）**：decode 自动选择 `host_pool` 作为 retraction backup 时在预算不足或 cgroup 不可读容器内启动即报错；已实现多 rank 一致性预算探测并在仅用于 retraction 的自动路径下降级为 `none` + warning（15/15 单测通过）。
- **租机工程细节**：`python-build-standalone` 缺少 `os.memfd_create`（改为 libc 调用并优先 `/dev/shm`）；`bench_serving` 随机数据集离线需预下载 ShareGPT；探针增加 error/abort 帧检测避免将失败请求误计为极快首 token。
