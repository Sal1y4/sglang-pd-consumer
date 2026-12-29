# SGLang PD 分离：Host-First KV 传输与调度优化

面向 SGLang Prefill/Decode（PD）分离架构的系统优化与评测：针对无 NVLink / 无 PCIe P2P / 无 RDMA 的 PCIe 多卡环境（已在 4×RTX 3090 与单卡 RTX 5070 实测；无 P2P/RDMA 的 L40S/L4/A10 等数据中心卡**预期适用，尚未在对应硬件验证**），定位并打通 KV 传输瓶颈，并基于最新 SGLang `main` 实现 Mooncake `tv2` Host 接收支持、同机一跳直写（默认关闭，需显式开启）、主机内存生命周期修复与有界分块还原。

*English summary: Systems optimization and evaluation for SGLang Prefill/Decode (PD) disaggregation across PCIe multi-GPU servers without NVLink / PCIe P2P / RDMA (measured on 4× RTX 3090 and 1× RTX 5070; expected to apply to non-P2P/non-RDMA L40S/L4/A10 instances, unverified on those GPUs). On 4× RTX 3090 (SGLang 1.0.0), our double-buffered pinned-SHM `HostStagedTransferEngine` lifts single-request send throughput from 1.1 GB/s (Mooncake TCP) to **12.7 GB/s**, delivers **3.6×** 1P1D goodput over Mooncake TCP, and cuts high-load decode ITL P99 from **102 ms to 28 ms** (2P2D reaches ~3.1× goodput vs 4× colocated mixed-chunk under strict `TPOT ≤ 20 ms`, and ties at `30 ms`, 2 seeds). Extending to latest SGLang `main`, we submitted upstream PRs for decode retraction low-memory fallback to `none` ([#62633](https://github.com/sgl-project/sglang/pull/62633), submitted) and Mooncake `tv2` dual device+host destination with host-abort leak fixes ([#62634](https://github.com/sgl-project/sglang/pull/62634), submitted, building on prior community efforts [#45990](https://github.com/sgl-project/sglang/pull/45990) and NIXL [#51559](https://github.com/sgl-project/sglang/pull/51559)), plus an opt-in **one-hop GPU→peer shared host-pool direct write** path and **bounded chunked H2D restore** verified on RTX 5070 (with explicit accounting of the subsequent H2D restore cost; multi-GPU ITL-spike gains remain to be verified).*

## 核心思路：定位瓶颈 → 引擎改进 → 碎片化优化 → 公平验证

1. **发现传输瓶颈**：无 RDMA 时 SGLang 的 Mooncake 后端退化为 TCP。在连接器中植入传输打点（`xfer_log.py`）后，定位到即使 P/D 在同一台机器，默认 Mooncake TCP 发送带宽也仅 **1.1 GB/s**（8K prompt 多出 360 ms TTFT，高负载下传输队列排队 **5–7 秒**）；同时验证了 `MC_FORCE_SHM`（仅面向 host memory segment，不适配 GPU KV pool）和 `UCX_TLS=sm`（缺少 NIXL 要求的 peer failure handler）不可用。
2. **双缓冲主机中转引擎**：实现 `HostStagedTransferEngine`（实现 SGLang 原生 `KVTransferEngine` 接口，设置 `SGLANG_MOONCAKE_TRANSFER_ENGINE=hoststage` 即可切换，对 SGLang 本体侵入仅约 30 行）。同机 P/D 跳过 TCP 协议栈，通过 `/dev/shm`（容器小 shm 下自动降级 `memfd`）锁页共享内存 + 双缓冲流水线，重叠 sender D2H 与 receiver H2D。
3. **高负载碎片化打包（Triton Gather/Scatter）**：4×3090 高负载打点暴露出二次瓶颈——KV pool 碎片化导致单次发送块从中位 2 MiB 缩至 2–4 KiB，逐块 `cudaMemcpyAsync` 退化为 launch-bound（带宽掉至 3.3 GB/s）。新增 `SGLANG_HOSTSTAGE_PACK=auto` 路径：当平均块小于阈值时，用 Triton GPU kernel 将碎块聚合进连续显存缓冲，单次大 DMA 拷出，对端一次拷入再 scatter 还原；配套 `SGLANG_HOSTSTAGE_VERIFY=1` 逐字节 CRC32 校验。
4. **多卡公平评测**：在 4×RTX 3090（PCIe 4.0 x16）上与 `--enable-mixed-chunk`（Sarathi 风格混合分块）及同路由、同 decode overlap 开关做全量对比，覆盖多档 SLO 扫描与 Qwen3-8B FP8 KV。
5. **面向 SGLang `main` 的 Host-First PD 演进**：既然无 P2P/RDMA 消费卡传输必经主机内存，进一步探索把解码端主机内存作为正式 KV 接收层——在 SGLang 上游社区已有探索（已关闭草案 [#45990](https://github.com/sgl-project/sglang/pull/45990) 与 NIXL [#51559](https://github.com/sgl-project/sglang/pull/51559)）的基础上，实现 Mooncake `tv2`（Device + Host 双注册，保持 `tv1` 冻结）与 Host Abort 永久泄漏修复（PR `#62634`，已提交）、小内存 decode retraction 自动降级修复（PR `#62633`，已提交）、同机 **`P GPU → D 共享 Host Pool` 一跳直写**（默认关闭，设 `SGLANG_HOSTSTAGE_DIRECT=1` 开启）以及 **有界分块 Restore（1024-token 预算）+ Admission 守卫**。同时明确记录代价：KV 先落主机内存后，解码前仍需执行一次 H2D 拷贝回显存。

## 主要结果（4×RTX 3090，PCIe 4.0 x16，Qwen3-4B / Qwen3-8B）

> 负载说明：随机数据集，输入 **512–4096 token 均匀分布（均值 ~2350）**，输出 **64–512 token 均匀分布（均值 ~290）**，泊松到达，每组 150 请求 × 2 种子。

### 1. KV 传输开销与真实发送带宽（单请求，P=GPU0，D=GPU1）

![KV Transfer Comparison](docs/figures/kv_transfer_comparison.png)

| 传输路径 | 额外 TTFT (512 / 2048 / 8192) | 实测发送带宽 | 暴露传输延迟 p50 / p90 |
|---|---|---|---|
| Mooncake TCP（默认） | +88 / +195 / +360 ms | 1.1 GB/s | 175 / 340 ms |
| Mooncake TCP（4 MiB 切片） | +85 / +174 / +233 ms | 1.3 GB/s | 154 / 215 ms |
| *参考：PyTorch 单流跨卡 staged copy* | — | *11.3 GB/s* | — |
| **hoststage（本仓库，双缓冲）** | **+31 / +39 / +45 ms** | **12.7 GB/s（11.5×）** | **19 / 20 ms** |

### 2. 多档 SLO 下的有效吞吐（Goodput）：紧交互 SLO 下 PD 优势显著

![SLO-Tier Goodput on 4x3090](docs/figures/slo_goodput_4x3090.png)

| 规模与模型 | 配置 | 速率 (req/s) | Goodput (`TPOT≤30ms`) | Goodput (`TPOT≤20ms`) | Decode ITL p99 |
|---|---|---|---|---|---|
| 2 卡 Qwen3-4B | 不分离 ×2（default / mixed512） | 1.3 | 1.29 / 1.24 | 0.97 / 0.94 | 82 / 88 ms |
| 2 卡 Qwen3-4B | 1P1D（TCP / 切片 4M / **hoststage**） | 1.3 | 0.31 / 0.61 / **1.13** | 0.31 / 0.61 / **1.13** | 19 / 20 / **20 ms** |
| 2 卡 Qwen3-4B | 不分离 ×2（default / mixed512）vs **1P1D hs** | 2.3 | 1.58 / 1.25 vs 1.00 | 0.44 / 0.27 vs **0.97** | 394 / 100 vs **26 ms** |
| 4 卡 Qwen3-4B | 不分离 ×4（mixed512）vs **2P2D hs** | 4.7 | 2.65 vs **2.68** | 0.86 vs **2.67 (3.1×)** | 97 vs **26 ms** |
| 4 卡 Qwen3-4B | 不分离 ×4（mixed512）vs **2P2D hs** | 6.0 | 1.65 vs **2.00 (+21%)** | 0.28 vs **1.99** *(2 seeds, 方差较大)* | 102 vs **28 ms** |
| 4 卡 Qwen3-4B | 1P3D / 3P1D（hoststage） | 6.0 | 0.06 / 0.58 | 0.06 / 0.06 | 17 / 34 ms |
| 2 卡 Qwen3-8B FP8 | 不分离 ×2（mixed512）vs **1P1D hs** | 1.2 | 0.19 vs **0.35** | 0.04 vs **0.35** *(TPOT≤25ms)* | 155 vs **28 ms** |

*(上表均基于 `TTFT ≤ 1 s`，2 种子均值；高负载 6.0 req/s 两颗种子到达密度差异较大，按同 seed 配对 2P2D 均占优，详见 [docs/report_zh.md](docs/report_zh.md) 与 [results/4x3090/slo_sweep.md](results/4x3090/slo_sweep.md)。)*

### 3. Decode 尾延迟隔离与 4 卡 xPyD 配比

![Decode ITL CDF and xPyD](docs/figures/decode_itl_tail_cdf.png)

- **尾延迟彻底收敛**：高负载下不分离基线即使开启 `--enable-mixed-chunk`（512），仍有 ~20% decode step 被 prefill 分块打断（ITL p99 达 **102 ms**；默认无 mixed-chunk 达 **532 ms**），而 PD 分离将 ITL p99 牢牢压在 **26–28 ms**。
- **P/D 比例必须匹配负载**：当前输入/输出均值比（~2350 : 290）下 2P2D 最优；1P3D 受限于 prefill 算力，3P1D 受限于 decode 容量与 3→1 传输汇聚。
- **碎片化打包实测（本地 RTX 5070 验证）**：在 `exp_pack.sh` 高负载碎片池下（中位块 2 KiB），开启 Triton gather/scatter 打包（`pack=auto`）相对逐块拷贝（`pack=0`）将发送吞吐由 **1.5 GB/s 提升至 4.4 GB/s**，exposed p90 延迟由 **767 ms 降至 121 ms**，全路径通过逐字节 CRC 校验（4×3090 端到端 `p8` 对比脚本已就绪）。

### 4. Host-First PD 演进与上游 PR（基于 SGLang `main`，RTX 5070 实测）

![Host-First 3-Trial Microbenchmark and Single-GPU E2E](docs/figures/hostfirst_direct_write_5070.png)

- **上游 PR #62633（已提交，[patches/01-f2-retraction-host-memory-fallback.patch](patches/01-f2-retraction-host-memory-fallback.patch)）**：修复自动选择的 decode retraction `host_pool` 在 cgroup / 小主机内存下启动报错问题；当预算不足或 cgroup 不可读时，所有 rank 通过 `all_reduce_launch_ranks` 一致降级为 `none`（避免静默落入无界 `cpu_tensor` 导致主机 OOM），并精确核算 MHA/非对称大页/draft 池开销。单测 **15/15 通过**（见下方复现命令）。
- **上游 PR #62634（已提交，[patches/02-mooncake-host-destination.patch](patches/02-mooncake-host-destination.patch)）**：在社区既有探索（已关闭的 Mooncake 草案 [#45990](https://github.com/sgl-project/sglang/pull/45990) 与在审的 NIXL [#51559](https://github.com/sgl-project/sglang/pull/51559)）基础上，基于最新 `main` 的 `wire/v2` 与 deferred-release 实现 Mooncake `tv2` 双目标（Device + Host）注册与按请求路由（保持 `tv1` 冻结，异构 TP / SWA / 关闭 deferred-release 自动回退 `DEVICE`，保持 Ascend 兼容），并修复部分 publish / 传输失败路径上的 host 页永久泄漏（按已发布 `prefill_rank` 精确核对 ACK，`_rebind()` 重置追踪器）。新增 **9** 项定向单测，3 个核心套件 **148/148** 通过（7 个相关套件 **204/204** 通过）。
- **同机一跳直写（`P GPU → D Shared Host Pool`，[patches/03-hostfirst-onehop-chunked-restore.patch](patches/03-hostfirst-onehop-chunked-restore.patch)）**：**默认关闭（`SGLANG_HOSTSTAGE_DIRECT=0`）**，显式开启后由 Decode 侧 `ShmHostTensorAllocator` 通过 Unix socket `SCM_RIGHTS` 导出 `memfd`，Prefill 侧 `mmap` + `cudaHostRegisterMapped` + `cudaHostGetDevicePointer` 直接写入对端 host 池；按块大小混合分发（`<256 KiB` 走 Triton `.cs` UVA 核，`≥256 KiB` 走硬件 Copy Engine `cudaMemcpyAsync` D2H）。
  - **RTX 5070 3 轮 128 MiB 离散块微基准（中位数与 min–max，原始数据见 [results/rtx5070/microbench_direct_vs_pack.json](results/rtx5070/microbench_direct_vs_pack.json)）**：

| 块大小（128 MiB） | Slab 逐块 (`→Host`) | Slab+Pack (`→GPU`) | 一跳直写 Hybrid (`→Host*`) | 说明 |
|---|---|---|---|---|
| 2 KiB（65,536 块） | 0.33 (0.27–0.34) | 3.89 (3.56–6.99) | **10.92 (10.85–11.12)** | UVA 核 |
| 4 KiB（32,768 块） | 0.69 (0.62–0.81) | 10.92 (10.29–11.46) | **12.04 (11.55–12.47)** | UVA 核 |
| 64 KiB（2,048 块） | 4.32 (4.23–4.96) | 15.48 (15.19–15.70) | **18.18 (18.07–18.21)** | UVA 核（纯 DMA 仅 7.12） |
| 128 KiB（1,024 块） | 5.58 (4.92–6.65) | 16.09 (12.57–16.18) | **18.35 (18.08–18.47)** | UVA 核（纯 DMA 12.82） |
| 4 MiB（32 块） | 10.32 (10.04–10.49) | 17.49 (17.48–17.79) | **34.33 (34.27–34.53)** | Copy Engine DMA（纯 UVA 21.62） |

  - **目标端差异与 H2D 还原代价**：`Slab+Pack` 已把数据写入对端 **GPU 显存（`→GPU`）**；而一跳直写落盘在 **Decode 主机内存（`→Host*`）**，解码前仍需执行 H2D 拷贝回显存（同脚本测得连续 128 MiB `ShmHostTensorAllocator` PyTorch `.copy_()` 中位数 **9.76 GB/s**，CUDA 锁页/JIT 路径更高）。因此两者终点不同，不能脱离还原开销直接等同。
- **有界分块 Restore（`chunk=1024`）与单卡 3 轮端到端验证**：
  - 功能与正确性：在 `page_size=64` 与 `page_size=1` 下，串行 17–8192 token **8/8 与不分离基线逐 token 一致**，零 CRC 错配、零 host 池泄漏。早期单卡两组并发 8192-token 注入实验分别测得最大 ITL `23.31 → 15.31 ms` 与 `16.78 → 16.64 ms`（几乎持平），因此 **ITL 尖峰改善尚未证实**。
  - **单卡 5070 三配置 × 3 种子端到端对比**（`Qwen3-0.6B`，`page_size=1`，`context_length=4096`，`hicache_size=2`，每轮 24 请求 @ 2.0 req/s，**仅看单卡 P+D 共卡趋势，不代表多卡吞吐**；原始数据见 [results/rtx5070/e2e_1p1d_3way/summary.json](results/rtx5070/e2e_1p1d_3way/summary.json)）：

| 配置（3 seeds 中位数 & min–max） | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | Max ITL (ms) | Goodput (`2s/30ms`, rps) |
|---|---|---|---|---|---|
| `hoststage_unpacked` (`pack=0`) | 151.4 (138.4–170.1) | 342.2 (302.7–1096.5) | 27.65 (26.70–27.68) | 90.9 (66.7–427.1) | 1.36 (1.29–1.48) |
| `hoststage_pack` (`pack=auto`) | **136.0** (133.2–141.8) | 236.6 (192.4–441.9) | 26.32 (26.13–26.76) | 125.2 (51.5–136.0) | 1.43 (1.24–1.49) |
| `hostfirst_direct` (`direct=1, chunk=1024`) | 143.2 (137.0–177.9) | **204.9** (203.6–340.8) | **23.86** (21.99–26.67) | **61.3** (59.9–192.7) | **1.46** (1.36–1.55) |

  *(可见 `hostfirst_direct` 因增加一次 H2D 还原，TTFT p50 较 `hoststage_pack` 略高 ~7 ms；但在 3 颗 seed 上均稳定跑完 24/24，TPOT p50 与 `2s/30ms` Goodput 略优，seed 1 Max ITL 仍有 192.7 ms 波动，真实多卡收益仍待多卡验证。)*

完整汇总表（含标准差、连接器打点）见 [results/4x3090/REPORT.md](results/4x3090/REPORT.md)，多档 SLO 扫描见 [results/4x3090/slo_sweep.md](results/4x3090/slo_sweep.md)，中文分析与配对 seed 统计说明见 [docs/report_zh.md](docs/report_zh.md)，开发排错日志见 [pd_bench/NOTES.md](pd_bench/NOTES.md)。

## 仓库结构

```
sglang-pd.patch                 对 SGLang v1.0.0 的全部改动（4×3090 复现基线）
patches/                        基于最新 SGLang main 的上游补丁集
  01-f2-retraction-host-memory-fallback.patch   PR #62633（已提交）：小内存 decode retraction 降级 none
  02-mooncake-host-destination.patch            PR #62634（已提交）：Mooncake tv2 双目标注册 + Host Abort 修复
  03-hostfirst-onehop-chunked-restore.patch     本地拓展：同机一跳直写（默认关闭）+ 有界分块 Restore
src/                            两个新增核心文件的直接可读副本（已包含在 v1.0.0 patch 中）
  host_staged_transfer_engine.py   主机中转 KV 传输引擎（双缓冲 + Triton gather/scatter + CRC 校验）
  xfer_log.py                      连接器传输打点（SGLANG_PD_XFER_LOG_DIR 开启）
pd_bench/                       评测套件：路由、负载、等价性校验、SLO 扫描、绘图
  bench_hostfirst_direct.py        RTX 5070 3 轮微基准（unpacked / pack / direct UVA & DMA / H2D 还原）
  bench_e2e_3way_5070.py           RTX 5070 单卡三配置 × 3 种子端到端对比脚本
  slo_sweep.py                     多档 SLO goodput 矩阵统计
  plot_results.py                  从实测数据复现报告图表（4 张图）
  test_hoststage_engine.py         双进程字节级正确性与分块带宽测试
  rental/setup.sh, run_all.sh      租机一键复现脚本（含 PCIe 带宽检查与断点续跑）
results/
  4x3090/                          4×RTX 3090 实测结果（REPORT.md、slo_sweep.md、summary.json）
  rtx5070/                         RTX 5070 实测原始 JSON/JSONL（微基准 3 轮 + 1P1D 三配置 × 3 种子）
docs/                           中文实验报告与图表（report_zh.md, figures/）
```

## 复现与单测验证

需要一台 2–4 卡 NVIDIA Linux 机器（驱动支持 CUDA 13，devel 镜像）。在 Vast.ai 4×RTX 3090 上完整跑完 `p0–p7` 约 3 小时（费用约 $3）。

```bash
git clone <this repo> pd_rental && cd pd_rental
bash pd_bench/rental/setup.sh      # 安装 sglang 1.0.0 + 传输后端，打补丁，下载模型与数据集
bash pd_bench/rental/run_all.sh    # 自动测卡间 PCIe 带宽、标定单卡饱和吞吐并执行全套实验
```

### 正确性与单测清单（最新实测）

- **端到端 token 级等价性**（`check_pd_function.sh`）：24 条 17–6000 token 混合长度请求，贪心解码串行 **24/24** 与不分离基线逐 token 一致（TCP 与 hoststage 均通过）；Host-First 一跳直写串行 **8/8**（17–8192 tokens，`page_size=1/64`）逐 token 一致且零 CRC 错配。
- **引擎字节级校验**：`pd_bench/test_hoststage_engine.py` 与 `pd_bench/bench_hostfirst_direct.py` 对随机块、2/4/8/64/128 KiB 碎片块及逐块/打包/直写路径做逐字节比对。
- **上游 PR #62633 单测（15/15 通过）**：
  ```bash
  pytest test/registered/kv_cache/test_hicache_auto_size.py
  ```
- **上游 PR #62634 单测（新增 9 项，核心 3 套件 148/148，完整 7 套件 204/204 通过）**：
  ```bash
  pytest test/registered/disaggregation/test_mooncake_host_destination.py \
         test/registered/disaggregation/test_mooncake_transfer_batching.py \
         test/registered/disaggregation/test_disaggregation_wire.py \
         test/registered/disaggregation/test_deferred_decode_kv_release.py \
         test/registered/disaggregation/test_receiver_connection_pool.py \
         test/registered/disaggregation/test_mooncake_deferred_kv_release.py \
         test/registered/disaggregation/test_npu_ascend_conn.py
  ```

## 许可

基于 [SGLang](https://github.com/sgl-project/sglang)（Apache-2.0）二次开发，本仓库采用 Apache-2.0 许可。
