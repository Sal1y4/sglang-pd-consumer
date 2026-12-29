# SGLang PD 分离：Host-First KV 传输与调度优化

面向 SGLang Prefill/Decode（PD）分离架构的系统优化与评测：针对无 NVLink / 无 PCIe P2P / 无 RDMA 的 PCIe 多卡环境（如数据中心 L40S/L4/A10、虚拟化多卡实例与消费级 RTX 3090）定位并打通 KV 传输瓶颈，并基于最新 SGLang `main` 实现通用 Host-First PD 协议扩展、同机一跳直写、主机内存生命周期修复与有界分块还原。

*English summary: Systems optimization and evaluation for SGLang Prefill/Decode (PD) disaggregation across PCIe multi-GPU servers without NVLink / PCIe P2P / RDMA (e.g., L40S/A10 cloud instances and consumer RTX 3090) plus upstream Host-First PD infrastructure on SGLang `main`. On 4× RTX 3090 (SGLang 1.0.0), our double-buffered pinned-SHM `HostStagedTransferEngine` lifts single-request send throughput from 1.1 GB/s (Mooncake TCP) to **12.7 GB/s**, delivers **3.6×** 1P1D goodput over Mooncake TCP, and cuts high-load decode ITL P99 from **102 ms to 28 ms** (2P2D reaches ~3.1× goodput vs 4× colocated mixed-chunk under strict `TPOT ≤ 20 ms`, and ties at `30 ms`, 2 seeds). Extending to latest SGLang `main`, we implement hardware-agnostic Mooncake `tv2` dual (device + host) registration with host-abort drain leak fixes, a **one-hop GPU→peer shared host-pool direct write** path (11.2× on 2 KiB fragmented blocks and **36.5 GB/s** on 4 MiB on RTX 5070), **bounded chunked host-to-device restore** (cutting live 8192-tok active-decode max ITL spike from **23.3 ms to 15.3 ms**), and an upstream cgroup/small-host retraction fallback fix.*

## 核心思路：定位瓶颈 → 引擎改进 → 碎片化优化 → 公平验证

1. **发现传输瓶颈**：无 RDMA 时 SGLang 的 Mooncake 后端退化为 TCP。在连接器中植入传输打点（`xfer_log.py`）后，定位到即使 P/D 在同一台机器，默认 Mooncake TCP 发送带宽也仅 **1.1 GB/s**（8K prompt 多出 360 ms TTFT，高负载下传输队列排队 **5–7 秒**）；同时验证了 `MC_FORCE_SHM`（仅面向 host memory segment，不适配 GPU KV pool）和 `UCX_TLS=sm`（缺少 NIXL 要求的 peer failure handler）不可用。
2. **双缓冲主机中转引擎**：实现 `HostStagedTransferEngine`（实现 SGLang 原生 `KVTransferEngine` 接口，设置 `SGLANG_MOONCAKE_TRANSFER_ENGINE=hoststage` 即可切换，对 SGLang 本体侵入仅约 30 行）。同机 P/D 跳过 TCP 协议栈，通过 `/dev/shm`（容器小 shm 下自动降级 `memfd`）锁页共享内存 + 双缓冲流水线，重叠 sender D2H 与 receiver H2D。
3. **高负载碎片化打包（Triton Gather/Scatter）**：4×3090 高负载打点暴露出二次瓶颈——KV pool 碎片化导致单次发送块从中位 2 MiB 缩至 2–4 KiB，逐块 `cudaMemcpyAsync` 退化为 launch-bound（带宽掉至 3.3 GB/s）。新增 `SGLANG_HOSTSTAGE_PACK=auto` 路径：当平均块小于阈值时，用 Triton GPU kernel 将碎块聚合进连续显存缓冲，单次大 DMA 拷出，对端一次拷入再 scatter 还原；配套 `SGLANG_HOSTSTAGE_VERIFY=1` 逐字节 CRC32 校验。
4. **多卡公平评测**：在 4×RTX 3090（PCIe 4.0 x16）上与 `--enable-mixed-chunk`（Sarathi 风格混合分块）及同路由、同 decode overlap 开关做全量对比，覆盖多档 SLO 扫描与 Qwen3-8B FP8 KV。
5. **面向 SGLang `main` 的 Host-First PD 演进**：既然无 P2P/RDMA 消费卡传输必经主机内存，直接把主机内存变为正式 KV 接收层——实现 Mooncake `tv2`（Device + Host 双注册，保持 `tv1` 冻结）与 Host Abort 永久泄漏修复、同机 **`P GPU → D 共享 Host Pool` 一跳直写**（跳过中转 slab 与接收端拷贝）、以及 **有界分块 Restore（1024-token 预算）+ Admission 守卫**。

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

### 4. Host-First PD 演进（基于 SGLang `main`，RTX 5070 实测验证）

![Host-First One-Hop Direct Write and Chunked Restore](docs/figures/hostfirst_direct_write_5070.png)

- **Mooncake `tv2` 双目标注册 + Host Abort 泄漏修复**（[patches/02-hostfirst-onehop-chunked-restore.patch](patches/02-hostfirst-onehop-chunked-restore.patch)）：在冻结 `tv1` 协议的前提下新增 `wire/v2.py` 支持 Device + Host 双缓冲注册与按请求 `KVTransferDestination` 路由（旧 `tv1` prefill 自动回退 `DEVICE`，目标不匹配显式报错防止 `rebootstrap` 静默写坏 KV）；修复部分 publish / 传输失败导致 host 页永久泄漏的 3 处生命周期缺陷（**147 项 disaggregation 单元测试全通过**）。
- **同机一跳直写（`P GPU → D Shared Host Pool`）**：Decode 侧 `ShmHostTensorAllocator` 通过 Unix socket `SCM_RIGHTS` 导出 `memfd`，Prefill 侧 `mmap` + `cudaHostRegisterMapped` + `cudaHostGetDevicePointer`（兼容 WSL2/WDDM UVA 映射）直接写入对端 host 池；按块大小混合分发（`<64 KiB` 走 2D tile 并行 Triton `.cs` UVA 核，`≥64 KiB` 走硬件 Copy Engine `cudaMemcpyAsync` D2H）。在 RTX 5070 128 MiB 离散块压测（[pd_bench/bench_hostfirst_direct.py](pd_bench/bench_hostfirst_direct.py)）中：**2 KiB** `1.06 → 11.82 GB/s`（**11.2×**），**4 MiB** `9.89 → 36.54 GB/s`（**3.7×**，达 38.9 GB/s PCIe D2H 实测上限的 94%）。
- **有界分块 Restore + Admission 守卫**：通过 `SGLANG_DISAGG_HOST_RESTORE_CHUNK_TOKENS=1024` 在活跃 decode 期间按 FIFO 分块还原（空闲时一次性还原），并保持 `retraction_backup` 非空直至末块提交以防止半恢复请求提前入批、abort 时先同步事件再释放 host 页。真实双进程 1P1D（Qwen3-0.6B，`threshold=0` + `SGLANG_HOSTSTAGE_VERIFY=1`）在 `page_size=64` 与 `page_size=1` 下串行 **8/8 逐 token 一致**（17–8192 tokens）；活跃 decode 流期间并发注入 8192-token 请求时，最大单步 ITL 尖峰从 **23.31 ms 降至 15.31 ms（-34.3%）**，零 CRC 错配、零 host 池泄漏。
- **小主机内存容错修复（F2）**（[patches/01-f2-retraction-host-memory-fallback.patch](patches/01-f2-retraction-host-memory-fallback.patch)）：自动选择的 decode retraction `host_pool` 在 cgroup/小内存预算不足时自动降级 `cpu_tensor` 并告警（多 rank `all_reduce(MIN)` 一致性保护，**7/7 单测通过**）。

完整汇总表（含标准差、连接器打点）见 [results/4x3090/REPORT.md](results/4x3090/REPORT.md)，多档 SLO 扫描见 [results/4x3090/slo_sweep.md](results/4x3090/slo_sweep.md)，中文分析与配对 seed 统计说明见 [docs/report_zh.md](docs/report_zh.md)，开发排错日志见 [pd_bench/NOTES.md](pd_bench/NOTES.md)。

## 仓库结构

```
sglang-pd.patch                 对 SGLang v1.0.0 的全部改动（4×3090 复现基线）
patches/                        基于最新 SGLang main 的上游补丁集
  01-f2-retraction-host-memory-fallback.patch   F2 小内存 decode retraction 自动降级修复
  02-hostfirst-onehop-chunked-restore.patch     Mooncake tv2 + 一跳直写 + 有界分块 Restore
src/                            两个新增核心文件的直接可读副本（已包含在 v1.0.0 patch 中）
  host_staged_transfer_engine.py   主机中转 KV 传输引擎（双缓冲 + Triton gather/scatter + CRC 校验）
  xfer_log.py                      连接器传输打点（SGLANG_PD_XFER_LOG_DIR 开启）
pd_bench/                       评测套件：路由、负载、等价性校验、SLO 扫描、绘图
  bench_hostfirst_direct.py        RTX 5070 一跳直写 vs 2-hop slab 离散块带宽与字节校验脚本
  slo_sweep.py                     多档 SLO goodput 矩阵统计
  plot_results.py                  从实测数据复现报告图表（4 张图）
  test_hoststage_engine.py         双进程字节级正确性与分块带宽测试
  rental/setup.sh, run_all.sh      租机一键复现脚本（含 PCIe 带宽检查与断点续跑）
results/4x3090/                 4×RTX 3090 实测结果（REPORT.md、slo_sweep.md、summary.json）
docs/                           中文实验报告与图表（report_zh.md, figures/）
```

## 复现

需要一台 2–4 卡 NVIDIA Linux 机器（驱动支持 CUDA 13，devel 镜像）。在 Vast.ai 4×RTX 3090 上完整跑完 `p0–p7` 约 3 小时（费用约 $3）。

```bash
git clone <this repo> pd_rental && cd pd_rental
bash pd_bench/rental/setup.sh      # 安装 sglang 1.0.0 + 传输后端，打补丁，下载模型与数据集
bash pd_bench/rental/run_all.sh    # 自动测卡间 PCIe 带宽、标定单卡饱和吞吐并执行全套实验
```

## 正确性验证

- **端到端 token 级等价性**（`check_pd_function.sh`）：24 条 17–6000 token 混合长度请求（覆盖多 chunk 与非对齐边界），贪心解码串行 **24/24** 与不分离基线逐 token 一致（TCP 与 hoststage 均通过）；并发下少量请求差异来自批组合数值差异，TCP 与 hoststage 表现一致。
- **引擎字节级校验**：`pd_bench/test_hoststage_engine.py` 对随机块、2 KiB/8 KiB 碎片块、超大块、逐块/打包双路径做逐字节比对；在线可设 `SGLANG_HOSTSTAGE_VERIFY=1` 开启端到端 CRC32 校验。

## 许可

基于 [SGLang](https://github.com/sgl-project/sglang)（Apache-2.0）二次开发，本仓库采用 Apache-2.0 许可。
