# SGLang PD 分离：消费级多卡（无 NVLink / P2P / RDMA）

在 SGLang 1.0.0 上做 prefill/decode（PD）分离的二次开发和系统评测，目标是普通的消费级多卡机器：卡间没有 NVLink、没有 P2P、没有 RDMA 网卡。

*English summary: PD disaggregation for SGLang 1.0.0 on consumer multi-GPU boxes. The KV transfer path is the bottleneck there, so this repo adds a host-staged KV transfer engine (pinned shared-memory double buffering). On 4× RTX 3090, 1P1D goodput under SLO is 3.6× that of the default Mooncake TCP path. Against four colocated replicas with mixed chunked prefill, 2P2D reaches about 3× the goodput under a strict TPOT ≤ 20 ms SLO and ties at 30 ms (2 runs per point), with decode ITL p99 down from 102 ms to 28 ms.*

## 思路：发现瓶颈 → 改进 → 用数字验证

1. **发现瓶颈**：在没有 RDMA 的机器上，SGLang 的 Mooncake 后端走 TCP。我给连接器加了传输打点，发现即使 P、D 在同一台机器上，实际发送带宽也只有约 1.1 GB/s，8K 上下文的 TTFT 因此多出 360 ms。负载上来以后，请求要在传输队列里排 5 到 7 秒。
2. **改进**：写了 `HostStagedTransferEngine`。同机的 P、D 之间不走 TCP：P 卡用 `cudaMemcpyAsync` 把 KV 拷到锁页共享内存，D 卡直接拷走，用双缓冲让两段 PCIe 流水并行，控制面用 ZMQ。它实现 SGLang 已有的传输引擎接口，设置 `SGLANG_MOONCAKE_TRANSFER_ENGINE=hoststage` 即可切换，不改调度器。
3. **验证**：在 4×RTX 3090 上用一键脚本跑完整套对比，结果如下。

## 主要结果（4×RTX 3090，PCIe 4.0 x16，Qwen3-4B）

**单请求：PD 比不分离多出来的 TTFT（ms，中位数）**

| 传输路径 | 512 | 2048 | 8192 | 实测发送带宽 |
|---|---|---|---|---|
| Mooncake TCP（默认） | +88 | +195 | +360 | 1.1 GB/s |
| Mooncake TCP，切片调到 4 MiB | +85 | +174 | +233 | 1.3 GB/s |
| **hoststage（本仓库）** | **+31** | **+39** | **+45** | **12.7 GB/s** |

**负载（输入约 4096、输出约 512 token，SLO：TTFT ≤ 1 s 且 TPOT ≤ 30 ms）**

| 配置 | 速率 (req/s) | goodput | ITL p99 |
|---|---|---|---|
| 2 卡，不分离 ×2 | 1.3 | 1.29 | 82 ms |
| 2 卡，1P1D，TCP | 1.3 | 0.31 | 19 ms |
| 2 卡，1P1D，hoststage | 1.3 | 1.13 | 20 ms |
| 4 卡，不分离 ×4 | 6.0 | 1.65 | 102 ms |
| 4 卡，2P2D，hoststage | 6.0 | **2.00** | **28 ms** |
| 4 卡，1P3D / 3P1D | 6.0 | 0.06 / 0.58 | 17 / 34 ms |

- 传输路径决定 PD 能不能用：同样负载下，hoststage 的 goodput 是默认 TCP 的 3.6 倍。
- PD 把 decode 的尾延迟压到约 20 到 28 ms，因为长 prefill 不再插进 decode 批次。
- P/D 比例要和负载匹配：这个负载下 2P2D 最好，1P3D 被 prefill 卡住，3P1D 被 decode 卡住。
- **已知局限**：负载下 KV 池碎片化，每次传输的连续块从 2 MiB 缩到 2 到 4 KiB，hoststage 实际带宽掉到 3.3 GB/s。下一步是在 GPU 上用 gather kernel 打包后一次拷出。
- Qwen3-8B + FP8 KV：hoststage 额外 TTFT 约 47 ms；负载下 PD goodput 比不分离高 11%，TPOT p99 从 39 ms 降到 23 ms。

完整的表格（含标准差、各速率点、传输打点统计）见 [results/4x3090/REPORT.md](results/4x3090/REPORT.md)，中文分析见 [docs/report_zh.md](docs/report_zh.md)，开发过程中的排错记录见 [pd_bench/NOTES.md](pd_bench/NOTES.md)。

## 仓库结构

```
sglang-pd.patch                 对 SGLang v1.0.0 的全部改动（4 个文件）
src/                            两个新文件的副本，方便直接阅读（已包含在 patch 里）
  host_staged_transfer_engine.py   主机中转 KV 传输引擎
  xfer_log.py                      连接器传输打点（SGLANG_PD_XFER_LOG_DIR 开启）
pd_bench/                       评测脚本：路由、负载、正确性比对、统计
  rental/setup.sh, run_all.sh     租机一键脚本
results/4x3090/                 租机实测结果（汇总 JSON、报告、运行日志）
docs/report_zh.md               中文实验报告
```

## 复现

需要一台有 2 到 4 张 NVIDIA 卡的 Linux 机器，驱动支持 CUDA 13，使用 devel 镜像。我用的是 Vast.ai 上的 4×RTX 3090，跑完全套约 3 小时，花费约 3 美元。

```bash
git clone <this repo> pd_rental && cd pd_rental
bash pd_bench/rental/setup.sh      # 装 sglang 1.0.0 + 传输后端，打补丁，下模型和数据集
bash pd_bench/rental/run_all.sh    # 跑全部实验，生成 pd_bench/results/REPORT.md
```

`run_all.sh` 会先测每张卡的 PCIe 带宽，低于 10 GB/s 时直接退出，避免在降速插槽上浪费钱。请求速率按实测的单卡饱和吞吐自动设置，每一步完成后写标记，中断后重跑会跳过已完成的步骤。

## 正确性

- PD 输出与不分离的输出逐 token 比对：串行请求 24/24 完全一致（TCP 和 hoststage 都是）。并发时少量请求在若干 token 后出现差异，来自批次组合不同带来的数值差，TCP 路径同样存在。
- `pd_bench/test_hoststage_engine.py` 对传输引擎做字节级校验。

## 设计取舍

- **为什么经主机中转**：消费卡之间没有 P2P，跨卡拷贝驱动内部本来也要经过主机内存。自己管理锁页 slab 可以双缓冲流水，并且去掉 TCP 协议栈。
- **slab 大小**（默认 4 对，每块 32 MiB）：太大浪费锁页内存，太小每次往返的固定开销占比高。
- **共享内存**：/dev/shm 空间够时用命名文件；不够时用 memfd，对端通过 /proc/<pid>/fd 打开。
- **控制面**：ZMQ REQ/REP，每片等确认，简单可靠；每片多一次几十微秒的往返，对 MB 级数据可以忽略。

## 许可

基于 [SGLang](https://github.com/sgl-project/sglang)（Apache-2.0）修改，本仓库同样使用 Apache-2.0。
