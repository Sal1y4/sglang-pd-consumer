# 实验报告：消费级多卡上的 SGLang PD 分离

## 环境与方法

- 硬件：Vast.ai 4×RTX 3090（PCIe 4.0 x16，每卡 D2H 约 22 GB/s、H2D 约 25 GB/s，卡间无 P2P）。开发和功能验证在单张 RTX 5070（WSL2）上完成。
- 软件：SGLang 1.0.0，Mooncake TransferEngine 0.3.14（TCP），NIXL 1.6.0。
- 模型：Qwen3-4B（主实验），Qwen3-8B + FP8 KV（附加组）。
- 负载：随机数据集，输入约 4096 token、输出约 512 token，泊松到达。请求速率按实测单卡饱和吞吐 C（1.67 req/s）取 0.4C、0.7C、0.9C，再乘以卡数。每个点 150 个请求、2 个种子，表中取均值。
- SLO：TTFT ≤ 1 s 且 TPOT ≤ 30 ms。goodput 指每秒满足 SLO 的请求数。
- 公平对比：不分离基线和 PD decode 使用相同的调度器开关；路由器对两种部署是同一个实现。

## 结果 1：KV 传输是瓶颈（单请求，P、D 各占一张卡）

PD 比不分离多出来的 TTFT（中位数，ms）：

| 传输路径 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| Mooncake TCP（默认） | +88 | +110 | +195 | +192 | +360 |
| Mooncake TCP，切片调到 4 MiB | +85 | +114 | +174 | +170 | +233 |
| hoststage | +31 | +34 | +39 | +38 | +45 |

连接器打点（发送耗时 / 数据量）：TCP 1.1 GB/s，切片版 1.3 GB/s，hoststage 12.7 GB/s。真正暴露在 TTFT 里的传输时间（最后一块发送结束减去入队时间）：TCP 175 ms，hoststage 19 ms。

分块 prefill 时，前面块的传输和后面块的计算是重叠的，所以额外 TTFT 不能直接换算成带宽，必须看打点数据。

## 结果 2：2 张卡，1P1D 与 2 个不分离副本

| 配置 | 速率 | goodput | TTFT p50 | TPOT p99 | ITL p99 |
|---|---|---|---|---|---|
| 不分离 ×2 | 1.3 | 1.29 | 402 ms | 27.7 ms | 82 ms |
| 不分离 ×2 | 3.0 | 0.98 | 526 ms | 55.9 ms | 532 ms |
| PD，TCP | 1.3 | 0.31 | 1436 ms | 17.3 ms | 19 ms |
| PD，切片 4 MiB | 1.3 | 0.61 | 1267 ms | 17.5 ms | 20 ms |
| PD，hoststage | 1.3 | 1.13 | 590 ms | 17.2 ms | 20 ms |
| PD，hoststage | 3.0 | 0.56 | 3310 ms | 20.6 ms | 28 ms |

- 传输路径决定 PD 能不能用：同样 1.3 req/s，hoststage 的 goodput 是 TCP 的 3.6 倍。TCP 和切片版在负载下，请求要在传输队列里排 5 到 7 秒（打点 queue p50），hoststage 不到 1 ms。
- PD 让 decode 的尾延迟非常稳定：ITL p99 约 20 到 28 ms，不分离是 82 到 532 ms，因为长 prefill 不再插进 decode 批次。
- 但 1P1D 只有一张卡做 prefill，高负载时 TTFT 排队，goodput 反而不如 2 个副本。PD 的收益取决于 P/D 比例，于是有了 4 卡实验。

## 结果 3：4 张卡的 xPyD 比例

| 配置 | goodput（2.7 / 4.7 / 6.0 req/s） | ITL p99（6.0 req/s） |
|---|---|---|
| 不分离 ×4（mixed chunk 512） | 2.46 / 2.65 / 1.65 | 102 ms |
| 1P3D | 0.97 / 0.07 / 0.06 | 17 ms |
| 2P2D | 2.41 / 2.68 / 2.00 | 28 ms |
| 3P1D | 2.09 / 0.98 / 0.58 | 34 ms |

- 2P2D 对比 4 个混批不分离副本：TPOT ≤ 20 ms 时 goodput 约为 3 倍，放宽到 30 ms 时持平（每点 2 次运行）；高负载下 ITL p99 从 102 ms 降到 28 ms。
- 1P3D 被 prefill 卡住，3P1D 被 decode 卡住。在这个输入/输出比例下，P 和 D 的算力需求接近 1:1。

## 结果 4：负载下的 KV 碎片化

- 单请求时，每次传输是 72 个 2 MiB 的连续块，hoststage 达到 12.7 GB/s。
- 负载下 KV 池碎片化，块缩到 p10 2 KiB、p50 4 KiB，hoststage 实际发送带宽掉到 3.3 GB/s（8B FP8 时为 2.1 GB/s），原因是每块一次 `cudaMemcpyAsync` 的固定开销占了主导。
- 1P3D 时 decode 池较空，块更大（p50 344 KiB），带宽回到 10 GB/s，印证了这个解释。
- 下一步：在 GPU 上用 gather kernel 把碎块打包成连续缓冲，再一次拷出（或用 `cudaMemcpyBatchAsync`）。

## 结果 5：Qwen3-8B + FP8 KV

- FP8 让 KV 字节数减半，hoststage 的额外 TTFT 从 49 到 58 ms 降到约 47 ms；TCP 下 FP8 的额外 TTFT 约 100 到 125 ms。
- 负载下（2 卡，0.67 req/s）：PD goodput 0.40，不分离 0.36（+11%）；TPOT p99 分别为 23 ms 和 39 ms。

## 排错记录

- Mooncake TCP 默认切片太小，每片的固定开销大。把切片调大能改善约 35%，但上限受 TCP 协议栈限制。
- `MC_FORCE_SHM` 看起来“几乎没有开销”，实际上一个字节都没传成：SHM 传输共享的是主机内存段，而 KV 在显存里。
- NIXL：UCX 默认配置在 P、D 共卡时并发崩溃；在租用的容器里，UCX 后端 60 秒内初始化不了；`UCX_TLS=sm` 因为共享内存传输不支持 NIXL 要求的对端错误处理，建不起端点。
- decode 的 overlap 调度在 P、D 共用一张卡时会触发 illegal memory access（需要 overlap 和 CUDA graph 同时开着），在两张卡上没有复现。
- 租机过程中遇到的问题：python-build-standalone 没有 `os.memfd_create`（改为通过 libc 调用，并默认用 /dev/shm）；压测工具的 random 数据集在离线时需要 ShareGPT 文件；探针曾把失败请求当成快速成功（已加检测）。

## 已知问题（可作为上游 issue）

- decode 端 host_pool 固定预留约 10 GiB 内存，小内存机器启动失败。
- Mooncake TCP 默认切片过小，同机传输时建议更大的默认值，或在文档中说明。
- decode overlap 调度 + CUDA graph 在 P、D 共卡时出现 illegal memory access。
- 压测工具的 random 数据集隐式依赖 ShareGPT 下载，离线时报错信息不清楚。
