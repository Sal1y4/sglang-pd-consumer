# PD on consumer GPUs: results (a0c5b6eff631, 2026-12-14)

```
devices: ['NVIDIA GeForce RTX 3090', 'NVIDIA GeForce RTX 3090', 'NVIDIA GeForce RTX 3090', 'NVIDIA GeForce RTX 3090']
0 peer access: ['-', False, False, False]
1 peer access: [False, '-', False, False]
2 peer access: [False, False, '-', False]
3 peer access: [False, False, False, '-']
PCIE cuda:0 D2H 22.4 GB/s  H2D 24.7 GB/s
PCIE cuda:1 D2H 23.2 GB/s  H2D 25.3 GB/s
PCIE cuda:2 D2H 22.5 GB/s  H2D 25.1 GB/s
PCIE cuda:3 D2H 23.3 GB/s  H2D 25.1 GB/s
cuda:0 -> cuda:1 (torch, no P2P => staged): 11.3 GB/s
Filesystem      Size  Used Avail Use% Mounted on
shm             125G  1.5M  125G   1% /dev/shm
```

## Function (P on GPU 0, D on GPU 1)
```
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 0 (prompt 17 tokens): first difference at output token 8
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 2 (prompt 511 tokens): first difference at output token 2
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 4 (prompt 2049 tokens): first difference at output token 42
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 7 (prompt 6000 tokens): first difference at output token 56
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 11 (prompt 1000 tokens): first difference at output token 6
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 12 (prompt 2049 tokens): first difference at output token 41
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 14 (prompt 4100 tokens): first difference at output token 19
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:  request 20 (prompt 2049 tokens): first difference at output token 1
pd_bench/results/function/default/hs_nooverlap/compare_concurrent.txt:concurrent: 16/24 requests identical (1536 reference tokens)
pd_bench/results/function/default/hs_nooverlap/compare_serial.txt:serial: 24/24 requests identical (1536 reference tokens)
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 0 (prompt 17 tokens): first difference at output token 8
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 2 (prompt 511 tokens): first difference at output token 2
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 4 (prompt 2049 tokens): first difference at output token 40
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 7 (prompt 6000 tokens): first difference at output token 56
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 10 (prompt 511 tokens): first difference at output token 46
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 11 (prompt 1000 tokens): first difference at output token 6
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 12 (prompt 2049 tokens): first difference at output token 41
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:  request 20 (prompt 2049 tokens): first difference at output token 1
pd_bench/results/function/default/hs_overlap/compare_concurrent.txt:concurrent: 16/24 requests identical (1536 reference tokens)
pd_bench/results/function/default/hs_overlap/compare_serial.txt:serial: 24/24 requests identical (1536 reference tokens)
pd_bench/results/function/default/tcp/compare_concurrent.txt:  request 0 (prompt 17 tokens): first difference at output token 8
pd_bench/results/function/default/tcp/compare_concurrent.txt:  request 20 (prompt 2049 tokens): first difference at output token 1
pd_bench/results/function/default/tcp/compare_concurrent.txt:concurrent: 22/24 requests identical (1536 reference tokens)
pd_bench/results/function/default/tcp/compare_serial.txt:serial: 24/24 requests identical (1536 reference tokens)
```
PD decode args used below: ''
## KV transfer cost (extra TTFT over colocated, ms)
```
extra TTFT over baseline (median ms), e2_coloc/coloc_page1.json
  pd_bench/results/e2_hoststage/mooncake_page1_hoststage.json 512:    30.7  1024:    33.8  2048:    39.4  4096:    37.5  8192:    45.1
  pd_bench/results/e2_tcp/mooncake_page1_tcp.json 512:    87.8  1024:   110.3  2048:   194.7  4096:   192.4  8192:   360.4
  pd_bench/results/e2_tcp_slice4m/mooncake_page1_slice4m.json 512:    84.5  1024:   113.8  2048:   173.9  4096:   170.4  8192:   232.7
```

One-GPU capacity (Qwen/Qwen3-4B): 1.67 req/s

## 1 GPU baseline: prefill stalls decode?
SLO: TTFT <= 1000 ms, TPOT <= 30 ms; mean ± std over seeds

| setup | rate | seeds | req/s | goodput | SLO % | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p50 | ITL p99 | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b1_default | 0.67 | 2 | 0.69 ± 0.10 | 0.65 ± 0.04 | 94 ± 7 | 427 ± 95 | 1025 ± 221 | 19.0 ± 3.7 | 32.0 ± 7.1 | 14.4 ± 1.0 | 135.0 ± 152.1 | 0 |
| b1_default | 1.2 | 2 | 1.18 ± 0.14 | 0.53 ± 0.41 | 47 ± 41 | 539 ± 53 | 1812 ± 913 | 30.7 ± 9.2 | 55.7 ± 18.4 | 18.4 ± 3.3 | 440.7 ± 176.9 | 0 |
| b1_default | 1.5 | 2 | 1.39 ± 0.10 | 0.28 ± 0.35 | 21 ± 27 | 657 ± 192 | 5304 ± 5714 | 40.4 ± 13.4 | 63.3 ± 17.6 | 22.2 ± 5.1 | 596.9 ± 107.6 | 0 |
| b1_mixed2048 | 0.67 | 2 | 0.69 ± 0.10 | 0.65 ± 0.04 | 94 ± 7 | 443 ± 97 | 1122 ± 318 | 18.6 ± 3.4 | 31.2 ± 6.9 | 14.3 ± 1.0 | 238.2 ± 57.1 | 0 |
| b1_mixed2048 | 1.2 | 2 | 1.18 ± 0.14 | 0.56 ± 0.42 | 50 ± 41 | 569 ± 69 | 1961 ± 1027 | 30.3 ± 9.2 | 55.3 ± 18.9 | 18.2 ± 3.3 | 286.2 ± 10.1 | 0 |
| b1_mixed2048 | 1.5 | 2 | 1.39 ± 0.10 | 0.30 ± 0.39 | 23 ± 30 | 744 ± 255 | 5382 ± 5721 | 39.7 ± 13.3 | 63.5 ± 19.2 | 22.1 ± 5.3 | 293.1 ± 15.2 | 0 |
| b1_mixed512 | 0.67 | 2 | 0.69 ± 0.10 | 0.62 ± 0.02 | 89 ± 9 | 506 ± 113 | 1329 ± 363 | 18.8 ± 3.8 | 32.3 ± 8.8 | 14.3 ± 1.0 | 90.2 ± 5.3 | 0 |
| b1_mixed512 | 1.2 | 2 | 1.17 ± 0.13 | 0.46 ± 0.36 | 42 ± 35 | 736 ± 174 | 3269 ± 2341 | 32.5 ± 11.6 | 57.8 ± 17.9 | 19.1 ± 4.2 | 102.5 ± 8.6 | 0 |
| b1_mixed512 | 1.5 | 2 | 1.35 ± 0.05 | 0.21 ± 0.29 | 16 ± 22 | 1739 ± 1352 | 8329 ± 9262 | 44.8 ± 16.7 | 65.7 ± 18.5 | 23.0 ± 5.5 | 106.6 ± 6.2 | 0 |
| b1_short_control | 0.67 | 2 | 0.70 ± 0.10 | 0.70 ± 0.10 | 100 ± 0 | 48 ± 2 | 80 ± 8 | 12.4 ± 0.2 | 13.3 ± 0.6 | 12.2 ± 0.1 | 22.5 ± 2.9 | 0 |
| b1_short_control | 1.2 | 2 | 1.22 ± 0.17 | 1.22 ± 0.17 | 100 ± 0 | 50 ± 0 | 90 ± 22 | 12.9 ± 0.2 | 13.8 ± 0.5 | 12.5 ± 0.1 | 25.7 ± 0.7 | 0 |
| b1_short_control | 1.5 | 2 | 1.50 ± 0.20 | 1.50 ± 0.20 | 100 ± 0 | 51 ± 0 | 88 ± 10 | 13.1 ± 0.2 | 14.1 ± 0.6 | 12.6 ± 0.1 | 29.4 ± 5.2 | 0 |

## 2 GPUs: 1P1D vs 2 colocated replicas (Qwen/Qwen3-4B)
SLO: TTFT <= 1000 ms, TPOT <= 30 ms; mean ± std over seeds

| setup | rate | seeds | req/s | goodput | SLO % | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p50 | ITL p99 | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c2_default | 1.3 | 2 | 1.31 ± 0.17 | 1.29 ± 0.13 | 98 ± 2 | 402 ± 68 | 953 ± 99 | 17.4 ± 2.2 | 27.7 ± 3.2 | 14.0 ± 0.7 | 82.4 ± 80.9 | 0 |
| c2_default | 2.3 | 2 | 2.18 ± 0.26 | 1.58 ± 0.50 | 75 ± 32 | 462 ± 111 | 1072 ± 138 | 25.1 ± 5.3 | 45.1 ± 19.0 | 16.4 ± 2.0 | 394.3 ± 189.7 | 0 |
| c2_default | 3 | 2 | 2.63 ± 0.19 | 0.98 ± 1.20 | 39 ± 49 | 526 ± 107 | 3052 ± 2965 | 35.3 ± 10.9 | 55.9 ± 21.8 | 19.6 ± 3.9 | 531.9 ± 75.0 | 0 |
| c2_mixed512 | 1.3 | 2 | 1.31 ± 0.17 | 1.24 ± 0.09 | 95 ± 6 | 488 ± 115 | 1270 ± 429 | 17.6 ± 2.6 | 28.2 ± 6.9 | 14.0 ± 0.9 | 88.4 ± 4.8 | 0 |
| c2_mixed512 | 2.3 | 2 | 2.14 ± 0.24 | 1.25 ± 0.70 | 61 ± 40 | 661 ± 127 | 1657 ± 564 | 26.6 ± 6.5 | 50.4 ± 24.3 | 17.4 ± 3.0 | 100.3 ± 10.2 | 0 |
| c2_mixed512 | 3 | 2 | 2.52 ± 0.13 | 0.52 ± 0.66 | 21 ± 27 | 999 ± 466 | 4588 ± 4212 | 39.6 ± 14.0 | 63.3 ± 24.0 | 22.1 ± 6.1 | 104.7 ± 9.1 | 0 |
| pd11_hs | 1.3 | 2 | 1.31 ± 0.17 | 1.13 ± 0.03 | 87 ± 9 | 590 ± 60 | 1512 ± 369 | 15.1 ± 1.0 | 17.2 ± 2.0 | 15.0 ± 1.0 | 19.6 ± 4.0 | 0 |
| pd11_hs | 2.3 | 2 | 2.02 ± 0.07 | 1.00 ± 0.41 | 50 ± 22 | 1058 ± 516 | 6662 ± 5822 | 17.4 ± 1.7 | 19.7 ± 1.3 | 17.6 ± 1.8 | 26.4 ± 3.5 | 0 |
| pd11_hs | 3 | 2 | 2.13 ± 0.47 | 0.56 ± 0.60 | 24 ± 23 | 3310 ± 3004 | 18627 ± 22517 | 17.8 ± 0.6 | 20.6 ± 0.3 | 17.7 ± 1.1 | 28.4 ± 1.9 | 0 |
| pd11_slice4m | 1.3 | 2 | 1.28 ± 0.15 | 0.61 ± 0.20 | 49 ± 21 | 1267 ± 707 | 4273 ± 2731 | 15.1 ± 1.0 | 17.5 ± 2.1 | 15.1 ± 1.0 | 19.7 ± 3.7 | 0 |
| pd11_slice4m | 2.3 | 2 | 1.39 ± 0.24 | 0.09 ± 0.06 | 6 ± 3 | 11354 ± 8229 | 42259 ± 26132 | 15.4 ± 0.5 | 20.2 ± 0.1 | 15.4 ± 0.6 | 23.4 ± 1.5 | 0 |
| pd11_slice4m | 3 | 2 | 1.16 ± 0.12 | 0.01 ± 0.02 | 1 ± 1 | 27304 ± 5188 | 76975 ± 17581 | 14.7 ± 0.1 | 22.7 ± 0.6 | 14.7 ± 0.0 | 25.4 ± 0.3 | 0 |
| pd11_tcp | 1.3 | 2 | 0.89 ± 0.66 | 0.31 ± 0.11 | 42 ± 19 | 1436 ± 813 | 5724 ± 3167 | 15.0 ± 0.9 | 17.3 ± 1.9 | 15.0 ± 0.8 | 19.3 ± 3.4 | 1 |
| pd11_tcp | 2.3 | 2 | 0.77 ± 0.42 | 0.01 ± 0.02 | 3 ± 4 | 17656 ± 12049 | 57066 ± 30883 | 14.6 ± 0.1 | 19.4 ± 0.1 | 14.8 ± 0.1 | 21.6 ± 0.3 | 1 |
| pd11_tcp | 3 | 2 | 1.16 ± 0.17 | 0.01 ± 0.02 | 1 ± 1 | 30496 ± 8721 | 78135 ± 25368 | 14.7 ± 0.4 | 21.7 ± 1.9 | 14.6 ± 0.3 | 23.6 ± 2.1 | 0 |

## 4 GPUs: xPyD ratio
SLO: TTFT <= 1000 ms, TPOT <= 30 ms; mean ± std over seeds

| setup | rate | seeds | req/s | goodput | SLO % | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p50 | ITL p99 | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x4_coloc_mixed512 | 2.7 | 2 | 2.57 ± 0.32 | 2.46 ± 0.23 | 96 ± 3 | 472 ± 112 | 1161 ± 177 | 16.5 ± 2.0 | 25.2 ± 5.7 | 13.7 ± 0.7 | 86.4 ± 5.3 | 0 |
| x4_coloc_mixed512 | 4.7 | 2 | 3.91 ± 0.31 | 2.65 ± 1.26 | 69 ± 38 | 570 ± 141 | 1458 ± 439 | 24.9 ± 6.0 | 40.6 ± 13.1 | 16.5 ± 2.3 | 96.6 ± 7.0 | 0 |
| x4_coloc_mixed512 | 6 | 2 | 4.54 ± 0.21 | 1.65 ± 1.72 | 37 ± 40 | 691 ± 156 | 1967 ± 780 | 32.6 ± 8.1 | 59.4 ± 21.5 | 18.9 ± 3.3 | 102.0 ± 7.9 | 0 |
| x4_pd1p3d | 2.7 | 2 | 2.43 ± 0.15 | 0.97 ± 0.65 | 41 ± 29 | 1436 ± 858 | 4072 ± 3036 | 13.6 ± 0.4 | 14.6 ± 0.3 | 13.6 ± 0.4 | 15.5 ± 0.5 | 0 |
| x4_pd1p3d | 4.7 | 2 | 2.83 ± 0.21 | 0.07 ± 0.04 | 2 ± 1 | 8426 ± 3093 | 18165 ± 7825 | 13.9 ± 0.1 | 15.5 ± 0.3 | 13.9 ± 0.0 | 16.5 ± 0.2 | 0 |
| x4_pd1p3d | 6 | 2 | 2.80 ± 0.24 | 0.06 ± 0.06 | 2 ± 2 | 12065 ± 2707 | 24790 ± 7160 | 13.9 ± 0.1 | 15.6 ± 0.5 | 13.8 ± 0.1 | 16.7 ± 0.6 | 0 |
| x4_pd2p2d | 2.7 | 2 | 2.55 ± 0.31 | 2.41 ± 0.11 | 95 ± 7 | 487 ± 92 | 1128 ± 254 | 14.8 ± 1.0 | 16.5 ± 1.1 | 14.8 ± 0.9 | 18.5 ± 1.6 | 0 |
| x4_pd2p2d | 4.7 | 2 | 3.88 ± 0.24 | 2.68 ± 0.82 | 70 ± 25 | 795 ± 261 | 2661 ± 1517 | 17.1 ± 1.5 | 19.0 ± 1.7 | 17.1 ± 1.6 | 25.5 ± 5.0 | 0 |
| x4_pd2p2d | 6 | 2 | 4.31 ± 0.11 | 2.00 ± 1.64 | 46 ± 37 | 1426 ± 991 | 5310 ± 4748 | 18.4 ± 0.9 | 20.1 ± 0.6 | 18.4 ± 0.9 | 28.0 ± 1.0 | 0 |
| x4_pd3p1d | 2.7 | 2 | 2.44 ± 0.22 | 2.09 ± 0.21 | 86 ± 16 | 543 ± 121 | 2185 ± 1579 | 19.2 ± 2.3 | 22.3 ± 1.8 | 19.3 ± 2.4 | 29.3 ± 4.6 | 0 |
| x4_pd3p1d | 4.7 | 2 | 3.07 ± 0.27 | 0.98 ± 0.58 | 31 ± 16 | 3521 ± 2239 | 11895 ± 7103 | 23.0 ± 0.2 | 24.3 ± 0.2 | 23.0 ± 0.1 | 35.0 ± 2.1 | 0 |
| x4_pd3p1d | 6 | 2 | 3.12 ± 0.26 | 0.58 ± 0.08 | 19 ± 1 | 6493 ± 1770 | 17494 ± 5584 | 23.2 ± 0.0 | 24.5 ± 0.0 | 23.2 ± 0.0 | 34.3 ± 2.0 | 0 |
## FP8 KV (Qwen3-8B): extra TTFT over colocated, ms
```
extra TTFT over baseline (median ms), e7_coloc_bf16/coloc_page1_bf16.json
  pd_bench/results/e7_hs_bf16/mooncake_page1_hs_bf16.json 1024:    49.4  4096:    55.4  8192:    58.0
extra TTFT over baseline (median ms), e7_coloc_fp8/coloc_page1_fp8.json
  pd_bench/results/e7_hs_fp8/mooncake_page1_hs_fp8.json 1024:    47.5  4096:    47.4  8192:    47.5
  pd_bench/results/e7_tcp_fp8/mooncake_page1_tcp_fp8.json 1024:   102.3  4096:   125.3  8192:   118.3
```

## FP8 KV under load (Qwen3-8B, 2 GPUs)
SLO: TTFT <= 1000 ms, TPOT <= 30 ms; mean ± std over seeds

| setup | rate | seeds | req/s | goodput | SLO % | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p50 | ITL p99 | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c2_8b_fp8_mixed512 | 0.67 | 2 | 0.68 ± 0.09 | 0.36 ± 0.07 | 54 ± 17 | 779 ± 142 | 1923 ± 479 | 25.5 ± 2.2 | 38.7 ± 4.1 | 21.4 ± 0.3 | 144.7 ± 6.0 | 1 |
| c2_8b_fp8_mixed512 | 1.2 | 2 | 1.17 ± 0.15 | 0.19 ± 0.15 | 17 ± 15 | 986 ± 187 | 2322 ± 495 | 34.4 ± 6.0 | 64.9 ± 25.2 | 23.2 ± 1.6 | 155.2 ± 7.2 | 0 |
| c2_8b_fp8_mixed512 | 1.5 | 2 | 1.40 ± 0.15 | 0.09 ± 0.08 | 7 ± 7 | 1114 ± 244 | 3263 ± 1589 | 42.1 ± 10.6 | 73.5 ± 29.5 | 24.6 ± 2.8 | 158.3 ± 8.9 | 0 |
| pd11_8b_fp8_hs | 0.67 | 2 | 0.68 ± 0.09 | 0.40 ± 0.00 | 58 ± 7 | 912 ± 73 | 2500 ± 622 | 21.9 ± 0.5 | 23.4 ± 1.1 | 21.9 ± 0.4 | 24.7 ± 0.6 | 0 |
| pd11_8b_fp8_hs | 1.2 | 2 | 1.15 ± 0.12 | 0.35 ± 0.10 | 31 ± 12 | 1513 ± 506 | 5178 ± 3524 | 23.5 ± 1.2 | 26.4 ± 2.5 | 23.5 ± 1.4 | 28.2 ± 3.2 | 0 |
| pd11_8b_fp8_hs | 1.5 | 2 | 1.29 ± 0.00 | 0.22 ± 0.18 | 17 ± 14 | 2753 ± 2000 | 12719 ± 12526 | 24.2 ± 0.6 | 25.5 ± 0.4 | 24.3 ± 0.4 | 29.0 ± 1.7 | 0 |
## KV transfer timing from the connector (see transfer_stats.py)
```
| run | sends | blocks/send | block p10 | block p50 | send GB/s | reqs | exposed p50 | exposed p90 | queue p50 |
|---|---|---|---|---|---|---|---|---|---|
| e2_hoststage | 72 | 72 | 2097152 | 2097152 | 12.7 | 26 | 19.4 | 20.3 | 0.4 |
| e2_tcp | 72 | 72 | 2097152 | 2097152 | 1.1 | 26 | 175.3 | 340.3 | 0.4 |
| e2_tcp_slice4m | 72 | 72 | 2097152 | 2097152 | 1.3 | 26 | 154.1 | 215.3 | 0.4 |
| e7_hs_bf16 | 52 | 72 | 2097152 | 2097152 | 12.3 | 16 | 20.0 | 21.5 | 0.4 |
| e7_hs_fp8 | 52 | 72 | 2097152 | 2097152 | 9.1 | 16 | 12.2 | 22.9 | 0.5 |
| e7_tcp_fp8 | 52 | 72 | 2097152 | 2097152 | 0.6 | 16 | 89.0 | 91.5 | 0.4 |
| fn_hs_nooverlap | 138 | 72 | 2048 | 2048 | 12.1 | 48 | 81.9 | 449.3 | 1.2 |
| fn_hs_overlap | 138 | 72 | 2048 | 2048 | 11.4 | 48 | 58.9 | 519.6 | 1.1 |
| pd11_8b_fp8_hs | 2945 | 72 | 1024 | 2048 | 2.1 | 945 | 11.8 | 853.5 | 0.5 |
| pd11_hs | 3010 | 72 | 2048 | 4096 | 3.3 | 945 | 18.7 | 2237.6 | 0.6 |
| pd11_slice4m | 2936 | 72 | 2048 | 4096 | 0.6 | 945 | 5206.3 | 21020.1 | 5024.8 |
| pd11_tcp | 2928 | 72 | 2048 | 4096 | 0.5 | 943 | 6929.4 | 23147.0 | 6713.9 |
| x4_pd1p3d | 3266 | 72 | 57344 | 344064 | 10.2 | 945 | 13.2 | 42.0 | 0.6 |
| x4_pd2p2d | 2892 | 72 | 4096 | 14336 | 5.6 | 945 | 16.4 | 796.0 | 0.4 |
| x4_pd3p1d | 2703 | 72 | 2048 | 2048 | 1.4 | 945 | 82.5 | 770.0 | 0.5 |
```
