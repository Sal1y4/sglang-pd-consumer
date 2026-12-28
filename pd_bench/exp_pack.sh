#!/usr/bin/env bash
# Packed vs per-block hoststage copies under a fragmented KV pool.
# One PD pair per setting; a loaded phase (rate HI) churns the pool, then a
# trickle (rate LO, ~1 request in flight) measures isolated-request TTFT on the
# fragmented pool. The connector log gives block sizes and send throughput.
#
#   P_GPUS=0 D_GPUS=0 MODEL=Qwen/Qwen3-0.6B pd_bench/exp_pack.sh
# On one GPU (P and D sharing it) the numbers are reference only.
set -u
cd "$(dirname "$0")/.."
HI=${HI:-6}; LO=${LO:-0.3}
for pack in 0 auto; do
  tag=pack_$pack
  rm -rf pd_bench/results/$tag pd_bench/results/xfer/$tag
  SGLANG_HOSTSTAGE_PACK=$pack SGLANG_MOONCAKE_TRANSFER_ENGINE=hoststage \
    SGLANG_PD_XFER_LOG_DIR=$PWD/pd_bench/results/xfer/$tag \
    TAG=$tag RATES="$HI $LO" SEEDS="1" NUM_PROMPTS=${NUM_PROMPTS:-200} \
    P_GPUS=${P_GPUS:-0} D_GPUS=${D_GPUS:-0} MODEL=${MODEL:-Qwen/Qwen3-0.6B} \
    P_MEMFRAC=${P_MEMFRAC:-0.30} D_MEMFRAC=${D_MEMFRAC:-0.30} GRAPH_BS=${GRAPH_BS:-64} \
    D_ARGS=${D_ARGS:---disable-overlap-schedule} bash pd_bench/run_pd.sh
done
. pd_bench/env.sh
$PY pd_bench/transfer_stats.py pd_bench/results/xfer
$PY pd_bench/summarize.py pd_bench/results/pack_0 pd_bench/results/pack_auto --slo-ttft 1000 --slo-tpot 30
