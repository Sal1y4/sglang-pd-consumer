#!/usr/bin/env bash
# Baseline: N colocated (non-disaggregated) replicas with chunked prefill,
# one per GPU, behind sglang's router (or a single server when N=1).
# Poisson arrivals over a sweep of request rates, several seeds each.
#
#   GPUS="0 1" MODEL=Qwen/Qwen3-1.7B RATES="2 4 6" SEEDS="1 2 3" TAG=coloc2 pd_bench/run_colocated.sh
#
# Workload knobs (see workload.sh): IN_LEN RANGE_IN OUT_LEN RANGE_OUT NUM_PROMPTS
set -u
cd "$(dirname "$0")/.." && . pd_bench/env.sh && . pd_bench/lib.sh && . pd_bench/workload.sh
GPUS=${GPUS:-0}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
CHUNK=${CHUNK:-2048}
MEMFRAC=${MEMFRAC:-0.80}
GRAPH_BS=${GRAPH_BS:-128}
RATES=${RATES:-"1 2 3 4"}
SEEDS=${SEEDS:-"1 2 3"}
TAG=${TAG:-coloc}
EXTRA_ARGS=${EXTRA_ARGS:-}
OUT=$ROOT/pd_bench/results/$TAG
mkdir -p "$OUT"
trap stop_all EXIT

urls=()
# PORT_BASE lets several single-GPU runs share one box (run_all p3 runs four at once).
port=${PORT_BASE:-31000}
[ -n "${PORT_BASE:-}" ] && export PORT_WAIT_RE=":$PORT_BASE "
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g start_server "$TAG-server-gpu$g.log" $PY -m sglang.launch_server \
    --model-path "$MODEL" --port $port --chunked-prefill-size $CHUNK --mem-fraction-static $MEMFRAC \
    --cuda-graph-max-bs-decode $GRAPH_BS --log-level warning $EXTRA_ARGS
  urls+=("http://127.0.0.1:$port")
  port=$((port + 1))
done
for u in "${urls[@]}"; do wait_ready "$u" || exit 1; done

if [ ${#urls[@]} -gt 1 ]; then
  # Same router as the PD runs, in plain load-balancing mode.
  start_server "$TAG-router.log" $PY pd_bench/router.py --mode colocated --workers "${urls[@]}" \
    --policy ${POLICY:-least} --port 30000
  wait_ready http://127.0.0.1:30000 || exit 1
  target=(--host 127.0.0.1 --port 30000)
else
  target=(--base-url "${urls[0]}")
fi

warmup "${target[@]}" --model "$MODEL"
for rate in $RATES; do
  for seed in $SEEDS; do
    echo "[$TAG] rate=$rate seed=$seed"
    bench "$OUT/rate${rate}_seed${seed}.jsonl" "${target[@]}" --model "$MODEL" $(workload_args) \
      --request-rate "$rate" --seed "$seed" --tag "$TAG" > "$LOGDIR/$TAG-bench-r${rate}-s${seed}.log" 2>&1 \
      || echo "  bench failed, see $LOGDIR/$TAG-bench-r${rate}-s${seed}.log"
  done
done
