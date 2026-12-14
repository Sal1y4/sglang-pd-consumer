#!/usr/bin/env bash
# PD disaggregation: prefill servers on P_GPUS, decode servers on D_GPUS
# (one server per listed GPU; listing the same GPU twice puts two servers on
# it, which is only for functional checks), behind pd_bench/router.py.
#
#   P_GPUS="0" D_GPUS="1" BACKEND=mooncake MODEL=Qwen/Qwen3-1.7B RATES="2 4" TAG=pd_1p1d pd_bench/run_pd.sh
#
# BACKEND: mooncake (MOONCAKE_PROTOCOL=tcp unless set) | nixl (UCX)
# P_ARGS / D_ARGS: extra server args per role; EXTRA_ARGS: both.
set -u
cd "$(dirname "$0")/.." && . pd_bench/env.sh && . pd_bench/lib.sh && . pd_bench/workload.sh
P_GPUS=${P_GPUS:-0}
D_GPUS=${D_GPUS:-1}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
BACKEND=${BACKEND:-mooncake}
CHUNK=${CHUNK:-2048}
P_MEMFRAC=${P_MEMFRAC:-0.80}
D_MEMFRAC=${D_MEMFRAC:-0.80}
GRAPH_BS=${GRAPH_BS:-128}
RATES=${RATES:-"1 2 3 4"}
SEEDS=${SEEDS:-"1 2 3"}
TAG=${TAG:-pd}
EXTRA_ARGS=${EXTRA_ARGS:-}
P_ARGS=${P_ARGS:-}
D_ARGS=${D_ARGS:-}
export MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL:-tcp}
OUT=$ROOT/pd_bench/results/$TAG
mkdir -p "$OUT"
trap stop_all EXIT

common=(--model-path "$MODEL" --disaggregation-transfer-backend "$BACKEND" --log-level warning $EXTRA_ARGS)
pspecs=(); purls=(); durls=()
port=31000; bport=8998; i=0
for g in $P_GPUS; do
  CUDA_VISIBLE_DEVICES=$g start_server "$TAG-prefill$i-gpu$g.log" $PY -m sglang.launch_server "${common[@]}" \
    --disaggregation-mode prefill --disaggregation-bootstrap-port $bport --port $port \
    --chunked-prefill-size $CHUNK --mem-fraction-static $P_MEMFRAC $P_ARGS
  purls+=("http://127.0.0.1:$port"); pspecs+=("http://127.0.0.1:$port@$bport")
  port=$((port + 1)); bport=$((bport + 1)); i=$((i + 1))
done
i=0
for g in $D_GPUS; do
  CUDA_VISIBLE_DEVICES=$g start_server "$TAG-decode$i-gpu$g.log" $PY -m sglang.launch_server "${common[@]}" \
    --disaggregation-mode decode --port $port --mem-fraction-static $D_MEMFRAC \
    --cuda-graph-max-bs-decode $GRAPH_BS \
    --disaggregation-decode-retraction-backup ${RETRACT_BACKUP:-cpu_tensor} $D_ARGS
  durls+=("http://127.0.0.1:$port")
  port=$((port + 1)); i=$((i + 1))
done
for u in "${purls[@]}" "${durls[@]}"; do wait_ready "$u" || exit 1; done
start_server "$TAG-router.log" $PY pd_bench/router.py --mode pd --prefill "${pspecs[@]}" \
  --decode "${durls[@]}" --policy ${POLICY:-least} --port 30000
wait_ready http://127.0.0.1:30000 || exit 1

[ -n "${NO_BENCH:-}" ] && { echo "servers up; NO_BENCH set, sleeping"; sleep infinity; }
warmup --host 127.0.0.1 --port 30000 --model "$MODEL"
for rate in $RATES; do
  for seed in $SEEDS; do
    echo "[$TAG] rate=$rate seed=$seed"
    bench "$OUT/rate${rate}_seed${seed}.jsonl" --host 127.0.0.1 --port 30000 --model "$MODEL" \
      $(workload_args) --request-rate "$rate" --seed "$seed" --tag "$TAG" \
      > "$LOGDIR/$TAG-bench-r${rate}-s${seed}.log" 2>&1 \
      || echo "  bench failed, see $LOGDIR/$TAG-bench-r${rate}-s${seed}.log"
  done
done
