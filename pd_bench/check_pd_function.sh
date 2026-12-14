#!/usr/bin/env bash
# Functional check of PD disaggregation: greedy outputs through 1P1D must
# match a plain server token for token. Works with both servers on one GPU
# (P_GPU=D_GPU), which is what this check is for; timings from such a run
# mean nothing.
#
#   BACKEND=mooncake P_GPU=0 D_GPU=0 pd_bench/check_pd_function.sh
set -u
cd "$(dirname "$0")/.." && . pd_bench/env.sh && . pd_bench/lib.sh
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
BACKEND=${BACKEND:-mooncake}
P_GPU=${P_GPU:-0}; D_GPU=${D_GPU:-0}
CHUNK=${CHUNK:-2048}
FRAC=${FRAC:-0.35}
EXTRA_ARGS=${EXTRA_ARGS:-}
export MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL:-tcp}
# Refs are per EXTRA_ARGS variant (e.g. --enable-deterministic-inference makes
# kernels batch-invariant, so even the concurrent comparison must be exact).
VARIANT=${VARIANT:-default}
OUT=$ROOT/pd_bench/results/function/$VARIANT
REF=$OUT/ref
mkdir -p "$REF"
LABEL=${LABEL:-$BACKEND}   # result/log name, e.g. mooncake_hoststage
OUT=$OUT/$LABEL
mkdir -p "$OUT"
trap stop_all EXIT
common=(--model-path "$MODEL" --chunked-prefill-size $CHUNK --log-level warning $EXTRA_ARGS)

mkdir -p "$OUT"
if [ ! -f "$REF/ref_serial.json" ]; then
  CUDA_VISIBLE_DEVICES=$P_GPU start_server fn-ref.log $PY -m sglang.launch_server "${common[@]}" \
    --port 31000 --mem-fraction-static $FRAC
  wait_ready http://127.0.0.1:31000 || exit 1
  for m in serial concurrent; do
    $PY pd_bench/check_equivalence.py --url http://127.0.0.1:31000 --mode $m --save "$REF/ref_$m.json" || exit 1
  done
  # The plain server against itself: how much do concurrent runs differ with
  # no PD at all (batch-composition numerics)?
  $PY pd_bench/check_equivalence.py --url http://127.0.0.1:31000 --mode concurrent \
    --compare "$REF/ref_concurrent.json" | tee "$REF/self_concurrent.txt"
  stop_all
fi

CUDA_VISIBLE_DEVICES=$P_GPU start_server fn-prefill-$LABEL.log $PY -m sglang.launch_server "${common[@]}" \
  --disaggregation-mode prefill --disaggregation-transfer-backend $BACKEND --disaggregation-bootstrap-port 8998 \
  --port 31000 --mem-fraction-static $FRAC ${P_ARGS:-}
CUDA_VISIBLE_DEVICES=$D_GPU start_server fn-decode-$LABEL.log $PY -m sglang.launch_server "${common[@]}" \
  --disaggregation-mode decode --disaggregation-transfer-backend $BACKEND \
  --disaggregation-decode-retraction-backup ${RETRACT_BACKUP:-cpu_tensor} --port 31001 --mem-fraction-static $FRAC \
  ${D_ARGS:-}
wait_ready http://127.0.0.1:31000 || exit 1
wait_ready http://127.0.0.1:31001 || exit 1
start_server fn-router-$LABEL.log $PY pd_bench/router.py --mode pd \
  --prefill http://127.0.0.1:31000@8998 --decode http://127.0.0.1:31001 --port 30000
wait_ready http://127.0.0.1:30000 || exit 1
rc=0
for m in serial concurrent; do
  $PY pd_bench/check_equivalence.py --url http://127.0.0.1:30000 --mode $m --compare "$REF/ref_$m.json" \
    | tee "$OUT/compare_$m.txt" || rc=1
done
exit $rc
