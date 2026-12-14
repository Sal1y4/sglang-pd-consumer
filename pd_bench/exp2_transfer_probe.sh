#!/usr/bin/env bash
# Experiment 2: what does one request's KV transfer cost, per backend and
# KV page size? Isolated requests (no queueing), TTFT vs prompt length, PD
# minus colocated. On the dev box both PD servers share one GPU, so read the
# results as a diagnosis of the transfer path, not as deployment numbers.
#
#   CONFIGS="coloc:1 mooncake:1 mooncake:64 nixl:1 nixl:64" pd_bench/exp2_transfer_probe.sh
set -u
cd "$(dirname "$0")/.." && . pd_bench/env.sh && . pd_bench/lib.sh
MODEL=${MODEL:-Qwen/Qwen3-0.6B}
P_GPU=${P_GPU:-0}; D_GPU=${D_GPU:-0}
CHUNK=${CHUNK:-2048}
FRAC=${FRAC:-0.35}
LENS=${LENS:-512,1024,2048,4096,8192}
CONFIGS=${CONFIGS:-"coloc:1 mooncake:1 nixl:1 coloc:64 mooncake:64 nixl:64"}
TAG=${TAG:-e2_probe}
export MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL:-tcp}
OUT=$ROOT/pd_bench/results/$TAG
mkdir -p "$OUT"
trap stop_all EXIT

for c in $CONFIGS; do
  backend=${c%%:*}; page=${c##*:}
  common=(--model-path "$MODEL" --chunked-prefill-size $CHUNK --page-size $page --log-level warning
          --context-length 16384 ${EXTRA_ARGS:-})
  name=${backend}_page${page}${SUFFIX:-}
  echo "=== $name"
  if [ $backend = coloc ]; then
    CUDA_VISIBLE_DEVICES=$P_GPU start_server $TAG-$name.log $PY -m sglang.launch_server "${common[@]}" \
      --port 31000 --mem-fraction-static $FRAC
    url=http://127.0.0.1:31000
    wait_ready $url || continue
  else
    CUDA_VISIBLE_DEVICES=$P_GPU start_server $TAG-$name-prefill.log $PY -m sglang.launch_server "${common[@]}" \
      --disaggregation-mode prefill --disaggregation-transfer-backend $backend \
      --disaggregation-bootstrap-port 8998 --port 31000 --mem-fraction-static $FRAC
    CUDA_VISIBLE_DEVICES=$D_GPU start_server $TAG-$name-decode.log $PY -m sglang.launch_server "${common[@]}" \
      --disaggregation-mode decode --disaggregation-transfer-backend $backend \
      --disaggregation-decode-retraction-backup cpu_tensor --port 31001 --mem-fraction-static $FRAC ${D_ARGS:-}
    wait_ready http://127.0.0.1:31000 && wait_ready http://127.0.0.1:31001 || { stop_all; continue; }
    start_server $TAG-$name-router.log $PY pd_bench/router.py --mode pd \
      --prefill http://127.0.0.1:31000@8998 --decode http://127.0.0.1:31001 --port 30000
    url=http://127.0.0.1:30000
    wait_ready $url || { stop_all; continue; }
  fi
  $PY pd_bench/transfer_probe.py --url $url --lens $LENS --out "$OUT/$name.json" || echo "  probe failed"
  stop_all
done
cd "$OUT" && for p in 1 64; do
  [ -f coloc_page$p.json ] && $PY "$ROOT/pd_bench/transfer_probe.py" --compare coloc_page$p.json \
    $(ls *_page$p*.json | grep -v ^coloc)
done
