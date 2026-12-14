# Helpers shared by the pd_bench run scripts. Source after env.sh.
#   start_server LOG ARGS...        launch a server in its own process group
#   wait_ready URL [TIMEOUT_S]      poll /health until it answers
#   stop_all                        kill the process groups this script started
#   bench OUT_JSONL ARGS...         one bench_serving run (Poisson, streaming)

PIDS=()
LOGDIR=${LOGDIR:-$ROOT/pd_bench/results/logs}
mkdir -p "$LOGDIR"

# On the WSL2 dev box an OOM must kill only the job, not WSL (machine notes): set
# MEM_SCOPE=10G there to run each server in a memory-capped systemd scope.
if [ -n "${MEM_SCOPE:-}" ]; then
  RUNPREFIX=(setsid systemd-run --user --scope -q -p MemoryMax=$MEM_SCOPE -p MemorySwapMax=2G)
else
  RUNPREFIX=(setsid)
fi

# The subshell execs setsid, which (not being a group leader) calls setsid()
# in place and execs the server (systemd-run --scope execs too), so $! is the
# server's PID and also its process-group id: stop_all can kill the whole
# tree (sglang's scheduler/detokenizer children) and nothing else.
start_server() {
  local log=$1; shift
  ( exec "${RUNPREFIX[@]}" "$@" ) > "$LOGDIR/$log" 2>&1 &
  PIDS+=($!)
}

wait_ready() {
  local url=$1 t=${2:-600} i
  for ((i = 0; i < t; i += 2)); do
    curl -sf "$url/health" > /dev/null && return 0
    sleep 2
  done
  echo "server at $url not ready after ${t}s" >&2
  return 1
}

stop_all() {
  local p
  for p in "${PIDS[@]}"; do kill -TERM -- -"$p" 2>/dev/null; done
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    local alive=0
    for p in "${PIDS[@]}"; do kill -0 -- -"$p" 2>/dev/null && alive=1; done
    [ $alive = 0 ] && break
    sleep 1
  done
  for p in "${PIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
  PIDS=()
  # Wait until the ports are free again so the next server can bind them.
  # PORT_WAIT_RE narrows this when several runs share the box (parallel p3).
  for _ in $(seq 1 30); do
    ss -ltn 2>/dev/null | grep -qE "${PORT_WAIT_RE:-:(3000[0-9]|310[0-9][0-9]|899[0-9]) }" || break
    sleep 1
  done
}

# A throwaway burst before measuring: the first requests after start pay
# for Triton/JIT compiles and allocator growth (seen as a 10x TTFT outlier on
# the first measured run of every server before this was added).
warmup() {
  $PY -m sglang.benchmark.serving --backend sglang --disable-tqdm "$@" --dataset-name random \
    --random-input-len ${IN_LEN:-4096} --random-output-len 64 --random-range-ratio 0.125 \
    --num-prompts 32 --request-rate 8 --seed 999 > "$LOGDIR/warmup-${TAG:-run}.log" 2>&1
}

bench() {
  local out=$1; shift
  $PY -m sglang.benchmark.serving --backend sglang --disable-tqdm --output-details --flush-cache \
    --output-file "$out" "$@"
}
