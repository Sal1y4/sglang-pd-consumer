#!/usr/bin/env bash
# All PD experiments, in order of importance, resumable: a finished step
# leaves results/<tag>/.done and is skipped on rerun, so an interrupted
# (or interruptible-priced) instance loses at most one step.
#
#   bash pd_bench/rental/run_all.sh            # everything that fits the GPU count
#   STEPS="p0 p1 p2" bash pd_bench/rental/run_all.sh
#   QUICK=1 ...                                 # 1 seed, fewer prompts: a ~1 h smoke run
#
# At the end: results/REPORT.md and pd_results_<host>.tar.gz to download.
set -u
cd "$(dirname "$0")/../.."
. pd_bench/env.sh
R=pd_bench/results
mkdir -p $R
NG=$(nvidia-smi -L | wc -l)
# Qwen3-4B: same KV size per token as 1.7B within 30% but much heavier
# prefill, so the prefill-vs-decode interference PD removes is visible.
export MODEL=${MODEL:-Qwen/Qwen3-4B}
STEPS=${STEPS:-"p0 p1 p2 p3 p4 p5 p7"}   # p6 (prefix reuse) is optional: add it if time allows
if [ -n "${QUICK:-}" ]; then export SEEDS=${SEEDS:-1} NUM_PROMPTS=${NUM_PROMPTS:-100}
else export SEEDS=${SEEDS:-"1 2"} NUM_PROMPTS=${NUM_PROMPTS:-150}; fi
SLO="--slo-ttft ${SLO_TTFT:-1000} --slo-tpot ${SLO_TPOT:-30}"
HS="SGLANG_MOONCAKE_TRANSFER_ENGINE=hoststage"
log() { echo "[run_all $(date +%H:%M:%S)] $*" | tee -a $R/run_all.log; }
done_or_run() {  # TAG [VAR=value ...] CMD...: run CMD unless TAG finished before
  local tag=$1; shift
  [ -f $R/$tag/.done ] && { log "skip $tag (done)"; return; }
  log "start $tag"; local t0=$SECONDS
  # Every PD run also logs its prefill-side KV sends (transfer_stats.py).
  env TAG=$tag SGLANG_PD_XFER_LOG_DIR=$PWD/$R/xfer/$tag "$@" > $R/logs/run-$tag.txt 2>&1 \
    && mkdir -p $R/$tag && touch $R/$tag/.done
  log "end $tag ($(( (SECONDS - t0) / 60 )) min)"
  rm -f /dev/shm/sglang-hoststage-*
}
want() { [[ " $STEPS " == *" $1 "* ]]; }
mkdir -p $R/logs

# ---- p0: environment and the claim "no P2P / no RDMA" -------------------------------
if want p0; then
  mkdir -p $R/env
  { nvidia-smi; nvidia-smi topo -m; nvidia-smi nvlink -s 2>&1 | head -5; } > $R/env/nvidia.txt 2>&1
  $PY - > $R/env/p2p.txt 2>&1 <<'EOF'
import torch, time
n = torch.cuda.device_count()
print("devices:", [torch.cuda.get_device_name(i) for i in range(n)])
for i in range(n):
    print(i, "peer access:", [torch.cuda.can_device_access_peer(i, j) if i != j else "-" for j in range(n)])
def bw(src, dst, reps=5):
    dev = src.device if src.is_cuda else dst.device
    with torch.cuda.device(dev):  # synchronize() only waits for the current device
        dst.copy_(src); torch.cuda.synchronize(dev); t = time.perf_counter()
        for _ in range(reps): dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize(dev); return reps * src.numel() / (time.perf_counter() - t) / 1e9
h = torch.empty(1 << 30, dtype=torch.uint8).pin_memory()
for i in range(n):  # every card: a narrow riser (mining board) shows up here
    d = torch.empty(1 << 30, dtype=torch.uint8, device=f"cuda:{i}")
    print(f"PCIE cuda:{i} D2H {bw(d, h):.1f} GB/s  H2D {bw(h, d):.1f} GB/s")
    del d
if n > 1:
    a = torch.empty(1 << 30, dtype=torch.uint8, device="cuda:0"); b = torch.empty_like(a, device="cuda:1")
    print(f"cuda:0 -> cuda:1 (torch, no P2P => staged): {bw(a, b):.1f} GB/s")
EOF
  ls /sys/class/infiniband 2>/dev/null > $R/env/rdma.txt; $PY -m pip freeze > $R/env/pip_freeze.txt 2>/dev/null || true
  df -h /dev/shm >> $R/env/p2p.txt
  cat $R/env/p2p.txt | tee -a $R/run_all.log
  # Fail fast: a box whose cards sit on x1/x4 risers makes every transfer
  # number meaningless; better to destroy it within minutes than pay for hours.
  slow=$(awk '/^PCIE/ { if ($4 + 0 < '${MIN_PCIE_GBPS:-10}' || $7 + 0 < '${MIN_PCIE_GBPS:-10}') print $2 }' $R/env/p2p.txt)
  if [ -n "$slow" ] && [ -z "${ALLOW_SLOW_PCIE:-}" ]; then
    log "PCIe below ${MIN_PCIE_GBPS:-10} GB/s on: $slow. Destroy this instance and pick another (or ALLOW_SLOW_PCIE=1)."
    exit 2
  fi
  if grep -q "True" $R/env/p2p.txt; then log "NOTE: some GPU pairs report peer access (P2P/NVLink): not the target setup"; fi
fi

# ---- p1: function on two real GPUs (P on 0, D on 1); also re-checks F4 / F7 ---------
if want p1 && [ $NG -ge 2 ]; then
  FN="P_GPU=0 D_GPU=1 FRAC=0.80 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=60 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=60"
  for v in "fn_tcp:BACKEND=mooncake LABEL=tcp" \
           "fn_nixl_default_ucx:BACKEND=nixl LABEL=nixl_default_ucx" \
           "fn_hs_overlap:BACKEND=mooncake LABEL=hs_overlap $HS" \
           "fn_hs_nooverlap:BACKEND=mooncake LABEL=hs_nooverlap $HS D_ARGS=--disable-overlap-schedule"; do
    tag=${v%%:*}
    [ -n "${NO_NIXL:-}" ] && [ "$tag" = fn_nixl_default_ucx ] && continue  # its UCX init hangs on rented boxes
    done_or_run $tag $FN ${v#*:} bash pd_bench/check_pd_function.sh
  done
  grep -h . $R/function/default/*/compare_*.txt | tee -a $R/run_all.log
fi
# Decode flags for all PD load runs: keep the overlap scheduler only if the
# 2-GPU hoststage check survived it (F7).
# Overlap stays on only if that check really passed: no illegal access, the
# serial pass is exact and the concurrent pass ran (a run that failed for any
# other reason must not count as "survived").
OV=$R/function/default/hs_overlap
if ! grep -qs "illegal memory" $R/logs/fn-decode-hs_overlap.log \
   && grep -qs "serial: 24/24" $OV/compare_serial.txt && grep -qs "concurrent:" $OV/compare_concurrent.txt; then
  PD_D_ARGS=
else
  PD_D_ARGS=--disable-overlap-schedule
fi
log "PD decode args: '${PD_D_ARGS}'"

# ---- p2: per-request KV transfer cost, P and D on different GPUs ---------------------
if want p2 && [ $NG -ge 2 ]; then
  P2="MODEL=$MODEL P_GPU=0 D_GPU=1 FRAC=0.80 LENS=512,1024,2048,4096,8192 D_ARGS=$PD_D_ARGS"
  # Fair baseline: colocated with the same scheduler flags PD decode uses (F8).
  done_or_run e2_coloc       $P2 CONFIGS=coloc:1 EXTRA_ARGS="$PD_D_ARGS" bash pd_bench/exp2_transfer_probe.sh
  done_or_run e2_tcp         $P2 CONFIGS=mooncake:1 SUFFIX=_tcp bash pd_bench/exp2_transfer_probe.sh
  done_or_run e2_tcp_slice4m $P2 CONFIGS=mooncake:1 SUFFIX=_slice4m MC_TCP_SLICE_SIZE=4194304 bash pd_bench/exp2_transfer_probe.sh
  done_or_run e2_nixl        $P2 CONFIGS=nixl:1 SUFFIX=_ucxdefault bash pd_bench/exp2_transfer_probe.sh
  done_or_run e2_hoststage   $P2 CONFIGS=mooncake:1 SUFFIX=_hoststage $HS bash pd_bench/exp2_transfer_probe.sh
  ( cd $R && $PY ../transfer_probe.py --compare e2_coloc/coloc_page1.json $(ls e2_*/mooncake_*.json e2_*/nixl_*.json 2>/dev/null) ) \
    > $R/e2_summary.txt 2>&1; cat $R/e2_summary.txt | tee -a $R/run_all.log
fi

# ---- capacity: request rates are fractions of what one GPU sustains ------------------
# (depends on card and model, so measured instead of guessed): all prompts at
# once on one plain server; req/s at saturation = C. Rates: 0.4C 0.7C 0.9C per GPU.
[ -n "${CAP:-}" ] && echo "$CAP" > $R/capacity.txt   # reuse a capacity measured before
if [ ! -s $R/capacity.txt ]; then
  done_or_run cap1 bash -c "GPUS=0 RATES=inf SEEDS=1 NUM_PROMPTS=80 bash pd_bench/run_colocated.sh"
  $PY -c "import json,sys; print(round(json.loads(open(sys.argv[1]).readlines()[-1])['request_throughput'], 2))" \
    $R/cap1/rateinf_seed1.jsonl > $R/capacity.txt 2>/dev/null || echo 1.5 > $R/capacity.txt
fi
CAP=$(cat $R/capacity.txt)
rates() { awk -v c=$CAP -v g=$1 'BEGIN { printf "%.2g %.2g %.2g", 0.4*c*g, 0.7*c*g, 0.9*c*g }'; }
log "one-GPU capacity $CAP req/s; rates 1 GPU: $(rates 1) | 2 GPUs: $(rates 2) | 4 GPUs: $(rates 4)"

# ---- p3: baseline on one GPU: does long prefill stall decode, and does mixing help? --
# The four configs are independent single-GPU runs: one per card at once when
# there are four cards (own ports), else one after another on GPU 0.
if want p3; then
  i=0
  for v in "b1_default:" "b1_mixed2048:EXTRA_ARGS=--enable-mixed-chunk" \
           "b1_mixed512:CHUNK=512 EXTRA_ARGS=--enable-mixed-chunk" "b1_short_control:IN_LEN=256"; do
    tag=${v%%:*}; args=${v#*:}
    if [ $NG -ge 4 ]; then
      done_or_run $tag bash -c "GPUS=$i PORT_BASE=$((31000 + i)) RATES='$(rates 1)' $args bash pd_bench/run_colocated.sh" &
      sleep 5
    else
      done_or_run $tag bash -c "GPUS=0 RATES='$(rates 1)' $args bash pd_bench/run_colocated.sh"
    fi
    i=$((i + 1))
  done
  wait
fi

# ---- p4: 2 GPUs: 1P1D (three transfer paths) vs two colocated replicas ---------------
if want p4 && [ $NG -ge 2 ]; then
  R2="RATES='$(rates 2)'"
  PD2="D_ARGS=$PD_D_ARGS"
  done_or_run c2_default   bash -c "$R2 GPUS='0 1' bash pd_bench/run_colocated.sh"
  done_or_run c2_mixed512  bash -c "$R2 GPUS='0 1' CHUNK=512 EXTRA_ARGS=--enable-mixed-chunk bash pd_bench/run_colocated.sh"
  # If PD decode had to drop the overlap scheduler, measure what that alone
  # costs a colocated server, so it is not mistaken for a PD effect.
  [ -n "$PD_D_ARGS" ] && done_or_run c2_mixed512_nooverlap \
    bash -c "$R2 GPUS='0 1' CHUNK=512 EXTRA_ARGS='--enable-mixed-chunk --disable-overlap-schedule' bash pd_bench/run_colocated.sh"
  done_or_run pd11_tcp     $PD2 bash -c "$R2 P_GPUS=0 D_GPUS=1 bash pd_bench/run_pd.sh"
  done_or_run pd11_slice4m $PD2 MC_TCP_SLICE_SIZE=4194304 bash -c "$R2 P_GPUS=0 D_GPUS=1 bash pd_bench/run_pd.sh"
  done_or_run pd11_hs      $PD2 $HS bash -c "$R2 P_GPUS=0 D_GPUS=1 bash pd_bench/run_pd.sh"
fi

# ---- p5: 4 GPUs: xPyD ratio vs 4 colocated replicas (hoststage transfer) -------------
if want p5 && [ $NG -ge 4 ]; then
  R4="RATES='$(rates 4)'"
  done_or_run x4_coloc_mixed512 bash -c "$R4 GPUS='0 1 2 3' CHUNK=512 EXTRA_ARGS=--enable-mixed-chunk bash pd_bench/run_colocated.sh"
  for pd in "1:0:1 2 3" "2:0 1:2 3" "3:0 1 2:3"; do
    np=${pd%%:*}; rest=${pd#*:}; pg=${rest%%:*}; dg=${rest#*:}; nd=$(echo $dg | wc -w)
    done_or_run x4_pd${np}p${nd}d D_ARGS="$PD_D_ARGS" $HS bash -c "$R4 P_GPUS='$pg' D_GPUS='$dg' bash pd_bench/run_pd.sh"
  done
fi

# ---- p6: decode-side prefix reuse on a multi-turn shared-prefix workload -------------
if want p6 && [ $NG -ge 2 ]; then
  G="WORKLOAD=gsp RATES='$(rates 2)'"
  done_or_run g2_coloc      bash -c "$G GPUS='0 1' bash pd_bench/run_colocated.sh"
  done_or_run g2_pd11_hs    D_ARGS="$PD_D_ARGS" $HS bash -c "$G P_GPUS=0 D_GPUS=1 bash pd_bench/run_pd.sh"
  done_or_run g2_pd11_hs_dradix D_ARGS="$PD_D_ARGS --disaggregation-decode-enable-radix-cache" $HS \
    bash -c "$G P_GPUS=0 D_GPUS=1 bash pd_bench/run_pd.sh"
fi

# ---- p7: FP8 KV on a bigger model: half the bytes on the wire ------------------------
# Qwen3-8B fills 16 of 24 GB with weights, so FP8 KV also doubles the KV pool.
if want p7 && [ $NG -ge 2 ]; then
  M8=${MODEL_FP8:-Qwen/Qwen3-8B}
  F8="--kv-cache-dtype ${FP8_DTYPE:-fp8_e4m3}"
  P7="MODEL=$M8 P_GPU=0 D_GPU=1 FRAC=0.85 LENS=1024,4096,8192 D_ARGS=$PD_D_ARGS"
  done_or_run e7_coloc_bf16 $P7 CONFIGS=coloc:1 SUFFIX=_bf16 EXTRA_ARGS="$PD_D_ARGS" bash pd_bench/exp2_transfer_probe.sh
  done_or_run e7_hs_bf16    $P7 CONFIGS=mooncake:1 SUFFIX=_hs_bf16 $HS bash pd_bench/exp2_transfer_probe.sh
  done_or_run e7_coloc_fp8  $P7 CONFIGS=coloc:1 SUFFIX=_fp8 EXTRA_ARGS="$F8 $PD_D_ARGS" bash pd_bench/exp2_transfer_probe.sh
  done_or_run e7_hs_fp8     $P7 CONFIGS=mooncake:1 SUFFIX=_hs_fp8 EXTRA_ARGS="$F8" $HS bash pd_bench/exp2_transfer_probe.sh
  done_or_run e7_tcp_fp8    $P7 CONFIGS=mooncake:1 SUFFIX=_tcp_fp8 EXTRA_ARGS="$F8" bash pd_bench/exp2_transfer_probe.sh
  ( cd $R && for d in bf16 fp8; do $PY ../transfer_probe.py --compare e7_coloc_$d/coloc_page1_$d.json e7_*_$d/mooncake_*.json; done ) \
    > $R/e7_summary.txt 2>&1; cat $R/e7_summary.txt | tee -a $R/run_all.log
  done_or_run c2_8b_fp8_mixed512 MODEL=$M8 bash -c "RATES='$(rates 1)' GPUS='0 1' CHUNK=512 EXTRA_ARGS='--enable-mixed-chunk $F8' MEMFRAC=0.85 bash pd_bench/run_colocated.sh"
  done_or_run pd11_8b_fp8_hs MODEL=$M8 D_ARGS="$PD_D_ARGS" $HS \
    bash -c "RATES='$(rates 1)' EXTRA_ARGS='$F8' P_MEMFRAC=0.85 D_MEMFRAC=0.85 P_GPUS=0 D_GPUS=1 bash pd_bench/run_pd.sh"
fi

# ---- p8: packed copies for a fragmented KV pool, on and off on the same box ----------
# Only the two PD setups that matter (1P1D, 2P2D) plus their colocated
# references, so a pack-only rental is short:
#   CAP=1.67 STEPS="p0 p1 p8" bash pd_bench/rental/run_all.sh
if want p8 && [ $NG -ge 2 ]; then
  R2="RATES='$(rates 2)'"
  done_or_run p8_c2_default bash -c "$R2 GPUS='0 1' bash pd_bench/run_colocated.sh"
  for pk in 0 auto; do
    done_or_run p8_pd11_hs_pack$pk D_ARGS="$PD_D_ARGS" $HS SGLANG_HOSTSTAGE_PACK=$pk \
      bash -c "$R2 P_GPUS=0 D_GPUS=1 bash pd_bench/run_pd.sh"
  done
  if [ $NG -ge 4 ]; then
    R4="RATES='$(rates 4)'"
    done_or_run p8_x4_coloc_mixed512 bash -c "$R4 GPUS='0 1 2 3' CHUNK=512 EXTRA_ARGS=--enable-mixed-chunk bash pd_bench/run_colocated.sh"
    for pk in 0 auto; do
      done_or_run p8_x4_pd2p2d_pack$pk D_ARGS="$PD_D_ARGS" $HS SGLANG_HOSTSTAGE_PACK=$pk \
        bash -c "$R4 P_GPUS='0 1' D_GPUS='2 3' bash pd_bench/run_pd.sh"
    done
  fi
  $PY pd_bench/slo_sweep.py $R > $R/slo_sweep.txt 2>&1 || true
fi

# ---- report --------------------------------------------------------------------------
section() {  # TITLE GLOB...
  local title=$1; shift
  local dirs; dirs=$(cd $R && ls -d $@ 2>/dev/null)  # unquoted: the globs must expand
  [ -n "$dirs" ] || return 0
  echo; echo "## $title"; (cd $R && $PY ../summarize.py $dirs $SLO 2>&1)
}
{
  echo "# PD on consumer GPUs: results ($(hostname), $(date -u +%F))"; echo
  echo '```'; cat $R/env/p2p.txt 2>/dev/null; echo '```'; echo
  echo "## Function (P on GPU 0, D on GPU 1)"; echo '```'; grep -H . $R/function/default/*/compare_*.txt 2>/dev/null; echo '```'
  echo "PD decode args used below: '${PD_D_ARGS}'"
  echo "## KV transfer cost (extra TTFT over colocated, ms)"; echo '```'; cat $R/e2_summary.txt 2>/dev/null; echo '```'
  echo; echo "One-GPU capacity ($MODEL): $(cat $R/capacity.txt 2>/dev/null) req/s"
  section "1 GPU baseline: prefill stalls decode?" 'b1_*'
  section "2 GPUs: 1P1D vs 2 colocated replicas ($MODEL)" 'c2_default' 'c2_mixed512*' 'pd11_tcp' 'pd11_slice4m' 'pd11_hs'
  section "4 GPUs: xPyD ratio" 'x4_*'
  section "Multi-turn shared prefix: decode radix cache" 'g2_*'
  echo "## FP8 KV (Qwen3-8B): extra TTFT over colocated, ms"; echo '```'; cat $R/e7_summary.txt 2>/dev/null; echo '```'
  section "FP8 KV under load (Qwen3-8B, 2 GPUs)" 'c2_8b_*' 'pd11_8b_*'
  section "Packed KV copies on a fragmented pool (p8)" 'p8_*'
  echo "## KV transfer timing from the connector (see transfer_stats.py)"; echo '```'
  $PY pd_bench/transfer_stats.py $R/xfer 2>&1 | tail -40; echo '```'
} > $R/REPORT.md
tar czf pd_results_$(hostname).tar.gz -C pd_bench results
log "report: $R/REPORT.md; download pd_results_$(hostname).tar.gz"
