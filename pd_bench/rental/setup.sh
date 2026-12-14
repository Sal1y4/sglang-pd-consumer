#!/usr/bin/env bash
# One-time setup on a rented Linux box with NVIDIA consumer GPUs.
# Needs: NVIDIA driver >= 580 (CUDA 13), Python 3.12 available to uv, and a
# CUDA 13 *devel* image (nvcc: flashinfer JIT-compiles kernels for the card),
# e.g. Vast.ai template "nvidia/cuda:13.0.x-cudnn-devel-ubuntu24.04".
# Idempotent: rerunning skips what is already there.
set -euo pipefail
B=$(cd "$(dirname "$0")/../.." && pwd)        # bundle root (pd_rental/)
cd "$B"
log() { echo "[setup $(date +%H:%M:%S)] $*"; }

drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
log "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs), driver $drv"
[ "${drv%%.*}" -ge 580 ] || { echo "driver $drv < 580: pick a host with CUDA 13 support"; exit 1; }
df -h /dev/shm | tail -1

# Mooncake links against rdma-core even in TCP mode.
if [ "$(id -u)" = 0 ] && ! ldconfig -p | grep -q libibverbs.so.1; then
  log "apt: rdma-core user libs"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    libibverbs1 ibverbs-providers librdmacm1 libnuma1 curl rsync iproute2 > /dev/null
fi

command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }
if [ ! -x venv/bin/python ]; then
  log "venv + sglang 1.0.0 (torch cu130)"
  uv venv -q venv -p 3.12
  uv pip install -q -p venv/bin/python "sglang==1.0.0" huggingface_hub \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
  # Same versions as on the dev box; --no-deps so they cannot move torch.
  uv pip install -q -p venv/bin/python --no-deps mooncake-transfer-engine-cuda13==0.3.14 nixl-cu13==1.6.0 nixl==1.6.0
fi
# hoststage control messages; not a dependency of sglang itself.
venv/bin/python -c "import msgpack" 2>/dev/null || uv pip install -q -p venv/bin/python msgpack
SITE=$(venv/bin/python -c "import sglang, os; print(os.path.dirname(os.path.dirname(sglang.__file__)))")
SUM=$(sha256sum sglang-pd.patch | cut -c1-16)
if [ "$(cat "$SITE/sglang/.pd_patch_applied" 2>/dev/null)" != "$SUM" ]; then
  if [ -f "$SITE/sglang/.pd_patch_applied" ]; then
    # A newer bundle: put back pristine sglang files, then apply the new patch.
    log "patch changed: reinstalling sglang 1.0.0 files"
    uv pip install -q -p venv/bin/python --reinstall --no-deps "sglang==1.0.0"
    # Files the patch adds are not in the wheel, so the reinstall leaves them.
    grep '^+++ b/python/' sglang-pd.patch | sed 's#^+++ b/python/##' | while read -r f; do
      grep -q "^--- /dev/null" <(grep -B1 "^+++ b/python/$f" sglang-pd.patch) && rm -f "$SITE/$f"
    done
  fi
  log "apply sglang-pd.patch to $SITE"
  patch -p2 -d "$SITE" --forward < sglang-pd.patch
  echo "$SUM" > "$SITE/sglang/.pd_patch_applied"
fi

CU13=$SITE/nvidia/cu13/lib
CUDA_HOME_GUESS=$( [ -d /usr/local/cuda ] && echo /usr/local/cuda || dirname "$(dirname "$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)")")
cat > pd_bench/local_env.sh <<EOF
PY=$B/venv/bin/python
OVERLAY=$B/no-overlay
export LD_LIBRARY_PATH=$CU13\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export CUDA_HOME=$CUDA_HOME_GUESS
export PATH=$B/venv/bin:\$CUDA_HOME/bin:\$PATH
EOF
. pd_bench/local_env.sh

log "import check"
$PY -c "import sglang, mooncake.engine, nixl_cu13; from sglang.srt.distributed.device_communicators.host_staged_transfer_engine import HostStagedTransferEngine; print('imports ok, sglang', sglang.__version__)"

log "models"
for m in ${MODELS:-Qwen/Qwen3-4B Qwen/Qwen3-0.6B Qwen/Qwen3-8B}; do HF_HUB_OFFLINE=0 venv/bin/hf download -q "$m" > /dev/null; done
# The benchmark's "random" dataset samples text from ShareGPT; runs are offline.
HF_HUB_OFFLINE=0 venv/bin/hf download -q --repo-type dataset anon8231489123/ShareGPT_Vicuna_unfiltered \
  ShareGPT_V3_unfiltered_cleaned_split.json > /dev/null
log "done; next: bash pd_bench/rental/run_all.sh"
