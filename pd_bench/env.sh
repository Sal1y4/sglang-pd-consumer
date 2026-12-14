# Sourced by the pd_bench scripts. Machine-specific paths go in
# pd_bench/local_env.sh (git-ignored); the rental script writes its own.
#   PY        python with sglang's dependencies installed
#   OVERLAY   directory whose sglang/ is this checkout's python/sglang
#   EXTRA     extra site dir (transfer backends), optional
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
[ -f "$HERE/local_env.sh" ] && . "$HERE/local_env.sh"
PY=${PY:-python}
OVERLAY=${OVERLAY:-$ROOT/python}
export PYTHONPATH=$OVERLAY${EXTRA:+:$EXTRA}${PYTHONPATH:+:$PYTHONPATH}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
