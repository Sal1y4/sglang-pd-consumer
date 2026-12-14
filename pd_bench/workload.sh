# The request mix every experiment uses (baseline and PD alike).
# bench_serving's random dataset: random-token prompts, input uniform in
# [IN_LEN*RANGE, IN_LEN], output uniform in [OUT_LEN*RANGE, OUT_LEN] (one
# ratio for both), ignore_eos so output lengths are exact. Defaults: inputs
# 512..4096 (mean ~2300), outputs 64..512 (mean ~290). The wide input range
# mixes chat-sized prompts with long documents; the long ones are what stall
# decode in a colocated server.
IN_LEN=${IN_LEN:-4096}
OUT_LEN=${OUT_LEN:-512}
RANGE=${RANGE:-0.125}
NUM_PROMPTS=${NUM_PROMPTS:-200}

# WORKLOAD=gsp: multi-turn conversations sharing a long system prompt
# (bench_serving's generated-shared-prefix), for the decode prefix-reuse runs.
GSP_GROUPS=${GSP_GROUPS:-16}; GSP_PER_GROUP=${GSP_PER_GROUP:-8}; GSP_TURNS=${GSP_TURNS:-3}
GSP_SYS=${GSP_SYS:-2048}; GSP_Q=${GSP_Q:-256}; GSP_OUT=${GSP_OUT:-256}

workload_args() {
  if [ "${WORKLOAD:-random}" = gsp ]; then
    echo --dataset-name generated-shared-prefix --gsp-num-groups $GSP_GROUPS \
      --gsp-prompts-per-group $GSP_PER_GROUP --gsp-num-turns $GSP_TURNS --gsp-system-prompt-len $GSP_SYS \
      --gsp-question-len $GSP_Q --gsp-output-len $GSP_OUT --warmup-requests 2
    return
  fi
  echo --dataset-name random --random-input-len $IN_LEN --random-output-len $OUT_LEN \
    --random-range-ratio $RANGE --num-prompts $NUM_PROMPTS --warmup-requests 2
}
