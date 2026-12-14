#!/usr/bin/env bash
# Experiment 1: does a long prompt's prefill stall decode in a colocated
# server, and how does chunked prefill trade that against TTFT?
#   a) mixed workload (inputs 512..4096) at chunk sizes 512 / 2048 / 4096
#   b) control: same rates, short prompts only (inputs 32..256), chunk 2048:
#      decode load without long prefills, so its ITL tail is the "no
#      interference" reference.
# One GPU, one replica. Rates span light load to saturation (~2.7 req/s for
# Qwen3-1.7B on an RTX 5070 at chunk 2048, from a calibration sweep).
set -u
cd "$(dirname "$0")/.."
RATES=${RATES:-"1 1.5 2 2.5 3"}
SEEDS=${SEEDS:-"1 2 3"}
MODEL=${MODEL:-Qwen/Qwen3-1.7B}
export MODEL RATES SEEDS
for c in 2048 512 4096; do
  CHUNK=$c TAG=e1_coloc_chunk$c pd_bench/run_colocated.sh
done
CHUNK=2048 IN_LEN=256 TAG=e1_coloc_short_chunk2048 pd_bench/run_colocated.sh
