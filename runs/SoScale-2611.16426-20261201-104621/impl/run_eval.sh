#!/usr/bin/env bash
# Entrypoint contract for paper-reprise's from-scratch runner:
#   bash impl/run_eval.sh <claim_id>   -> prints per-task scores and `avg_acc: <pct>`
#   bash impl/run_eval.sh --smoke      -> tiny self-test (8 calib samples, 8 eval docs)
# Reads: $PAPER_REPRISE_MODEL (base model path), ${PAPER_REPRISE_TASKS:-<7 paper tasks>},
#        ${PAPER_REPRISE_GPUS:-1}. GPU choice is the caller's HIP_VISIBLE_DEVICES
#        (shared ROCm box: only ever pass idle GPUs).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = "--smoke" ]; then
  CLAIM="qwen3-0.6b-nvfp4-soscale-had"
  SMOKE="--smoke"
  export PAPER_REPRISE_MODEL="${PAPER_REPRISE_MODEL:-/group/amdneuralopt/huggingface/pretrained_models/Qwen/Qwen3-0.6B}"
  export PAPER_REPRISE_TASKS="${PAPER_REPRISE_TASKS:-arc_easy}"
else
  CLAIM="${1:?usage: run_eval.sh <claim_id> | --smoke}"
  SMOKE=""
fi

export PAPER_REPRISE_TASKS="${PAPER_REPRISE_TASKS:-gsm8k,hellaswag,mmlu,arc_challenge,arc_easy,boolq,piqa}"
export TOKENIZERS_PARALLELISM=false
export HF_ALLOW_CODE_EVAL=1
if [ -z "${HIP_VISIBLE_DEVICES:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "refusing to run without HIP_VISIBLE_DEVICES set (shared GPU server)" >&2
  exit 2
fi

cd "$HERE"
python eval_one.py "$CLAIM" $SMOKE
