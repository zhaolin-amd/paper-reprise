#!/usr/bin/env bash
# Quick sanity sweep: WikiText-2 PPL (seqlen 2048) of every weight quantizer on a small
# Qwen3, W4A4 with MSE-searched activations. Not a paper table; validates ordering.
# usage: HIP_VISIBLE_DEVICES=<idle> bash impl/sanity_ppl.sh <model_tag> <model_path> <fmt> [methods...]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG=$1; MP=$2; FMT=$3; shift 3
METHODS=${*:-"rtn scalesearch gptq mserec soscale"}
OUT="${SANITY_OUT:-$HERE/../logs/sanity}"; mkdir -p "$OUT"
export PAPER_REPRISE_MODEL="$MP" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export SOSCALE_QCACHE="/scratch/${USER}/paper-reprise-models/SoScale-2611.16426/sanity"
cd "$HERE"
for m in $METHODS; do
  if [ "$FMT" = "bf16" ]; then cid="$TAG-bf16-ppl"; else cid="$TAG-$FMT-$m-ppl"; fi
  python eval_one.py "$cid" > "$OUT/$cid.log" 2>&1
  echo "$cid $(grep -E '^wikitext2_ppl' "$OUT/$cid.log")"
  [ "$FMT" = "bf16" ] && break
done
