#!/usr/bin/env bash
# Run a drive.py claim list on one GPU after a predecessor PID exits (sequential queues).
# usage: bash impl/chain.sh <wait_pid> <gpu> <run_dir> <claim>...
set -u
WAIT=$1; GPU=$2; RD=$3; shift 3
while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
cd "$RD/../.."
echo "[chain] $(date '+%F %T') GPU $GPU status before launch:"; rocm-smi --showuse --showmeminfo vram | grep -E "GPU\[$GPU\]"
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HIP_VISIBLE_DEVICES=$GPU \
  exec .venv/bin/python "$RD/impl/drive.py" "$RD" "$@"
