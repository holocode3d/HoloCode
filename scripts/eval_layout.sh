#!/usr/bin/env bash
# Evaluate a prediction file (swift infer output) with the 3D layout metrics used in the paper:
# RATE, AOE, RSE, mIoU, Acc@0.25 and Acc@0.50.
#
# Usage:
#   bash scripts/eval_layout.sh outputs/arranger_grpo/checkpoint-final/infer_sage_result.jsonl
#   bash scripts/eval_layout.sh <result.jsonl> --scene-rank-metric iou --worst-scene-topk 50
#
# Main env vars:
#   ROT_MODE   rotation parameterization of the predictions (default: axis_angle)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/eval_layout.sh <result.jsonl> [extra eval_metrics.py args]" >&2
  exit 1
fi
if [ ! -f "$1" ]; then
  echo "[Error] File not found: $1" >&2
  exit 1
fi
# Resolve the input before changing into the repo root so relative paths keep working.
RESULT_JSONL="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; shift
cd "${REPO_ROOT}"

: "${ROT_MODE:=axis_angle}"
: "${PYTHON:=python}"

"${PYTHON}" codes/eval_metrics.py \
  -i "${RESULT_JSONL}" \
  -m ate,aoe,ase,rate,rse,iou,acc25,acc50,aoe_hist \
  --rot-mode "${ROT_MODE}" \
  "$@"
