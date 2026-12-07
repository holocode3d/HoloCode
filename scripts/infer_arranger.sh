#!/usr/bin/env bash
# Run Arranger inference with vLLM on the test sets and evaluate the predicted layouts.
#
# Usage:
#   bash scripts/infer_arranger.sh
#   MODEL_DIR=outputs/arranger_grpo/checkpoint-final DATASETS="sage 3dfront" bash scripts/infer_arranger.sh
#
# Main env vars:
#   MODEL_DIR    trained checkpoint (default: ${OUTPUT_ROOT}/arranger_grpo/checkpoint-final)
#   DATA_DIR     directory with test_<dataset>.jsonl and images (default: ${REPO_ROOT}/datasets)
#   DATASETS     space-separated dataset names to run (default: "sage 3dfront")
#   RESULT_DIR   where infer_<dataset>_result.jsonl is written
#                (default: ${MODEL_DIR} for a local checkpoint, else ${OUTPUT_ROOT}/infer)
#   SKIP_INFER   set to 1 to only run evaluation on existing results
#   TEMPERATURE, TOP_P, TOP_K, SEED
#                optional sampling overrides. Unset (default), vLLM samples with
#                temperature 1.0 (the checkpoints' generation_config.json sets no
#                sampling parameters) and the engine seed is ms-swift's default 42.
#                This is how the reported numbers were produced; single runs vary
#                by a few tenths of a point even with a fixed SEED. TEMPERATURE=0
#                (greedy) narrows this, but batched bf16 kernels in vLLM can still
#                change a few digits between runs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source scripts/_env.sh

: "${OUTPUT_ROOT:=${REPO_ROOT}/outputs}"
: "${MODEL_DIR:=${OUTPUT_ROOT}/arranger_grpo/checkpoint-final}"
: "${MODEL_TYPE:=qwen3_5}"
: "${DATA_DIR:=${REPO_ROOT}/datasets}"
: "${DATASETS:=sage 3dfront}"
if [ -d "${MODEL_DIR}" ]; then
  : "${RESULT_DIR:=${MODEL_DIR}}"
else
  : "${RESULT_DIR:=${OUTPUT_ROOT}/infer}"   # MODEL_DIR is a model id, not a local directory
fi
: "${ROT_MODE:=axis_angle}"          # quat | euler | rot6d | axis_angle
: "${SKIP_INFER:=0}"
: "${PYTHON:=python}"

: "${IMAGE_MAX_TOKEN_NUM:=2048}"
: "${VLLM_MAX_MODEL_LEN:=4096}"
: "${MAX_NEW_TOKENS:=2048}"
: "${REPETITION_PENALTY:=1.05}"
: "${VLLM_GPU_MEMORY_UTILIZATION:=0.9}"
: "${MAX_BATCH_SIZE:=8}"
: "${TEMPERATURE:=}"
: "${TOP_P:=}"
: "${TOP_K:=}"
: "${SEED:=}"
SAMPLING_ARGS=()
[ -n "${TEMPERATURE}" ] && SAMPLING_ARGS+=(--temperature "${TEMPERATURE}")
[ -n "${TOP_P}" ] && SAMPLING_ARGS+=(--top_p "${TOP_P}")
[ -n "${TOP_K}" ] && SAMPLING_ARGS+=(--top_k "${TOP_K}")
[ -n "${SEED}" ] && SAMPLING_ARGS+=(--seed "${SEED}")
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

export ROOT_IMAGE_DIR="${DATA_DIR}"
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export TORCH_COMPILE_DISABLE=1
export VLLM_TORCH_COMPILE_LEVEL=0
export ROT_MODE

mkdir -p "${RESULT_DIR}"

# Keep results in the original directory while Swift loads a portable view.
if [ "${SKIP_INFER}" != "1" ] && [ -f "${MODEL_DIR}/args.json" ]; then
  SANITIZED_CKPT_DIR=$(mktemp -d)
  trap 'rm -rf -- "${SANITIZED_CKPT_DIR}"' EXIT
  "${PYTHON}" scripts/sanitize_ckpt.py "${MODEL_DIR}" "${SANITIZED_CKPT_DIR}"
  MODEL_DIR="${SANITIZED_CKPT_DIR}"
fi

run_infer() {
  local dataset_path="$1"
  local result_path="$2"

  IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM}" \
  SWIFT_PATCH_CONV3D=1 \
  "${PYTHON}" -m swift.cli.infer \
    --model "${MODEL_DIR}" \
    --model_type "${MODEL_TYPE}" \
    --infer_backend vllm \
    --load_data_args false \
    --repetition_penalty "${REPETITION_PENALTY}" \
    ${SAMPLING_ARGS[@]+"${SAMPLING_ARGS[@]}"} \
    --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --response_prefix "" \
    --val_dataset "${dataset_path}" \
    --result_path "${result_path}" \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
    --max_batch_size "${MAX_BATCH_SIZE}"

  if [ ! -f "${result_path}" ]; then
    echo "[Error] Inference did not produce ${result_path}." >&2
    exit 1
  fi
}

for dataset in ${DATASETS}; do
  result_path="${RESULT_DIR}/infer_${dataset}_result.jsonl"
  if [ "${SKIP_INFER}" != "1" ]; then
    echo "[Info] Inference on ${dataset} -> ${result_path}"
    run_infer "${DATA_DIR}/test_${dataset}.jsonl" "${result_path}"
  fi
  echo "[Info] Evaluating ${result_path}"
  "${PYTHON}" codes/eval_metrics.py \
    -i "${result_path}" \
    -m ate,aoe,ase,rate,rse,iou,acc25,acc50,aoe_hist \
    --rot-mode "${ROT_MODE}"
done
