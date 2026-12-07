#!/usr/bin/env bash
set -euo pipefail

# Arranger SFT: full fine-tuning of the VLM (ms-swift) to map a scene image to
# Blender-Python layout code.
#
# Usage:
#   # single node (uses all visible GPUs)
#   bash scripts/train_arranger_sft.sh
#
#   # multi-node (run once per node, NODE_RANK = 0..NNODES-1)
#   NNODES=4 NODE_RANK=0 MASTER_ADDR=<ip> bash scripts/train_arranger_sft.sh
#
# Main environment variables (defaults in brackets):
#   MODEL           base model id or local path        [Qwen/Qwen3.5-9B-Base]
#   MODEL_TYPE      ms-swift model type                [qwen3_5]
#   DATA_DIR        dir with train_/test_*.jsonl + images [${REPO_ROOT}/datasets]
#   DATASET         dataset suffix (train_${DATASET}.jsonl) [sage_3dfront]
#   OUTPUT_DIR      training output dir                [${OUTPUT_ROOT}/arranger_sft]
#   EPOCH, LR, MAX_LENGTH, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE, EVAL_STEPS, SAVE_STEPS
#   GLOBAL_BATCH_SIZE  sequences per optimizer step  [512, as in the paper]
#   GRAD_ACCUM      derived from GLOBAL_BATCH_SIZE / (TRAIN_BATCH_SIZE * world size)
#                   unless set explicitly (4 on 4x8 GPUs, 8 on 2x8, 16 on 1x8)
#   NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT, NPROC_PER_NODE
#   SAVE_ON_EACH_NODE  true if OUTPUT_DIR is not on storage shared by all nodes
#   PYTHON          python interpreter                 [python]
#   REPORT_TO       swift --report_to                  [wandb]

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source scripts/_env.sh

# ----------------------------------------------------------------------------
# Model / data / output
# ----------------------------------------------------------------------------
: "${MODEL:=Qwen/Qwen3.5-9B-Base}"
: "${MODEL_TYPE:=qwen3_5}"
: "${DATA_DIR:=${REPO_ROOT}/datasets}"
: "${DATASET:=sage_3dfront}"
: "${OUTPUT_ROOT:=${REPO_ROOT}/outputs}"
: "${OUTPUT_DIR:=${OUTPUT_ROOT}/arranger_sft}"
: "${RUN_NAME:=arranger_sft}"
: "${PYTHON:=python}"

TRAIN_DATASET="${DATA_DIR}/train_${DATASET}.jsonl"
VAL_DATASET="${DATA_DIR}/test_${DATASET}.jsonl"

# ----------------------------------------------------------------------------
# Training hyperparameters
# ----------------------------------------------------------------------------
: "${EPOCH:=10}"
: "${LR:=1e-5}"
: "${MAX_LENGTH:=2048}"
: "${TRAIN_BATCH_SIZE:=4}"
: "${EVAL_BATCH_SIZE:=4}"
: "${GLOBAL_BATCH_SIZE:=512}"
: "${EVAL_STEPS:=500}"
: "${SAVE_STEPS:=2000}"
: "${ATTN_IMPL:=flash_attn}"
: "${DATASET_NUM_PROC:=16}"
: "${DATALOADER_NUM_WORKERS:=4}"
: "${SAVE_ON_EACH_NODE:=false}"

# ----------------------------------------------------------------------------
# Distributed
# ----------------------------------------------------------------------------
: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${MASTER_PORT:=29500}"
if [ -z "${NPROC_PER_NODE:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NPROC_PER_NODE=$(echo "${CUDA_VISIBLE_DEVICES}" | awk -F',' '{print NF}')
  else
    NPROC_PER_NODE=$(nvidia-smi -L | wc -l)
  fi
fi

TOTAL_GPUS=$((NNODES * NPROC_PER_NODE))
# The released checkpoint used 4 nodes x 8 GPUs, TRAIN_BATCH_SIZE=4 and
# GRAD_ACCUM=4 (global batch 512). Derive GRAD_ACCUM so other GPU counts keep
# the same global batch, step count and LR schedule.
if [ -z "${GRAD_ACCUM:-}" ]; then
  per_step=$((TRAIN_BATCH_SIZE * TOTAL_GPUS))
  if [ $((GLOBAL_BATCH_SIZE % per_step)) -ne 0 ]; then
    echo "[Error] GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} is not divisible by TRAIN_BATCH_SIZE (${TRAIN_BATCH_SIZE}) x world size (${TOTAL_GPUS})." >&2
    echo "        Set TRAIN_BATCH_SIZE / GRAD_ACCUM explicitly." >&2
    exit 1
  fi
  GRAD_ACCUM=$((GLOBAL_BATCH_SIZE / per_step))
elif [ $((TRAIN_BATCH_SIZE * TOTAL_GPUS * GRAD_ACCUM)) -ne "${GLOBAL_BATCH_SIZE}" ]; then
  echo "[Warn] Global batch is $((TRAIN_BATCH_SIZE * TOTAL_GPUS * GRAD_ACCUM)), not ${GLOBAL_BATCH_SIZE}; results will differ from the released checkpoint."
fi

# Nodes that rename the last checkpoint at the end. Fail now, not after training,
# if a previous checkpoint-final is in the way.
RENAME_ON_THIS_NODE=false
if [ "${NODE_RANK}" = "0" ] || [ "${SAVE_ON_EACH_NODE}" = "true" ]; then
  RENAME_ON_THIS_NODE=true
fi
if [ "${RENAME_ON_THIS_NODE}" = "true" ] && [ -e "${OUTPUT_DIR}/checkpoint-final" ]; then
  echo "[Error] ${OUTPUT_DIR}/checkpoint-final already exists; move it away or set OUTPUT_DIR." >&2
  exit 1
fi

# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
export DEEPSPEED_TRITON_MATMUL_AUTOTUNE=0
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${USER:-root}}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-OFF}"
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-WARNING}"
export PYTORCH_ALLOC_CONF='expandable_segments:True'
# Image paths inside the jsonl files are resolved relative to this directory.
export ROOT_IMAGE_DIR="${DATA_DIR}"

: "${REPORT_TO:=wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-holocode_sft}"
# For air-gapped clusters you may want: export HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1

for f in "${TRAIN_DATASET}" "${VAL_DATASET}"; do
  if [ ! -f "${f}" ]; then
    echo "[Error] Dataset not found: ${f}" >&2
    exit 1
  fi
done

echo "[Info] nodes=${NNODES} rank=${NODE_RANK} gpus/node=${NPROC_PER_NODE} master=${MASTER_ADDR}:${MASTER_PORT}"
echo "[Info] model=${MODEL} output=${OUTPUT_DIR}"
echo "[Info] global_batch=$((TRAIN_BATCH_SIZE * TOTAL_GPUS * GRAD_ACCUM)) (per_device=${TRAIN_BATCH_SIZE} x world=${TOTAL_GPUS} x grad_accum=${GRAD_ACCUM})"

# ----------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------
"${PYTHON}" -m torch.distributed.run \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m swift.cli.sft \
  --model "${MODEL}" \
  --dataset "${TRAIN_DATASET}" \
  --val_dataset "${VAL_DATASET}" \
  --load_from_cache_file true \
  --train_type full \
  --model_type "${MODEL_TYPE}" \
  --torch_dtype bfloat16 \
  --response_prefix "" \
  --num_train_epochs "${EPOCH}" \
  --per_device_train_batch_size "${TRAIN_BATCH_SIZE}" \
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE}" \
  --attn_impl "${ATTN_IMPL}" \
  --padding_free false \
  --learning_rate "${LR}" \
  --freeze_vit true \
  --freeze_aligner true \
  --group_by_length true \
  --gradient_checkpointing true \
  --vit_gradient_checkpointing false \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --eval_strategy steps \
  --eval_steps "${EVAL_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 1 \
  --save_only_model true \
  --save_on_each_node "${SAVE_ON_EACH_NODE}" \
  --logging_steps 5 \
  --max_length "${MAX_LENGTH}" \
  --output_dir "${OUTPUT_DIR}" \
  --warmup_ratio 0.05 \
  --deepspeed zero2 \
  --dataset_num_proc "${DATASET_NUM_PROC}" \
  --neftune_noise_alpha 5 \
  --add_version false \
  --report_to "${REPORT_TO}" \
  --run_name "${RUN_NAME}" \
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"

# ----------------------------------------------------------------------------
# Rename the last checkpoint to checkpoint-final (rank-0 node, or every node
# with SAVE_ON_EACH_NODE=true)
# ----------------------------------------------------------------------------
if [ "${RENAME_ON_THIS_NODE}" != "true" ]; then
  exit 0
fi

LAST_CKPT=$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-[0-9]*' 2>/dev/null | sort -V | tail -n1 || true)
if [ -n "${LAST_CKPT}" ]; then
  if [ -e "${OUTPUT_DIR}/checkpoint-final" ]; then
    echo "[Error] ${OUTPUT_DIR}/checkpoint-final already exists; move it away or set OUTPUT_DIR." >&2
    exit 1
  fi
  mv "${LAST_CKPT}" "${OUTPUT_DIR}/checkpoint-final"
  basename "${LAST_CKPT}" > "${OUTPUT_DIR}/checkpoint-final/rename_from.txt"
  echo "[Info] Renamed ${LAST_CKPT} -> ${OUTPUT_DIR}/checkpoint-final"
else
  echo "[Error] No checkpoint-[0-9]* directory found under ${OUTPUT_DIR}" >&2
  exit 1
fi
