#!/usr/bin/env bash
# Arranger GRPO: reinforce the SFT Arranger with 3D layout rewards (ms-swift rlhf, co-located vLLM).
#
# Usage:
#   # single node (uses all visible GPUs)
#   bash scripts/train_arranger_grpo.sh
#
#   # multi-node: run on every node with its own NODE_RANK
#   NNODES=4 NODE_RANK=0 MASTER_ADDR=<ip> bash scripts/train_arranger_grpo.sh
#
# Main environment variables (defaults in parentheses):
#   MODEL_PATH       initial checkpoint (${OUTPUT_ROOT}/arranger_sft/checkpoint-final)
#   DATA_DIR         dataset + image root (${REPO_ROOT}/datasets)
#   TRAIN_DATASET    GRPO jsonl (${DATA_DIR}/train_grpo_sage_3dfront_2k.jsonl)
#   OUTPUT_ROOT      outputs root (${REPO_ROOT}/outputs)
#   OUTPUT_DIR       run output (${OUTPUT_ROOT}/arranger_grpo)
#   RW_FUNCS         space-separated reward names ("acc25_3d acc50_3d iou_3d format_3d")
#   RW_WEIGHTS       space-separated reward weights ("1.0 1.0 1.0 0.1")
#   NUM_GENERATIONS (32), GENERATION_BATCH_SIZE (COMPLETIONS_PER_STEP), MAX_COMPLETION_LENGTH (2048),
#   BETA (0.04), LR (1e-6), EPOCH (1), BATCH_SIZE (1)
#   COMPLETIONS_PER_STEP  completions per optimizer step (NUM_GENERATIONS, i.e.
#                    one prompt x 32 generations per step as in the paper)
#   GRAD_ACCUM       derived from COMPLETIONS_PER_STEP / (BATCH_SIZE * world size)
#                    unless set explicitly (1 on 4x8 GPUs, 2 on 2x8, 4 on 1x8)
#   NNODES (1), NODE_RANK (0), MASTER_ADDR (127.0.0.1), MASTER_PORT (29500),
#   NPROC_PER_NODE (number of visible GPUs)
#   SAVE_ON_EACH_NODE (false; set true if OUTPUT_DIR is not shared by all nodes)
#   PYTHON (python), REPORT_TO (wandb)
#
# Offline clusters: export HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1 before running.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source scripts/_env.sh

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
: "${PYTHON:=python}"
: "${DATA_DIR:=${REPO_ROOT}/datasets}"
: "${OUTPUT_ROOT:=${REPO_ROOT}/outputs}"
: "${MODEL_PATH:=${OUTPUT_ROOT}/arranger_sft/checkpoint-final}"
: "${OUTPUT_DIR:=${OUTPUT_ROOT}/arranger_grpo}"
: "${TRAIN_DATASET:=${DATA_DIR}/train_grpo_sage_3dfront_2k.jsonl}"
# 2k total: 1k SAGE + 1k 3D-FRONT scenes (1993 rows after 7 missing 3D-FRONT scenes).
# Evaluation is disabled (--eval_strategy no). VAL_DATASET is passed only so ms-swift
# does not split a validation subset off the training data.
: "${VAL_DATASET:=${TRAIN_DATASET}}"
: "${PLUGIN_PATH:=codes/grpo_reward_plugin.py}"
: "${RUN_NAME:=$(basename "${OUTPUT_DIR}")}"

SYSTEM_PROMPT="You are a 3D scene generation expert. Please output Python code that uses a create() function to lay out objects."

# Rotation parameterization read by the reward plugin.
: "${ROT_MODE:=axis_angle}"

# -----------------------------------------------------------------------------
# Rewards (see codes/grpo_reward_plugin.py for available functions:
# acc25_3d acc50_3d iou_3d format_3d rse_3d raoe_3d)
# -----------------------------------------------------------------------------
read -r -a RW_FUNCS <<< "${RW_FUNCS:-acc25_3d acc50_3d iou_3d format_3d}"
read -r -a RW_WEIGHTS <<< "${RW_WEIGHTS:-1.0 1.0 1.0 0.1}"

# -----------------------------------------------------------------------------
# Training hyperparameters
# -----------------------------------------------------------------------------
: "${TRAIN_TYPE:=full}"
: "${ATTN_IMPL:=flash_attn}"
: "${NUM_GENERATIONS:=32}"                  # completions per prompt (G)
: "${AUTO_ADJUST_GENERATION_BATCH_SIZE:=true}"
: "${MAX_COMPLETION_LENGTH:=2048}"
: "${BETA:=0.04}"
: "${LR:=1e-6}"
: "${BATCH_SIZE:=1}"
: "${COMPLETIONS_PER_STEP:=${NUM_GENERATIONS}}"
# One rollout batch per optimizer step; must be divisible by the global batch size and NUM_GENERATIONS.
: "${GENERATION_BATCH_SIZE:=${COMPLETIONS_PER_STEP}}"
: "${EPOCH:=1}"
: "${LOGGING_STEPS:=5}"
: "${SAVE_STEPS:=100}"
: "${SAVE_TOTAL_LIMIT:=1}"
: "${IMAGE_MAX_TOKEN_NUM:=2048}"

# Co-located vLLM rollout engine.
: "${VLLM_MODE:=colocate}"
: "${VLLM_GPU_MEMORY_UTILIZATION:=0.4}"
: "${VLLM_MAX_MODEL_LEN:=2048}"

: "${REPORT_TO:=wandb}"
: "${WANDB_PROJECT:=holocode_grpo}"
export WANDB_PROJECT

# -----------------------------------------------------------------------------
# Distributed
# -----------------------------------------------------------------------------
if [ -z "${NPROC_PER_NODE:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    NPROC_PER_NODE=$(echo "${CUDA_VISIBLE_DEVICES}" | awk -F',' '{print NF}')
  else
    NPROC_PER_NODE=$(nvidia-smi -L | wc -l)
  fi
fi
: "${NNODES:=1}"
: "${NODE_RANK:=0}"
: "${MASTER_ADDR:=127.0.0.1}"
: "${MASTER_PORT:=29500}"
# Static rendezvous keeps torch's global rank 0 on NODE_RANK=0, which saves the
# checkpoints and renames checkpoint-final (c10d orders nodes by host name).
: "${RDZV_BACKEND:=static}"
: "${RDZV_ID:=holocode_arranger_grpo}"     # used by dynamic backends; identical on all nodes
: "${SAVE_ON_EACH_NODE:=false}"

# -----------------------------------------------------------------------------
# Runtime environment
# -----------------------------------------------------------------------------
export ROOT_IMAGE_DIR="${DATA_DIR}"        # image paths in the jsonl are relative to this
export ROT_MODE
export DEEPSPEED_TRITON_MATMUL_AUTOTUNE=0
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${USER:-root}}"
mkdir -p "${TRITON_CACHE_DIR}"
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_SUPPRESS_ERRORS=1
export VLLM_TORCH_COMPILE_LEVEL=0
export VLLM_TARGET_DEVICE="cuda"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-OFF}"
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-WARNING}"

# Set DISABLE_MODEL_LOADING_PROGRESS=true to silence progress bars (e.g. for batch-job logs).
: "${DISABLE_MODEL_LOADING_PROGRESS:=false}"
if [ "${DISABLE_MODEL_LOADING_PROGRESS}" = "true" ]; then
  export TQDM_DISABLE=1
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  export VLLM_USE_TQDM=0
fi

# -----------------------------------------------------------------------------
# Checks
# -----------------------------------------------------------------------------
if [ ! -f "${PLUGIN_PATH}" ]; then
  echo "[Error] Reward plugin not found: ${PLUGIN_PATH}" >&2
  exit 1
fi
if [ ! -f "${TRAIN_DATASET}" ]; then
  echo "[Error] Training dataset not found: ${TRAIN_DATASET}" >&2
  exit 1
fi
# A local initial checkpoint must exist (otherwise swift tries the hub). Only a
# bare "org/name" is treated as a hub id.
case "${MODEL_PATH}" in
  /*|./*|../*|*/*/*)
    if [ ! -d "${MODEL_PATH}" ]; then
      echo "[Error] Initial checkpoint not found: ${MODEL_PATH} (run scripts/train_arranger_sft.sh first or set MODEL_PATH)." >&2
      exit 1
    fi
    ;;
esac
if [ "${#RW_FUNCS[@]}" -ne "${#RW_WEIGHTS[@]}" ]; then
  echo "[Error] RW_FUNCS (${#RW_FUNCS[@]}) and RW_WEIGHTS (${#RW_WEIGHTS[@]}) must have the same length." >&2
  exit 1
fi

gcd() {
  local a=$1 b=$2 t
  while [ "$b" -ne 0 ]; do
    t=$((a % b)); a=$b; b=$t
  done
  echo "$a"
}

lcm() {
  local a=$1 b=$2
  echo $((a / $(gcd "$a" "$b") * b))
}

# The released checkpoint used 4 nodes x 8 GPUs with BATCH_SIZE=1 and
# GRAD_ACCUM=1: 32 completions (one prompt x 32 generations) per optimizer step,
# 1993 steps. Derive GRAD_ACCUM so other GPU counts keep that step size.
resolve_grad_accum() {
  local world_size=$((NPROC_PER_NODE * NNODES))
  local per_micro=$((BATCH_SIZE * world_size))
  if [ -z "${GRAD_ACCUM:-}" ]; then
    if [ $((COMPLETIONS_PER_STEP % per_micro)) -ne 0 ]; then
      echo "[Error] COMPLETIONS_PER_STEP=${COMPLETIONS_PER_STEP} is not divisible by BATCH_SIZE (${BATCH_SIZE}) x world size (${world_size})." >&2
      echo "        Set BATCH_SIZE / GRAD_ACCUM explicitly (the step size will then differ from the paper)." >&2
      exit 1
    fi
    GRAD_ACCUM=$((COMPLETIONS_PER_STEP / per_micro))
  elif [ $((per_micro * GRAD_ACCUM)) -ne "${COMPLETIONS_PER_STEP}" ]; then
    echo "[Warn] $((per_micro * GRAD_ACCUM)) completions per optimizer step, not ${COMPLETIONS_PER_STEP}; step count and results will differ from the released checkpoint."
  fi
  # Only used if evaluation is enabled: swift needs the global eval batch to be
  # divisible by NUM_GENERATIONS. Use the smallest such per-device size.
  : "${EVAL_BATCH_SIZE:=$((NUM_GENERATIONS / $(gcd "${NUM_GENERATIONS}" "${world_size}")))}"
}

# swift requires GENERATION_BATCH_SIZE to be a multiple of both the global
# batch size and NUM_GENERATIONS; optionally bump it to the smallest valid value.
resolve_generation_batch_size() {
  local world_size=$((NPROC_PER_NODE * NNODES))
  local global_bs=$((BATCH_SIZE * world_size))
  local min_valid

  if [ "${global_bs}" -le 0 ] || [ "${GENERATION_BATCH_SIZE}" -le 0 ]; then
    echo "[Error] Invalid global batch size (${global_bs}) or GENERATION_BATCH_SIZE (${GENERATION_BATCH_SIZE})." >&2
    exit 1
  fi
  min_valid=$(lcm "${global_bs}" "${NUM_GENERATIONS}")

  if [ $((GENERATION_BATCH_SIZE % global_bs)) -ne 0 ] || [ $((GENERATION_BATCH_SIZE % NUM_GENERATIONS)) -ne 0 ]; then
    if [ "${AUTO_ADJUST_GENERATION_BATCH_SIZE}" = "true" ]; then
      echo "[Warn] GENERATION_BATCH_SIZE=${GENERATION_BATCH_SIZE} is incompatible with global batch size ${global_bs} / NUM_GENERATIONS ${NUM_GENERATIONS}; using ${min_valid}."
      GENERATION_BATCH_SIZE="${min_valid}"
    else
      echo "[Error] GENERATION_BATCH_SIZE=${GENERATION_BATCH_SIZE} must be divisible by global batch size ${global_bs} and NUM_GENERATIONS ${NUM_GENERATIONS} (smallest valid: ${min_valid})." >&2
      exit 1
    fi
  fi
  echo "[Info] world_size=${world_size}, global_batch_size=${global_bs}, grad_accum=${GRAD_ACCUM}, completions_per_step=$((global_bs * GRAD_ACCUM)), num_generations=${NUM_GENERATIONS}, generation_batch_size=${GENERATION_BATCH_SIZE}"
}

# -----------------------------------------------------------------------------
# Train
# -----------------------------------------------------------------------------
run_standard() {
  resolve_grad_accum
  resolve_generation_batch_size

  echo "[Info] Arranger GRPO: model=${SOURCE_MODEL_PATH}"
  echo "[Info]   dataset=${TRAIN_DATASET}"
  echo "[Info]   output=${OUTPUT_DIR}"
  echo "[Info]   rewards=${RW_FUNCS[*]} weights=${RW_WEIGHTS[*]}"
  echo "[Info]   nodes=${NNODES} node_rank=${NODE_RANK} gpus/node=${NPROC_PER_NODE} master=${MASTER_ADDR}:${MASTER_PORT}"

  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,max_split_size_mb:128' \
  IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM}" \
  SWIFT_PATCH_CONV3D=1 \
  "${PYTHON}" -m torch.distributed.run \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --rdzv_id="${RDZV_ID}" \
    --rdzv_backend="${RDZV_BACKEND}" \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    -m swift.cli.rlhf \
    --rlhf_type grpo \
    --model "${MODEL_PATH}" \
    --train_type "${TRAIN_TYPE}" \
    --model_kwargs '{"fix_mistral_regex": true}' \
    --num_train_epochs "${EPOCH}" \
    --dataset "${TRAIN_DATASET}" \
    --val_dataset "${VAL_DATASET}" \
    --external_plugins "${PLUGIN_PATH}" \
    --reward_funcs "${RW_FUNCS[@]}" \
    --reward_weights "${RW_WEIGHTS[@]}" \
    --num_generations "${NUM_GENERATIONS}" \
    --generation_batch_size "${GENERATION_BATCH_SIZE}" \
    --max_completion_length "${MAX_COMPLETION_LENGTH}" \
    --beta "${BETA}" \
    --torch_dtype bfloat16 \
    --response_prefix "" \
    --learning_rate "${LR}" \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --per_device_eval_batch_size "${EVAL_BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --gradient_checkpointing true \
    --freeze_vit true \
    --freeze_aligner true \
    --attn_impl "${ATTN_IMPL}" \
    --logging_steps "${LOGGING_STEPS}" \
    --eval_strategy no \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit "${SAVE_TOTAL_LIMIT}" \
    --save_only_model true \
    --save_on_each_node "${SAVE_ON_EACH_NODE}" \
    --output_dir "${OUTPUT_DIR}" \
    --system "${SYSTEM_PROMPT}" \
    --report_to "${REPORT_TO}" \
    --run_name "${RUN_NAME}" \
    --add_version false \
    --deepspeed zero2_offload \
    --warmup_ratio 0.05 \
    --use_vllm true \
    --vllm_mode "${VLLM_MODE}" \
    --log_completions true \
    --vllm_gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
    --vllm_max_model_len "${VLLM_MAX_MODEL_LEN}" \
    --vllm_enable_prefix_caching true
}

# Rename the last checkpoint-<step> to checkpoint-final (rank-0 node, or every
# node with SAVE_ON_EACH_NODE=true).
finalize_checkpoint() {
  local final_ckpt="${OUTPUT_DIR}/checkpoint-final"
  local last_ckpt
  last_ckpt=$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-[0-9]*' 2>/dev/null | sort -V | tail -n1 || true)

  if [ -n "${last_ckpt}" ]; then
    if [ -e "${final_ckpt}" ]; then
      echo "[Error] ${final_ckpt} already exists, refusing to overwrite it." >&2
      exit 1
    fi
    mv "${last_ckpt}" "${final_ckpt}"
    basename "${last_ckpt}" > "${final_ckpt}/rename_from.txt"
    echo "[Info] Renamed ${last_ckpt} -> ${final_ckpt}"
    # args.json records the temporary sanitized view; point it back at the source.
    if [ -n "${SANITIZED_CKPT_DIR:-}" ] && [ -f "${final_ckpt}/args.json" ]; then
      "${PYTHON}" - "${final_ckpt}/args.json" "${SANITIZED_CKPT_DIR}" "${SOURCE_MODEL_PATH}" <<'PY'
import json, sys
path, tmp_dir, source = sys.argv[1:]
with open(path, encoding="utf-8") as f:
    args = json.load(f)
if args.get("model") == tmp_dir:
    args["model"] = source
    with open(path, "w", encoding="utf-8") as f:
        json.dump(args, f, ensure_ascii=False, indent=2)
PY
    fi
  elif [ -d "${final_ckpt}" ]; then
    echo "[Info] No checkpoint-<step> found; keeping existing ${final_ckpt}."
  else
    echo "[Error] No checkpoint-<step> or checkpoint-final under ${OUTPUT_DIR}." >&2
    exit 1
  fi
}

# Swift re-reads checkpoint args.json; strip stale plugin paths without changing
# the source checkpoint. Each node gets its own temporary view.
RENAME_ON_THIS_NODE=false
if [ "${NODE_RANK}" = "0" ] || [ "${SAVE_ON_EACH_NODE}" = "true" ]; then
  RENAME_ON_THIS_NODE=true
fi
# Fail now, not after training, if a previous checkpoint-final is in the way.
if [ "${RENAME_ON_THIS_NODE}" = "true" ] && [ -e "${OUTPUT_DIR}/checkpoint-final" ]; then
  echo "[Error] ${OUTPUT_DIR}/checkpoint-final already exists; move it away or set OUTPUT_DIR." >&2
  exit 1
fi

SOURCE_MODEL_PATH="${MODEL_PATH}"
if [ -f "${MODEL_PATH}/args.json" ]; then
  SANITIZED_CKPT_DIR=$(mktemp -d)
  trap 'rm -rf -- "${SANITIZED_CKPT_DIR}"' EXIT
  "${PYTHON}" scripts/sanitize_ckpt.py "${MODEL_PATH}" "${SANITIZED_CKPT_DIR}"
  MODEL_PATH="${SANITIZED_CKPT_DIR}"
fi

run_standard
echo "[Info] Arranger GRPO training finished."

if [ "${RENAME_ON_THIS_NODE}" = "true" ]; then
  finalize_checkpoint
fi
