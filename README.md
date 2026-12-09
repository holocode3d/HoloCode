# HoloCode

Official code for **HoloCode: A Code-Centric Multi-Agent Framework for Image-to-3D Scene Generation** (**NeurIPS 2026**).

[Project Page](https://holocode3d.github.io/) · [Paper](https://arxiv.org/abs/2612.11499) · [Checkpoints & Data (Hugging Face)](https://huggingface.co/collections/HoloCode/holocode)

## Overview

Given a single image and 2D bounding boxes of objects in the scene, HoloCode predicts **executable Blender Python code** that places every object in 3D space using a simple `create(name=..., loc=..., rot=..., scale=...)` call.

The full HoloCode framework has three agents that read and edit this shared scene code:

- **Arranger** (VLM): predicts the initial 3D layout code from the input image and 2D object boxes.
- **Modeler**: attaches a 3D mesh to each object (via asset retrieval or image-to-3D generation).
- **Refiner** (VLM): renders the 3D scene, compares it with the input image, and refines the layout code.

**What is included in this repository:**
We release the **Arranger** (built on `Qwen3.5-9B-Base`, trained with SFT + GRPO) for 3D layout estimation, including its training scripts, vLLM inference, and 3D layout evaluation metrics (RATE, AOE, RSE, mIoU, Acc@0.25, Acc@0.50). The Modeler, Refiner, and full scene-generation evaluation are not included here.

---

## 1. Installation

```bash
git clone https://github.com/holocode3d/HoloCode.git
cd HoloCode

bash scripts/install.sh
conda activate holo
```

**Requirements:** Linux with an NVIDIA GPU, CUDA 12.9 (`nvcc` on `PATH`), conda, a C++ compiler, and Git.
Always use `scripts/install.sh` instead of `pip install -r requirements.txt`—it handles package versions and compiles `causal-conv1d`, `flash-attn`, and `PyTorch3D` from source (takes ~20 minutes on a multi-core machine).

<details>
<summary>Installation tips (faster builds, pip warnings, driver paths)</summary>

- **Faster compilation on H100/H200:** set `TORCH_CUDA_ARCH_LIST=9.0 FLASH_ATTN_CUDA_ARCHS=90 MAX_JOBS=<cores> bash scripts/install.sh`.
- **Miniconda `>= 25`:** accept conda's `defaults` Terms of Service first, or pass `CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes`.
- **Expected pip warnings:** `scripts/install.sh` intentionally pins `vllm==0.17.1`, `ms-swift==4.0.0`, `transformers==5.2.0`, and `flash-linear-attention==0.6.0` (with a small Qwen3.5 RoPE patch). Pip may print dependency conflict warnings at the end—these are expected and safe to ignore for training and offline vLLM inference.
- **CUDA driver discovery:** training and inference scripts source `scripts/_env.sh`, which automatically sets `TRITON_LIBCUDA_PATH` if the system `ldconfig` cache points to a missing `libcuda.so.1`.

</details>

---

## 2. Data & Checkpoints

All datasets and pretrained checkpoints are hosted on Hugging Face in the [HoloCode Collection](https://huggingface.co/collections/HoloCode/holocode).

### Download the datasets

The datasets are already merged and ready to use (no preprocessing needed). Download and extract them into `datasets/`:

```bash
hf download HoloCode/HoloCode --type dataset --local-dir datasets
cd datasets
sha256sum -c SHA256SUMS.txt
tar -xf sage.tar
tar -xf 3dfront.tar
cd ..
```

This gives you:

```text
datasets/
├── train_sage_3dfront.jsonl          # SFT training set (234,645 samples)
├── test_sage_3dfront.jsonl           # SFT validation set (5,323 samples)
├── train_grpo_sage_3dfront_2k.jsonl  # GRPO training set (1,993 samples: 1k SAGE + 1k 3D-FRONT)
├── test_sage.jsonl                   # SAGE test set (4,327 samples)
├── test_3dfront.jsonl                # 3D-FRONT test set (996 samples)
├── sage/                             # SAGE images
└── 3dfront/                          # 3D-FRONT images
```

<details>
<summary>Example JSONL sample format</summary>

Each `*.jsonl` file follows the [ms-swift](https://github.com/modelscope/ms-swift) chat format, with image paths relative to `DATA_DIR` (`datasets/` by default):

```json
{
  "messages": [
    {"role": "system", "content": "You are an expert in 3D scene reconstruction using the Blender Python API. ..."},
    {"role": "user", "content": "Analyze the input image <image> and generate the corresponding Blender Python layout code. ...\nObject 0 bbox: [x, y, w, h]\n..."},
    {"role": "assistant", "content": "create(name=..., loc=..., rot=..., scale=...)\n..."}
  ],
  "images": ["sage/<scene_id>/<scene_id>.jpg"]
}
```

</details>

### Download pretrained checkpoints

| Checkpoint | Description | Base Model | Hugging Face |
| --- | --- | --- | --- |
| **Arranger GRPO** | Final model (Stage 1 SFT + Stage 2 GRPO) | `Qwen/Qwen3.5-9B-Base` | [HoloCode/HoloCode-Arranger-GRPO](https://huggingface.co/HoloCode/HoloCode-Arranger-GRPO) |
| **Arranger SFT** | Stage 1 SFT checkpoint (for running GRPO directly) | `Qwen/Qwen3.5-9B-Base` | [HoloCode/HoloCode-Arranger-SFT](https://huggingface.co/HoloCode/HoloCode-Arranger-SFT) |

Download into the default folders expected by the scripts:

```bash
# Final Arranger model (for inference & evaluation)
hf download HoloCode/HoloCode-Arranger-GRPO --local-dir outputs/arranger_grpo/checkpoint-final

# Stage-1 SFT model (optional, if you want to start from GRPO directly)
hf download HoloCode/HoloCode-Arranger-SFT --local-dir outputs/arranger_sft/checkpoint-final
```

> **Tip:** You can also skip manual downloads and pass a Hugging Face repo ID directly with `USE_HF=1`, e.g.
> `USE_HF=1 MODEL_DIR=HoloCode/HoloCode-Arranger-GRPO bash scripts/infer_arranger.sh`.

---

## 3. Inference & Evaluation

Run vLLM inference and compute 3D layout metrics on both SAGE and 3D-FRONT:

```bash
bash scripts/infer_arranger.sh
```

To re-evaluate an existing prediction file without re-running inference:

```bash
bash scripts/eval_layout.sh outputs/arranger_grpo/checkpoint-final/infer_sage_result.jsonl
```

**Good to know:**
- By default, inference samples at `temperature=1.0` (matching the numbers reported in the paper), so repeated runs can vary slightly (roughly ±0.5 on mIoU / Acc@0.50). Pass `TEMPERATURE=0` if you prefer greedy decoding.
- Useful environment overrides: `MODEL_DIR=...`, `DATA_DIR=...`, `DATASETS="sage 3dfront"`, `CUDA_VISIBLE_DEVICES=0`.
- Rotations use 3D axis-angle representation (`ROT_MODE=axis_angle`), and predicted objects are matched to ground truth by their `name` in `create(...)`. See [eval/metrics.py](eval/metrics.py) (entry point: [codes/eval_metrics.py](codes/eval_metrics.py)) for metric definitions.

---

## 4. Training

Training runs in two stages: **Stage 1 (SFT)** followed by **Stage 2 (GRPO)** with 3D geometric rewards (3D IoU, Acc@0.25, Acc@0.50, and code executability/format).

```bash
# Stage 1: SFT (saves to outputs/arranger_sft/checkpoint-final)
bash scripts/train_arranger_sft.sh

# Stage 2: GRPO (loads outputs/arranger_sft/checkpoint-final, saves to outputs/arranger_grpo/checkpoint-final)
bash scripts/train_arranger_grpo.sh
```

To disable Weights & Biases logging, prefix with `REPORT_TO=none`. To override any hyperparameter, check the environment variables documented at the top of each script.

### Running on different GPU counts

The paper's checkpoints were trained on **4 nodes × 8 GPUs**. Both scripts automatically adjust gradient accumulation (`GRAD_ACCUM`) based on your total GPU count so you get the exact same effective batch size as the paper:

| Stage | Effective Batch Size per Step | 4×8 GPUs | 2×8 GPUs | 1×8 GPUs |
| --- | --- | --- | --- | --- |
| **SFT** | 512 sequences (`TRAIN_BATCH_SIZE=4`) | `GRAD_ACCUM=4` | `8` | `16` |
| **GRPO** | 32 completions = 1 prompt × 32 rollouts (`BATCH_SIZE=1`) | `GRAD_ACCUM=1` | `2` | `4` |

For multi-node training, run the script on every node with standard `torchrun` variables:

```bash
NNODES=4 NODE_RANK=0 MASTER_ADDR=<rank0-ip> MASTER_PORT=29500 bash scripts/train_arranger_sft.sh
```

<details>
<summary>Advanced training notes (non-shared storage, moving checkpoints)</summary>

- **Non-shared storage across nodes:** multi-node runs assume `OUTPUT_DIR` is on a shared filesystem. If each node only has local disk, set `SAVE_ON_EACH_NODE=true` so every node saves its own `checkpoint-final`.
- **Moving checkpoints across machines:** our GRPO and inference scripts automatically sanitize any machine-specific plugin paths stored in `args.json` without modifying your original checkpoint. If you use a checkpoint with another `ms-swift` command on a different machine, you can create a portable symlinked copy with:
  ```bash
  python scripts/sanitize_ckpt.py /path/to/checkpoint /path/to/checkpoint-portable
  ```

</details>

---

## Repository Structure

| Path | Description |
| --- | --- |
| `scripts/` | Entry-point scripts for installation, SFT/GRPO training, inference, and evaluation |
| `codes/` | `create()` layout interface (`gen_func.py`) and thin entry points (`eval_metrics.py`, `grpo_reward_plugin.py`) |
| `eval/` | Modular 3D layout evaluation package (`parser.py`, `geometry.py`, `metrics.py`, `reporting.py`, `runner.py`, `rotation_utils.py`) |
| `rewards/` | Modular GRPO 3D layout reward package (`geometry.py`, `scoring.py`, `orms.py`) |

## Acknowledgements

This project builds on [ms-swift](https://github.com/modelscope/ms-swift), [Qwen](https://github.com/QwenLM), SAGE, and [3D-FRONT](https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset).

## Citation

```bibtex
@article{chen2026holocode,
  title   = {HoloCode: A Code-Centric Multi-Agent Framework for Image-to-3D Scene Generation},
  author  = {Hanlin Chen and Chung-Ching Lin and Yuyang Zhao and Dongyue Lu and Zhengyuan Yang and Xiaofei Wang and Kevin Lin and Zhendong Wang and Yu Yang and Lijuan Wang},
  journal = {arXiv preprint arXiv:2612.11499},
  year    = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE). Datasets and model weights are subject to their respective licenses.
