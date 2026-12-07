# HoloCode

Official code for **HoloCode: A Code-Centric Multi-Agent Framework for Image-to-3D Scene Generation**.

[Project page](https://holocode3d.github.io/) · [Paper](https://holocode3d.github.io/static/paper.pdf) · [Checkpoints & Data (Hugging Face)](https://huggingface.co/collections/HoloCode/holocode)

Given a single image and 2D object boxes, HoloCode predicts **executable Blender Python layout code**: one
`create(name=..., loc=..., rot=..., scale=...)` call per object. Three agents share this code as the scene state:

- **Arranger** (VLM) – predicts the initial layout script from the image and ordered boxes.
- **Modeler** – binds each object placeholder to a mesh (asset retrieval, or image-to-3D generation as a fallback).
- **Refiner** (VLM) – renders the scene, compares it with the input image and edits the code.

The Arranger is a Qwen3.5-9B-Base model trained with SFT and then GRPO, using rewards computed
directly from the parsed code (3D IoU, Acc@0.25, Acc@0.50 and a format/executability reward).

**This repository releases the Arranger for 3D layout estimation**: its SFT and GRPO training, inference, and
the layout metrics (RATE, AOE, RSE, mIoU, Acc@0.25, Acc@0.50). The Modeler, the Refiner, the image-to-3D scene
generation metrics and the evaluation of compared methods are not included.

## Repository layout

| Path | Content |
| --- | --- |
| `scripts/` | Entry points: installation, training, inference, evaluation |
| `codes/` | `create` interface (`gen_func.py`), GRPO reward plugin, layout metrics (`eval_metrics.py`) |
| `eval/` | Rotation-representation utilities used by the metrics and rewards |

## Installation

```bash
git clone https://github.com/holocode3d/HoloCode.git
cd HoloCode

# Training / inference / evaluation environment (Python 3.11)
bash scripts/install.sh
conda activate holo   # or your ENV_NAME
```

Prerequisites: conda, an NVIDIA driver, CUDA 12.9 with `nvcc` on `PATH` (tested; other
CUDA 12 versions are unverified), a C++ compiler and Git. causal-conv1d, flash-attn and
PyTorch3D (fetched from GitHub) are compiled from source (about 20 minutes on a large
build host); set `TORCH_CUDA_ARCH_LIST=9.0` and `FLASH_ATTN_CUDA_ARCHS=90` to build only
for H100/H200 (plus `MAX_JOBS=<cores>` to parallelize compilation). On recent Miniconda
releases (`>=25`), accept the `defaults` channel terms first or set
`CONDA_PLUGINS_AUTO_ACCEPT_TOS=yes` for non-interactive runs.

Use `scripts/install.sh` rather than a direct `pip install -r requirements.txt`:
the reproduced Python 3.11 stack pins vLLM 0.17.1 (torch 2.10.0 / Triton 3.6.0),
ms-swift 4.0.0 and transformers 5.2.0. Their dependency metadata conflicts, so the
installer installs vLLM first, adds flash-linear-attention (whose metadata asks for
transformers>=5.6.2) with `--no-deps`, finishes with transformers 5.2.0 (pip then reports the
intentional metadata conflicts with vLLM `<5` and flash-linear-attention `>=5.6.2`),
and idempotently backports the transformers 5.3 RoPE list-to-set fix for Qwen3.5.
The attention packages are pinned too; tilelang 0.1.16 enables
flash-linear-attention 0.6.0 backward kernels on H100/H200 with Triton 3.6.0.
Offline vLLM inference is tested with this stack; vLLM's OpenAI API server is not
(pip also reports a starlette conflict on that path).

Training and inference source `scripts/_env.sh`: when no `libcuda.so.1` listed in
the `ldconfig` cache actually exists (e.g. a stale `/usr/local/cuda/compat/lib`
entry), it sets `TRITON_LIBCUDA_PATH` to the first common driver directory that
has one (`/usr/local/nvidia/lib64` first). An explicit `TRITON_LIBCUDA_PATH` is
always respected.

## Data

The processed datasets are hosted on Hugging Face at [HoloCode/HoloCode](https://huggingface.co/datasets/HoloCode/HoloCode).
Download and extract them into `datasets/` (the default `DATA_DIR` read by all scripts; override with `DATA_DIR=...`):

```bash
hf download HoloCode/HoloCode --type dataset --local-dir datasets
cd datasets
sha256sum -c SHA256SUMS.txt
tar -xf sage.tar
tar -xf 3dfront.tar
cd ..
```

Each `*.jsonl` file is in the [ms-swift](https://github.com/modelscope/ms-swift) chat format with `messages` and
`images`; relative image paths are resolved against `DATA_DIR`.

```
datasets/
├── train_sage_3dfront.jsonl            # Arranger SFT train (234,645 rows)
├── test_sage_3dfront.jsonl             # Arranger SFT val (5,323 rows)
├── train_grpo_sage_3dfront_2k.jsonl    # Arranger GRPO train (1,993 rows)
├── test_sage.jsonl                     # SAGE evaluation (4,327 rows)
├── test_3dfront.jsonl                  # 3D-FRONT evaluation (996 rows)
├── sage/                               # SAGE scene images (from sage.tar)
└── 3dfront/                            # 3D-FRONT scene images (from 3dfront.tar)
```

An Arranger sample looks like:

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

All `*.jsonl` files and image archives are ready to use—no preprocessing or merging is needed.
`train_grpo_sage_3dfront_2k.jsonl` combines 1k SAGE + 1k 3D-FRONT scenes (1,993 rows after
seven missing 3D-FRONT scenes); the original GRPO run used 1,993 steps, with one prompt
per step and 32 generations per prompt.

## Checkpoints

Pretrained Arranger checkpoints are released in the [HoloCode Hugging Face collection](https://huggingface.co/collections/HoloCode/holocode):

| Checkpoint | Stage | Base model | Hugging Face |
| --- | --- | --- | --- |
| Arranger SFT | Stage 1 (SFT) | `Qwen/Qwen3.5-9B-Base` | [HoloCode/HoloCode-Arranger-SFT](https://huggingface.co/HoloCode/HoloCode-Arranger-SFT) |
| Arranger GRPO | Stage 2 (SFT + GRPO, final) | `Qwen/Qwen3.5-9B-Base` | [HoloCode/HoloCode-Arranger-GRPO](https://huggingface.co/HoloCode/HoloCode-Arranger-GRPO) |

Download into the default locations expected by the scripts (optional `sha256sum -c SHA256SUMS.txt` inside each directory verifies integrity):

```bash
# Final Arranger checkpoint for inference / evaluation
hf download HoloCode/HoloCode-Arranger-GRPO --local-dir outputs/arranger_grpo/checkpoint-final

# Stage-1 SFT checkpoint (to run GRPO without repeating SFT)
hf download HoloCode/HoloCode-Arranger-SFT --local-dir outputs/arranger_sft/checkpoint-final
```

You can also point the scripts directly at a Hugging Face repo ID with `USE_HF=1` (e.g.,
`USE_HF=1 MODEL_DIR=HoloCode/HoloCode-Arranger-GRPO bash scripts/infer_arranger.sh` or
`USE_HF=1 MODEL_PATH=HoloCode/HoloCode-Arranger-SFT bash scripts/train_arranger_grpo.sh`).

## Training

Each training stage is a single script. They run on one node by default and on several nodes with the usual
`torchrun` variables. Hyperparameters default to the values used in the paper and can be overridden
through environment variables (see the header of each script).

The released checkpoints were trained on 4 nodes x 8 GPUs. To keep the same optimizer steps on other GPU
counts, both scripts derive `GRAD_ACCUM` from the total number of GPUs unless you set it:

| Stage | Per optimizer step | 4x8 GPUs | 2x8 GPUs | 1x8 GPUs |
| --- | --- | --- | --- | --- |
| SFT | `GLOBAL_BATCH_SIZE=512` sequences (`TRAIN_BATCH_SIZE=4`) | `GRAD_ACCUM=4` | 8 | 16 |
| GRPO | `COMPLETIONS_PER_STEP=32` = 1 prompt x 32 generations (`BATCH_SIZE=1`) | `GRAD_ACCUM=1` | 2 | 4 |

The script stops if the total GPU count does not divide these sizes; then set `TRAIN_BATCH_SIZE`/`BATCH_SIZE`
and `GRAD_ACCUM` yourself (the step size, step count and LR schedule will then differ from the paper).
The log line `[Info] global_batch=...` (SFT) / `completions_per_step=...` (GRPO) shows the value in use.

```bash
# Arranger: SFT, then GRPO initialized from outputs/arranger_sft/checkpoint-final
bash scripts/train_arranger_sft.sh
bash scripts/train_arranger_grpo.sh

# Multi-node example (run on every node with its own NODE_RANK)
NNODES=4 NODE_RANK=0 MASTER_ADDR=<rank0-ip> MASTER_PORT=29500 bash scripts/train_arranger_sft.sh
```

Checkpoints are written to `outputs/<stage>/`; the last checkpoint is renamed to `checkpoint-final`.
Multi-node runs assume `OUTPUT_DIR` is on storage shared by all nodes. Otherwise set `SAVE_ON_EACH_NODE=true`
so every node keeps (and renames) its own copy; GRPO on each node then finds the SFT `checkpoint-final` locally.
Training logs go to Weights & Biases by default (`REPORT_TO=none` to disable).

GRPO initialization and inference automatically load a temporary checkpoint view
with stale `external_plugins` / `custom_register_path` entries cleared in `args.json`.
Weights are symlinked and the original checkpoint is preserved. The GRPO reward
plugin defaults to the repository-relative `codes/grpo_reward_plugin.py` so new
checkpoints avoid a machine-specific absolute plugin path.
For other Swift commands, create a persistent view with:

```bash
python scripts/sanitize_ckpt.py /path/to/checkpoint /path/to/checkpoint-portable
```

The destination must be new or empty and outside the original checkpoint; keep
the original files available because the view symlinks them.

## Inference and evaluation

```bash
# Arranger inference with vLLM + layout metrics (RATE, AOE, RSE, mIoU, Acc@0.25, Acc@0.50)
bash scripts/infer_arranger.sh

# Re-score an existing prediction file
bash scripts/eval_layout.sh outputs/arranger_grpo/checkpoint-final/infer_sage_result.jsonl
```

Inference samples with vLLM's default temperature 1.0 (the checkpoints' `generation_config.json` sets no
sampling parameters), which is how the reported numbers were obtained. Single runs of the same checkpoint
therefore differ slightly (about ±0.5 points in mIoU / Acc@0.50 in our runs); fixing `SEED` alone does not
remove this. Set `TEMPERATURE`, `TOP_P`, `TOP_K` or `SEED` to override. `TEMPERATURE=0` (greedy decoding)
reduces the spread, but vLLM's batched bf16 kernels can still change a few digits of some outputs between runs.

Rotations in the data and predictions use the compact 3-D axis-angle form (`ROT_MODE=axis_angle`, the default
of the scripts and of `codes/eval_metrics.py`).

Predicted and reference objects are matched by the `name` argument of `create(...)`, so names should be unique
within a scene (if a name appears more than once, only its last `create` call is kept). Missing, extra or invalid
objects count as failures.
Metric definitions are in `codes/eval_metrics.py` and the appendix of the paper.

## Acknowledgements

This project builds on [ms-swift](https://github.com/modelscope/ms-swift), [Qwen](https://github.com/QwenLM),
SAGE and [3D-FRONT](https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset).

## Citation

```bibtex
@article{holocode,
  title  = {HoloCode: A Code-Centric Multi-Agent Framework for Image-to-3D Scene Generation},
  author = {TBD},
  year   = {2026}
}
```

## License

Released under the [MIT License](LICENSE). Datasets and model weights follow their own licenses.
