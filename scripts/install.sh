#!/usr/bin/env bash
# Create the `holo` environment used for training, inference and evaluation.
#
# Usage:
#   bash scripts/install.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

: "${ENV_NAME:=holo}"

eval "$(conda shell.bash hook)"
conda create -n "${ENV_NAME}" python=3.11 -y
conda activate "${ENV_NAME}"

# NGC PyTorch containers export PIP_CONSTRAINT=/etc/pip/constraint.txt to pin
# their own torch build; it also applies to this fresh env and blocks vLLM's
# torch==2.10.0. Other user constraints are left alone.
if [ "${PIP_CONSTRAINT:-}" = "/etc/pip/constraint.txt" ]; then
  echo "[Info] Ignoring the NGC container PIP_CONSTRAINT for ${ENV_NAME}."
  unset PIP_CONSTRAINT
fi

# vLLM installs torch and its declared transformers dependency first. Swift
# needs transformers <5.3; exclude the conflicting packages from the second solve.
pip install vllm==0.17.1
pip install -r <(sed '/^vllm==/d; /^transformers==/d; /^causal-conv1d==/d; /^flash-linear-attention==/d' requirements.txt)

export FORCE_CUDA=1
pip install causal-conv1d==1.7.0 --no-build-isolation
pip install flash-attn==2.8.3.post2 --no-build-isolation
pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9" --no-build-isolation

# flash-linear-attention 0.6.0 declares transformers>=5.6.2, which conflicts
# with Swift; its kernels (from fla-core) work with transformers 5.2.0.
pip install flash-linear-attention==0.6.0 --no-deps

# Keep Swift's supported transformers version. pip reports the intentional
# metadata conflicts with vLLM (<5) and flash-linear-attention (>=5.6.2).
# Install with dependencies: the transformers 4.x pulled in by vLLM leaves
# huggingface-hub<1.0, but 5.2.0 needs huggingface-hub>=1.3 and typer-slim.
pip install transformers==5.2.0
python - <<'PY'
from importlib.util import find_spec
from pathlib import Path

path = Path(find_spec("transformers").origin).parent / "modeling_rope_utils.py"
old = "set() if ignore_keys_at_rope_validation is None else ignore_keys_at_rope_validation"
new = "set() if ignore_keys_at_rope_validation is None else set(ignore_keys_at_rope_validation)"
text = path.read_text()
if text.count(old) == 1:
    path.write_text(text.replace(old, new, 1))
    print(f"[Info] Backported transformers RoPE list-to-set fix in {path}")
elif old not in text and text.count(new) == 1:
    print(f"[Info] Transformers RoPE fix already applied in {path}")
else:
    raise RuntimeError(f"Unexpected RoPE validation code in {path}; cannot apply backport")
PY
