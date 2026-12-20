#!/usr/bin/env bash
# Build the general environment (.venv) only. No .venv-sim on training machines.
# Usage: scripts/act/01_setup_gen.sh            -> install + check
#        scripts/act/01_setup_gen.sh --fix-blackwell -> also swap torch to the cu128 build (sm_120 GPUs)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# A conda env (even base) leaks PATH/PYTHONPATH/LD_LIBRARY_PATH into the uv env; refuse to run inside one.
if [ -n "${CONDA_PREFIX:-}" ] || [ "${CONDA_SHLVL:-0}" -gt 0 ]; then
  echo "Conda environment is active (${CONDA_DEFAULT_ENV:-${CONDA_PREFIX:-base}}). Run 'conda deactivate' (repeat until no (env) prefix), then re-run."
  echo "To stop base auto-activating: conda config --set auto_activate_base false"
  exit 1
fi
command -v uv >/dev/null || { echo "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg missing: sudo apt-get install -y ffmpeg"; exit 1; }
echo "--- ffmpeg AV1 decoders ---"; ffmpeg -hide_banner -decoders 2>/dev/null | grep -i av1 || echo "WARNING: no AV1 decoder in ffmpeg"
[ -x .venv/bin/python ] || make install-gen

if [ "${1:-}" = "--fix-blackwell" ]; then
  # PyPI torch 2.7.0 is built for CUDA 12.6 (up to sm_90); RTX Pro 6000 / RTX 50xx are sm_120 and need cu128.
  # Same torch version, so lerobot/torchcodec pins still hold. NOTE: plain `uv sync` / `uv run` will revert this;
  # use `source .venv/bin/activate` (or `uv run --no-sync`).
  uv pip install --python .venv/bin/python --reinstall \
    torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
fi

.venv/bin/python - <<'PY'
import torch, sys
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if not torch.cuda.is_available(): sys.exit("CUDA not available")
cap = torch.cuda.get_device_capability(0); arch = f"sm_{cap[0]}{cap[1]}"
print("device", torch.cuda.get_device_name(0), arch, "built archs", torch.cuda.get_arch_list())
try:
    x = torch.randn(1024, 1024, device="cuda"); (x @ x).sum().item()
    torch.nn.functional.conv2d(torch.randn(2,3,64,64,device="cuda"), torch.randn(8,3,3,3,device="cuda"))
    print("GPU kernels OK")
except Exception as e:
    print("GPU kernel FAILED:", e); print("-> rerun with --fix-blackwell"); sys.exit(1)
PY
