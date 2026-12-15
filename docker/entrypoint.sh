#!/usr/bin/env bash
# Entry point of docker/compose.yaml: pick the NVIDIA Vulkan ICD, check the
# runtime libraries, run the command, then give datasets/ and outputs/ back to
# the host user (the container runs as root).
set -uo pipefail

unset VK_ICD_FILENAMES
for icd in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json; do
    if [ -f "$icd" ]; then export VK_ICD_FILENAMES="$icd"; break; fi
done
if [ -z "${VK_ICD_FILENAMES:-}" ]; then
    echo "WARNING: no NVIDIA Vulkan ICD found; Isaac Sim rendering will fail." >&2
    echo "         Check the driver and nvidia-container-toolkit on the host." >&2
fi

for lib in libGLU.so.1 libXt.so.6 libX11.so.6 libvulkan.so.1; do
    ldconfig -p | grep -q "$lib" || echo "WARNING: $lib missing in image." >&2
done

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader 2>/dev/null \
    || echo "WARNING: nvidia-smi failed: the container cannot see the GPU." >&2

# HF_TOKEN and WANDB_API_KEY from docker/.env are read directly by
# huggingface_hub and wandb, so no interactive login is needed.

restore() {
    chown -R "${HOST_UID:-1000}:${HOST_GID:-1000}" \
        /workspace/physicalai/datasets /workspace/physicalai/outputs \
        /workspace/physicalai/stores 2>/dev/null || true
}
trap restore EXIT

"$@"
