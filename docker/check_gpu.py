"""Check that PyTorch in this environment can actually run on the GPU.

An RTX 5090 is compute capability 12.0 (sm_120). PyTorch wheels built for
CUDA 12.6 or older do not contain sm_120 kernels: torch.cuda.is_available()
still returns True, but the first kernel fails with
"no kernel image is available for execution on the device".
"""
import sys

import torch

print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    sys.exit("FAIL: torch.cuda.is_available() is False")

major, minor = torch.cuda.get_device_capability(0)
arch = f"sm_{major}{minor}"
archs = torch.cuda.get_arch_list()
print(f"GPU 0: {torch.cuda.get_device_name(0)} ({arch})")
print(f"kernels in this build: {' '.join(archs)}")

if arch not in archs and f"compute_{major}{minor}" not in archs:
    sys.exit(
        f"FAIL: this torch build has no {arch} kernels. "
        "Install torch 2.7.0+cu128 (or newer) from https://download.pytorch.org/whl/cu128"
    )

x = torch.randn(1024, 1024, device="cuda")
conv = torch.nn.Conv2d(3, 8, 3).cuda()
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = (x @ x).sum() + conv(torch.randn(2, 3, 64, 64, device="cuda")).sum()
torch.cuda.synchronize()
print(f"OK: matmul + conv ran on {arch} (result {y.item():.1f})")
