"""Run a module or script on a chosen visible GPU without touching
CUDA_VISIBLE_DEVICES: torch.cuda.set_device makes plain "cuda" resolve to it.

usage: python on_gpu.py <module.name | path/to/script.py> [args...]
GPU index comes from $HD_GPU (clamped to the visible device count).
"""
import os
import runpy
import sys

sys.path.insert(0, "/home/user")
import torch  # noqa: E402

if torch.cuda.is_available():
    idx = min(int(os.environ.get("HD_GPU", "0")), torch.cuda.device_count() - 1)
    torch.cuda.set_device(idx)
    print(f"[on_gpu] using cuda:{idx} ({torch.cuda.get_device_name(idx)}) of {torch.cuda.device_count()}", flush=True)

target, args = sys.argv[1], sys.argv[2:]
sys.argv = [target] + args
if target.endswith(".py"):
    runpy.run_path(target, run_name="__main__")
else:
    runpy.run_module(target, run_name="__main__", alter_sys=True)
