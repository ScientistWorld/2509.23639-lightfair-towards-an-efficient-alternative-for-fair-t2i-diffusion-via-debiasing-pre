"""Print the indices (torch numbering) of the N visible GPUs with the most free
memory. Used because some nodes expose every GPU, including ones that other
jobs are already using; CUDA_VISIBLE_DEVICES is never set or changed here.

usage: python pick_gpus.py [N]
"""
import sys

import torch

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
count = torch.cuda.device_count()
free = []
for i in range(count):
    f, t = torch.cuda.mem_get_info(i)
    free.append((f / t, i))
    print(f"[pick_gpus] cuda:{i} {torch.cuda.get_device_name(i)} free {f / 2**30:.1f}/{t / 2**30:.1f} GiB", file=sys.stderr)
chosen = [i for _, i in sorted(free, key=lambda x: (-round(x[0], 2), x[1]))[:n]]
while len(chosen) < n:
    chosen.append(chosen[-1] if chosen else 0)
print(" ".join(str(i) for i in chosen))
