"""ns-train without CUDA pinned memory for the CPU image cache.
nerfstudio pins every cached image; PyTorch's pinned allocator rounds each buffer up to a power of two, so
~1800 1280x800 frames need ~9 GB pinned on top of the regular copies and WSL (15 GB) OOM-kills the run.
Pinning only speeds up the per-step host->GPU copy, so turning it off costs a negligible amount of speed.
usage: python ns_train_nopin.py <normal ns-train arguments>"""
import sys
import torch

torch.Tensor.pin_memory = lambda self, *a, **k: self

from nerfstudio.scripts.train import entrypoint

sys.argv[0] = "ns-train"
entrypoint()
