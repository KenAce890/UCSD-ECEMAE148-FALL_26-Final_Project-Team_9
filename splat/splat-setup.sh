#!/usr/bin/env bash
# Gaussian splatting setup for RTX 5070 Ti (Blackwell, sm_120) inside WSL2 Ubuntu.
# Run inside Ubuntu:  bash /mnt/c/Users/cngam/splat-setup.sh
# Safe to re-run; each step skips work that's already done.
set -euo pipefail

echo "== 1. System build tools + CUDA 12.8 toolkit (WSL repo: toolkit only, NO Linux driver) =="
if ! command -v /usr/local/cuda-12.8/bin/nvcc >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y build-essential git wget ninja-build
  cd /tmp
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb
  sudo apt-get update
  sudo apt-get install -y cuda-toolkit-12-8
fi
# PyTorch's extension builder requires GCC < 14 for CUDA 12.8; Ubuntu 26.04 defaults to GCC 15.
command -v g++-13 >/dev/null 2>&1 || sudo apt-get install -y gcc-13 g++-13
# open3d (imported by ns-process-data) needs libusb.
ldconfig -p | grep -q libusb-1.0.so.0 || sudo apt-get install -y libusb-1.0-0
# glibc >= 2.41 (Ubuntu 26.04 has 2.43) declares cospi/sinpi/rsqrt noexcept, which
# clashes with CUDA 12.8's math_functions.h. Add the matching noexcept (backup kept as .orig).
MF=/usr/local/cuda-12.8/include/crt/math_functions.h
if ! grep -q 'rsqrt(double x) noexcept' "$MF"; then
  sudo cp -n "$MF" "$MF.orig"
  sudo sed -i -E 's/\b(rsqrt|sinpi|cospi)\(double x\);/\1(double x) noexcept (true);/; s/\b(rsqrtf|sinpif|cospif)\(float x\);/\1(float x) noexcept (true);/' "$MF"
fi
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
grep -q 'cuda-12.8' ~/.bashrc || cat >> ~/.bashrc <<'EOF'
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
EOF
nvcc --version | tail -n 2

echo "== 2. Miniconda =="
if [ ! -x "$HOME/miniconda3/bin/conda" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  "$HOME/miniconda3/bin/conda" init bash
fi
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda config --set plugins.auto_accept_tos yes 2>/dev/null || true

echo "== 3. conda env 'splat' (python 3.10) =="
conda env list | grep -q '^splat ' || conda create -n splat python=3.10 -y
conda activate splat

echo "== 4. PyTorch for CUDA 12.8 =="
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "== 5. Check GPU + arch list (want sm_120) =="
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"

echo "== 6. nerfstudio =="
pip install nerfstudio

echo "== 7. Build gsplat for Blackwell (sm_120) =="
# --no-deps so --force-reinstall doesn't swap out the cu128 torch;
# --no-build-isolation so the build sees the installed torch.
CC=gcc-13 CXX=g++-13 NVCC_CCBIN=g++-13 \
TORCH_CUDA_ARCH_LIST="12.0" pip install --no-cache-dir --force-reinstall --no-deps \
  --no-build-isolation --no-binary gsplat gsplat

echo "== 7b. Patch nerfstudio 1.1.5 checkpoint loading for torch >= 2.6 =="
# torch 2.6 made torch.load weights_only=True by default; nerfstudio's own checkpoints hold numpy
# scalars, so ns-export / ns-viewer / ns-render / --load-dir fail. Same fix as upstream (backups: .orig).
NS=$(python -c "import nerfstudio,os;print(os.path.dirname(nerfstudio.__file__))")
for f in "$NS/utils/eval_utils.py" "$NS/engine/trainer.py"; do
  grep -q 'weights_only=False' "$f" && continue
  cp --update=none "$f" "$f.orig"
  sed -i -E 's/torch\.load\(([^)]*)map_location="cpu"\)/torch.load(\1map_location="cpu", weights_only=False)/' "$f"
done

echo "== 7c. COLMAP 3.11 + ffmpeg in their own env, exposed on PATH =="
# Separate env so conda doesn't touch the pip-installed packages in 'splat'.
# Pinned to 3.11: nerfstudio 1.1.5 passes COLMAP 3.x flags (renamed in 4.x) and its
# vocab_tree.fbow can't be read by COLMAP >= 3.12.
conda env list | grep -q '^colmap ' || conda create -y -n colmap --override-channels -c conda-forge \
  --strict-channel-priority 'colmap=3.11' ffmpeg
mkdir -p ~/.local/bin
for b in colmap ffmpeg ffprobe; do ln -sf "$HOME/miniconda3/envs/colmap/bin/$b" "$HOME/.local/bin/$b"; done
grep -q 'HOME/.local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.local/bin:$PATH"
colmap -h | head -n 1

echo "== 8. Smoke test =="
python - <<'PY'
import torch, gsplat
from gsplat import rasterization
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
print("gsplat", gsplat.__version__)
N = 100
dev = "cuda"
means = torch.randn(N, 3, device=dev) + torch.tensor([0, 0, 5.0], device=dev)
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)
scales = torch.rand(N, 3, device=dev) * 0.1
opac = torch.rand(N, device=dev)
colors = torch.rand(N, 3, device=dev)
viewmats = torch.eye(4, device=dev)[None]
Ks = torch.tensor([[300., 0, 128], [0, 300., 128], [0, 0, 1]], device=dev)[None]
img, alpha, _ = rasterization(means, quats, scales, opac, colors, viewmats, Ks, 256, 256)
print("rasterization OK:", tuple(img.shape))
PY
ns-train --help >/dev/null && echo "ns-train OK"
ns-process-data --help >/dev/null && echo "ns-process-data OK"
echo "ALL DONE. Use:  conda activate splat"
