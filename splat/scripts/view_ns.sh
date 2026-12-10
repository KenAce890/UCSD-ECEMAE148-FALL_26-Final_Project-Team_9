# Open the trained track2 splat in the nerfstudio viewer (http://localhost:7007).
source ~/miniconda3/etc/profile.d/conda.sh
conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
cd ~/splat
ns-viewer --load-config ~/splat/outputs/${EXP:-track2}/splatfacto/v1/config.yml --viewer.websocket-port ${PORT:-7007}
