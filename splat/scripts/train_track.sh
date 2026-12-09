source ~/miniconda3/etc/profile.d/conda.sh
conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
cd ~/splat
date
T=${T:-~/splat/dataset1}; EXP=${EXP:-dataset1}
S="$(cd "$(dirname "$0")" && pwd)"
python -I $S/ns_train_nopin.py splatfacto --output-dir ~/splat/outputs --experiment-name $EXP --timestamp v1 \
  --vis tensorboard --steps-per-eval-all-images 1000000 \
  --pipeline.datamanager.cache-images-type uint8 \
  nerfstudio-data --data $T --load-3D-points True \
  --orientation-method none --center-method none --auto-scale-poses True \
  --eval-mode interval --eval-interval 10 > ~/splat/train_$EXP.log 2>&1
echo "train exit: $?"
date
grep -vE 'Warning|custom_|^\s*$' ~/splat/train_$EXP.log | tail -n 5
