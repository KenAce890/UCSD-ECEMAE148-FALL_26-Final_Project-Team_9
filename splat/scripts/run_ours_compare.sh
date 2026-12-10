# Train the team's gsplat trainer (~/splat/our_trainer) on the dataset1 nerfstudio data, 15k then 30k steps.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
cd ~/splat/our_trainer
D=~/splat/dataset1/transforms.json
for S in 15000 30000; do
  OUT=~/splat/ours_on_ns_ds1; [ $S = 30000 ] && OUT=~/splat/ours_on_ns_ds1_30k
  echo "== $S steps -> $OUT  $(date)"
  python train_splat.py $D --out $OUT --steps $S --pose-opt 0 --max-gaussians 1500000 > $OUT.log 2>&1
  echo "exit $?  $(date)"
  grep -vE 'Warning|warn\(' $OUT.log | tail -n 2
done
