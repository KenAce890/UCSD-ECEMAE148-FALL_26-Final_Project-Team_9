# Train a splatfacto model for one prepped object (from object_prep.sh).
# usage: bash object_train.sh NAME [STEPS]
source ~/miniconda3/etc/profile.d/conda.sh; conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8; export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
NAME=$1; STEPS=${2:-30000}
D=~/splat/objects/$NAME
cd ~/splat
echo "== [$NAME] train $STEPS steps  $(date +%T)"
python -I /mnt/c/Users/cngam/dataset1_splat_model/scripts/ns_train_nopin.py splatfacto \
  --output-dir ~/splat/outputs --experiment-name obj_$NAME --timestamp v1 \
  --max-num-iterations $STEPS --vis tensorboard --steps-per-eval-all-images 1000000 \
  --pipeline.datamanager.cache-images-type uint8 \
  nerfstudio-data --data $D --load-3D-points True \
  --orientation-method none --center-method none --auto-scale-poses False \
  --eval-mode interval --eval-interval 10 > $D/train.log 2>&1
echo "train exit: $?  $(date +%T)"
grep -vE 'Warning|custom_|^\s*$' $D/train.log | tail -n 3
CFG=~/splat/outputs/obj_$NAME/splatfacto/v1/config.yml
ns-eval --load-config $CFG --output-path $D/eval.json > $D/eval.log 2>&1 && \
  python -I -c "import json,sys; r=json.load(open(sys.argv[1]))['results']; print('eval psnr %.2f ssim %.3f' % (r['psnr'], r['ssim']))" $D/eval.json
ns-export gaussian-splat --load-config $CFG --output-dir $D/export > $D/export.log 2>&1
ls -la $D/export
echo "== [$NAME] TRAIN_DONE  $(date +%T)"
