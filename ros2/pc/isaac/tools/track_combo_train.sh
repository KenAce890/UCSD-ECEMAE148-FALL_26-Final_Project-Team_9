# Train the track splat on dataset1 + phone video frames, then export it in metric world coordinates.
[ -f ~/splat/HOLD_TRACK ] && { echo "== [track] training held (~/splat/HOLD_TRACK): run track_combo_train.sh later"; exit 0; }
# Bilateral grid: per-image colour correction, because the OAK and the phone see different exposure/white balance.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8; export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
T=~/splat/track_combo; EXP=track_combo; DS=/mnt/c/Users/cngam/dataset1_splat_model/scripts
RUN=~/splat/outputs/$EXP/splatfacto/v1; OUT=~/splat/export/$EXP; mkdir -p $OUT
cd ~/splat
echo "== [track] train  $(date +%T)"
python -I $DS/ns_train_nopin.py splatfacto --output-dir ~/splat/outputs --experiment-name $EXP --timestamp v1 \
  --vis tensorboard --steps-per-eval-all-images 1000000 \
  --pipeline.datamanager.cache-images-type uint8 --pipeline.model.use-bilateral-grid True \
  nerfstudio-data --data $T --load-3D-points True \
  --orientation-method none --center-method none --auto-scale-poses True \
  --eval-mode interval --eval-interval 10 > $T/train.log 2>&1
echo "train exit: $?  $(date +%T)"
grep -vE 'Warning|custom_|^\s*$' $T/train.log | tail -n 3
ns-export gaussian-splat --load-config $RUN/config.yml --output-dir $OUT > $OUT/export.log 2>&1
python -I $DS/to_metric.py $RUN $OUT/splat.ply $OUT/track_splat_metric.ply
ns-eval --load-config $RUN/config.yml --output-path $OUT/eval.json > $OUT/eval.log 2>&1 && \
  python -I -c "import json,sys; r=json.load(open(sys.argv[1]))['results']; print('eval psnr %.2f ssim %.3f' % (r['psnr'], r['ssim']))" $OUT/eval.json
W=/mnt/c/Users/cngam/track_combo_splat_model; mkdir -p $W
cp $OUT/track_splat_metric.ply $T/world_frame.json $T/transforms.json $OUT/eval.json $W/
ls -la $W
echo "== [track] TRACK_TRAIN_DONE  $(date +%T)"
