set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
S="$(cd "$(dirname "$0")" && pwd)"   # this scripts folder
T=${T:-~/splat/dataset1}; EXP=${EXP:-dataset1}; W=${W:-/mnt/c/Users/cngam/dataset1_splat_model}
RUN=~/splat/outputs/$EXP/splatfacto/v1
OUT=~/splat/export/$EXP; mkdir -p $OUT
cd ~/splat
echo "== export"
ns-export gaussian-splat --load-config $RUN/config.yml --output-dir $OUT 2>&1 | grep -vE 'Warning|custom_|^\s*$' | tail -n 2
python -I $S/to_metric.py $RUN $OUT/splat.ply $OUT/track_splat_metric.ply
echo "== ns-eval (held-out frames, masked people excluded? no: nerfstudio eval is unmasked)"
ns-eval --load-config $RUN/config.yml --output-path $OUT/eval.json 2>&1 | grep -vE 'Warning|custom_|^\s*$' | tail -n 1
python -c "import json;r=json.load(open('$OUT/eval.json'))['results'];print({k:round(v,4) for k,v in r.items() if not k.endswith('_std') and 'num_rays' not in k})"
echo "== independent render check of the metric ply"
python -I $S/render_check.py $T $OUT/track_splat_metric.ply $OUT/render_check_real_vs_splat.jpg
echo "== copy deliverables to Windows"
mkdir -p $W
cp $OUT/track_splat_metric.ply $T/world_frame.json $T/transforms.json $OUT/eval.json $W/
cp $T/pinhole.json $W/camera_pinhole.json
cp $OUT/render_check_real_vs_splat.jpg $W/
ls -la $W
