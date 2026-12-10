# Prepare one walk-around video for splat training: frames -> person masks -> COLMAP -> nerfstudio transforms.json.
# usage: bash object_prep.sh NAME VIDEO N_FRAMES [ONLY_RANGES]
#   e.g. bash object_prep.sh cone_red ~/splat/data/isaac_assets/videos/IMG_2550.MOV 180
source ~/miniconda3/etc/profile.d/conda.sh; conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8; export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
set -e
NAME=$1; VIDEO=$2; N=$3; ONLY=${4:-}
S=/mnt/c/Users/cngam/isaac_assets/scripts
D=~/splat/objects/$NAME
mkdir -p $D/colmap/sparse; cd ~
if [ -f $D/frames.csv ] && [ "$(ls $D/images | wc -l)" -ge "$N" ]; then
  echo "== [$NAME] frames already extracted ($(ls $D/images | wc -l)), skipping"
else
  echo "== [$NAME] frames  $(date +%T)"
  python -I $S/video_frames.py "$VIDEO" $D --n $N ${ONLY:+--only "$ONLY"}
fi
echo "== [$NAME] person masks  $(date +%T)"
python -I /mnt/c/Users/cngam/dataset1_splat_model/scripts/masks.py $D 2>&1 | grep -v Warning | tail -n 1
cd $D
echo "== [$NAME] COLMAP features  $(date +%T)"
rm -f colmap/database.db
colmap feature_extractor --database_path colmap/database.db --image_path images --ImageReader.mask_path masks_colmap \
  --ImageReader.camera_model OPENCV --ImageReader.single_camera 1 \
  --SiftExtraction.use_gpu 1 --SiftExtraction.max_num_features 8192 > colmap/feat.log 2>&1
echo "== [$NAME] COLMAP matching  $(date +%T)"
colmap sequential_matcher --database_path colmap/database.db --SiftMatching.use_gpu 1 \
  --SequentialMatching.overlap 20 --SequentialMatching.quadratic_overlap 1 \
  --SequentialMatching.loop_detection 1 --SequentialMatching.loop_detection_period 5 \
  --SequentialMatching.vocab_tree_path ~/.local/share/nerfstudio/vocab_tree.fbow > colmap/match.log 2>&1
echo "== [$NAME] COLMAP mapper  $(date +%T)"
colmap mapper --database_path colmap/database.db --image_path images --output_path colmap/sparse \
  --Mapper.num_threads -1 > colmap/mapper.log 2>&1
BEST=$(for m in colmap/sparse/*/; do n=$(colmap model_analyzer --path $m 2>&1 | grep -oP 'Registered images: \K[0-9]+'); echo "$n $m"; done | sort -n | tail -n 1)
echo "== [$NAME] best model: $BEST of $(ls images | wc -l) frames"
M=$(echo $BEST | cut -d' ' -f2)
colmap model_analyzer --path $M 2>&1 | grep -E 'Points|Mean reprojection' | sed 's/.*\] //'
python -I - "$M" "$D" <<'EOF'
import sys, json, os
from pathlib import Path
from nerfstudio.process_data.colmap_utils import colmap_to_json
m, d = sys.argv[1], sys.argv[2]
n = colmap_to_json(recon_dir=Path(m), output_dir=Path(d), ply_filename="sparse_pc.ply")
t = json.load(open(f"{d}/transforms.json"))
for f in t["frames"]:
    stem = os.path.splitext(os.path.basename(f["file_path"]))[0]
    f["mask_path"] = f"masks/{stem}.png"
json.dump(t, open(f"{d}/transforms.json", "w"), indent=1)
print(f"transforms.json: {n} frames, camera {t.get('camera_model')} fl_x={t.get('fl_x', 0):.0f} w={t.get('w')} h={t.get('h')}")
EOF
echo "== [$NAME] PREP_DONE  $(date +%T)"
