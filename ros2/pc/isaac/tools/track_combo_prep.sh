# Add the phone walk-through of the track (IMG_5932) to the dataset1 COLMAP model, keeping dataset1's metric world frame.
#  1. frames + person masks from the video
#  2. video-only COLMAP, just to self-calibrate the phone camera (OPENCV)
#  3. copy dataset1's database, add the video frames with those fixed intrinsics, match video<->all (vocab tree)
#     and video<->video (nearby pairs), then continue dataset1's model with `mapper --input_path`
#  4. combo_align.py: similarity back onto dataset1's model, then dataset1's world transform -> transforms.json
source ~/miniconda3/etc/profile.d/conda.sh; conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8; export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
set -e
S=/mnt/c/Users/cngam/isaac_assets/scripts
D1=~/splat/dataset1
VIDEO=~/splat/data/isaac_assets/videos/IMG_5932.MOV
V=~/splat/data/track5932
C=~/splat/track_combo
VOCAB=~/.local/share/nerfstudio/vocab_tree.fbow
N=${N:-450}

if [ -f $V/frames.csv ] && [ "$(ls $V/images | wc -l)" -ge "$N" ]; then echo "== frames already extracted"; else
  echo "== [track] frames  $(date +%T)"
  python -I $S/video_frames.py "$VIDEO" $V --n $N --long 1280
fi
if [ ! -d $V/masks_colmap ]; then
  echo "== [track] person masks  $(date +%T)"
  python -I /mnt/c/Users/cngam/dataset1_splat_model/scripts/masks.py $V 2>&1 | grep -v Warning | tail -n 1
fi

echo "== [track] video-only COLMAP for phone intrinsics  $(date +%T)"
mkdir -p $V/colmap/sparse; cd $V
if [ ! -f $V/colmap/intrinsics.txt ]; then
  rm -rf colmap/database.db colmap/sparse/*
  colmap feature_extractor --database_path colmap/database.db --image_path images --ImageReader.mask_path masks_colmap \
    --ImageReader.camera_model OPENCV --ImageReader.single_camera 1 \
    --SiftExtraction.use_gpu 1 --SiftExtraction.max_num_features 8192 > colmap/feat.log 2>&1
  colmap sequential_matcher --database_path colmap/database.db --SiftMatching.use_gpu 1 \
    --SequentialMatching.overlap 15 --SequentialMatching.quadratic_overlap 1 \
    --SequentialMatching.loop_detection 1 --SequentialMatching.loop_detection_period 5 \
    --SequentialMatching.vocab_tree_path $VOCAB > colmap/match.log 2>&1
  colmap mapper --database_path colmap/database.db --image_path images --output_path colmap/sparse \
    --Mapper.init_min_tri_angle 4 --Mapper.init_max_forward_motion 1.0 --Mapper.tri_min_angle 1.0 \
    --Mapper.num_threads -1 > colmap/mapper.log 2>&1
  BEST=$(for m in colmap/sparse/*/; do n=$(colmap model_analyzer --path $m 2>&1 | grep -oP 'Registered images: \K[0-9]+'); echo "$n $m"; done | sort -n | tail -n 1)
  echo "video-only best model: $BEST of $(ls images | wc -l)"
  M=$(echo $BEST | cut -d' ' -f2)
  colmap model_converter --input_path $M --output_path colmap/txt --output_type TXT > /dev/null 2>&1 || { mkdir -p colmap/txt; colmap model_converter --input_path $M --output_path colmap/txt --output_type TXT; }
  grep -v '^#' colmap/txt/cameras.txt | head -n 1 | tee colmap/intrinsics.txt
fi
PARAMS=$(awk '{printf "%s", $5; for (i=6;i<=NF;i++) printf ",%s", $i}' colmap/intrinsics.txt)
echo "phone camera OPENCV params: $PARAMS"

echo "== [track] combined workspace  $(date +%T)"
rm -rf $C; mkdir -p $C/images $C/masks $C/masks_colmap $C/colmap
for f in $D1/images/*.jpg; do ln -s $f $C/images/; done
for f in $D1/masks/*.png; do ln -s $f $C/masks/; done
for f in $D1/masks_colmap/*.png; do ln -s $f $C/masks_colmap/; done
: > $C/new_images.txt
for f in $V/images/*.jpg; do b=$(basename $f .jpg); n=v5932_${b#frame_}
  ln -s $f $C/images/$n.jpg; ln -s $V/masks/$b.png $C/masks/$n.png; ln -s $V/masks_colmap/$b.jpg.png $C/masks_colmap/$n.jpg.png
  echo $n.jpg >> $C/new_images.txt; done
cp $D1/colmap/database.db $C/colmap/database.db
cd $C
echo "== [track] features for $(wc -l < new_images.txt) video frames  $(date +%T)"
colmap feature_extractor --database_path colmap/database.db --image_path images --image_list_path new_images.txt \
  --ImageReader.mask_path masks_colmap --ImageReader.camera_model OPENCV --ImageReader.single_camera 1 \
  --ImageReader.camera_params "$PARAMS" --SiftExtraction.use_gpu 1 --SiftExtraction.max_num_features 8192 > colmap/feat.log 2>&1
echo "== [track] matching video -> all (vocab tree) and video <-> video  $(date +%T)"
colmap vocab_tree_matcher --database_path colmap/database.db --SiftMatching.use_gpu 1 \
  --VocabTreeMatching.vocab_tree_path $VOCAB --VocabTreeMatching.match_list_path new_images.txt \
  --VocabTreeMatching.num_images 60 > colmap/match_vt.log 2>&1
python -I - new_images.txt > colmap/pairs.txt <<'EOF'
import sys
n = [l.strip() for l in open(sys.argv[1]) if l.strip()]
for i in range(len(n)):
    for j in list(range(i + 1, min(i + 13, len(n)))) + [i + 16, i + 24, i + 32]:
        if j < len(n): print(n[i], n[j])
EOF
colmap matches_importer --database_path colmap/database.db --match_list_path colmap/pairs.txt --match_type pairs \
  --SiftMatching.use_gpu 1 > colmap/match_pairs.log 2>&1
echo "== [track] registering video frames into dataset1's model  $(date +%T)"
mkdir -p colmap/sparse/0
colmap mapper --database_path colmap/database.db --image_path images --input_path $D1/colmap/sparse/0 \
  --output_path colmap/sparse/0 \
  --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 --Mapper.ba_refine_extra_params 0 \
  --Mapper.tri_min_angle 1.0 --Mapper.num_threads -1 > colmap/mapper.log 2>&1
colmap model_analyzer --path colmap/sparse/0 2>&1 | grep -E 'Cameras|Registered images|Points|Mean reprojection' | sed 's/.*\] //'
python -I $S/combo_align.py $D1 $C colmap/sparse/0
echo "== [track] COMBO_PREP_DONE  $(date +%T)"
