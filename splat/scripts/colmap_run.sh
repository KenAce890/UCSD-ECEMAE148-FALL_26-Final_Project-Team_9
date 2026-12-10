set -e
export PATH="$HOME/.local/bin:$PATH"
T=${T:-~/splat/dataset1}; cd $T
P=$(~/miniconda3/envs/splat/bin/python -c "import json;d=json.load(open('pinhole.json'));print(f\"{d['fl_x']},{d['fl_y']},{d['cx']},{d['cy']}\")")
echo "camera PINHOLE $P"
mkdir -p colmap/sparse
run_feat() {
  rm -f colmap/database.db
  colmap feature_extractor --database_path colmap/database.db --image_path images \
    --ImageReader.mask_path masks_colmap --ImageReader.camera_model PINHOLE --ImageReader.single_camera 1 \
    --ImageReader.camera_params "$P" --SiftExtraction.use_gpu $1 --SiftExtraction.max_num_features 8192
}
date; echo "== features (GPU try)"
run_feat 1 > colmap/feat.log 2>&1 && GPU=1 || { echo "GPU SIFT failed -> CPU"; tail -n 3 colmap/feat.log; run_feat 0 > colmap/feat.log 2>&1; GPU=0; }
tail -n 2 colmap/feat.log
date; echo "== sequential matching + loop detection (gpu=$GPU)"
colmap sequential_matcher --database_path colmap/database.db --SiftMatching.use_gpu $GPU \
  --SequentialMatching.overlap 15 --SequentialMatching.quadratic_overlap 1 \
  --SequentialMatching.loop_detection 1 --SequentialMatching.loop_detection_period 5 \
  --SequentialMatching.vocab_tree_path ~/.local/share/nerfstudio/vocab_tree.fbow > colmap/match.log 2>&1 \
  || { echo "GPU matching failed -> CPU"; colmap sequential_matcher --database_path colmap/database.db --SiftMatching.use_gpu 0 \
  --SequentialMatching.overlap 15 --SequentialMatching.quadratic_overlap 1 --SequentialMatching.loop_detection 1 \
  --SequentialMatching.loop_detection_period 5 --SequentialMatching.vocab_tree_path ~/.local/share/nerfstudio/vocab_tree.fbow > colmap/match.log 2>&1; }
tail -n 2 colmap/match.log
date; echo "== mapper (intrinsics fixed)"
colmap mapper --database_path colmap/database.db --image_path images --output_path colmap/sparse \
  --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 --Mapper.ba_refine_extra_params 0 \
  --Mapper.init_min_tri_angle 4 --Mapper.init_max_forward_motion 1.0 --Mapper.init_min_num_inliers 80 \
  --Mapper.tri_min_angle 1.0 --Mapper.num_threads -1 > colmap/mapper.log 2>&1
# ^ forward-driving car at ~3 fps: default init (16 deg, <0.95 forward motion) rejects every pair.
date; echo "== models"
for m in colmap/sparse/*/; do echo "$m"; colmap model_analyzer --path $m 2>&1 | grep -E 'Registered images|Points|Mean reprojection|Mean track'; done
echo COLMAP_DONE
