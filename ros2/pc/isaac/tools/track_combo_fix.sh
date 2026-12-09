# Second pass for the track combo: the first vocab-tree pass gave each video frame 60 neighbours, all of them other
# video frames (they look alike), so no video<->dataset1 pair was ever matched and the mapper registered 0 video frames.
# Here every 3rd video frame retrieves 700 neighbours (> 449 other video frames, so ~250 dataset1 candidates each),
# then the mapper continues dataset1's model as before.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8; export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
set -e
S=/mnt/c/Users/cngam/isaac_assets/scripts
D1=~/splat/dataset1
C=~/splat/track_combo
VOCAB=~/.local/share/nerfstudio/vocab_tree.fbow
cd $C
awk 'NR % 3 == 1' new_images.txt > query_every3.txt
if [ "${SKIP_MATCH:-0}" = "1" ]; then echo "== [track-fix] matches already in the database"; else
echo "== [track-fix] vocab tree: $(wc -l < query_every3.txt) video frames x 700 neighbours  $(date +%T)"
colmap vocab_tree_matcher --database_path colmap/database.db --SiftMatching.use_gpu 1 \
  --VocabTreeMatching.vocab_tree_path $VOCAB --VocabTreeMatching.match_list_path query_every3.txt \
  --VocabTreeMatching.num_images 700 > colmap/match_vt3.log 2>&1
python -I - <<'EOF'
import sqlite3
c = sqlite3.connect("colmap/database.db")
vid = {i for i, nm in c.execute("select image_id, name from images") if nm.startswith("v5932")}
n, best = 0, []
for pid, r in c.execute("select pair_id, rows from two_view_geometries where rows > 0"):
    i2 = pid % 2147483647; i1 = (pid - i2) // 2147483647
    if (i1 in vid) != (i2 in vid): n += 1; best.append(r)
print(f"verified video<->dataset1 pairs: {n}, inliers top {sorted(best, reverse=True)[:8]}, median {sorted(best)[len(best)//2] if best else 0}")
EOF
fi
# image_registrator adds the video frames to dataset1's model without the mapper's repeated global bundle
# adjustments over all 2,500 images (the mapper spent >8 min in its first one); then triangulate + one BA
echo "== [track] registering video frames into dataset1's model  $(date +%T)"
rm -rf colmap/sparse/0 colmap/sparse/reg; mkdir -p colmap/sparse/0 colmap/sparse/reg
colmap image_registrator --database_path colmap/database.db --input_path $D1/colmap/sparse/0 \
  --output_path colmap/sparse/reg --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 \
  --Mapper.ba_refine_extra_params 0 > colmap/register.log 2>&1
colmap point_triangulator --database_path colmap/database.db --image_path images --input_path colmap/sparse/reg \
  --output_path colmap/sparse/0 --Mapper.tri_min_angle 1.0 > colmap/triangulate.log 2>&1
colmap bundle_adjuster --input_path colmap/sparse/0 --output_path colmap/sparse/0 \
  --BundleAdjustment.refine_focal_length 0 --BundleAdjustment.refine_principal_point 0 \
  --BundleAdjustment.refine_extra_params 0 --BundleAdjustment.max_num_iterations 50 > colmap/ba.log 2>&1
colmap model_analyzer --path colmap/sparse/0 2>&1 | grep -E 'Cameras|Registered images|Points|Mean reprojection' | sed 's/.*\] //'
python -I $S/combo_align.py $D1 $C colmap/sparse/0
echo "== [track] COMBO_PREP_DONE  $(date +%T)"
