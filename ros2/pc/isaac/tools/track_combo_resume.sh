# Resume track_combo_prep.sh after its matching step stopped: same workspace and database (pairs already matched are
# skipped by COLMAP), then pairs import, mapper continuing dataset1's model, and combo_align.py.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate splat
export CUDA_HOME=/usr/local/cuda-12.8; export PATH="$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
set -e
S=/mnt/c/Users/cngam/isaac_assets/scripts; D1=~/splat/dataset1; C=~/splat/track_combo
VOCAB=~/.local/share/nerfstudio/vocab_tree.fbow
cd $C
echo "== [track] resume matching video -> all (vocab tree)  $(date +%T)"
colmap vocab_tree_matcher --database_path colmap/database.db --SiftMatching.use_gpu 1 \
  --VocabTreeMatching.vocab_tree_path $VOCAB --VocabTreeMatching.match_list_path new_images.txt \
  --VocabTreeMatching.num_images 60 > colmap/match_vt2.log 2>&1
python -I - new_images.txt > colmap/pairs.txt <<'PY'
import sys
n = [l.strip() for l in open(sys.argv[1]) if l.strip()]
for i in range(len(n)):
    for j in list(range(i + 1, min(i + 13, len(n)))) + [i + 16, i + 24, i + 32]:
        if j < len(n): print(n[i], n[j])
PY
echo "== [track] video <-> video pairs  $(date +%T)"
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
