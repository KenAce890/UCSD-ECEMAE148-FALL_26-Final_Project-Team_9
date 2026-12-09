# Write a tar of the dataset1 splat to stdout: deliverables, nerfstudio dataset (+COLMAP model), nerfstudio run.
# usage (from Windows): wsl -d Ubuntu -u cngamer -- bash pack_for_t7.sh | ssh nano 'mkdir -p DEST && tar -xf - -C DEST'
set -e
N=dataset1_20261207_nerfstudio_colmap
tar -cf - \
  --transform "s#^mnt/c/Users/cngam/dataset1_splat_model#$N/deliverables#" \
  --transform "s#^home/cngamer/splat/dataset1#$N/nerfstudio_data#" \
  --transform "s#^home/cngamer/splat/outputs/dataset1/splatfacto/v1#$N/nerfstudio_run#" \
  --exclude 'scripts/__pycache__' \
  -C / \
  mnt/c/Users/cngam/dataset1_splat_model \
  home/cngamer/splat/dataset1/images home/cngamer/splat/dataset1/masks \
  home/cngamer/splat/dataset1/transforms.json home/cngamer/splat/dataset1/sparse_pc.ply \
  home/cngamer/splat/dataset1/pinhole.json home/cngamer/splat/dataset1/world_frame.json \
  home/cngamer/splat/dataset1/colmap/sparse/0 \
  home/cngamer/splat/outputs/dataset1/splatfacto/v1
