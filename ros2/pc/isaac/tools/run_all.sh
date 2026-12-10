# One sequential job (so nothing competes for RAM): track registration -> object splats -> combined track splat.
P=/mnt/c/Users/cngam/isaac_assets/scripts
V=~/splat/data/isaac_assets/videos
bash $P/track_combo_prep.sh || echo "!! TRACK PREP FAILED"
for o in chair_green chair_orange cone_red cone_yellow; do bash $P/object_train.sh $o 15000 || echo "!! $o TRAIN FAILED"; done
bash $P/object_prep.sh cone_blue  $V/IMG_2552.MOV 180 && bash $P/object_train.sh cone_blue 15000  || echo "!! cone_blue FAILED"
bash $P/object_prep.sh cone_small $V/IMG_2555.MOV 150 && bash $P/object_train.sh cone_small 15000 || echo "!! cone_small FAILED"
[ -f ~/splat/track_combo/transforms.json ] && bash $P/track_combo_train.sh || echo "!! TRACK TRAIN SKIPPED/FAILED"
echo ALL_DONE
