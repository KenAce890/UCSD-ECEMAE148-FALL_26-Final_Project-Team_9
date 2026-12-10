# Run object_prep.sh for all seven walk-around videos, one after another.
V=~/splat/data/isaac_assets/videos
P=/mnt/c/Users/cngam/isaac_assets/scripts/object_prep.sh
bash $P chair_green  $V/IMG_2553.MOV 250
bash $P chair_orange $V/IMG_2554.MOV 200
bash $P cone_red     $V/IMG_2550.MOV 180
bash $P cone_yellow  $V/IMG_2551.MOV 180
bash $P cone_blue    $V/IMG_2552.MOV 180
bash $P cone_small   $V/IMG_2555.MOV 150
bash $P robocar      $V/IMG_2556.MOV 200 "0-27,50-65"
echo ALL_PREP_DONE
