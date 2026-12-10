# Download the Isaac Sim 6.2 people assets the sim uses (public Isaac asset server) into isaac_assets/people,
# then bake the retargeted clips with retarget_bake.py (Isaac python).
#   characters: F_Business_02, male_adult_construction_05_new (Reallusion rigs, textured), biped_demo (clip skeleton)
#   clips: stand_walk_loop_in_place, stand_idle_loop (biped skeleton)
set -e
S=https://omniverse-content-production.s3-us-west-2.amazonaws.com
P=Assets/Isaac/6.2/Isaac/People
OUT=${OUT:-/c/Users/cngam/isaac_assets/people}
mkdir -p $OUT
get_prefix() {   # all non-thumbnail files under a prefix
  curl -s "$S/?prefix=$1" | grep -oE "<Key>[^<]*</Key>" | sed 's/<[^>]*>//g' | grep -v "/\.thumbs/" | grep -v "/$" | while read k; do
    f=$OUT/${k#$P/}; mkdir -p "$(dirname "$f")"
    [ -s "$f" ] || curl -s -f -o "$f" "$S/$k"
    echo "$(stat -c %s "$f") $k"
  done
}
for c in F_Business_02 male_adult_construction_05_new biped_demo; do get_prefix "$P/Characters/$c/"; done
for a in stand_walk_loop_in_place stand_idle_loop; do
  k=$P/Animations/$a.skelanim.usd; f=$OUT/Animations/$a.skelanim.usd; mkdir -p $OUT/Animations
  [ -s $f ] || curl -s -f -o $f $S/$k; echo "$(stat -c %s $f) $k"
done
