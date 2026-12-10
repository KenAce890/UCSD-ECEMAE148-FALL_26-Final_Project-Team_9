from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdSkel
R = r"C:\Users\cngam\isaac_assets\people"
import sys
st = Usd.Stage.Open(sys.argv[1] if len(sys.argv) > 1 else R + r"\Characters\F_Business_02\F_Business_02.usd")
sk = next(UsdSkel.Skeleton(p) for p in st.Traverse() if p.IsA(UsdSkel.Skeleton))
sj = list(sk.GetJointsAttr().Get())
an = Usd.Stage.Open(R + r"\Animations\stand_walk_loop_in_place.skelanim.usd")
aj = list(UsdSkel.Animation(an.GetDefaultPrim()).GetJointsAttr().Get())
print("skeleton joints", len(sj), sj[:6]); print("anim joints", len(aj), aj[:6])
ss = set(sj); missing = [j for j in aj if j not in ss]
print("anim joints not in skeleton:", len(missing), missing[:10])
print("skeleton joints not animated:", [j for j in sj if j not in set(aj)][:30])
a = UsdSkel.Animation(an.GetDefaultPrim())
print("anim attrs: rot samples", len(a.GetRotationsAttr().GetTimeSamples()), "trans", len(a.GetTranslationsAttr().GetTimeSamples()),
      "scales", len(a.GetScalesAttr().GetTimeSamples()))
print("anim translations[0][:3]", list(a.GetTranslationsAttr().Get(0))[:3])
print("skel rest translations[:3]", [tuple(m.ExtractTranslation()) for m in list(sk.GetRestTransformsAttr().Get())[:3]])
# what does the character prim stack look like down to the skeleton (scales / rotations)?
for p in st.Traverse():
    if p.IsA(UsdSkel.Skeleton): break
    x = p.GetAttribute("xformOpOrder").Get()
    if x: print(p.GetPath(), [(o, p.GetAttribute(o).Get()) for o in x])
app.close()
