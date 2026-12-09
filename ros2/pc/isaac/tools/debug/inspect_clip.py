from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import sys
from pxr import Usd, UsdSkel, UsdGeom
ch = Usd.Stage.Open(r"C:\Users\cngam\isaac_assets\people\Characters\original_female_adult_business_02\female_adult_business_02.usd")
sj = set(next(UsdSkel.Skeleton(p) for p in ch.Traverse() if p.IsA(UsdSkel.Skeleton)).GetJointsAttr().Get())
for f in sys.argv[1:]:
    st = Usd.Stage.Open(f)
    print("==", f, "up", UsdGeom.GetStageUpAxis(st), "mpu", UsdGeom.GetStageMetersPerUnit(st), "tcps", st.GetTimeCodesPerSecond(),
          "range", st.GetStartTimeCode(), st.GetEndTimeCode(), "default", st.GetDefaultPrim().GetPath() if st.GetDefaultPrim() else None)
    for p in st.Traverse():
        if p.IsA(UsdSkel.Animation):
            an = UsdSkel.Animation(p); j = list(an.GetJointsAttr().Get())
            ts = an.GetTranslationsAttr().GetTimeSamples()
            print("  anim", p.GetPath(), "joints", len(j), "in skeleton", sum(x in sj for x in j), j[:3], "samples", len(ts))
            if ts:
                t0, t1 = an.GetTranslationsAttr().Get(ts[0]), an.GetTranslationsAttr().Get(ts[-1])
                for k in range(3): print("   ", j[k], "t0", t0[k], "t_end", t1[k])
        elif p.GetTypeName() in ("SkelRoot", "Skeleton"):
            print("  ", p.GetTypeName(), p.GetPath())
app.close()
