from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdSkel, UsdGeom
import glob
for f in glob.glob(r"C:\Users\cngam\isaac_assets\people\Characters\*\*.usd") + glob.glob(r"C:\Users\cngam\isaac_assets\people\Animations\*.usd"):
    st = Usd.Stage.Open(f)
    print("==", f, "up", UsdGeom.GetStageUpAxis(st), "mpu", UsdGeom.GetStageMetersPerUnit(st), "default", st.GetDefaultPrim().GetPath() if st.GetDefaultPrim() else None)
    print("   layers:", [l.identifier.split("\\")[-1] for l in st.GetUsedLayers()][:8])
    for p in st.Traverse():
        t = p.GetTypeName()
        if t in ("SkelRoot", "Skeleton", "SkelAnimation") or (t == "Xform" and p.GetPath().pathElementCount <= 2):
            extra = ""
            if t == "Skeleton":
                sk = UsdSkel.Skeleton(p); extra = f"joints {len(sk.GetJointsAttr().Get() or [])}"
                b = UsdSkel.BindingAPI(p); extra += f" animSource {b.GetAnimationSourceRel().GetTargets()}"
            if t == "SkelAnimation":
                extra = f"joints {len(UsdSkel.Animation(p).GetJointsAttr().Get() or [])} time {st.GetStartTimeCode()}..{st.GetEndTimeCode()} fps {st.GetTimeCodesPerSecond()}"
            print("  ", t, p.GetPath(), extra, list(p.GetAppliedSchemas())[:4])
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(st.GetPseudoRoot()).ComputeAlignedRange()
    print("   bbox", bb.GetMin(), bb.GetMax())
app.close()
