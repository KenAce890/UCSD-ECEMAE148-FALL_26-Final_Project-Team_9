from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, UsdSkel
R = "C:/Users/cngam/isaac_assets/people/"
for f in ["Characters/biped_demo/biped_demo_meters.usd", "Characters/F_Business_02/F_Business_02.usd"]:
    st = Usd.Stage.Open(R + f)
    sk = next(UsdSkel.Skeleton(p) for p in st.Traverse() if p.IsA(UsdSkel.Skeleton))
    js = list(sk.GetJointsAttr().Get())
    print("==", f, len(js))
    print(" ".join(j.split("/")[-1] for j in js))
app.close()
