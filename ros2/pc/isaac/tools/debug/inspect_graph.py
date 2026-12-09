from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd
st = Usd.Stage.Open(r"C:\Users\cngam\isaac_assets\people\Characters\Biped_Setup.usd")
print("default", st.GetDefaultPrim().GetPath() if st.GetDefaultPrim() else None)
for p in st.Traverse():
    t = p.GetTypeName()
    if t in ("AnimationGraph", "SkelAnimation", "Skeleton", "SkelRoot") or "Variable" in t or "Graph" in t:
        print(t, p.GetPath())
    for at in p.GetAttributes():
        n = at.GetName()
        if "variable" in n.lower() or n.startswith("anim"):
            v = at.Get()
            print("   ", p.GetPath().name, n, repr(v)[:80])
    for r in p.GetRelationships():
        if r.GetTargets() and ("anim" in r.GetName().lower() or "skel" in r.GetName().lower()):
            print("   rel", p.GetPath().name, r.GetName(), r.GetTargets()[:2])
for l in st.GetUsedLayers(): print("layer", l.identifier[-80:])
app.close()
