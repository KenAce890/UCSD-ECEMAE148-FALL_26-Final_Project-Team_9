from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from pxr import Usd, Sdf
lay = Sdf.Layer.FindOrOpen(r"C:\Users\cngam\isaac_assets\people\Characters\Biped_Setup.usd")
print("sublayers", lay.subLayerPaths, "external refs:", sorted(lay.GetExternalReferences())[:30])
st = Usd.Stage.Open(lay)
for p in Usd.PrimRange(st.GetPrimAtPath("/World/CharacterAnimation/AnimationGraph/StateMachine/Walk")):
    print(p.GetTypeName(), p.GetPath())
    for r in p.GetRelationships():
        print("   rel", r.GetName(), r.GetTargets()[:4])
    for at in p.GetAttributes():
        v = at.Get()
        if v is not None and not at.GetName().startswith("xformOp"): print("   ", at.GetName(), repr(v)[:120])
app.close()
