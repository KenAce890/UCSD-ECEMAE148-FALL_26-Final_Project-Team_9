from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import sys
from pxr import Usd, UsdShade, Sdf
st = Usd.Stage.Open(sys.argv[1])
for p in st.Traverse():
    if p.IsA(UsdShade.Shader):
        sh = UsdShade.Shader(p)
        src = sh.GetSourceAsset("mdl") if sh.GetImplementationSource() == "sourceAsset" else sh.GetIdAttr().Get()
        ins = {i.GetBaseName(): i.Get() for i in sh.GetInputs() if isinstance(i.Get(), Sdf.AssetPath) or "color" in i.GetBaseName().lower()}
        print(p.GetPath(), src, {k: (v.path if isinstance(v, Sdf.AssetPath) else v) for k, v in ins.items()})
    elif p.IsA(UsdShade.Material):
        print("material", p.GetPath())
binds = set()
for p in st.Traverse():
    r = UsdShade.MaterialBindingAPI(p).GetDirectBindingRel()
    if r and r.GetTargets(): binds.add(str(r.GetTargets()[0]))
print("bound:", binds)
app.close()
