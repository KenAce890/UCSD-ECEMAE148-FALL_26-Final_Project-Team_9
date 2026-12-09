"""PLY splat -> USD (ParticleField3DGaussianSplat), the same converter build_track_scene.py uses.
usage: C:\\isaacsim\\python.bat convert_ply.py IN.ply OUT.usdc PRIM_NAME"""
import sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
PB = r"C:\isaacsim\extscache\omni.kit.converter.gsplat-0.1.26+110.1.0.wx64.r.cp312.u7f4\pip_prebundle"
sys.path.insert(0, PB)
from usd_convert_gsplat.cli import main as convert
src, dst, name = sys.argv[1:4]
sys.argv = ["usd_convert_gsplat", "-i", src, "-o", dst, "-n", name, "--up-axis", "Z"]
try:
    convert()
except SystemExit:
    pass
print("converted", dst)
app.close()
