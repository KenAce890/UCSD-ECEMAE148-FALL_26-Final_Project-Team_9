"""Build an Isaac Sim scene around the metric track splat and check it renders like the real camera.
Run with Isaac Sim's python:  C:\\isaacsim\\python.bat build_track_scene.py [--rendermode MODE]
Writes  C:\\Users\\cngam\\isaac_assets\\usd\\track_dataset1_splat.usdc   (ParticleField3DGaussianSplat, meters, +Z up)
        C:\\Users\\cngam\\isaac_assets\\usd\\track_scene.usda            (splat + physics scene + invisible floor collider at z=0)
        C:\\Users\\cngam\\isaac_assets\\check\\isaac_vs_real.jpg          (real undistorted frame | Isaac render, at 3 held-out poses)"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--rendermode", default=None, help="optional /rtx/rendermode override (e.g. RealTimePathTracing)")
ap.add_argument("--subframes", type=int, default=32)
a, _ = ap.parse_known_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 640, "height": 400})

import carb, omni.usd
import omni.replicator.core as rep
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
from PIL import Image

ROOT = r"C:\Users\cngam\isaac_assets"
PLY = r"C:\Users\cngam\dataset1_splat_model\track_splat_metric.ply"
TRANSFORMS = r"C:\Users\cngam\dataset1_splat_model\transforms.json"
SPLAT_USD = os.path.join(ROOT, "usd", "track_dataset1_splat.usdc")
SCENE_USD = os.path.join(ROOT, "usd", "track_scene.usda")
PB = r"C:\isaacsim\extscache\omni.kit.converter.gsplat-0.1.26+110.1.0.wx64.r.cp312.u7f4\pip_prebundle"
CHECK_FRAMES = ["frame_00100", "frame_01200", "frame_02000"]

# ---------------- 1. PLY -> USD splat ----------------
if not os.path.exists(SPLAT_USD):
    sys.path.insert(0, PB)
    from usd_convert_gsplat.cli import main as convert
    argv = sys.argv
    sys.argv = ["usd_convert_gsplat", "-i", PLY, "-o", SPLAT_USD, "-n", "TrackSplat", "--up-axis", "Z"]
    convert()
    sys.argv = argv
lay = Sdf.Layer.FindOrOpen(SPLAT_USD)
splat_stage = Usd.Stage.Open(lay)
print("splat usd: defaultPrim =", splat_stage.GetDefaultPrim().GetPath() if splat_stage.GetDefaultPrim() else None,
      "| prims:", [(str(p.GetPath()), p.GetTypeName()) for p in splat_stage.Traverse()][:6],
      "| upAxis", UsdGeom.GetStageUpAxis(splat_stage), "| m/unit", UsdGeom.GetStageMetersPerUnit(splat_stage))
splat_root = splat_stage.GetDefaultPrim().GetPath() if splat_stage.GetDefaultPrim() else next(iter(splat_stage.GetPseudoRoot().GetChildren())).GetPath()
del splat_stage

# ---------------- 2. scene ----------------
if os.path.exists(SCENE_USD): os.remove(SCENE_USD)   # rebuilt from scratch every run
stage = Usd.Stage.CreateNew(SCENE_USD)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
world = UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(world.GetPrim())
stage.GetRootLayer().customLayerData = {"comment": "Robocar courtyard track (dataset1, 2026-12-07). Meters, +Z up, floor at z=0."}

# untyped prim: it must take its type (ParticleField3DGaussianSplat) from the reference; a typed `def Xform`
# here would override it and the splat would not render
track = stage.DefinePrim("/World/Track")
track.GetReferences().AddReference(os.path.relpath(SPLAT_USD, os.path.dirname(SCENE_USD)).replace("\\", "/"), splat_root)

phys = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
phys.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); phys.CreateGravityMagnitudeAttr(9.81)

# invisible collision floor: top face at z = 0 (the splat has no collision)
floor = UsdGeom.Cube.Define(stage, "/World/FloorCollider")
floor.CreateSizeAttr(1.0)
floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05)); floor.AddScaleOp().Set(Gf.Vec3f(80, 80, 0.1))
floor.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")   # lights meshes added later; splats carry their own colour
light.CreateIntensityAttr(1000.0)

# cameras at held-out real poses (nerfstudio c2w is OpenGL: -Z forward, +Y up == USD camera convention)
tj = json.load(open(TRANSFORMS))
fx, W, H = tj["fl_x"], int(tj["w"]), int(tj["h"])
frames = {os.path.splitext(os.path.basename(f["file_path"]))[0]: np.array(f["transform_matrix"]) for f in tj["frames"]}
UsdGeom.Xform.Define(stage, "/World/Cameras")
cams = []
for name in CHECK_FRAMES:
    cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
    cam.CreateFocalLengthAttr(10.0)
    cam.CreateHorizontalApertureAttr(W / fx * 10.0); cam.CreateVerticalApertureAttr(H / fx * 10.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 500.0))
    cam.AddTransformOp().Set(Gf.Matrix4d(frames[name].T.tolist()))   # USD row-vector convention
    cams.append((name, str(cam.GetPath())))
stage.GetRootLayer().Save()
del stage
print("scene written:", SCENE_USD)

# ---------------- 3. render check ----------------
omni.usd.get_context().open_stage(SCENE_USD)
for _ in range(10): app.update()
tp = omni.usd.get_context().get_stage().GetPrimAtPath("/World/Track")
print("track prim type:", tp.GetTypeName())
s = carb.settings.get_settings()
if a.rendermode: s.set("/rtx/rendermode", a.rendermode)
print("rendermode:", s.get("/rtx/rendermode"))
rows, scores = [], []
for name, path in cams:
    rp = rep.create.render_product(path, (W, H))
    ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
    for _ in range(3): rep.orchestrator.step(rt_subframes=a.subframes)
    img = np.asarray(ann.get_data())[..., :3].astype(np.uint8)
    real = np.asarray(Image.open(os.path.join(ROOT, "check", f"real_{name.split('_')[1]}.jpg")).convert("RGB"))
    mse = np.mean((img.astype(float) - real.astype(float)) ** 2)
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-9)); scores.append(psnr)
    print(f"{name}: render mean {img.mean():.1f} vs real {real.mean():.1f}, PSNR {psnr:.2f} dB")
    rows.append(np.hstack([real, img]))
    ann.detach(); rp.destroy()
Image.fromarray(np.vstack(rows)).save(os.path.join(ROOT, "check", "isaac_vs_real.jpg"), quality=92)
print(f"mean PSNR vs real frames: {np.mean(scores):.2f} dB")
app.close()
