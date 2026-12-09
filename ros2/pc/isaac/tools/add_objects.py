"""Put object splats (cropped, metric, +Z up, origin on the ground; see crop_object.py) into the track scene.
Run with Isaac Sim's python:  C:\\isaacsim\\python.bat add_objects.py
Writes  usd\\<name>_splat.usdc        one ParticleField3DGaussianSplat per object
        usd\\sim_scene.usda           sublayers track_scene.usda (left untouched) and adds the objects with box colliders
        check\\objects_in_scene.jpg   renders from cameras looking at each object"""
import json, math, os, sys
import numpy as np

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 960, "height": 600})

import carb, omni.usd
import omni.replicator.core as rep
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from PIL import Image

ROOT = r"C:\Users\cngam\isaac_assets"
OBJ = r"\\wsl.localhost\Ubuntu\home\cngamer\splat\objects"
TRANSFORMS = r"C:\Users\cngam\dataset1_splat_model\transforms.json"
TRACK_USD = os.path.join(ROOT, "usd", "track_scene.usda")
PB = r"C:\isaacsim\extscache\omni.kit.converter.gsplat-0.1.26+110.1.0.wx64.r.cp312.u7f4\pip_prebundle"

tj = json.load(open(TRANSFORMS))
frames = {os.path.splitext(os.path.basename(f["file_path"]))[0]: np.array(f["transform_matrix"]) for f in tj["frames"]}

def pose_at_frame(frame, ahead=0.0, cam_x=0.0):
    """Ground pose (x, y, yaw_deg) under the car's camera at a recorded dataset1 frame.
    ahead: move along the heading (m); cam_x: where the camera sits along the object's +X (m)."""
    c2w = frames[frame]
    f = -c2w[:3, 2]; yaw = math.atan2(f[1], f[0])
    p = c2w[:3, 3] + (ahead - cam_x) * np.array([math.cos(yaw), math.sin(yaw), 0])
    return float(p[0]), float(p[1]), math.degrees(yaw)

# name, metric ply, pose, rigid body kind, mass kg
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--set", default="none", help="obstacle set on the track: none | scenery | cones | chairs | mixed")
ap.add_argument("--out", default="sim_scene.usda")
a, _ = ap.parse_known_args()
SCENE_USD = os.path.join(ROOT, "usd", a.out)

# courtyard centerline in the splat's world frame (tests/courtyard.npz + check/courtyard_align.json)
_z = np.load(r"\\wsl.localhost\Ubuntu-24.04\home\cngamer\team9\ros2\tests\courtyard.npz")
_A = json.load(open(os.path.join(ROOT, "check", "courtyard_align.json")))["courtyard_to_world"]
CL = (np.array(_A["R"]) @ _z["center"].T).T + np.array(_A["t"])
_S = np.r_[0, np.cumsum(np.hypot(*np.diff(CL, axis=0).T))]

def on_track(s, lat, yaw_off=0.0):
    """(x, y, yaw_deg) at s m along the centerline (driving direction), lat m to the left of it."""
    s = s % _S[-1]; i = min(int(np.searchsorted(_S, s)), len(CL) - 2)
    d = CL[i + 1] - CL[i]; d = d / np.hypot(*d); n = np.array([-d[1], d[0]])
    p = CL[i] + d * (s - _S[i]) + n * lat
    return float(p[0]), float(p[1]), math.degrees(math.atan2(d[1], d[0])) + yaw_off

LIB = {k: os.path.join(OBJ, k, "metric", k + ".ply") for k in
       ("robocar", "chair_green", "chair_orange", "cone_red", "cone_yellow", "cone_blue", "cone_small")}
# (prim name, library object, pose, rigid body kind, mass kg); obstacles are kinematic (they stay put, have colliders)
OBJECTS = [("Robocar", "robocar", pose_at_frame("frame_00100", cam_x=0.12), "kinematic", 3.0)]
SETS = {   # (object, s m, lateral m (+ left), extra yaw deg); s/lat like tests/nav_sim_check.py OBSTACLE_SETS
    "none": [],
    "scenery": [("chair_green", 14.0, 1.4, 90), ("chair_orange", 22.0, -1.4, -90), ("cone_red", 3.5, 1.0, 0),
                ("cone_yellow", 31.0, -1.0, 0)],
    "cones": [("cone_red", 15.0, 0.0, 0), ("cone_yellow", 37.5, -0.15, 0), ("cone_blue", 2.0, 0.15, 0)],
    "chairs": [("chair_green", 15.0, 0.25, 90), ("chair_orange", 25.0, -0.25, -90)],
    "mixed": [("cone_red", 3.0, -0.2, 0), ("cone_yellow", 8.0, 0.25, 0), ("chair_green", 15.0, 0.0, 90),
              ("cone_blue", 21.0, -0.3, 0), ("cone_red", 29.0, 0.0, 0), ("chair_orange", 37.0, 0.3, -90)],
}
for k, (obj, s_, lat, yo) in enumerate(SETS[a.set]):
    if os.path.exists(LIB[obj]):
        OBJECTS.append((f"{obj}_{k}", obj, on_track(s_, lat, yo), "kinematic", 2.0))
    else:
        print("skipping (not built yet):", obj)

# ---------------- 1. PLY -> USD splat per object ----------------
sys.path.insert(0, PB)
from usd_convert_gsplat.cli import main as convert
roots = {}
for name in sorted({o[1] for o in OBJECTS}):
    ply = LIB[name]
    out = os.path.join(ROOT, "usd", f"{name.lower()}_splat.usdc")
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(ply):
        argv = sys.argv; sys.argv = ["usd_convert_gsplat", "-i", ply, "-o", out, "-n", name.title().replace("_", ""), "--up-axis", "Z"]
        convert(); sys.argv = argv
    st = Usd.Stage.Open(out)
    roots[name] = (out, st.GetDefaultPrim().GetPath() if st.GetDefaultPrim() else next(iter(st.GetPseudoRoot().GetChildren())).GetPath())
    print(name, "->", out, roots[name][1])
    del st

# ---------------- 2. scene: track as a sublayer + objects ----------------
if os.path.exists(SCENE_USD): os.remove(SCENE_USD)
stage = Usd.Stage.CreateNew(SCENE_USD)
stage.GetRootLayer().subLayerPaths.append("./track_scene.usda")
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
UsdGeom.Xform.Define(stage, "/World/Objects")
checks = []
for name, obj, (x, y, yaw), kind, mass in OBJECTS:
    ply = LIB[obj]
    meta = json.load(open(ply[:-4] + ".json"))
    lo, hi = np.array(meta["bbox_min"]), np.array(meta["bbox_max"])
    if obj.startswith("cone") and obj != "cone_small":   # the 6x6 in base flange is too thin to survive the crop
        lo[:2] = np.minimum(lo[:2], -0.076); hi[:2] = np.maximum(hi[:2], 0.076)
    path = f"/World/Objects/{name}"
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0)); xf.AddRotateZOp().Set(yaw)
    # untyped so it takes ParticleField3DGaussianSplat from the reference
    sp = stage.DefinePrim(f"{path}/Splat")
    usd, root = roots[obj]
    sp.GetReferences().AddReference(os.path.relpath(usd, os.path.dirname(SCENE_USD)).replace("\\", "/"), root)
    col = UsdGeom.Cube.Define(stage, f"{path}/Collider")
    col.CreateSizeAttr(1.0)
    col.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2).tolist()))
    col.AddScaleOp().Set(Gf.Vec3f(*(hi - lo).tolist()))
    col.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    rb = UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    rb.CreateKinematicEnabledAttr(kind == "kinematic")
    UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(mass)
    print(f"{name}: at ({x:.2f}, {y:.2f}) yaw {yaw:.0f} deg, box {np.round(hi - lo, 3)} m, {kind}")
    # check cameras: chase (behind + above) and side
    size = float(np.max(hi - lo))
    for tag, back, side, up in (("chase", 4.0, 0.0, 1.8), ("side", 0.3, 3.2, 1.2)):
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        eye = np.array([x - back * size * cy - side * size * sy, y - back * size * sy + side * size * cy, up * size])
        tgt = np.array([x, y, 0.4 * (hi[2])])
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}_{tag}")
        cam.CreateFocalLengthAttr(18.0); cam.CreateHorizontalApertureAttr(20.955); cam.CreateVerticalApertureAttr(20.955 * 600 / 960)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 500.0))
        m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()), Gf.Vec3d(*tgt.tolist()), Gf.Vec3d(0, 0, 1)).GetInverse()
        cam.AddTransformOp().Set(m)
        checks.append(f"/World/Cameras/{name}_{tag}")
stage.GetRootLayer().Save()
del stage
print("scene written:", SCENE_USD)

# ---------------- 3. render check ----------------
omni.usd.get_context().open_stage(SCENE_USD)
for _ in range(10): app.update()
st = omni.usd.get_context().get_stage()
for name, *_ in OBJECTS:
    print(name, "splat prim type:", st.GetPrimAtPath(f"/World/Objects/{name}/Splat").GetTypeName())
imgs = []
for path in checks:
    rp = rep.create.render_product(path, (960, 600))
    ann = rep.AnnotatorRegistry.get_annotator("rgb"); ann.attach(rp)
    for _ in range(3): rep.orchestrator.step(rt_subframes=32)
    imgs.append(np.asarray(ann.get_data())[..., :3].astype(np.uint8))
    ann.detach(); rp.destroy()
rows = [np.hstack(imgs[i:i + 2]) for i in range(0, len(imgs), 2)]
Image.fromarray(np.vstack(rows)).save(os.path.join(ROOT, "check", "objects_in_scene.jpg"), quality=92)
print("check image written")
app.close()
