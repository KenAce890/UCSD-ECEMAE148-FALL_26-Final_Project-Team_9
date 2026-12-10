"""robocar26 in Isaac Sim: the real car's camera, IMU and wheel odometry on the courtyard track, driven by the
team's own ROS 2 stack (drive_gate's /ackermann_cmd), standing in for the VESC + OAK-D Pro W.
Run on Windows with Isaac Sim's Python (see ISAAC_SIM.md):
  C:\\isaacsim\\python.bat robocar_isaac.py --scene C:\\Users\\cngam\\isaac_assets\\usd\\sim_scene_combo.usda [--headless]

Publishes the car's names / types / frames:
  /oak/rgb/image_raw        bgr8 640x400 through the OAK-D Pro W lens (its own rational-polynomial calibration)
  /oak/rgb/camera_info      the same K + 8 distortion coefficients, rational_polynomial
  /oak/stereo/image_raw     16UC1 depth in mm, aligned to color (+ its camera_info)
  /oak/imu/data             gyro + accelerometer in oak_imu_frame (gravity included)
  /odom                     like vesc_to_odom: motor speed + servo command -> pose (no TF; the EKF owns odom->base_link)
  /tf_static                base_link -> oak -> oak_rgb_camera_optical_frame / oak_imu_frame (robot.yaml numbers)
  /sim/ground_truth         true pose (nav_msgs/Odometry, frame 'world' = the splat's metric frame)
  /sim/status               JSON: fps, speed, steering, stalled
  --truth-tf: also /odometry/filtered + TF odom->base_link from the truth (no EKF)
Subscribes /ackermann_cmd (what drive_gate sends to ackermann_to_vesc).

Car model (all from car.yaml / measurements; never tuned to make the stack look good):
  kinematic bicycle, wheelbase 0.26 m, steering + = left, clamp +0.300 / -0.318 rad (left 17.2 deg, right 18.2 deg),
  servo dead time + slew and speed lag fitted on the real AUTO bags (0.10 s, 1.5 rad/s, 0.30 s), motor stalls when |command| < --stall m/s.
ROS_DOMAIN_ID 42 by default; 26 (the real car) is refused unless --real-car-domain."""
import argparse, json, math, os, sys, threading, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default=r"C:\Users\cngam\isaac_assets\usd\sim_scene_combo.usda")   # dataset1 + phone video IMG_5932, floaters removed (ISAAC_SIM.md, Scene)
ap.add_argument("--car-prim", default="/World/Objects/Robocar")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--domain", type=int, default=42)
ap.add_argument("--real-car-domain", action="store_true", help="allow ROS_DOMAIN_ID 26 (only when asked to talk to the car)")
ap.add_argument("--start", default="", help="x,y,yaw_deg of base_link in the world frame (default: --start-s on the centerline)")
ap.add_argument("--start-s", type=float, default=12.0, help="start this far along the courtyard centerline (m)")
ap.add_argument("--courtyard", default="", help="courtyard.npz (track centerline) for the start pose")
ap.add_argument("--courtyard-align", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "courtyard_align.json"))
ap.add_argument("--wheelbase", type=float, default=0.26)
ap.add_argument("--steer-left", type=float, default=0.300)
ap.add_argument("--steer-right", type=float, default=0.318)
ap.add_argument("--servo-rate", type=float, default=1.5, help="rad/s at the wheels (fitted on the 2026-12-08 AUTO bags)")
ap.add_argument("--servo-dead", type=float, default=0.10, help="s from command to the servo starting to move (fitted)")
ap.add_argument("--speed-tau", type=float, default=0.30, help="s, first-order speed lag (fitted)")
ap.add_argument("--stall", type=float, default=0.2, help="motor stalls below this |command| (m/s)")
ap.add_argument("--odom-scale", type=float, default=1.0, help="wheel odometry speed / true speed")
ap.add_argument("--cam-x", type=float, default=0.292); ap.add_argument("--cam-z", type=float, default=0.237)
ap.add_argument("--cam-pitch", type=float, default=0.044)
ap.add_argument("--base-to-model", type=float, default=0.1775, help="splat model origin is this far ahead of base_link (rear axle)")
ap.add_argument("--render-w", type=int, default=1600, help="wide pinhole render, warped to the OAK lens")
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--depth", choices=["floor", "isaac"], default="floor",
                help="floor: splat depth, but floor pixels get the exact ground-plane depth + OAK stereo noise (see FLOOR_Z)")
ap.add_argument("--depth-median", type=int, default=7, choices=[0, 3, 5, 7],
                help="median filter on the depth like the OAK's StereoDepth (HIGH_DENSITY preset: 7x7); 7 = two 5x5 passes")
ap.add_argument("--floor-band", type=float, default=0.06, help="m: splat points lower than this above the ground plane are floor")
ap.add_argument("--terrain", default="", help="ground planes the car follows (height, pitch, roll); default: terrain_dataset1.npz next to this script (tools/terrain_from_poses.py, from the real car's poses); 'flat' = level car at z = 0")
ap.add_argument("--truth-tf", action="store_true")
ap.add_argument("--rendermode", default="")
ap.add_argument("--step-mode", choices=["orchestrator", "play"], default="play")
ap.add_argument("--subframes", type=int, default=1, help="render subframes per camera frame (path tracing samples)")
ap.add_argument("--people", nargs="*", default=[], help="animated people crossing the track: s[:side_m[:speed[:wait]]] each, or stand@s[:hold_s[:leave_side_m]] (people.py)")
ap.add_argument("--people-style", default="rl", choices=["rl", "biped"])
ap.add_argument("--synth", type=int, default=0, help="write N synthetic training frames instead of running the car (synth.py)")
ap.add_argument("--synth-out", default="C:/Users/cngam/isaac_assets/synth")
ap.add_argument("--replay", default="", help="JSON [[name, x, y, yaw_rad], ...] of base_link poses (e.g. the real car's): "
                "render the camera at each, save NAME.jpg (+ NAME.png pinhole depth, mm) into --replay-out, then exit")
ap.add_argument("--replay-out", default="C:/Users/cngam/isaac_assets/replay")
# night camera. The splat already IS the night (built from the car's own night frames): at the real car's poses the
# line finder sees nearly what it sees on the real frames (U-turn: white-line px 455 vs 650, no line in 7% vs 3%,
# 2026-12-08). --night-contrast < 1 makes a darker night: paint closer to the floor (I' = m + c (I - m), m = the
# image median) plus sensor grain. 0.6 + 5: no white line in 33% of the U-turn frames, like the 12-08 night runs.
ap.add_argument("--night-contrast", type=float, default=1.0)
ap.add_argument("--depth-support", type=int, default=1, help="1: drop depth points floating in the air (depth_support.py)")
ap.add_argument("--night-noise", type=float, default=0.0, help="grain sigma (8-bit levels)")
ap.add_argument("--max-frames", type=int, default=0, help="stop after this many camera frames (tests)")
ap.add_argument("--save-frames", default="", help="folder: save camera frames (debug, videos: tools/run_video.py)")
ap.add_argument("--save-every", type=int, default=30, help="with --save-frames: every Nth frame (depth only at 30+)")
a, _ = ap.parse_known_args()

if a.domain == 26 and not a.real_car_domain:
    sys.exit("ROS_DOMAIN_ID 26 is the real car's: refused (use --real-car-domain only when asked to connect to the car)")
os.environ["ROS_DOMAIN_ID"] = str(a.domain)
# Jazzy (Isaac on Windows otherwise falls back to its internal Humble) on rmw_zenoh_cpp through the router that
# run_setting.sh starts in WSL on 127.0.0.1:7447. Fast DDS can't link Windows and WSL here: mirrored networking
# gives WSL no address of its own, and Fast DDS drops loopback locators of a participant on another host (machine
# id differs). Zenoh is plain TCP to the router; loopback only, no multicast scouting, so nothing reaches the LAN.
os.environ["ROS_DISTRO"] = "jazzy"
os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"
os.environ["ZENOH_CONFIG_OVERRIDE"] = 'connect/endpoints=["tcp/127.0.0.1:7447"];listen/endpoints=["tcp/127.0.0.1:0"];scouting/multicast/enabled=false'

# ---------------- the OAK-D Pro W color camera (its factory calibration, from the car's camera_info) ----------------
W, H = 640, 400
K = np.array([[283.9478759765625, 0, 322.79638671875], [0, 283.9478759765625, 197.9774627685547], [0, 0, 1]])
D = np.array([0.7116734981536865, -0.07642339169979095, -0.00010371751704951748, 4.005104710813612e-05,
              -0.011761089786887169, 1.0507802963256836, 0.060892123728990555, -0.04389316216111183])  # k1 k2 p1 p2 k3 k4 k5 k6

def undistort_pts(uv):
    """pixel -> normalized pinhole coords for the rational model. The factory model has a pole near r = 2.45 and its
    distorted radius peaks at 1.15, short of the image corners (1.33): it is only calibrated out to ~127 deg
    horizontally. So the ray angle theta(rd) is taken from the model where it is monotonic (rd <= 97% of the peak)
    and continued linearly beyond it, giving the corners ~150 deg diagonal (the OAK-D Pro W's spec). Tangential terms
    (p1, p2 ~ 1e-4) are removed with a small correction."""
    k1, k2, p1, p2, k3, k4, k5, k6 = D
    xd = (uv[:, 0] - K[0, 2]) / K[0, 0]; yd = (uv[:, 1] - K[1, 2]) / K[1, 1]
    r = np.linspace(0, 2.4, 24001); r2 = r * r
    rd = r * (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
    n = int(np.argmax(np.diff(rd) <= 0)) or len(rd) - 1
    keep = rd[:n] <= 0.97 * rd[:n].max()
    r, rd = r[:n][keep], rd[:n][keep]
    th = np.arctan(r)
    slope = (th[-1] - th[-200]) / (rd[-1] - rd[-200])            # d theta / d rd at the end of the valid part
    x, y = xd, yd
    for _ in range(2):
        q2 = x * x + y * y
        tx = 2 * p1 * x * y + p2 * (q2 + 2 * x * x); ty = p1 * (q2 + 2 * y * y) + 2 * p2 * x * y
        ux, uy = xd - tx, yd - ty
        rdist = np.hypot(ux, uy)
        theta = np.where(rdist <= rd[-1], np.interp(rdist, rd, th), th[-1] + slope * (rdist - rd[-1]))
        theta = np.minimum(theta, np.radians(85.0))
        sc = np.where(rdist > 1e-12, np.tan(theta) / np.maximum(rdist, 1e-12), 1.0)
        x, y = ux * sc, uy * sc
    return np.stack([x, y], 1)

uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
XN = undistort_pts(np.stack([uu.ravel(), vv.ravel()], 1))          # every OAK pixel -> pinhole direction
half_x = np.abs(XN[:, 0]).max() * 1.01; half_y = np.abs(XN[:, 1]).max() * 1.01
RW = a.render_w; RF = RW / (2 * half_x); RH = int(math.ceil(2 * half_y * RF / 2) * 2)
MX = (XN[:, 0] * RF + RW / 2 - 0.5).reshape(H, W).astype(np.float32)   # where each OAK pixel samples the render
MY = (XN[:, 1] * RF + RH / 2 - 0.5).reshape(H, W).astype(np.float32)
# The real OAK's depth aligned to RGB is a PINHOLE image with the RGB K (no distortion), unlike the RGB itself:
# on 40 dataset1 depth frames the floor read with K alone is flat (94% within 1.5 cm, edges 0.0 cm) and read through
# the lens model it bows (38%, edges -2.5 cm). The stack (obstacle_node, costmap) uses K alone. So the published depth
# is resampled from the render to the K pinhole; the lens-warped depth stays for synth.py's labels.
_un, _vn = (uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]
assert np.abs(_un).max() < half_x and np.abs(_vn).max() < half_y, "render FOV too small for the pinhole depth"
MXP = (_un * RF + RW / 2 - 0.5).astype(np.float32); MYP = (_vn * RF + RH / 2 - 0.5).astype(np.float32)
x0i = np.clip(np.floor(MX).astype(np.int32), 0, RW - 2); y0i = np.clip(np.floor(MY).astype(np.int32), 0, RH - 2)
fx_, fy_ = (MX - x0i)[..., None], (MY - y0i)[..., None]
xn_i = np.clip(np.rint(MX).astype(np.int32), 0, RW - 1); yn_i = np.clip(np.rint(MY).astype(np.int32), 0, RH - 1)
print(f"OAK lens: {W}x{H}, render {RW}x{RH} pinhole f={RF:.1f}px (FOV {2*math.degrees(math.atan(half_x)):.0f} x {2*math.degrees(math.atan(half_y)):.0f} deg)")

# ---- floor depth (--depth floor) ----
# The splat's rendered depth is too noisy on the flat floor for the car's floor fit (obstacle_node.fit_floor: 40% of
# points within 1.5 cm of a plane): measured 27%, std 4.3 cm, and rays through thin splat reach 0.5 m below the floor.
# The OAK's stereo depth on that floor works on the car, so pixels whose splat point is below --floor-band above the
# ground plane (or missing) get the exact depth of the ground plane (base_link z = 0; the sim car drives on a flat
# plane) plus stereo noise. Everything standing up (cones, chairs, people, walls) keeps the splat depth.
# depth here is z along the optical axis: point = z * (xn, yn, 1); its height = cam_z - z * (yn cos(pitch) + sin(pitch))
_YN = _vn                                  # depth pixels are K-pinhole (see MXP)
FLOOR_DEN = _YN * math.cos(a.cam_pitch) + math.sin(a.cam_pitch)
FLOOR_Z = np.where(FLOOR_DEN > 1e-3, a.cam_z / np.maximum(FLOOR_DEN, 1e-3), np.inf)
STEREO_K = 0.1 / (283.95 * 0.075)          # OAK-D Pro W: sigma_z = z^2 * 0.1 px / (f 284 px * baseline 7.5 cm)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depth_support import DepthSupport
support = DepthSupport(K, H, W, a.cam_z, a.cam_pitch)

def floor_depth(dm, rng):
    floor = (FLOOR_Z < 12.0) & (~np.isfinite(dm) | (dm <= 0.05) | (a.cam_z - dm * FLOOR_DEN < a.floor_band))
    z = np.where(floor, FLOOR_Z + rng.normal(0, 1, dm.shape) * STEREO_K * FLOOR_Z ** 2, dm)
    return z, floor

def warp_rgb(img):
    a00 = img[y0i, x0i].astype(np.float32); a01 = img[y0i, x0i + 1]; a10 = img[y0i + 1, x0i]; a11 = img[y0i + 1, x0i + 1]
    return ((a00 * (1 - fx_) + a01 * fx_) * (1 - fy_) + (a10 * (1 - fx_) + a11 * fx_) * fy_).astype(np.uint8)

def warp_depth(dep):
    return dep[yn_i, xn_i]

# ---------------- Isaac Sim ----------------
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})
import carb, omni.usd
import omni.replicator.core as rep
from isaacsim.core.utils import extensions
from pxr import Gf, Sdf, Usd, UsdGeom
extensions.enable_extension("isaacsim.ros2.bridge")
app.update()
import rclpy
from rclpy.utilities import get_rmw_implementation_identifier as _rmw_id
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage

ctx = omni.usd.get_context()
ctx.open_stage(a.scene)
for _ in range(20): app.update()
stage = ctx.get_stage()
car_prim = stage.GetPrimAtPath(a.car_prim)
if not car_prim.IsValid(): sys.exit(f"no car prim {a.car_prim} in {a.scene}")
if a.rendermode: carb.settings.get_settings().set("/rtx/rendermode", a.rendermode)
print("rendermode:", carb.settings.get_settings().get("/rtx/rendermode"))

# car pose = base_link (rear axle middle) in the world; the splat model's origin is base_to_model ahead of it
xf = UsdGeom.Xformable(car_prim)
xf.ClearXformOpOrder()
op_t = xf.AddTranslateOp(); op_r = xf.AddRotateZOp(); op_pitch = xf.AddRotateYOp(); op_roll = xf.AddRotateXOp()

# ---- terrain: the scanned courtyard floor is not the flat z = 0 plane. From the real car's own poses (dataset1):
# ground height p5..p95 -2.5..+4.5 cm, pitch -0.8..+1.6 deg, roll -2.8..+2.0 deg. A level car at z = 0 saw the floor
# ~2 deg tilted and up to 7 cm off, which moves the track lines in the image and broke the stack's floor fit.
TERRAIN = None
_tp = a.terrain or os.path.join(os.path.dirname(os.path.abspath(__file__)), "terrain_dataset1.npz")
if a.terrain != "flat" and os.path.exists(_tp):
    _t = np.load(_tp)
    TERRAIN = (_t["origin"].astype(float), float(_t["cell"]), _t["abc"].astype(float))
    print(f"terrain: {os.path.basename(_tp)} {TERRAIN[2].shape[1]}x{TERRAIN[2].shape[0]} cells of {TERRAIN[1]} m", flush=True)
else:
    print("terrain: flat (z = 0, level)", flush=True)

def ground(x, y, yaw):
    """-> (z, pitch nose-up rad, roll left-up rad) of the ground at (x, y) for heading yaw."""
    if TERRAIN is None: return 0.0, 0.0, 0.0
    o, c, abc = TERRAIN
    i = int(np.clip(round((x - o[0]) / c), 0, abc.shape[1] - 1)); j = int(np.clip(round((y - o[1]) / c), 0, abc.shape[0] - 1))
    ga, gb, gc = abc[j, i]
    z = gc + ga * (x - (o[0] + i * c)) + gb * (y - (o[1] + j * c))
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    return z, math.atan(ga * cy_ + gb * sy_), math.atan(-ga * sy_ + gb * cy_)
# camera on the car: base_link -> oak (x, z, pitch down); USD cameras look down -Z with +Y up
cam = UsdGeom.Camera.Define(stage, Sdf.Path(a.car_prim).AppendChild("OakCam"))
cam.CreateFocalLengthAttr(10.0)
cam.CreateHorizontalApertureAttr(10.0 * RW / RF); cam.CreateVerticalApertureAttr(10.0 * RH / RF)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.03, 200.0))
cxf = UsdGeom.Xformable(cam.GetPrim()); cxf.ClearXformOpOrder()
cxf.AddTranslateOp().Set(Gf.Vec3d(a.cam_x - a.base_to_model, 0.0, a.cam_z))
# oak axes (x fwd, y left, z up) pitched down by cam_pitch; USD camera: -Z = forward, +Y = up
#   rotate so camera -Z -> +X (forward): rotateY(-90) then rotateX(90)... done as one matrix
pc, ps = math.cos(a.cam_pitch), math.sin(a.cam_pitch)
fwd = np.array([pc, 0, -ps]); up = np.array([ps, 0, pc]); right = np.cross(fwd, up)   # in car-model coords
Rcam = np.stack([right, up, -fwd], 1)                       # columns: camera X, Y, Z in car coords
m = Gf.Matrix4d(1.0); m.SetRotateOnly(Gf.Matrix3d(*Rcam.T.ravel().tolist()))
cxf.AddTransformOp().Set(m)

rp = rep.create.render_product(str(cam.GetPath()), (RW, RH))
ann_rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda"); ann_rgb.attach(rp)
ann_dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cuda"); ann_dep.attach(rp)

# ---- the lens warp on the GPU (only the finished 640x400 images come back to the CPU) ----
import warp as wp
wp.init()
_mx = wp.array(MX, dtype=wp.float32, device="cuda"); _my = wp.array(MY, dtype=wp.float32, device="cuda")

@wp.kernel
def _warp_rgb(src: wp.array3d(dtype=wp.uint8), mx: wp.array2d(dtype=wp.float32), my: wp.array2d(dtype=wp.float32),
              out: wp.array3d(dtype=wp.uint8)):
    i, j = wp.tid()
    x = mx[i, j]; y = my[i, j]
    x0 = wp.clamp(int(wp.floor(x)), 0, src.shape[1] - 2); y0 = wp.clamp(int(wp.floor(y)), 0, src.shape[0] - 2)
    fx = wp.clamp(x - float(x0), 0.0, 1.0); fy = wp.clamp(y - float(y0), 0.0, 1.0)
    for c in range(3):
        v = (float(src[y0, x0, c]) * (1.0 - fx) + float(src[y0, x0 + 1, c]) * fx) * (1.0 - fy) +             (float(src[y0 + 1, x0, c]) * (1.0 - fx) + float(src[y0 + 1, x0 + 1, c]) * fx) * fy
        out[i, j, 2 - c] = wp.uint8(wp.clamp(v + 0.5, 0.0, 255.0))      # RGB -> BGR

@wp.kernel
def _warp_depth(src: wp.array2d(dtype=wp.float32), mx: wp.array2d(dtype=wp.float32), my: wp.array2d(dtype=wp.float32),
                out: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    x = wp.clamp(int(mx[i, j] + 0.5), 0, src.shape[1] - 1); y = wp.clamp(int(my[i, j] + 0.5), 0, src.shape[0] - 1)
    out[i, j] = src[y, x]

_out_rgb = wp.zeros((H, W, 3), dtype=wp.uint8, device="cuda"); _out_dep = wp.zeros((H, W), dtype=wp.float32, device="cuda")
_mxp = wp.array(MXP, dtype=wp.float32, device="cuda"); _myp = wp.array(MYP, dtype=wp.float32, device="cuda")
_out_depp = wp.zeros((H, W), dtype=wp.float32, device="cuda")
_last = {}

def gpu_frame():
    """-> (bgr uint8 HxWx3, depth m float32 HxW) through the OAK lens, or None before the first frame."""
    r = ann_rgb.get_data(); d = ann_dep.get_data()
    if r is None or d is None or r.shape[0] == 0: return None
    r3 = r if r.shape[2] == 3 else wp.array(ptr=r.ptr, dtype=wp.uint8, shape=(r.shape[0], r.shape[1], 3),
                                            strides=(r.strides[0], r.strides[1], r.strides[2]), device="cuda")
    d2 = d if len(d.shape) == 2 else d.reshape((d.shape[0], d.shape[1]))
    wp.launch(_warp_rgb, dim=(H, W), inputs=[r3, _mx, _my, _out_rgb], device="cuda")
    wp.launch(_warp_depth, dim=(H, W), inputs=[d2, _mx, _my, _out_dep], device="cuda")
    _last["d2"] = d2
    return _out_rgb.numpy(), _out_dep.numpy()

def depth_pinhole():
    """-> depth m float32 HxW as the real OAK publishes it: K pinhole, aligned to RGB (call after gpu_frame)."""
    wp.launch(_warp_depth, dim=(H, W), inputs=[_last["d2"], _mxp, _myp, _out_depp], device="cuda")
    return _out_depp.numpy()


# ---------------- start pose ----------------
def centerline():
    cy = a.courtyard or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "courtyard.npz")
    z = np.load(cy); A = json.load(open(a.courtyard_align))["courtyard_to_world"]
    return (np.array(A["R"]) @ z["center"].T).T + np.array(A["t"])

def start_pose():
    if a.start:
        x, y, yd = map(float, a.start.split(",")); return x, y, math.radians(yd)
    C = centerline()
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
    i = int(np.searchsorted(s, a.start_s % s[-1])); j = min(i + 3, len(C) - 1)
    return float(C[i, 0]), float(C[i, 1]), math.atan2(C[j, 1] - C[i, 1], C[j, 0] - C[i, 0])

x, y, yaw = start_pose()
car = {"x": x, "y": y, "yaw": yaw, "v": 0.0, "steer": 0.0, "stalled": False,
       "ox": 0.0, "oy": 0.0, "oyaw": 0.0}          # wheel-odometry pose (vesc_to_odom integrates its own)
cmd = {"v": 0.0, "steer": 0.0, "t": 0.0}
lock = threading.Lock()
print(f"start: base_link at ({x:.2f}, {y:.2f}) yaw {math.degrees(yaw):.0f} deg")

def place_car():
    c, s_ = math.cos(car["yaw"]), math.sin(car["yaw"])
    mx_, my_ = car["x"] + a.base_to_model * c, car["y"] + a.base_to_model * s_
    gz, car["pitch"], car["roll"] = ground(mx_, my_, car["yaw"])
    op_t.Set(Gf.Vec3d(mx_, my_, gz))
    op_r.Set(math.degrees(car["yaw"]))
    op_pitch.Set(-math.degrees(car["pitch"]))        # USD rotateY(+) puts the nose down
    op_roll.Set(math.degrees(car["roll"]))

place_car()

people = None
if a.people:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import people as people_mod
    people = people_mod.People(stage, a.people, centerline(), style=a.people_style)
    print(f"people: {len(a.people)} on the track at s = {[float(p.replace('stand@', '').split(':')[0]) for p in a.people]}")
ppl_pos = []

# ---------------- ROS ----------------
rclpy.init()
node = rclpy.create_node("robocar_isaac")
print(f"ROS: {os.environ.get('ROS_DISTRO')} / {_rmw_id()} / domain {os.environ['ROS_DOMAIN_ID']}", flush=True)
if _rmw_id() != "rmw_zenoh_cpp": sys.exit(f"wrong RMW {_rmw_id()}: the sim stack in WSL uses rmw_zenoh_cpp")
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
RGB_FRAME, IMU_FRAME = "oak_rgb_camera_optical_frame", "oak_imu_frame"
pub_rgb = node.create_publisher(Image, "oak/rgb/image_raw", qos_profile_sensor_data)
pub_info = node.create_publisher(CameraInfo, "oak/rgb/camera_info", qos_profile_sensor_data)
pub_dep = node.create_publisher(Image, "oak/stereo/image_raw", qos_profile_sensor_data)
pub_dinfo = node.create_publisher(CameraInfo, "oak/stereo/camera_info", qos_profile_sensor_data)
pub_imu = node.create_publisher(Imu, "oak/imu/data", qos_profile_sensor_data)
pub_odom = node.create_publisher(Odometry, "odom", 10)
pub_truth = node.create_publisher(Odometry, "sim/ground_truth", 10)
pub_status = node.create_publisher(String, "sim/status", 10)
pub_tf = node.create_publisher(TFMessage, "/tf", 50)
pub_filt = node.create_publisher(Odometry, "odometry/filtered", 10) if a.truth_tf else None

def quat_rpy(r, p, yw):
    cr, sr, cp, sp, cy_, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(yw / 2), math.sin(yw / 2)
    return (sr * cp * cy_ - cr * sp * sy, cr * sp * cy_ + sr * cp * sy, cr * cp * sy - sr * sp * cy_, cr * cp * cy_ + sr * sp * sy)

def static_tfs():
    out = []
    for parent, child, xyz, rpy in (("base_link", "oak", (a.cam_x, 0.0, a.cam_z), (0, a.cam_pitch, 0)),
                                    ("oak", RGB_FRAME, (0, 0, 0), (-math.pi / 2, 0, -math.pi / 2)),
                                    ("oak", IMU_FRAME, (0, 0, 0), (0, 0, 0))):
        t = TransformStamped(); t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
        (t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w) = quat_rpy(*rpy)
        out.append(t)
    return TFMessage(transforms=out)

node.create_publisher(TFMessage, "/tf_static", latched).publish(static_tfs())

def on_cmd(m):
    with lock:
        cmd["v"], cmd["steer"], cmd["t"] = float(m.drive.speed), float(m.drive.steering_angle), time.monotonic()
node.create_subscription(AckermannDriveStamped, "ackermann_cmd", on_cmd, 10)
quit_req = threading.Event()   # /sim/shutdown (true): close cleanly, for scripted runs (run_setting.sh)
node.create_subscription(Bool, "sim/shutdown", lambda m: quit_req.set() if m.data else None, 10)

def caminfo(stamp):
    i = CameraInfo(); i.header.stamp, i.header.frame_id = stamp, RGB_FRAME
    i.width, i.height, i.distortion_model = W, H, "rational_polynomial"
    i.d = D.tolist(); i.k = K.ravel().tolist(); i.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
    i.p = [K[0, 0], 0.0, K[0, 2], 0.0, 0.0, K[1, 1], K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
    return i

ex = SingleThreadedExecutor(); ex.add_node(node)
threading.Thread(target=ex.spin, daemon=True).start()

# ---------------- physics (own thread, 200 Hz, wall clock: the stack runs in real time) ----------------
stop = threading.Event()
rng = np.random.default_rng(7)
gyro_bias = rng.normal(0, 0.002, 3)

def odom_msg(frame, child, x_, y_, yaw_, v_, w_, stamp):
    o = Odometry(); o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, frame, child
    o.pose.pose.position.x, o.pose.pose.position.y = x_, y_
    o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(yaw_ / 2), math.cos(yaw_ / 2)
    o.twist.twist.linear.x, o.twist.twist.angular.z = v_, w_
    return o

def physics():
    dt = 0.005; k = 0; t_next = time.monotonic(); prev_v = 0.0; hist = []
    while not stop.is_set():
        now = time.monotonic()
        with lock:
            cv, cs, ct = cmd["v"], cmd["steer"], cmd["t"]
        cmd_s_now = min(max(cs, -a.steer_right), a.steer_left)   # vesc_to_odom uses the servo COMMAND
        if now - ct > 0.5: cv = 0.0                      # no command: the VESC times out and stops
        hist.append((now, cs))
        while len(hist) > 2 and hist[1][0] <= now - a.servo_dead: hist.pop(0)
        cs = hist[0][1] if hist[0][0] <= now - a.servo_dead else 0.0   # the servo acts on the command servo_dead ago
        cs = min(max(cs, -a.steer_right), a.steer_left)  # servo end stops
        car["steer"] += float(np.clip(cs - car["steer"], -a.servo_rate * dt, a.servo_rate * dt))
        target = cv
        car["stalled"] = abs(cv) < a.stall and cv != 0.0
        if car["stalled"]: target = 0.0                  # sensorless motor: too little speed -> it stalls
        car["v"] += (target - car["v"]) * min(1.0, dt / a.speed_tau)
        w = car["v"] * math.tan(car["steer"]) / a.wheelbase
        car["x"] += car["v"] * math.cos(car["yaw"] + w * dt / 2) * dt
        car["y"] += car["v"] * math.sin(car["yaw"] + w * dt / 2) * dt
        car["yaw"] += w * dt
        # wheel odometry as vesc_to_odom: measured motor speed, angular rate from the SERVO COMMAND
        vo = car["v"] * a.odom_scale; wo = vo * math.tan(cmd_s_now) / a.wheelbase
        car["oyaw"] += wo * dt
        car["ox"] += vo * math.cos(car["oyaw"]) * dt; car["oy"] += vo * math.sin(car["oyaw"]) * dt
        st = node.get_clock().now().to_msg()
        if k % 2 == 0:                                   # IMU 100 Hz
            acc_long = (car["v"] - prev_v) / (2 * dt); prev_v = car["v"]
            # oak frame = base_link pitched down by cam_pitch: rotate (a_long, a_lat, g) into it
            # + gravity through the car's tilt on the terrain (the accelerometer reads +g along world up)
            p_, r_ = car.get("pitch", 0.0), car.get("roll", 0.0)
            ax_ = acc_long + 9.81 * math.sin(p_)
            ay_ = car["v"] * w + 9.81 * math.sin(r_) * math.cos(p_)
            az_ = 9.81 * math.cos(p_) * math.cos(r_)
            pc_, ps_ = math.cos(a.cam_pitch), math.sin(a.cam_pitch)
            ax_o, az_o = pc_ * ax_ - ps_ * az_, ps_ * ax_ + pc_ * az_
            gx_o, gz_o = -ps_ * w, pc_ * w
            im = Imu(); im.header.stamp, im.header.frame_id = st, IMU_FRAME
            g = np.array([gx_o, 0.0, gz_o]) + gyro_bias + rng.normal(0, 0.003, 3)
            acc = np.array([ax_o, ay_, az_o]) + rng.normal(0, 0.03, 3)
            im.angular_velocity.x, im.angular_velocity.y, im.angular_velocity.z = map(float, g)
            im.linear_acceleration.x, im.linear_acceleration.y, im.linear_acceleration.z = map(float, acc)
            im.orientation_covariance[0] = -1.0
            pub_imu.publish(im)
        if k % 4 == 0:                                   # odometry 50 Hz
            pub_odom.publish(odom_msg("odom", "base_link", car["ox"], car["oy"], car["oyaw"], vo, wo, st))
            pub_truth.publish(odom_msg("world", "base_link", car["x"], car["y"], car["yaw"], car["v"], w, st))
            if a.truth_tf:
                pub_filt.publish(odom_msg("odom", "base_link", car["x"], car["y"], car["yaw"], car["v"], w, st))
                t = TransformStamped(); t.header.stamp, t.header.frame_id, t.child_frame_id = st, "odom", "base_link"
                t.transform.translation.x, t.transform.translation.y = car["x"], car["y"]
                t.transform.rotation.z, t.transform.rotation.w = math.sin(car["yaw"] / 2), math.cos(car["yaw"] / 2)
                pub_tf.publish(TFMessage(transforms=[t]))
        k += 1; t_next += dt
        time.sleep(max(0.0, t_next - time.monotonic()))

threading.Thread(target=physics, daemon=True).start()

# ---------------- camera loop (main thread: Isaac renders here) ----------------
for _ in range(10): app.update()
frames, empty, t0, last_status = 0, 0, time.monotonic(), time.monotonic()
tim = []
t_ppl = t0
if a.step_mode == "play":
    if people: people.timeline_setup()
    import omni.timeline; carb.settings.get_settings().set("/omni/replicator/captureOnPlay", True); omni.timeline.get_timeline_interface().play()
if a.save_frames: os.makedirs(a.save_frames, exist_ok=True)
if a.synth:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import synth
    z_ = np.load(a.courtyard or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "courtyard.npz"))
    stop.set()                                       # no physics thread: the generator places the car itself
    synth.run(a.synth, a.synth_out, app=app, stage=stage, car=car, place_car=place_car, gpu_frame=gpu_frame, XN=XN,
              W=W, H=H, cam_x=a.cam_x, cam_z=a.cam_z, cam_pitch=a.cam_pitch, centerline=centerline(),
              half_width=float(z_["half_width"]), people=people)
    ex.shutdown(timeout_sec=1.0); node.destroy_node(); rclpy.try_shutdown(); app.close(); sys.exit(0)
if a.replay:                                         # same views as the real camera: sim vs real side by side
    import cv2
    stop.set(); os.makedirs(a.replay_out, exist_ok=True)
    poses = json.load(open(a.replay))
    for name, px_, py_, pyaw in poses:
        car["x"], car["y"], car["yaw"], car["v"] = float(px_), float(py_), float(pyaw), 0.0
        place_car()
        for _ in range(4): app.update()
        got = gpu_frame()
        if got is None: continue
        bgr, _ = got
        dm, _ = floor_depth(depth_pinhole(), rng) if a.depth == "floor" else (depth_pinhole(), None)
        cv2.imwrite(os.path.join(a.replay_out, f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(a.replay_out, f"{name}.png"),
                    np.where(np.isfinite(dm) & (dm > 0.05) & (dm < 12.0), dm * 1000, 0).astype(np.uint16))
    print(f"replay: {len(poses)} poses -> {a.replay_out}", flush=True)
    ex.shutdown(timeout_sec=1.0); node.destroy_node(); rclpy.try_shutdown(); app.close(); sys.exit(0)
try:
    while app.is_running() and not quit_req.is_set():
        tf0 = time.monotonic()
        place_car()
        if people:
            ppl_pos = people.update(tf0 - t0, tf0 - t_ppl, (car["x"], car["y"])); t_ppl = tf0
        T = [time.perf_counter()]
        if a.step_mode == "orchestrator": rep.orchestrator.step(rt_subframes=a.subframes, pause_timeline=False)
        else: app.update()
        T.append(time.perf_counter())
        stamp = node.get_clock().now().to_msg()
        got = gpu_frame()
        if got is None:
            empty += 1
            if empty > 50: sys.exit("camera gives no images (50 empty frames)")
            continue
        bgr, dm = got
        if a.night_contrast != 1.0 or a.night_noise > 0:
            f_ = bgr.astype(np.float32); m_ = float(np.median(f_))
            f_ = m_ + a.night_contrast * (f_ - m_)
            if a.night_noise > 0:
                f_ += rng.normal(0, a.night_noise, f_.shape[:2]).astype(np.float32)[..., None] + \
                    rng.normal(0, a.night_noise * 0.5, f_.shape).astype(np.float32)
            bgr = np.clip(f_, 0, 255).astype(np.uint8)
        dm = depth_pinhole()
        T.append(time.perf_counter())
        T.append(time.perf_counter())
        floor_px = None
        if a.depth == "floor":
            dm, floor_px = floor_depth(dm, rng)
        if a.depth_support:
            dm, n_float = support(dm)
        noise = rng.normal(0, 0.003, dm.shape)
        if floor_px is not None: noise[floor_px] = 0.0          # floor pixels already carry stereo noise
        dm = np.where(np.isfinite(dm) & (dm > 0.05) & (dm < 12.0), dm * (1 + noise), 0)
        dmm = (dm * 1000).astype(np.uint16)
        # the OAK filters its depth on the device (oak_node: HIGH_DENSITY preset = 7x7 median). Without it the splat's
        # floaters (faint Gaussians hanging along the recording camera's path, i.e. on the car's line) came through as
        # isolated points 0.1-0.6 m up, which the costmap piled into obstacles until the car was boxed in (smoke run).
        if a.depth_median:
            import cv2
            for _ in range(2 if a.depth_median == 7 else 1):
                dmm = cv2.medianBlur(dmm, min(a.depth_median, 5))
            # stereo error is spatially correlated (subpixel disparity error varies smoothly), so on the real car it
            # survives the median: the dataset1 floor reads ~94% within 1.5 cm of a plane. Add it after the median:
            # a coarse random field (patches ~16 px) upsampled, sigma_z = STEREO_K z^2 (OAK-D Pro W stereo geometry).
            field = cv2.resize(rng.normal(0, 1, (H // 16 + 1, W // 16 + 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
            zf = dmm.astype(np.float32) / 1000.0
            dmm = np.where(dmm > 0, np.clip((zf + field * STEREO_K * zf * zf) * 1000.0, 1, 65535), 0).astype(np.uint16)
        T.append(time.perf_counter())
        info = caminfo(stamp)
        img = Image(height=H, width=W, encoding="bgr8", step=W * 3, data=bgr.tobytes()); img.header = info.header
        dimg = Image(height=H, width=W, encoding="16UC1", step=W * 2, data=dmm.tobytes()); dimg.header = info.header
        pub_info.publish(info); pub_rgb.publish(img); pub_dinfo.publish(info); pub_dep.publish(dimg)
        T.append(time.perf_counter()); tim.append(np.diff(T) * 1000)
        frames += 1
        if a.max_frames and frames >= a.max_frames: break
        if a.save_frames and (frames % a.save_every == 1 % a.save_every or a.max_frames):
            from PIL import Image as PI
            PI.fromarray(bgr[..., ::-1]).save(os.path.join(a.save_frames, f"cam_{frames:05d}_{stamp.sec}.{stamp.nanosec:09d}.jpg"), quality=85)
            if a.save_every >= 30:
                PI.fromarray((np.clip(dm / 6.0, 0, 1) * 255).astype(np.uint8)).save(os.path.join(a.save_frames, f"depth_{frames:05d}.png"))
        if time.monotonic() - last_status > 1.0:
            fps = frames / (time.monotonic() - t0)
            pub_status.publish(String(data=json.dumps({"fps": round(fps, 1), "v": round(car["v"], 3), "steer": round(car["steer"], 3),
                                                       "stalled": car["stalled"], "x": round(car["x"], 2), "y": round(car["y"], 2),
                                                       "depth_valid_pct": round(100 * float((dmm > 0).mean()), 1),
                                                       "depth_floor_pct": round(100 * float(floor_px.mean()), 1) if floor_px is not None else None,
                                                       "people": [[round(px, 2), round(py, 2), w] for px, py, w in ppl_pos]})))
            last_status = time.monotonic()
            if frames % 150 < 31: print(f"sim: {fps:.1f} fps [render, rgb+warp, depth+warp, publish ms: {np.round(np.mean(tim[-30:], 0), 1).tolist()}], car ({car['x']:.2f}, {car['y']:.2f}) v {car['v']:.2f} steer {car['steer']:.3f}", flush=True)
        time.sleep(max(0.0, 1.0 / a.fps - (time.monotonic() - tf0)))
except KeyboardInterrupt:
    pass
finally:
    stop.set(); ex.shutdown(timeout_sec=1.0); node.destroy_node(); rclpy.try_shutdown(); app.close()
