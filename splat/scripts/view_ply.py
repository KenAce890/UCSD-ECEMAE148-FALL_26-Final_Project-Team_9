"""Browser viewer for a metric splat PLY: loads the .ply with plain gsplat and streams renders to viser.
usage: view_ply.py METRIC_PLY [TRANSFORMS_JSON] [--port 8080]
Open http://localhost:PORT in a browser (works from Windows when this runs in WSL).
Mouse: drag to orbit, right-drag to pan, scroll to zoom, WASD/QE to fly. The 'car pose' slider jumps to a captured frame."""
import sys, os, time, json, argparse
import numpy as np, torch, viser
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply
from gsplat import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("transforms", nargs="?"); ap.add_argument("--port", type=int, default=8080)
a = ap.parse_args()

dev = "cuda"
v = read_ply(a.ply)
f = lambda names: torch.tensor(np.stack([v[n] for n in names], -1), device=dev)
means = f(["x", "y", "z"])
quats = torch.nn.functional.normalize(f(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=-1)
scales = torch.exp(f(["scale_0", "scale_1", "scale_2"]))
opac = torch.sigmoid(torch.tensor(v["opacity"], device=dev))
rest = sorted([n for n in v.dtype.names if n.startswith("f_rest_")], key=lambda n: int(n.split("_")[-1]))
sh = torch.cat([f(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :], f(rest).reshape(-1, 3, len(rest) // 3).transpose(1, 2)], 1)
deg = int(np.sqrt(sh.shape[1])) - 1
print(f"loaded {len(v)} gaussians (SH degree {deg}) from {a.ply}")

poses = []  # car camera poses, OpenCV c2w
if a.transforms:
    meta = json.load(open(a.transforms))
    poses = [np.array(fr["transform_matrix"]) @ np.diag([1, -1, -1, 1]) for fr in meta["frames"]]

def mat_to_wxyz(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])

def wxyz_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

server = viser.ViserServer(port=a.port)
server.scene.set_up_direction("+z")
res = server.gui.add_slider("render width (px)", min=320, max=1920, step=160, initial_value=960)
pose_slider = server.gui.add_slider("car pose (frame)", min=0, max=max(len(poses) - 1, 1), step=1, initial_value=0) if poses else None
info = server.gui.add_markdown(f"**{len(v):,} Gaussians** · meters · +z up · floor z=0")

def goto_pose(client, i):
    c2w = poses[i]
    client.camera.wxyz = mat_to_wxyz(c2w[:3, :3])
    client.camera.position = c2w[:3, 3]
    client.camera.fov = 2 * np.arctan(meta["h"] / 2 / meta["fl_y"])   # vertical FOV of the car camera

@server.on_client_connect
def _(client):
    if poses: goto_pose(client, 0)

if pose_slider is not None:
    @pose_slider.on_update
    def _(_):
        for c in server.get_clients().values(): goto_pose(c, int(pose_slider.value))

last = {}
while True:
    for cid, client in list(server.get_clients().items()):
        cam = client.camera
        key = (tuple(np.round(cam.wxyz, 5)), tuple(np.round(cam.position, 4)), round(cam.fov, 4), round(cam.aspect, 3), res.value)
        if last.get(cid) == key: continue
        last[cid] = key
        W = int(res.value); H = max(16, int(W / cam.aspect))
        fy = H / 2 / np.tan(cam.fov / 2)
        K = torch.tensor([[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]], device=dev, dtype=torch.float32)
        c2w = np.eye(4); c2w[:3, :3] = wxyz_to_mat(cam.wxyz); c2w[:3, 3] = cam.position
        view = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
        with torch.no_grad():
            img, _, _ = rasterization(means, quats, scales, opac, sh, view, K[None], W, H, sh_degree=deg, near_plane=0.01)
        client.scene.set_background_image((img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), format="jpeg", jpeg_quality=85)
    time.sleep(0.01)
