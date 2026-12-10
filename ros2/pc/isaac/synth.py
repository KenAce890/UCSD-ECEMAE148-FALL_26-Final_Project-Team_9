"""Synthetic training frames for the obstacle model, from the Isaac Sim car's own camera (same lens, same mount).

robocar_isaac.py --synth N --synth-out DIR [--scene ..._mixed.usda] [--people ...]
For each frame: random car pose on the courtyard track (heading along the track, some lateral offset and yaw),
the scene's cone / chair splats and the people moved to random places (mostly ahead of the car, some on the
track), render, then exact labels from geometry and the rendered depth:
  racetrack  pixels whose ray hits the ground within the track's half width of the centerline, not occluded
  obstacle   pixels whose 3D point (ray x depth) lies inside a cone / chair collider box (one instance each)
  person     pixels inside a person's cylinder (r 0.3 m, 1.9 m tall)
Writes DIR/images/NNNNN.jpg (640x400 BGR like the OAK), DIR/inst/NNNNN.png (uint16 instance ids) and
DIR/meta/NNNNN.json ({id: class}). make_yolo_labels.py turns them into YOLO-seg labels (and adds the current
model's obstacle labels for things the scene has no geometry for, like the planters)."""
import json, math, os
import numpy as np
from pxr import Gf, Usd, UsdGeom

OBSTACLE, PERSON, TRACK = 0, 1, 2


def run(n, out, *, app, stage, car, place_car, gpu_frame, XN, W, H, cam_x, cam_z, cam_pitch, centerline, half_width,
        people=None, seed=11):
    rng = np.random.default_rng(seed)
    for d in ("images", "inst", "meta"): os.makedirs(os.path.join(out, d), exist_ok=True)
    C = np.asarray(centerline); seg = np.diff(np.vstack([C, C[:1]]), axis=0)
    S = np.r_[0, np.cumsum(np.hypot(*seg.T))]; LEN = S[-1]

    def at(s, lat):
        s %= LEN; i = min(int(np.searchsorted(S, s, side="right")) - 1, len(C) - 1)
        d = seg[i] / np.hypot(*seg[i]); nrm = np.array([-d[1], d[0]])
        return C[i] + d * (s - S[i]) + nrm * lat, math.atan2(d[1], d[0])

    def lateral(P):            # |distance| of ground points (N,2) to the centerline polyline
        best = np.full(len(P), np.inf)
        for i in range(len(C)):
            a_, sv = C[i], seg[i]
            t = np.clip(((P - a_) @ sv) / (sv @ sv), 0, 1)
            best = np.minimum(best, np.hypot(*(P - (a_ + t[:, None] * sv)).T))
        return best

    # movable obstacles: every /World/Objects child except the car, with its collider box
    objs = []
    for p in stage.GetPrimAtPath("/World/Objects").GetChildren():
        if p.GetName() == "Robocar": continue
        col = stage.GetPrimAtPath(p.GetPath().AppendChild("Collider"))
        xf = UsdGeom.Xformable(p); ops = {o.GetOpName(): o for o in xf.GetOrderedXformOps()}
        objs.append({"name": p.GetName(), "col": col, "t": ops.get("xformOp:translate"), "r": ops.get("xformOp:rotateZ")})
    print(f"synth: {len(objs)} movable obstacles, {len(people.ppl) if people else 0} people, {n} frames -> {out}", flush=True)
    xn = XN.reshape(H, W, 2)
    k = 0
    while k < n:
        # car pose
        s0 = rng.uniform(0, LEN); lat0 = float(np.clip(rng.normal(0, 0.25), -0.6, 0.6))
        (cx, cy), hd = at(s0, lat0)
        yaw = hd + math.radians(rng.normal(0, 12)) + (math.pi if rng.random() < 0.05 else 0.0)
        car["x"], car["y"], car["yaw"] = float(cx), float(cy), yaw
        place_car()
        # obstacles: ~60% somewhere 0.8-7 m ahead on/near the track, the rest parked far off (out of view)
        for o in objs:
            if rng.random() < 0.6:
                (ox, oy), oh = at(s0 + rng.uniform(0.8, 7.0), rng.uniform(-0.9, 0.9))
            else:
                ox, oy, oh = 1000.0 + rng.uniform(0, 50), 1000.0, 0.0
            o["t"].Set(Gf.Vec3d(float(ox), float(oy), 0.0)); o["r"].Set(float(math.degrees(oh) + rng.uniform(0, 360)))
        # people: each ~50% visible ahead (walking or standing), else far away
        ppos = []
        if people:
            for p in people.ppl:
                if rng.random() < 0.5:
                    pos, ph = at(s0 + rng.uniform(1.5, 8.0), rng.uniform(-1.8, 1.8))
                    head = ph + rng.uniform(-math.pi, math.pi)
                    p["pos"] = np.array(pos); p["state"] = "walk" if rng.random() < 0.7 else "idle"
                    people._clip(p, p["state"]); people._place(p, p["pos"], np.array([math.cos(head), math.sin(head)]))
                    ppos.append(np.array(pos))
                else:
                    p["pos"] = np.array([-1000.0, -1000.0]); people._place(p, p["pos"], np.array([1.0, 0.0]))
        for _ in range(4): app.update()                # let the renderer (and its temporal filters) settle
        got = gpu_frame()
        if got is None: continue
        bgr, dep = got
        # camera frame in the world
        c, s_ = math.cos(yaw), math.sin(yaw); pc, ps = math.cos(cam_pitch), math.sin(cam_pitch)
        fwd = np.array([c * pc, s_ * pc, -ps]); up = np.array([c * ps, s_ * ps, pc]); right = np.cross(fwd, up)
        Cw = np.array([cx + cam_x * c, cy + cam_x * s_, cam_z])
        ray = xn[..., :1] * right + xn[..., 1:] * (-up) + fwd             # per pixel, scaled so that depth = z
        inst = np.zeros((H, W), np.uint16); meta = {}
        # racetrack: ground hits within the half width, and the render sees the ground there (not occluded)
        dz = ray[..., 2]; dg = np.where(dz < -1e-3, -cam_z / np.minimum(dz, -1e-3), np.inf)
        ground = np.isfinite(dg) & (dg < 14.0) & (dep > 0.92 * dg - 0.05)
        idx = np.flatnonzero(ground)
        G = (Cw[None, :2] + ray.reshape(-1, 3)[idx, :2] * dg.ravel()[idx, None])
        on = np.zeros(H * W, bool); on[idx[lateral(G) <= half_width + 0.03]] = True
        if on.any(): inst.ravel()[on] = 1; meta[1] = TRACK
        # 3D points of every pixel with depth
        valid = np.isfinite(dep) & (dep > 0.05) & (dep < 14.0)
        P = Cw + ray * np.where(valid, dep, 0)[..., None]
        nid = 2
        for o in objs:
            M = UsdGeom.Xformable(o["col"]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            Mi = np.array(M.GetInverse())                                    # row-vector convention
            size = (o["col"].GetAttribute("size").Get() or 2.0) / 2 * 1.06
            loc = np.c_[P.reshape(-1, 3), np.ones(H * W)] @ Mi
            hit = valid.ravel() & np.all(np.abs(loc[:, :3]) <= size, 1)
            if hit.sum() > 30: inst.ravel()[hit] = nid; meta[nid] = OBSTACLE; nid += 1
        pid = 100
        for pos in ppos:
            r = np.hypot(P[..., 0] - pos[0], P[..., 1] - pos[1])
            hit = valid & (r < 0.3) & (P[..., 2] > -0.05) & (P[..., 2] < 1.9)
            if hit.sum() > 30: inst[hit] = pid; meta[pid] = PERSON; pid += 1
        from PIL import Image as PI
        PI.fromarray(bgr[..., ::-1]).save(os.path.join(out, "images", f"{k:05d}.jpg"), quality=92)
        PI.fromarray(inst).save(os.path.join(out, "inst", f"{k:05d}.png"))
        json.dump({"classes": {str(i): c_ for i, c_ in meta.items()}, "car": [cx, cy, yaw], "s": s0},
                  open(os.path.join(out, "meta", f"{k:05d}.json"), "w"))
        k += 1
        if k % 50 == 0: print(f"synth: {k}/{n}", flush=True)
