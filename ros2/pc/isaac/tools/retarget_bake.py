"""Bake Isaac's biped walk / idle clips onto the 6.2 People characters' Reallusion skeletons (offline retarget).

The 6.2 characters (RL rigs) only animate through the animation graph's runtime retargeting, which does not run
in our headless camera loop. So: for each mapped joint, take the clip's rotation relative to the biped's rest pose
(in skeleton space), express it in the RL skeleton's frame (up / left / forward from the rest poses), correct for
different rest poses (bone directions aligned first) and apply it to the RL rest pose; unmapped RL joints (twists,
fingers, face) follow their parents with rest local rotations. Writes one SkelAnimation .usda per character and clip.

usage: python.bat retarget_bake.py   (paths below)"""
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import os
import numpy as np
from pxr import Gf, Sdf, Usd, UsdSkel, Vt

R = "C:/Users/cngam/isaac_assets/people/"
SRC_SKEL = R + "Characters/biped_demo/biped_demo_meters.usd"
CLIPS = {"walk": R + "Animations/stand_walk_loop_in_place.skelanim.usd", "idle": R + "Animations/stand_idle_loop.skelanim.usd"}
CHARS = {"F_Business_02": R + "Characters/F_Business_02/F_Business_02.usd",
         "male_adult_construction_05_new": R + "Characters/male_adult_construction_05_new/male_adult_construction_05_new.usd"}
OUT = R + "Retargeted/"
MAP = {"Pelvis": "Hip", "Spine1": "Waist", "Spine2": "Spine01", "Chest": "Spine02", "Neck1": "NeckTwist01", "Head": "Head"}
for s in "LR":
    MAP.update({f"{s}_UpLeg": f"{s}_Thigh", f"{s}_LoLeg": f"{s}_Calf", f"{s}_Ankle": f"{s}_Foot", f"{s}_Ball": f"{s}_ToeBase",
                f"{s}_Clavicle": f"{s}_Clavicle", f"{s}_UpArm": f"{s}_Upperarm", f"{s}_LoArm": f"{s}_Forearm",
                f"{s}_Wrist": f"{s}_Hand"})
BONE_END = {}   # joint -> child used for its bone direction (both skeletons, by mapped names)
for s in "LR":
    BONE_END.update({f"{s}_UpLeg": f"{s}_LoLeg", f"{s}_LoLeg": f"{s}_Ankle", f"{s}_UpArm": f"{s}_LoArm",
                     f"{s}_LoArm": f"{s}_Wrist", f"{s}_Clavicle": f"{s}_UpArm", f"{s}_Ankle": f"{s}_Ball"})


def mats_to_np(ms):   # Gf row-vector 4x4 -> column-vector 4x4
    return np.array([np.array(m).T for m in ms])


def skel_info(path):
    st = Usd.Stage.Open(path)
    sk = next(UsdSkel.Skeleton(p) for p in st.Traverse() if p.IsA(UsdSkel.Skeleton))
    joints = [str(j) for j in sk.GetJointsAttr().Get()]
    rest = mats_to_np(sk.GetRestTransformsAttr().Get())
    parent = [joints.index(j.rsplit("/", 1)[0]) if "/" in j else -1 for j in joints]
    return joints, rest, parent


def to_world(local, parent):
    w = np.zeros_like(local)
    for i, p in enumerate(parent):
        w[i] = local[i] if p < 0 else w[p] @ local[i]
    return w


def frame(world, idx, up_a, up_b, left_a, left_b):
    up = world[idx[up_b], :3, 3] - world[idx[up_a], :3, 3]; up /= np.linalg.norm(up)
    left = world[idx[left_a], :3, 3] - world[idx[left_b], :3, 3]; left -= up * (left @ up); left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    return np.stack([left, up, fwd], 1)


def align(a, b):   # rotation taking unit vector a onto b
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-9: return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def quat(Rm):
    q = Gf.Matrix3d(*Rm.T.ravel().tolist()).ExtractRotation().GetQuat()   # back to row-vector convention
    return Gf.Quatf(q.GetReal(), Gf.Vec3f(q.GetImaginary()))


sj, s_rest, s_par = skel_info(SRC_SKEL)
sname = {j.split("/")[-1]: i for i, j in enumerate(sj)}
s_rest_w = to_world(s_rest, s_par)
Fs = frame(s_rest_w, sname, "Pelvis", "Head", "L_UpLeg", "R_UpLeg")
for s in "LR":
    d = s_rest_w[sname[f"{s}_LoArm"], :3, 3] - s_rest_w[sname[f"{s}_UpArm"], :3, 3]
    print(f"biped rest {s} upper arm elevation: {np.degrees(np.arcsin((Fs.T @ d)[1] / np.linalg.norm(d))):.0f} deg")
os.makedirs(OUT, exist_ok=True)

for cname, cpath in CHARS.items():
    tj, t_rest, t_par = skel_info(cpath)
    tname = {j.split("/")[-1]: i for i, j in enumerate(tj)}
    t_rest_w = to_world(t_rest, t_par)
    Ft = frame(t_rest_w, tname, "Hip", "Head", "L_Thigh", "R_Thigh")
    A = Ft @ Fs.T                                   # source skeleton space -> target skeleton space
    for s in "LR":
        d = t_rest_w[tname[f"{s}_Forearm"], :3, 3] - t_rest_w[tname[f"{s}_Upperarm"], :3, 3]
        print(f"{cname} rest {s} upper arm elevation: {np.degrees(np.arcsin((Ft.T @ d)[1] / np.linalg.norm(d))):.0f} deg")
    # rest-pose correction per mapped joint: turn the RL bone onto the biped's rest bone direction first
    O = {}
    for sjn, tjn in MAP.items():
        O[tjn] = np.eye(3)
        if sjn in BONE_END and MAP.get(BONE_END[sjn]):
            ds = A @ (s_rest_w[sname[BONE_END[sjn]], :3, 3] - s_rest_w[sname[sjn], :3, 3])
            dt = t_rest_w[tname[MAP[BONE_END[sjn]]], :3, 3] - t_rest_w[tname[tjn], :3, 3]
            O[tjn] = align(dt, ds)
    hip_h = t_rest_w[tname["Hip"], :3, 3] @ Ft[:, 1]; pel_h = s_rest_w[sname["Pelvis"], :3, 3] @ Fs[:, 1]
    for clip, cp in CLIPS.items():
        cst = Usd.Stage.Open(cp)
        an = UsdSkel.Animation(cst.GetDefaultPrim())
        aj = [str(j).split("/")[-1] for j in an.GetJointsAttr().Get()]
        times = an.GetRotationsAttr().GetTimeSamples()
        ost = Usd.Stage.CreateNew(OUT + f"{cname}_{clip}.usda")
        ost.SetStartTimeCode(times[0]); ost.SetEndTimeCode(times[-1]); ost.SetTimeCodesPerSecond(cst.GetTimeCodesPerSecond())
        oa = UsdSkel.Animation.Define(ost, "/Anim"); ost.SetDefaultPrim(oa.GetPrim())
        oa.GetJointsAttr().Set(Vt.TokenArray(tj))
        oa.GetScalesAttr().Set(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * len(tj)))
        for t in times:
            rots, trs = an.GetRotationsAttr().Get(t), an.GetTranslationsAttr().Get(t)
            loc = s_rest.copy()
            for k, n in enumerate(aj):
                i = sname[n]; q = rots[k]
                m = np.eye(4); m[:3, :3] = np.array(Gf.Matrix3d(Gf.Quatd(q.GetReal(), Gf.Vec3d(q.GetImaginary())))).T
                m[:3, 3] = trs[k]; loc[i] = m
            s_w = to_world(loc, s_par)
            t_w = np.zeros_like(t_rest_w)
            for k, p in enumerate(t_par):
                n = tj[k].split("/")[-1]
                src = [sjn for sjn, tjn in MAP.items() if tjn == n]
                if src:
                    i = sname[src[0]]
                    D = A @ (s_w[i, :3, :3] @ s_rest_w[i, :3, :3].T) @ A.T
                    Rw = D @ O[n] @ t_rest_w[k, :3, :3]
                else:
                    Rw = (t_w[p, :3, :3] if p >= 0 else np.eye(3)) @ t_rest[k, :3, :3]
                t_w[k, :3, :3] = Rw
                t_w[k, :3, 3] = (t_w[p] @ t_rest[k])[:3, 3] if p >= 0 else t_rest[k, :3, 3]
            lrot, ltr = [], []
            for k, p in enumerate(t_par):
                Rl = t_w[k, :3, :3] if p < 0 else t_w[p, :3, :3].T @ t_w[k, :3, :3]
                tr = t_rest[k, :3, 3].copy()
                if tj[k].split("/")[-1] == "Hip":    # hip bob, scaled to the character's hip height
                    bob = (s_w[sname["Pelvis"], :3, 3] @ Fs[:, 1]) - pel_h
                    tr = tr + Ft[:, 1] * bob * hip_h / pel_h if p < 0 else tr + (t_w[p, :3, :3].T @ Ft[:, 1]) * bob * hip_h / pel_h
                lrot.append(quat(Rl)); ltr.append(Gf.Vec3f(*tr.tolist()))
            oa.GetRotationsAttr().Set(Vt.QuatfArray(lrot), t); oa.GetTranslationsAttr().Set(Vt.Vec3fArray(ltr), t)
        ost.GetRootLayer().Save()
        print("wrote", OUT + f"{cname}_{clip}.usda", len(times), "frames")
app.close()
