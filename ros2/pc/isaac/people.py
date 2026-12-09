"""Animated people for the Isaac Sim courtyard: each one crosses the track back and forth at a point along it.

Two styles:
  rl     (default) Isaac Sim 6.2 People characters (Reallusion rigs, textured: business woman, construction worker)
         with Isaac's biped walk / idle clips retargeted onto their skeletons offline (retarget_bake.py ->
         people/Retargeted/*.usda) and bound directly. Isaac's animation graph does the retargeting at run time in
         the editor, but its pose never reached the render in our headless camera loop, so the clips are baked.
  biped  the grey biped_demo mannequin with the clips bound directly. The car's model does not see the mannequin
         as a person (it is a grey mocap suit), so this is only a fallback.
The sim moves each character along its path every frame; the timeline loops over the walk clip (80 frames at
30 fps) so the bound clips keep playing. No navmesh: the splat scene has no meshes, and the paths are straight.

Spec, one per person: "s[:side_m[:speed[:wait]]]"  (s = metres along the courtyard centerline, side_m = how far
off the centre line each end of the crossing is, speed m/s, wait s at each end, randomised +-50%).
Or "stand@s[:hold_s[:leave_side_m]]": stands in the middle of the lane at s (idle) until the car has been within
1.5 m of them for hold_s (default 10), then walks off the track to leave_side_m (default 2.2, + = left) and stays
there: the person test (stop before them, no backing up or going around, drive on once they are gone)."""
import math, os
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel

ROOT = os.environ.get("ROBOCAR_PEOPLE_DIR", r"C:\Users\cngam\isaac_assets\people")
RL_CHARS = ["Characters/F_Business_02/F_Business_02.usd",
            "Characters/male_adult_construction_05_new/male_adult_construction_05_new.usd"]
BIPED = "Characters/biped_demo/biped_demo_meters.usd"
CLIPS = {"walk": "Animations/stand_walk_loop_in_place.skelanim.usd", "idle": "Animations/stand_idle_loop.skelanim.usd"}
FACING_DEG = {"biped": 90.0}   # the mannequin's forward in its own frame (check render); RL rigs: from the rest pose


def _path(f):
    return os.path.join(ROOT, f).replace("\\", "/")


class People:
    def __init__(self, stage, specs, centerline, style="rl", seed=3):
        self.stage, self.C, self.style = stage, np.asarray(centerline), style
        self.S = np.r_[0, np.cumsum(np.hypot(*np.diff(self.C, axis=0).T))]
        self.rng = np.random.default_rng(seed)
        UsdGeom.Xform.Define(stage, "/World/People")
        self.anim = {}
        names = [os.path.splitext(os.path.basename(c))[0] for c in RL_CHARS] if style == "rl" else ["biped"]
        for nm in names:
            for k, f in CLIPS.items():
                fp = f"Retargeted/{nm}_{k}.usda" if style == "rl" else f
                q = stage.DefinePrim(f"/World/People/Clips/{nm}_{k}"); q.GetReferences().AddReference(_path(fp))
                self.anim[(nm, k)] = q.GetPath()
        self.ppl = []
        for i, spec in enumerate(specs):
            stand = spec.startswith("stand@")
            f = (spec.replace("stand@", "").split(":") + [None] * 4)[:4]
            if stand:
                s, hold, leave = float(f[0]), float(f[1] or 10.0), float(f[2] or 2.2)
                speed, wait, side = 0.8, 1e9, abs(leave)
                a_, b_ = self.on_track(s, 0.0), self.on_track(s, leave)
            else:
                s, side = float(f[0]), float(f[1] or 2.2)
                speed, wait = float(f[2] or 1.0), float(f[3] or 8.0)
                a_, b_ = self.on_track(s, -side), self.on_track(s, side)
            xf = UsdGeom.Xform.Define(stage, f"/World/People/P{i}")
            ch = stage.DefinePrim(f"/World/People/P{i}/Char")
            cf = _path(RL_CHARS[i % len(RL_CHARS)] if style == "rl" else BIPED)
            ch.GetReferences().AddReference(cf)
            src = Usd.Stage.Open(cf)
            cx = UsdGeom.Xformable(ch); cx.ClearXformOpOrder()
            if UsdGeom.GetStageUpAxis(src) == UsdGeom.Tokens.y: cx.AddRotateXOp().Set(90.0)   # Y-up asset in a Z-up world
            sc = UsdGeom.GetStageMetersPerUnit(src) / max(UsdGeom.GetStageMetersPerUnit(stage), 1e-9)
            if abs(sc - 1) > 1e-6: cx.AddScaleOp().Set(Gf.Vec3f(sc, sc, sc))
            xf.ClearXformOpOrder(); ot = xf.AddTranslateOp(); orot = xf.AddRotateZOp()
            sk = next(q for q in Usd.PrimRange(ch) if q.IsA(UsdSkel.Skeleton))
            p = {"a": a_, "b": b_, "speed": speed, "wait": wait, "ot": ot, "or": orot, "pos": a_.copy(), "to": b_,
                 "state": "idle", "until": 1e18 if stand else self.rng.uniform(0, wait), "clip": None, "s": s,
                 "stand": stand, "hold": hold if stand else 0.0, "near_since": None, "left": False,
                 "name": names[i % len(names)], "bind": UsdSkel.BindingAPI.Apply(sk),
                 "facing": FACING_DEG["biped"] if style == "biped" else self._facing(UsdSkel.Skeleton(sk))}
            self.ppl.append(p)
            self._clip(p, "idle")
            self._place(p, a_, b_ - a_)

    def on_track(self, s, lat):
        s = s % self.S[-1]; i = min(int(np.searchsorted(self.S, s)), len(self.C) - 2)
        d = self.C[i + 1] - self.C[i]; d = d / np.hypot(*d); n = np.array([-d[1], d[0]])
        return self.C[i] + d * (s - self.S[i]) + n * lat

    @staticmethod
    def _facing(sk):
        """Forward of an RL rig at rest, deg in its (Z-up) frame: left (L_Thigh - R_Thigh) x up."""
        js = [str(j).split("/")[-1] for j in sk.GetJointsAttr().Get()]
        topo = UsdSkel.Topology(sk.GetJointsAttr().Get())
        w = UsdSkel.ConcatJointTransforms(topo, sk.GetRestTransformsAttr().Get())
        left = np.array(w[js.index("L_Thigh")].ExtractTranslation()) - np.array(w[js.index("R_Thigh")].ExtractTranslation())
        fwd = np.cross(left, [0, 0, 1])
        return math.degrees(math.atan2(fwd[1], fwd[0]))

    def _clip(self, p, k):
        if p["clip"] != k:
            p["bind"].CreateAnimationSourceRel().SetTargets([self.anim[(p["name"], k)]]); p["clip"] = k

    def _place(self, p, pos, heading):
        p["ot"].Set(Gf.Vec3d(float(pos[0]), float(pos[1]), 0.0))
        p["or"].Set(math.degrees(math.atan2(heading[1], heading[0])) - p["facing"])

    def update(self, t, dt, car_xy=None):
        """t: sim time (s), dt: since the last call, car_xy: the car (for stand@ people). Returns [(x, y, walking)]."""
        out = []
        for p in self.ppl:
            if p["stand"] and p["state"] == "idle" and not p["left"] and car_xy is not None:
                near = float(np.hypot(car_xy[0] - p["pos"][0], car_xy[1] - p["pos"][1])) < 1.5
                p["near_since"] = (p["near_since"] if p["near_since"] is not None else t) if near else None
                if p["near_since"] is not None and t - p["near_since"] >= p["hold"]:
                    p["until"] = t; p["left"] = True
                    print(f"person at s={p['s']:.1f}: car near for {p['hold']:.0f} s, walking off the track", flush=True)
            if p["state"] == "idle":
                if t >= p["until"]: p["state"] = "walk"; self._clip(p, "walk")
                self._place(p, p["pos"], p["to"] - p["pos"])
            else:
                d = p["to"] - p["pos"]; L = float(np.hypot(*d))
                step = p["speed"] * dt
                if L <= step:
                    p["pos"] = p["to"].copy(); p["to"] = p["a"] if p["to"] is p["b"] else p["b"]
                    if p["stand"]:                         # off the track: stays there
                        p["wait"] = 1e9
                    p["state"] = "idle"; p["until"] = t + p["wait"] * self.rng.uniform(0.5, 1.5); self._clip(p, "idle")
                else:
                    p["pos"] = p["pos"] + d / L * step
                self._place(p, p["pos"], d if L > 1e-6 else p["to"] - p["pos"])
            out.append((float(p["pos"][0]), float(p["pos"][1]), p["state"] == "walk"))
        return out

    def timeline_setup(self):
        """Loop the timeline over the walk clip (80 frames at 30 fps) so the bound clips keep playing."""
        import omni.timeline
        tl = omni.timeline.get_timeline_interface()
        tl.set_start_time(0.0); tl.set_end_time(80.0 / 30.0); tl.set_looping(True)
