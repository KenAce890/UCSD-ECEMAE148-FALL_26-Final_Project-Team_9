# Unity: a driving game inside a Gaussian splat of the real track

This folder turns a Gaussian splat of our courtyard track into a drivable Unity game.
It is the DonkeyCar simulator (sdsandbox) upgraded to Unity 6, with the splat as the world.
You can drive it with the keyboard like a game, or connect DonkeyCar to it and record training tubs
in the same format as the real car's tubs (`../mycar_sim/`).

| Folder | What |
|---|---|
| `sdsim_overlay/sdsim/` | Every file we changed or added in [tawnkramer/sdsandbox](https://github.com/tawnkramer/sdsandbox) (MIT). Copy it over a clean sdsandbox checkout. It includes the Unity 6 fixes, the `track2` and `dataset1` scenes, the splat builder and the Gaussian splat plugin. |
| `sdsim_overlay/sdsim/Assets/SplatTrack/` | Our code: `Editor/SplatTrackBuilder.cs` adds the menu **Tools → Splat Track**, and `SplatPoseCheck.cs` is a camera that checks the splat lines up with the real capture poses. |
| `sdsim_overlay/sdsim/Packages/org.nesnausk.gaussian-splatting/` | [aras-p/UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) v2.0.0 (MIT): renders the splat. |
| `splat_track_kit/tools/make_unity_track_files.py` | Turns the splat's camera poses (`transforms.json`) into the centerline, start pose and ground size Unity needs. |
| `splat_track_kit/tools/sim_lap_test.py` | Drives one lap over the sim's TCP API (port 9091) by following the centerline. Use it to check a built sim. |
| `splat_track_kit/tools/split_tub.py` | Splits a DonkeyCar tub into one tub per session and names each one after its track. |
| `splat_track_kit/donkey/` | `donkey_track2.py` (registers the gym ids for the new scenes) and the `myconfig.py` additions. |
| `splat_track_kit/GUIDE.md` | The click-by-click log of how `track2` was first built in the editor. |
| `splat_track_kit/sim_test_frames/` | A real tub frame next to two sim frames from the same spot. |

The `.ply` splats and the built simulator (ready to run: `robocar_splat_sim_windows.zip`) are in the [sim-assets-2026-12-09 release](https://github.com/lililen/ECE-MAE148---Fall-2026---Team-9/releases/tag/sim-assets-2026-12-09).

---

## Part 1: rebuild our splat sim from this repo

You need Windows, an NVIDIA GPU, **Unity 6000.6.12f1** (install it from Unity Hub) and about 3 GB of disk.

1. Get sdsandbox: `git clone https://github.com/tawnkramer/sdsandbox` (or download the zip).
2. Copy `unity/sdsim_overlay/sdsim/` over `sdsandbox/sdsim/` and say yes to replacing files.
3. Download the splats from the [sim-assets-2026-12-09 release](https://github.com/lililen/ECE-MAE148---Fall-2026---Team-9/releases/tag/sim-assets-2026-12-09) and copy them into
   `sdsandbox/sdsim/Assets/StreamingAssets/` with these names:
   - `track_splat_metric.ply`: the release's `track2_splat_metric.ply` (118 MB), **renamed**. Used by the `track2` scene.
   - `dataset1_splat_metric.ply` (67 MB), same name. Used by the `dataset1` scene.
4. In Unity Hub: **Add → Add project from disk** and pick `sdsandbox/sdsim`. The first import takes 5 to 10 minutes.
5. Open `Assets/Scenes/menu` and press **Play**. Click **track2** or **dataset1**. The car spawns on the
   centerline inside the splat. Drive with the arrow keys or W/A/S/D.
6. To build the game: **File → Build Profiles → Windows → Build**, into an empty folder such as `C:\sims\splat_sim\`.
   The `.exe` there is the game. DonkeyCar can also start it (`DONKEY_SIM_PATH` in `mycar_sim/myconfig.py`).

If the car falls through the floor or the splat is missing, see "Problems we hit" below.

---

## Part 2: make your own game from a splat

The idea: **the splat is only a picture**. It has no surfaces, so nothing can stand on it or bump into it.
You draw the splat for the eyes and put invisible colliders where the real ground and walls are, for the physics.
Everything else is a normal Unity game.

### Step 1. Capture

- Record a video (or a ROS bag) that walks or drives through the whole play area. Go slowly, keep the camera
  steady, and cover every spot from more than one angle.
- **The splat only looks right near where the camera went.** Our track looks sharp within about ±0.7 m of the
  driven line and smears beyond that. Capture from wherever the player's camera will be: a car game needs
  views from car height (about 0.25 m for us). A phone walk-through at chest height fills in the gaps
  (see "Mixing a phone video" in `../splat/README.md`).
- Lighting is baked in. A night capture gives you a night game.
- Keep people out of the shot, or mask them (`../splat/scripts/masks.py` does it automatically).

### Step 2. Train the splat, in real meters

Use the pipeline in `../splat/`: frames → COLMAP poses → nerfstudio `splatfacto` → `.ply`. Setup is in
`../splat/splat-setup.sh` (WSL2, CUDA, an RTX 50-series GPU), and each model's README has the exact commands.

Make the splat **metric**, with **+z up** and the **floor at z = 0** (`../splat/scripts/align.py`, `to_metric.py`).
This step matters most for a game: in meters, a car or a cone has its real size, and the floor collider is just
a plane at height 0. We set scale from the OAK's stereo depth. With a phone you can instead measure one real
distance (for example a lane width) and scale to it.

Output: a standard 3DGS `.ply` (positions, scales, rotations, opacity, SH colors) plus `transforms.json`
(every camera pose, in the same frame).

Optional clean-up before Unity:
- `../ros2/pc/isaac/tools/filter_swept.py` removes floaters in the space the capture camera moved through.
- `../ros2/pc/isaac/tools/crop_object.py` cuts one object (a cone, a chair) out of its own splat, stands it
  upright and scales it to a measured size. This is how we made obstacle props.

### Step 3. Set up the Unity project

- Start from sdsandbox (Part 1) if you want the DonkeyCar car, telemetry and gym interface. For any other game,
  use an empty **URP** or **Built-in** 3D project.
- Add the splat plugin: copy `sdsim_overlay/sdsim/Packages/org.nesnausk.gaussian-splatting/` into your
  project's `Packages/` folder.
- **Project Settings → Player → Other Settings:** untick *Auto Graphics API for Windows* and put **Direct3D12**
  first. The plugin needs compute shaders.
- **Project Settings → Quality:** set **Anti Aliasing to Disabled** at every level. MSAA breaks splat rendering.
- Put the `.ply` in `Assets/StreamingAssets/`. v2.0.0 of the plugin loads it by path when the game runs, so it
  ships with the build as a plain file.

### Step 4. Place the splat

Add an empty GameObject and give it a `GaussianSplatRenderer` component pointing at the `.ply`
(`SplatTrackBuilder.AddSplatRenderer` shows how to set this from code).

Axes: the splat is right-handed with +z up. Unity is left-handed with +y up. So **unity = (x, z, y)**, which
means scale `(1, -1, 1)`, then rotate -90° about X. `SplatTrackBuilder.ApplyOrientation` does this. If the scene
comes out mirrored, use **Tools → Splat Track → Use alternate splat orientation**.

Scale: 1 Unity unit = 1 m, unless your game is built at another scale. sdsandbox builds its car 8 times life
size, so our tracks use `worldScale = 8` and everything (splat, path, start, floor) is multiplied by 8.

To check the alignment, put `SplatPoseCheck` on a camera. It jumps to a capture pose (its `frame` field).
The Game view should then look like the real photo from that spot, for example
`../splat/tracks/dataset1/render_check_real_vs_splat.jpg`.

### Step 5. Add invisible physics

- **Floor:** a `BoxCollider` with its top face at y = 0, the size of the play area, and no renderer. The builder
  sizes it from `groundCenter` / `groundSize` in `<track>_info.json`. If the ground is not flat, build a
  `MeshCollider` from the camera heights instead. In Isaac Sim we did this with a 10 cm terrain grid made from
  the car's poses (`../ros2/pc/isaac/tools/terrain_from_poses.py`).
- **Walls, curbs, planters:** boxes placed by eye in the Scene view, with the splat as your guide.
- **Props and obstacles:** for each object splat (Step 2), add a child box collider of the object's real size.
  Our cone colliders use the real 6x6 in base, because the crop loses the thin base.
  `../ros2/pc/isaac/tools/add_objects.py` places them the same way in Isaac.

### Step 6. Spawn point and track path

`python splat_track_kit/tools/make_unity_track_files.py transforms.json OUT --name mytrack` writes:
- `mytrack_path.txt`: the centerline (one lap, a point every 0.25 m) from the capture path. sdsandbox's
  `PathManager` uses it for cross-track error. You can also use it for checkpoints, AI cars or a minimap.
- `mytrack_info.json`: start position and heading, floor bounds, and the capture camera's height, pitch and FOV.
- `mytrack_poses.txt`: every capture pose, for `SplatPoseCheck`.

Put them in `Assets/Resources/Track/`. In sdsandbox, **Tools → Splat Track → Build track objects in open scene**
then creates `SplatTrack/Splat`, `GroundCollider` and `CarStart`, and connects `PathManager` and `CarSpawner`.
To add a new track the quick way, copy the `CreateDataset1` menu item in `SplatTrackBuilder.cs` with your track
name and `.ply` name. It copies the `track2` scene, rebuilds it, adds it to Build Settings and adds a menu button.

### Step 7. Gameplay

Everything here is normal Unity. The splat changes nothing.
- **Player:** sdsandbox's car, Unity's `WheelCollider` car, or a character controller.
- **Camera:** match the real camera if the game is a training sim. Ours is 0.26 m high, pitched about 2° down,
  with an 80° vertical FOV. Those numbers are in `_info.json`, and the matching sdsandbox camera settings are in
  `../mycar_sim/myconfig.py`. For a player game, put a chase camera behind the car.
- **Laps and checkpoints:** trigger colliders along the centerline points. A minimal lap timer:

```csharp
using UnityEngine;
// Put on a thin BoxCollider (Is Trigger) across the track at the start line. The car needs a Rigidbody.
public class LapLine : MonoBehaviour
{
    float lapStart = -1f, best = float.MaxValue;
    void OnTriggerEnter(Collider other)
    {
        if (other.attachedRigidbody == null) return;
        if (lapStart >= 0f)
        {
            float lap = Time.time - lapStart;
            best = Mathf.Min(best, lap);
            Debug.Log($"Lap {lap:F2} s (best {best:F2} s)");
        }
        lapStart = Time.time;
    }
}
```

- **Obstacles to dodge:** object splats with box colliders, placed by hand or at random spots along the path.
- **Off-track:** use distance from the centerline. In sdsandbox this is the car's `cte` telemetry.
  `../ros2/pc/isaac/track_dataset1_lines.npz` has the real half-width at each point of our track.

### Step 8. Build and run

**File → Build Profiles → Windows → Build.** The `.ply` in StreamingAssets is copied next to the game. Our
`track2` (118 MB, 475k Gaussians) and `dataset1` (67 MB, 272k) run smoothly on an RTX 5070 Ti. For weaker
GPUs, prune low-opacity Gaussians or train with fewer of them.

---

## Problems we hit (and the fixes, already in the overlay)

| Problem | Fix |
|---|---|
| sdsandbox does not compile in Unity 6 | `Rigidbody.velocity` → `linearVelocity` (Car, UnityStandardCarAdapter, Standard Assets car scripts). `GetInstanceID()` car keys → `RaceCameras.CarKey()`. `PostProcessingFactory` no longer uses the removed `EndNameEditAction`. |
| The menu never answers DonkeyCar (`get_scene_names` / `load_scene` hang) | There are two `SandboxServer`s (9091 cars, 9092 private API), and in Unity 6 `FindObjectOfType` can return the wrong one. `SceneLoaded.cs` now notifies every non-private server. |
| Splat is black, flickers or is missing | Direct3D12 first, anti-aliasing off at every quality level. |
| Car is tiny or huge compared with the track | sdsandbox's car is 8x life size: use `worldScale = 8` (`make_unity_track_files.py --scale 8`). Telemetry `pos_*` is divided by 8, so it comes out in meters. |
| Car falls through the world | The splat has no physics. Rebuild the track (it makes `GroundCollider`) and make sure `CarStart` is just above y = 0. |
| Scene is mirrored | **Tools → Splat Track → Use alternate splat orientation.** |
| Smeared floor away from the line | That area was never seen by the capture. Add a walk-through from other angles (tone-match phone frames to the car camera first, see "Mixing a phone video" in `../splat/README.md`), or keep the player near the line. |
| DonkeyCar times out connecting | The sim loads the splat at start. `GYM_CONF["start_delay"] = 20` in `myconfig.py`. |

## Related

- `../mycar_sim/`: the DonkeyCar car folder that drives this sim and records tubs.
- `../ros2/pc/ISAAC_SIM.md`: the same splats in Isaac Sim, driving the full ROS 2 stack (planner, obstacle node).
- `../SIMULATION.md`: where every simulator and obstacle-avoidance file lives, and where the big files are.
