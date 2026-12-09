# Track 2 splat → DonkeyCar sim (sdsandbox): remaining steps

Project: `C:\Users\cngam\Downloads\sdsandbox-master\sdsandbox-master\sdsim`, opened in **Unity 6000.6**.

## Already done ✅
- sdsandbox upgraded to Unity 6. The 4 compile errors are fixed (`CarSpawner.cs`, `RaceCameras.cs`, `PostProcessingFactory.cs`).
- Splat plugin **aras-p/UnityGaussianSplatting v2.0.0** installed in `Packages/org.nesnausk.gaussian-splatting`.
- Graphics API: **Direct3D12** first for Windows. Anti-aliasing **off** at all quality levels.
- Track kit copied in:
  - `Assets/SplatTrack/Editor/SplatTrackBuilder.cs` adds the menu **Tools → Splat Track**.
  - `Assets/SplatTrack/SplatPoseCheck.cs` is the alignment-check camera.
  - `Assets/Resources/Track/track2_path.txt`, `track2_poses.txt` and `track2_info.json` hold the centerline (43 m lap), the capture poses and the start pose.
- Splat copied to `Assets/StreamingAssets/track_splat_metric.ply`.
- **World scale is 8×.** sdsandbox builds its car 8× life-size: 8 Unity units = 1 m, and telemetry `pos_*` is divided by 8. So the splat, path, start point and floor are all scaled by 8 to keep the car the right size relative to the track. If you built the track before this change, **run Tools → Splat Track → Build track objects in open scene again** in the `track2` scene, then save.

---

## 1. Check that the stock sim still works
1. Open `Assets/Scenes/menu` (already open). Press **Play ▶**.
2. Click a stock track, for example *Generated Road*. A car should spawn.
3. Press Play again to stop.

If the Console shows red errors, ask Claude to read them from the log.

## 2. Create the `track2` scene
1. In the Project panel, go to `Assets/Scenes`. Right-click → **Create → Scene**, and name it exactly **`track2`**. Double-click it to open it.
2. Delete everything in the Hierarchy (Main Camera, Directional Light).
3. **File → Build Profiles** (called *Build Settings* in older versions) → **Scene List** → **Add Open Scenes**.
4. From `Assets/Scenes`, drag **ScenePrefab** into the Hierarchy. Then right-click it → **Prefab → Unpack Completely**.
5. Menu **Tools → Splat Track → Build track objects in open scene**. This creates:
   - `SplatTrack/Splat`, which renders your `.ply`.
   - `SplatTrack/GroundCollider`, an invisible floor at y = 0.
   - `SplatTrack/CarStart`, a spawn point on the centerline.
   - It also sets **PathManager** to load the `track2_path` points, and **CarSpawner** to spawn at `CarStart`.

   Check the Console. Any yellow "field … not found" warning names a field you need to set by hand.
6. In the Hierarchy, expand ScenePrefab → **world**. Turn off (untick) the visible meshes, such as the ground, roads and walls, so only the splat shows. Keep everything that has scripts, plus the light.
7. **Ctrl+S** to save the scene.

The splat should now be visible in the Scene view. It's about 26 × 11 m, which is roughly 206 × 92 Unity units at 8× scale. Press **F** with `SplatTrack` selected to frame it.

## 3. Check the alignment
1. **GameObject → Camera** to add a camera. Rename it `PoseCheck`.
2. **Add Component → Splat Pose Check**.
3. In the Game view, change **Frame** to 0, 500 and 1200. You should see the real courtyard from the car's capture viewpoint. Compare with `C:\Users\cngam\track2_splat_model\render_check_real_vs_splat.jpg`.
   - Courtyard looks right → good. The plugin's source shows no axis flips, so the default orientation should be correct.
   - Mirrored left/right, or upside down → run **Tools → Splat Track → Use alternate splat orientation**.
4. The red line in the Scene view is the centerline and the green dot is the start. They should sit on the white center dashes.
5. Delete the `PoseCheck` camera and save.

## 4. Add `track2` to the sim menu
1. Open `Assets/Scenes/menu`.
2. In the Hierarchy, select **_TcpMenuController**.
3. In the Inspector, under **Tcp Menu Handler → Scene_names**, click **+** and type `track2`.
4. Save. Press **Play** and check that track2 loads and the car sits on the floor at the line. If the car falls or sticks, raise `SplatTrack/CarStart` a little in the `track2` scene.

## 5. Build the simulator
**File → Build Profiles → Windows** → **Build**, into a new folder such as `C:\sims\splat_sim\`. The exe it produces is your sim.

## 6. Drive and record with DonkeyCar
1. Copy `splat_track_kit/donkey/donkey_track2.py` into your `mycar` folder.
2. Append `splat_track_kit/donkey/myconfig_sim_additions.py` to `mycar/myconfig.py`, and set `DONKEY_SIM_PATH` to the built exe.
3. Run `python manage.py drive` and open <http://localhost:8887>. Drive it; recording happens while throttle > 0. Tubs land in `mycar/data/` in the same format as your real tub.
4. Train on real and sim tubs together: `donkey train --tub data/tub_real,data/tub_sim1 --model models/mix.h5`.

## 7. Match the sim camera to the real car
- The capture camera was **0.269 m** above the floor, pitched **2.4° down**, with an **80° vertical FOV**.
- The stock sim car's camera sits about 0.21 m up, pitched 15° down, with a 90° FOV.
- `myconfig_sim_additions.py` already moves the camera to match: `offset_y 1.59`, `offset_z 0.553`, `rot_x 2.4`, `fov 80`.
- Compare a sim frame with a real 160×120 tub frame, and fine-tune `fov` and `fish_eye_x/y` for the wide OAK lens.

## Limits to keep in mind
- The splat looks good only within about ±0.7 m of where you drove during capture.
- The near ground is a bit smeared, and some lane dashes are missing. Use blur/noise augmentation and mix in real data.
- Lighting is fixed to that night.

## Second track: dataset1 (sharper courtyard splat)
- Files: `Resources/Track/dataset1_{path,poses,info}` (from `make_unity_track_files.py ... --name dataset1`; 7 clean laps, 43 m lap) and `StreamingAssets/dataset1_splat_metric.ply` (copy of `C:\Users\cngam\dataset1_splat_model\track_splat_metric.ply`). Centerline plot: `centerline_check_dataset1.png`.
- In Unity: **Tools > Splat Track > Create dataset1 scene (copy of track2)**. It copies track2.unity to dataset1.unity, rebuilds the splat/ground/start objects, adds the scene to Build Settings and adds a `dataset1` button to the menu. Then rebuild the player.
- In `mycar/myconfig.py`: `SIM_TRACK = "dataset1"` (or `"track2"`).
