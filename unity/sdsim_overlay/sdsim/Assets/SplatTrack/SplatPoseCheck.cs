// Put this on a spare Camera in the track scene. In the Editor it jumps the camera to one of the
// real capture poses (from <track>_poses.txt), so the Game view should match the real photo
// splat_runs/.../images/frame_NNNNN.jpg (or render_check_real_vs_splat.jpg).
//  - Picture matches                 -> alignment is right.
//  - Picture is mirrored left/right  -> Tools > Splat Track > Use alternate splat orientation.
// Disable or delete this camera before building the sim.
using UnityEngine;

[ExecuteAlways, RequireComponent(typeof(Camera))]
public class SplatPoseCheck : MonoBehaviour
{
    public string posesResource = "Track/track2_poses";
    [Tooltip("Capture frame index (0-based)")] public int frame = 500;
    [Tooltip("Vertical FOV of the undistorted capture camera")] public float verticalFov = 80f;
    [Tooltip("Show the centerline nodes as gizmos")] public bool drawPath = true;
    public string pathResource = "Track/track2_path";

    Vector3[] pos, fwd, up;
    Vector3[] path;

    void Load()
    {
        var ta = Resources.Load<TextAsset>(posesResource);
        if (ta == null) { Debug.LogError($"Resources/{posesResource}.txt not found"); return; }
        var lines = ta.text.Split('\n');
        var n = 0; foreach (var l in lines) if (l.Trim().Length > 0) n++;
        pos = new Vector3[n]; fwd = new Vector3[n]; up = new Vector3[n];
        int i = 0;
        foreach (var l in lines)
        {
            var t = l.Trim().Split(',');
            if (t.Length != 10) continue;
            float F(int k) => float.Parse(t[k], System.Globalization.CultureInfo.InvariantCulture);
            pos[i] = new Vector3(F(1), F(2), F(3)); fwd[i] = new Vector3(F(4), F(5), F(6)); up[i] = new Vector3(F(7), F(8), F(9)); i++;
        }
        var pa = Resources.Load<TextAsset>(pathResource);
        if (pa != null)
        {
            var pl = new System.Collections.Generic.List<Vector3>();
            foreach (var l in pa.text.Split('\n'))
            {
                var t = l.Trim().Split(',');
                if (t.Length != 3) continue;
                var c = System.Globalization.CultureInfo.InvariantCulture;
                pl.Add(new Vector3(float.Parse(t[0], c), float.Parse(t[1], c) - 0.1f, float.Parse(t[2], c)));
            }
            path = pl.ToArray();
        }
    }

    void OnValidate() { pos = null; Apply(); }
    void OnEnable() { Apply(); }

    void Apply()
    {
        if (pos == null) Load();
        if (pos == null || pos.Length == 0) return;
        frame = Mathf.Clamp(frame, 0, pos.Length - 1);
        transform.SetPositionAndRotation(pos[frame], Quaternion.LookRotation(fwd[frame], up[frame]));
        var cam = GetComponent<Camera>();
        cam.fieldOfView = verticalFov;
        cam.nearClipPlane = 0.02f;
        cam.depth = 100;          // draw on top of the sim's own cameras, so the Game view shows this one
        cam.allowMSAA = false;    // splats can't render with MSAA
    }

    void OnDrawGizmos()
    {
        if (!drawPath || path == null) return;
        Gizmos.color = Color.red;
        for (int i = 0; i < path.Length; i++) Gizmos.DrawLine(path[i], path[(i + 1) % path.Length]);
        Gizmos.color = Color.green;
        if (path.Length > 0) Gizmos.DrawSphere(path[0], 0.08f);
    }
}
