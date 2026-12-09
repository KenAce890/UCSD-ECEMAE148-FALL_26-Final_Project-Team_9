// Builds a Gaussian-splat track inside an sdsandbox scene.
// Menu: Tools > Splat Track > Build track objects in open scene      (track2, in the open scene)
//       Tools > Splat Track > Create dataset1 scene (copy of track2)  (one click: new scene + build list + menu button)
//
// Expects:
//   Assets/Resources/Track/<name>_info.json and <name>_path.txt  (from make_unity_track_files.py)
//   Assets/StreamingAssets/<s_Ply>                          (the splat .ply)
//   aras-p UnityGaussianSplatting (v2+) installed
//   the sdsandbox "ScenePrefab" already dragged into the scene and unpacked (PathManager, CarSpawner)
using System;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class SplatTrackBuilder
{
    // the track the menu items below act on (Resources/Track/<s_Track>_info.json, StreamingAssets/<s_Ply>)
    static string s_Track = "track2";
    static string s_Ply = "track_splat_metric.ply";
    const string TemplateScene = "Assets/Scenes/track2.unity";
    const string MenuScene = "Assets/Scenes/menu.unity";

    [Serializable]
    class TrackInfo
    {
        public string name, pathName;
        public float[] startPos, groundCenter, groundSize;
        public float worldScale = 1f, startYawDeg, camHeightM, camHeightUnity, camPitchDownDeg, captureVFovDeg, lapLengthM;
    }

    [MenuItem("Tools/Splat Track/Build track objects in open scene")]
    static void Build() => BuildTrack("track2", "track_splat_metric.ply");

    [MenuItem("Tools/Splat Track/Create dataset1 scene (copy of track2)")]
    static void CreateDataset1() => CreateTrackScene("dataset1", "dataset1_splat_metric.ply");

    // Copies the track2 scene (ScenePrefab already unpacked and its meshes hidden), rebuilds the splat objects
    // for another track, saves it, adds it to Build Settings and adds a button for it to the menu scene.
    static void CreateTrackScene(string track, string ply)
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        AssetDatabase.Refresh();
        if (Resources.Load<TextAsset>($"Track/{track}_info") == null) { Debug.LogError($"Missing Assets/Resources/Track/{track}_info.json"); return; }
        if (!System.IO.File.Exists(System.IO.Path.Combine(Application.streamingAssetsPath, ply))) { Debug.LogError($"Missing Assets/StreamingAssets/{ply}"); return; }

        string dst = $"Assets/Scenes/{track}.unity";
        if (AssetDatabase.LoadAssetAtPath<SceneAsset>(dst) == null && !AssetDatabase.CopyAsset(TemplateScene, dst))
        { Debug.LogError($"Couldn't copy {TemplateScene} to {dst}"); return; }
        var scene = EditorSceneManager.OpenScene(dst, OpenSceneMode.Single);
        if (!BuildTrack(track, ply)) return;
        foreach (var mb in UnityEngine.Object.FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (mb != null && mb.GetType().Name == "SplatPoseCheck")
            {
                var so = new SerializedObject(mb);
                SetString(so, "posesResource", $"Track/{track}_poses");
                SetString(so, "pathResource", $"Track/{track}_path");
                so.ApplyModifiedProperties();
            }
        EditorSceneManager.SaveScene(scene);

        var list = EditorBuildSettings.scenes.ToList();
        if (!list.Any(x => x.path == dst)) { list.Add(new EditorBuildSettingsScene(dst, true)); EditorBuildSettings.scenes = list.ToArray(); }

        var menu = EditorSceneManager.OpenScene(MenuScene, OpenSceneMode.Additive);
        bool added = false;
        foreach (var go in menu.GetRootGameObjects())
            foreach (var mb in go.GetComponentsInChildren<MonoBehaviour>(true))
            {
                if (mb == null || mb.GetType().Name != "TcpMenuHandler") continue;
                var so = new SerializedObject(mb);
                var arr = so.FindProperty("scene_names");
                if (arr == null || !arr.isArray) continue;
                bool has = false;
                for (int i = 0; i < arr.arraySize; i++) if (arr.GetArrayElementAtIndex(i).stringValue == track) has = true;
                if (!has) { arr.arraySize++; arr.GetArrayElementAtIndex(arr.arraySize - 1).stringValue = track; so.ApplyModifiedProperties(); }
                added = true;
            }
        if (added) EditorSceneManager.SaveScene(menu); else Debug.LogWarning($"No TcpMenuHandler in {MenuScene}; add '{track}' to its scene_names by hand.");
        EditorSceneManager.CloseScene(menu, true);
        AssetDatabase.SaveAssets();
        Debug.Log($"Scene {dst} created, added to Build Settings and to the menu. Next: File > Build Profiles > Build.");
    }

    static bool BuildTrack(string track, string ply)
    {
        s_Track = track; s_Ply = ply;
        var infoAsset = Resources.Load<TextAsset>($"Track/{s_Track}_info");
        if (infoAsset == null) { Debug.LogError($"Missing Assets/Resources/Track/{s_Track}_info.json"); return false; }
        var info = JsonUtility.FromJson<TrackInfo>(infoAsset.text);
        if (info.worldScale <= 0) info.worldScale = 1f;
        s_Scale = info.worldScale;

        var old = GameObject.Find("SplatTrack");
        if (old != null) Undo.DestroyObjectImmediate(old);
        var root = new GameObject("SplatTrack");
        Undo.RegisterCreatedObjectUndo(root, "Build splat track");

        // --- splat: world frame is right-handed +z up; Unity is left-handed +y up.
        // unity = (x, z, y)  ==  scale (1,-1,1) then rotate -90 about X.
        // If the pose check shows a mirrored scene, use "Tools > Splat Track > Use alternate splat orientation".
        var splat = new GameObject("Splat");
        splat.transform.SetParent(root.transform, false);
        ApplyOrientation(splat.transform, alternate: false);   // also applies worldScale (sdsandbox: 8 units = 1 m)
        AddSplatRenderer(splat);

        // --- invisible floor (splats have no physics). Top surface at y = 0 = the splat's floor.
        var ground = new GameObject("GroundCollider");
        ground.transform.SetParent(root.transform, false);
        ground.transform.localPosition = new Vector3(info.groundCenter[0], -info.groundSize[1] / 2, info.groundCenter[2]);
        var box = ground.AddComponent<BoxCollider>();
        box.size = new Vector3(info.groundSize[0], info.groundSize[1], info.groundSize[2]);

        // --- car start on the centerline, facing along it
        var start = new GameObject("CarStart");
        start.transform.SetParent(root.transform, false);
        // the sdsandbox car's root sits ~0.56 units above its wheels' contact point; drop it from a bit higher
        start.transform.localPosition = new Vector3(info.startPos[0], 0.8f, info.startPos[2]);
        start.transform.localRotation = Quaternion.Euler(0, info.startYawDeg, 0);

        // --- sdsandbox PathManager: load our point path instead of a random road
        var pm = FindByTypeName("PathManager");
        if (pm != null)
        {
            var so = new SerializedObject(pm);
            SetBool(so, "doMakeRandomPath", false);
            SetBool(so, "doLoadScriptPath", false);
            SetBool(so, "doLoadGameObjectPath", false);
            SetBool(so, "doLoadPointPath", true);
            SetString(so, "pathToLoad", info.pathName);
            SetObj(so, "startPos", start.transform);
            so.ApplyModifiedProperties();
            Debug.Log($"PathManager: point path '{info.pathName}' ({info.lapLengthM:F1} m lap, x{info.worldScale} scale).");
        }
        else Debug.LogWarning("No PathManager in the scene. Drag in sdsandbox's ScenePrefab (Assets/Scenes) and unpack it, then run this again.");

        // --- sdsandbox CarSpawner: spawn at CarStart
        var spawner = FindByTypeName("CarSpawner");
        if (spawner != null)
        {
            var so = new SerializedObject(spawner);
            var arr = so.FindProperty("startsTm");
            if (arr != null && arr.isArray)
            {
                arr.arraySize = 1;
                arr.GetArrayElementAtIndex(0).objectReferenceValue = start.transform;
                so.ApplyModifiedProperties();
                Debug.Log("CarSpawner.startsTm -> CarStart.");
            }
            else Debug.LogWarning("CarSpawner has no 'startsTm' array; set the spawn point by hand.");
        }
        else Debug.LogWarning("No CarSpawner in the scene (it comes with ScenePrefab).");

        EditorSceneManager.MarkSceneDirty(root.scene);
        Selection.activeGameObject = root;
        Debug.Log($"Splat track '{s_Track}' built. Capture camera: height {info.camHeightM:F3} m, pitch {info.camPitchDownDeg:F1} deg down, vertical FOV {info.captureVFovDeg:F1} deg. " +
                  "Next: disable the ScenePrefab's visible 'world' meshes, then check alignment with SplatPoseCheck.");
        return true;
    }

    [MenuItem("Tools/Splat Track/Use alternate splat orientation")]
    static void Alternate() => SetOrientation(true);

    [MenuItem("Tools/Splat Track/Use default splat orientation")]
    static void Default() => SetOrientation(false);

    static float s_Scale = 0f;

    // the open scene's name when a track info file exists for it (track2, dataset1, ...)
    static string SceneManagerName()
    {
        var n = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name;
        return Resources.Load<TextAsset>($"Track/{n}_info") != null ? n : null;
    }

    static float LoadScale()
    {
        var ta = Resources.Load<TextAsset>($"Track/{s_Track}_info");
        if (ta == null) return 1f;
        var info = JsonUtility.FromJson<TrackInfo>(ta.text);
        return info.worldScale > 0 ? info.worldScale : 1f;
    }

    static void SetOrientation(bool alternate)
    {
        var sr = SceneManagerName();
        if (sr != null) s_Track = sr;
        s_Scale = LoadScale();
        var splat = GameObject.Find("SplatTrack/Splat");
        if (splat == null) { Debug.LogError("Build the track first."); return; }
        Undo.RecordObject(splat.transform, "Splat orientation");
        ApplyOrientation(splat.transform, alternate);
        EditorSceneManager.MarkSceneDirty(splat.scene);
    }

    static void ApplyOrientation(Transform t, bool alternate)
    {
        float k = s_Scale > 0 ? s_Scale : LoadScale();
        t.localPosition = Vector3.zero;
        if (!alternate)
        {   // plugin uses PLY coords as-is in Unity local space -> mirror y, rotate -90 about X
            t.localRotation = Quaternion.Euler(-90, 0, 0);
            t.localScale = new Vector3(k, -k, k);
        }
        else
        {   // in case the plugin already flips z on load -> a plain +90 rotation about X
            t.localRotation = Quaternion.Euler(90, 0, 0);
            t.localScale = new Vector3(k, k, k);
        }
    }

    static void AddSplatRenderer(GameObject go)
    {
        var type = AppDomain.CurrentDomain.GetAssemblies()
            .SelectMany(a => { try { return a.GetTypes(); } catch { return Type.EmptyTypes; } })
            .FirstOrDefault(t => t.Name == "GaussianSplatRenderer" && typeof(Component).IsAssignableFrom(t));
        if (type == null)
        {
            Debug.LogError("GaussianSplatRenderer not found. Install aras-p/UnityGaussianSplatting (package folder) first.");
            return;
        }
        var comp = go.AddComponent(type);
        // v2 loads the PLY by path (relative paths resolve against StreamingAssets). Find its path field.
        var so = new SerializedObject(comp);
        var it = so.GetIterator();
        string setName = null;
        while (it.NextVisible(true))
        {
            var n = it.name.ToLowerInvariant();
            if (it.propertyType == SerializedPropertyType.String && (n.Contains("source") || n.Contains("path") || n.Contains("file")))
            {
                it.stringValue = s_Ply; setName = it.name; break;
            }
        }
        so.ApplyModifiedProperties();
        if (setName != null) Debug.Log($"GaussianSplatRenderer.{setName} = {s_Ply}");
        else Debug.LogWarning($"Couldn't find the splat source field: set 'Source File' to {s_Ply} in the Inspector.");
    }

    static UnityEngine.Object FindByTypeName(string typeName)
    {
        foreach (var mb in UnityEngine.Object.FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            if (mb != null && mb.GetType().Name == typeName) return mb;
        return null;
    }

    static void SetBool(SerializedObject so, string n, bool v) { var p = so.FindProperty(n); if (p != null) p.boolValue = v; else Debug.LogWarning($"field {n} not found"); }
    static void SetString(SerializedObject so, string n, string v) { var p = so.FindProperty(n); if (p != null) p.stringValue = v; else Debug.LogWarning($"field {n} not found"); }
    static void SetObj(SerializedObject so, string n, UnityEngine.Object v) { var p = so.FindProperty(n); if (p != null) p.objectReferenceValue = v; else Debug.LogWarning($"field {n} not found"); }
}
