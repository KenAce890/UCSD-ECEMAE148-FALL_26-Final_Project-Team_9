using UnityEngine;
using UnityEngine.PostProcessing;
using System.IO;

namespace UnityEditor.PostProcessing
{
    public class PostProcessingFactory
    {
        [MenuItem("Assets/Create/Post-Processing Profile", priority = 201)]
        static void MenuCreatePostProcessingProfile()
        {
            // Unity 6 removed EndNameEditAction (int instance IDs), so create the asset directly
            // in the selected folder instead of using the inline rename flow.
            string folder = "Assets";
            var sel = Selection.activeObject;
            if (sel != null)
            {
                string p = AssetDatabase.GetAssetPath(sel);
                if (!string.IsNullOrEmpty(p))
                    folder = AssetDatabase.IsValidFolder(p) ? p : Path.GetDirectoryName(p).Replace('\\', '/');
            }
            string path = AssetDatabase.GenerateUniqueAssetPath(folder + "/New Post-Processing Profile.asset");
            var profile = CreatePostProcessingProfileAtPath(path);
            ProjectWindowUtil.ShowCreatedAsset(profile);
        }

        internal static PostProcessingProfile CreatePostProcessingProfileAtPath(string path)
        {
            var profile = ScriptableObject.CreateInstance<PostProcessingProfile>();
            profile.name = Path.GetFileName(path);
            profile.fog.enabled = true;
            AssetDatabase.CreateAsset(profile, path);
            return profile;
        }
    }
}
