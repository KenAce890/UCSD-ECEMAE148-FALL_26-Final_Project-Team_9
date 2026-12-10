using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class SceneLoaded : MonoBehaviour
{
    public bool inFrontEnd = false;

    // Start is called before the first frame update
    void Start()
    {
        // There are two SandboxServers (9091 for cars, 9092 private API). FindObjectOfType used to
        // happen to return the car server; in Unity 6 it can return the private one, so the menu
        // never answered get_scene_names / load_scene. Notify the car server explicitly.
        foreach (SandboxServer server in GameObject.FindObjectsByType<SandboxServer>(FindObjectsSortMode.None))
        {
            if (!server.privateAPI)
                server.OnSceneLoaded(inFrontEnd);
        }
    }    
}
