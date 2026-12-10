"""Isaac Sim startup script: open a scene and look through one of its cameras.
isaac-sim.bat --/isaac/startup/create_new_stage=false --exec "open_scene.py [SCENE_USD] [CAMERA_PRIM]" """
import asyncio, sys
import omni.kit.app, omni.usd

SCENE = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\cngam\isaac_assets\usd\track_scene.usda"
CAMERA = sys.argv[2] if len(sys.argv) > 2 else "/World/Cameras/frame_00100"


async def _open():
    app = omni.kit.app.get_app()
    for _ in range(120):          # let the UI and viewport finish starting
        await app.next_update_async()
    await omni.usd.get_context().open_stage_async(SCENE)
    for _ in range(30):
        await app.next_update_async()
    try:
        from omni.kit.viewport.utility import get_active_viewport
        get_active_viewport().camera_path = CAMERA
    except Exception as e:        # viewport camera is a convenience only
        print("open_scene: could not set camera:", e)
    print("open_scene: opened", SCENE)

asyncio.ensure_future(_open())
