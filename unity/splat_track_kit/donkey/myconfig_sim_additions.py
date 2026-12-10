# ---- Append to mycar/myconfig.py to drive and record on the splat track in the sim ----
import os as _os, sys as _sys   # `donkey train` does not put the mycar folder on the import path
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import donkey_track2
donkey_track2.register()                       # adds gym id "donkey-track2-v0" -> scene "track2"
donkey_track2.register("donkey-dataset1-v0", "dataset1")   # the sharper dataset1 courtyard splat

DONKEY_GYM = True
DONKEY_SIM_PATH = r"C:\Users\cngam\Downloads\DonkeycarSim\donkey_sim.exe"   # or "remote" if you start the sim yourself
SIM_TRACK = "track2"                            # which splat track to drive: "track2" or "dataset1"
DONKEY_GYM_ENV_NAME = f"donkey-{SIM_TRACK}-v0"
SIM_HOST = "127.0.0.1"

IMAGE_W = 160                                   # same size as the real car's tub images
IMAGE_H = 120

GYM_CONF = {
    "body_style": "donkey",
    "body_rgb": (128, 128, 128),
    "car_name": "splatcar",
    "font_size": 100,
    "start_delay": 20.0,   # seconds to wait for the sim to open its port (it loads the 112 MB splat at startup)
    "cam_config": {
        "img_w": IMAGE_W, "img_h": IMAGE_H, "img_d": 3, "img_enc": "JPG",
        # Unity's fov is VERTICAL. 80 = the splat's undistorted capture camera (fy 476.9 px, 800 px tall).
        # The real tub images come from the wide OAK lens, so compare a sim frame with a real tub frame
        # and tune fov / fish_eye_x / fish_eye_y until the horizon and track edges line up.
        "fov": 80,
        "fish_eye_x": 0.0, "fish_eye_y": 0.0,
        # Match the real camera mount. The sim is 8 units = 1 m, and its car body sits ~0.56 units above
        # the ground, with the default camera 1.12 above that (1.68 = 0.21 m, pitched 15 deg down).
        # Real capture camera: 0.269 m (2.15 units) above the floor, pitched 2.4 deg down.
        "offset_x": 0.0, "offset_y": 1.59, "offset_z": 0.553,
        "rot_x": 2.4, "rot_y": 0.0, "rot_z": 0.0,
    },
}

SIM_RECORD_LOCATION = True    # also records pos/pos_x,y,z and cte into the tub
SIM_RECORD_GYROACCEL = False
SIM_RECORD_VELOCITY = False
SIM_RECORD_LIDAR = False

# Windows sim: drive from the web page (http://localhost:8887). The joystick part reads /dev/input/js0, which only exists on Linux.
USE_JOYSTICK_AS_DEFAULT = False
