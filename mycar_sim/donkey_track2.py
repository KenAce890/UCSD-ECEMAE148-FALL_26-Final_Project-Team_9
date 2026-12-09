"""Register a gym id for the custom sdsandbox scene, so DonkeyCar can load it by name.

gym-donkeycar hard-codes one scene per env id, so a new scene needs a new id.
Put this file in your mycar folder and add to myconfig.py:

    import donkey_track2; donkey_track2.register()
    DONKEY_GYM_ENV_NAME = "donkey-track2-v0"

`level` must equal the Unity scene name exactly, and that name must be in the
sim menu's TcpMenuHandler.scene_names list.
"""

ENV_ID = "donkey-track2-v0"
LEVEL = "track2"


def _register_with(gym_module, env_id, level):
    reg = gym_module.envs.registry
    known = reg.keys() if hasattr(reg, "keys") else getattr(reg, "env_specs", {}).keys()
    if env_id in known:
        return
    gym_module.register(id=env_id, entry_point="gym_donkeycar.envs.donkey_env:DonkeyEnv",
                        kwargs={"level": level})


def register(env_id=ENV_ID, level=LEVEL):
    done = False
    # donkeycar/gym-donkeycar versions differ on gym vs gymnasium: register with whichever exist.
    for name in ("gymnasium", "gym"):
        try:
            mod = __import__(name)
        except ImportError:
            continue
        _register_with(mod, env_id, level)
        done = True
    if not done:
        raise ImportError("neither gymnasium nor gym is installed")
