from glob import glob
from setuptools import setup

pkg = "robocar26_bringup"
setup(
    name=pkg,
    version="0.1.0",
    packages=[pkg],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{pkg}"]),
        (f"share/{pkg}", ["package.xml"]),
        (f"share/{pkg}/config", glob("config/*.yaml")),
        (f"share/{pkg}/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        f"drive_gate = {pkg}.drive_gate:main",
        f"calibrate_speed = {pkg}.calibrate_speed:main",
        f"crsf_joy = {pkg}.crsf_joy:main",
        f"ble_joy = {pkg}.ble_joy:main",
    ]},
)
