from glob import glob
from setuptools import setup

pkg = "robocar26_localization"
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
        f"ekf_inputs = {pkg}.ekf_inputs:main",
        f"pose_check = {pkg}.pose_check:main",
    ]},
)
