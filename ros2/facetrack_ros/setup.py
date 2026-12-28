from glob import glob

from setuptools import setup

# ``facetrack`` (the core) is a symlink to the repository's top-level package,
# so the ROS package and the laptop tools always run the same code.
setup(
    name="facetrack_ros",
    version="0.2.0",
    packages=["facetrack_ros", "facetrack", "facetrack.cli"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/facetrack_ros"]),
        ("share/facetrack_ros", ["package.xml"]),
        ("share/facetrack_ros/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": [
        "facetrack_node = facetrack_ros.node:main",
        "webcam_node = facetrack_ros.webcam_node:main",
        "hands_node = facetrack_ros.hands_node:main",
        "download_models = facetrack.cli.download_models:main",
    ]},
)
