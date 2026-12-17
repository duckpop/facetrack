from setuptools import setup

setup(
    name="facetrack_ros",
    version="0.1.0",
    packages=["facetrack_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/facetrack_ros"]),
        ("share/facetrack_ros", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["facetrack_node = facetrack_ros.node:main"]},
)
