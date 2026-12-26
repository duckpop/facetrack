"""Gazebo with a drone and two walking people.  facetrack flies the drone, your hands at the webcam switch its mode.

  ros2 launch facetrack_sim sim.launch.py
  ros2 launch facetrack_sim sim.launch.py mode:=follow hands:=false     # without your webcam
  ros2 launch facetrack_sim sim.launch.py device:=1                     # another webcam
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SHARE = get_package_share_directory("facetrack_sim")
ARGS = {
    "mode": ("tripod", "mode to start in: follow | tripod | group"),
    "hands": ("true", "read your hand signs from the webcam (needs mediapipe, see docs/ROS2.md)"),
    "device": ("0", "webcam for the hand signs: index, /dev/videoN or a video file"),
    "gui": ("true", "open the Gazebo window and the drone's camera window"),
    "world": (os.path.join(SHARE, "worlds", "people.sdf"), "Gazebo world to load"),
}


def _start(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    gui = a["gui"].lower() == "true"
    actions = [
        IncludeLaunchDescription(
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py"),
            launch_arguments={"gz_args": ("-r " if gui else "-r -s --headless-rendering ") + a["world"],
                              "on_exit_shutdown": "true"}.items()),
        # [ = Gazebo to ROS 2, ] = ROS 2 to Gazebo.  A new sensor on the drone needs a line here.
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen", arguments=[
            "/drone/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/drone/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
            "/drone/cmd@geometry_msgs/msg/Twist]gz.msgs.Twist",
        ], remappings=[("/drone/cmd", "/facetrack/cmd")]),
        # The simulated people share one face, so only their clothes tell them apart.
        Node(package="facetrack_ros", executable="facetrack_node", name="facetrack", output="screen",
             parameters=[{"input": "image", "mode": a["mode"], "gestures": False, "face_recognition": False,
                          "detect_width": 1280, "show_window": gui}],
             remappings=[("image", "/drone/camera/image"), ("camera_info", "/drone/camera/camera_info")]),
    ]
    if a["hands"].lower() == "true":
        actions.append(Node(package="facetrack_ros", executable="hands_node", name="hands", output="screen",
                            parameters=[{"device": a["device"], "show_window": gui}]))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in ARGS.items()]
        + [AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.join(SHARE, "models")),
           OpaqueFunction(function=_start)])
