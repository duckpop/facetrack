"""Start facetrack in one command.

  ros2 launch facetrack_ros facetrack.launch.py                         # laptop webcam + live window
  ros2 launch facetrack_ros facetrack.launch.py device:=0 right_device:=2 stereo:=/path/stereo.json   # two cameras: real distance
  ros2 launch facetrack_ros facetrack.launch.py input:=camera_node      # webcam as a separate node publishing /camera/image_raw
  ros2 launch facetrack_ros facetrack.launch.py dfov_deg:=78 persons:=true
  ros2 launch facetrack_ros facetrack.launch.py input:=grove grove_port:=/dev/ttyACM0
  ros2 launch facetrack_ros facetrack.launch.py input:=topic image:=/camera/image_raw camera_info:=/camera/camera_info
  ros2 launch facetrack_ros facetrack.launch.py cam_height_m:=1.1 cam_tilt_deg:=10   # enables method 2
  ros2 launch facetrack_ros facetrack.launch.py vehicle_pose:=/mavros/local_position/pose mount_tilt_deg:=20
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {
    "input": ("webcam", "webcam (read inside facetrack, fastest) | camera_node | grove | topic"),
    "show_window": ("true", "open a live OpenCV window with boxes/angles/distances"),
    "fps": ("30.0", "webcam frame rate"),
    "fourcc": ("", "webcam pixel format: empty = try MJPG first; or MJPG / YUYV (see v4l2-ctl --list-formats-ext)"),
    "detect_width": ("640", "detector input width (smaller = faster); 0 = full resolution"),
    "device": ("0", "webcam index or /dev/videoN or a video file"),
    "right_device": ("", "right-hand camera of a pair (device is the left one); needs stereo"),
    "stereo": ("", "two-camera calibration JSON (facetrack-calibrate --right-source)"),
    "width": ("1280", "requested webcam width"),
    "height": ("720", "requested webcam height"),
    "image": ("/camera/image_raw", "image topic for input:=topic"),
    "camera_info": ("/camera/camera_info", "camera_info topic for input:=topic"),
    "calib": ("", "calibration JSON/YAML (facetrack-calibrate)"),
    "hfov_deg": ("0.0", "horizontal FOV (0 = unset)"),
    "dfov_deg": ("70.0", "diagonal FOV, used if nothing better is given"),
    "focal_mm": ("0.0", "lens focal length mm (with sensor_w_mm)"),
    "sensor_w_mm": ("0.0", "sensor width mm"),
    "detector": ("auto", "auto | yunet | haar"),
    "persons": ("false", "also detect bodies (body-height cue, feet for method 2)"),
    "mode": ("tripod", "follow (lock on one person, move to follow, search when lost) | "
                       "tripod (turn + up/down) | group (fit everyone, turn + up/down)"),
    "follow_distance_m": ("4.0", "follow mode: distance to keep from the person"),
    "follow_speed_mps": ("0.5", "follow mode: top speed (slow)"),
    "search_yaw_dps": ("20.0", "follow mode: turn rate while searching for a lost person (0 = off)"),
    "vertical": ("climb", "climb | gimbal | off: what up/down error drives"),
    "gestures": ("true", "hand gestures (needs mediapipe): fist, thumbs up, two fingers, open palm, pointing"),
    "photo_dir": ("~/facetrack_photos", "where photos and videos are saved"),
    "cam_height_m": ("0.0", "camera height above ground for method 2 (0 = off unless vehicle_pose)"),
    "cam_tilt_deg": ("0.0", "camera tilt below horizontal"),
    "vehicle_pose": ("/mavros/local_position/pose", "PoseStamped with drone height + attitude"),
    "mount_tilt_deg": ("0.0", "camera angle below the drone's nose"),
    "grove_port": ("/dev/ttyACM0", "Grove Vision AI V2 serial port"),
    "grove_model": ("face", "face | person | pose | coco"),
    "grove_size": ("240x240", "model input size"),
}


def _nodes(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    webcam_params = dict(calib=a["calib"], hfov_deg=float(a["hfov_deg"]), dfov_deg=float(a["dfov_deg"]),
                         focal_mm=float(a["focal_mm"]), sensor_w_mm=float(a["sensor_w_mm"]),
                         device=a["device"], width=int(a["width"]), height=int(a["height"]),
                         fps=float(a["fps"]), fourcc=a["fourcc"])
    mode = a["input"]
    params = dict(webcam_params,
                  right_device=a["right_device"], stereo=a["stereo"],
                  input={"grove": "grove", "webcam": "webcam"}.get(mode, "image"),
                  show_window=a["show_window"].lower() == "true",
                  gestures=a["gestures"].lower() == "true", photo_dir=a["photo_dir"], detect_width=int(a["detect_width"]),
                  detector=a["detector"], persons=a["persons"].lower() == "true",
                  mode=a["mode"], follow_distance_m=float(a["follow_distance_m"]),
                  follow_speed_mps=float(a["follow_speed_mps"]), search_yaw_dps=float(a["search_yaw_dps"]),
                  vertical=a["vertical"], cam_height_m=float(a["cam_height_m"]),
                  cam_tilt_deg=float(a["cam_tilt_deg"]), mount_tilt_deg=float(a["mount_tilt_deg"]),
                  grove_port=a["grove_port"], grove_model=a["grove_model"], grove_size=a["grove_size"])
    image, info = a["image"], a["camera_info"]
    nodes = []
    if mode == "camera_node":
        image, info = "/camera/image_raw", "/camera/camera_info"
        nodes.append(Node(package="facetrack_ros", executable="webcam_node", name="webcam", namespace="camera",
                          output="screen", parameters=[webcam_params]))
    nodes.append(Node(package="facetrack_ros", executable="facetrack_node", name="facetrack", output="screen",
                      parameters=[params],
                      remappings=[("image", image), ("camera_info", info), ("vehicle_pose", a["vehicle_pose"])]))
    return nodes


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in ARGS.items()]
                             + [OpaqueFunction(function=_nodes)])
