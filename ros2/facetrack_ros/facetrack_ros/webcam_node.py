"""Webcam publisher that also publishes camera_info built from your camera specs.

    ros2 run facetrack_ros webcam_node --ros-args -p device:=0 -p dfov_deg:=70.0
    ros2 run facetrack_ros webcam_node --ros-args -p calib:=/path/camera.json

Publishes image_raw (bgr8) and camera_info.  The resolution is read from the
device; the optics come from (first that is set): calib, focal_mm + sensor_w_mm,
hfov_deg, dfov_deg (default 70 = typical laptop webcam).
"""

from __future__ import annotations

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from facetrack import CameraModel

from .capture import open_camera
from .img import from_bgr


def camera_from_params(node: Node, w: int, h: int) -> CameraModel:
    calib, focal_mm, sensor_w_mm, hfov, dfov = (
        node.get_parameter(n).value for n in ("calib", "focal_mm", "sensor_w_mm", "hfov_deg", "dfov_deg"))
    if calib:
        return CameraModel.from_calibration(calib).scaled(w, h)
    if focal_mm > 0 and sensor_w_mm > 0:
        return CameraModel.from_sensor(w, h, focal_mm, sensor_w_mm, name="specs")
    if hfov > 0:
        return CameraModel.from_fov(w, h, hfov_deg=hfov, name="hfov")
    return CameraModel.from_fov(w, h, dfov_deg=dfov, name="dfov")


def declare_camera_params(node: Node) -> None:
    node.declare_parameter("calib", "")
    node.declare_parameter("focal_mm", 0.0)
    node.declare_parameter("sensor_w_mm", 0.0)
    node.declare_parameter("hfov_deg", 0.0)
    node.declare_parameter("dfov_deg", 70.0)


def camera_info_msg(cam: CameraModel, frame_id: str) -> CameraInfo:
    ci = CameraInfo()
    ci.header.frame_id = frame_id
    ci.width, ci.height = cam.width, cam.height
    ci.distortion_model = "plumb_bob"
    ci.d = [float(v) for v in (list(cam.dist) + [0.0] * 5)[:5]]
    ci.k = [cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0]
    ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    ci.p = [cam.fx, 0.0, cam.cx, 0.0, 0.0, cam.fy, cam.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return ci


class WebcamNode(Node):
    def __init__(self):
        super().__init__("webcam")
        self.declare_parameter("device", "0")
        self.declare_parameter("width", 1280)
        self.declare_parameter("height", 720)
        self.declare_parameter("fps", 30.0)
        self.declare_parameter("fourcc", "")
        self.declare_parameter("frame_id", "camera")
        declare_camera_params(self)
        dev, width, height, fps, fourcc, self.frame_id = (
            self.get_parameter(n).value for n in ("device", "width", "height", "fps", "fourcc", "frame_id"))
        self.cap, frame, how = open_camera(dev, width, height, fps, log=self.get_logger().warning, fourcc=fourcc)
        self.is_file = how == "file"
        h, w = frame.shape[:2]
        cam = camera_from_params(self, w, h)
        self.info = camera_info_msg(cam, self.frame_id)
        self.get_logger().info(f"camera {dev} ({how}): {w}x{h}, fx={cam.fx:.1f}, HFOV {cam.hfov_deg:.1f} deg "
                               f"({cam.name})")
        self.pub_img = self.create_publisher(Image, "image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, "camera_info", 2)
        self.create_timer(1.0 / max(1.0, fps), self.tick)

    def tick(self):
        ok, frame = self.cap.read()
        if not ok and self.is_file:  # loop video files (handy for testing)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warning("frame grab failed", throttle_duration_sec=2.0)
            return
        self.info.header.stamp = self.get_clock().now().to_msg()
        self.pub_img.publish(from_bgr(frame, self.info.header))
        self.pub_info.publish(self.info)


def main():
    rclpy.init()
    node = WebcamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cap.release()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
