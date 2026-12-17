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

from .img import from_bgr


def camera_from_params(node: Node, w: int, h: int) -> CameraModel:
    p = node.get_parameter
    if p("calib").value:
        cam = CameraModel.from_calibration(p("calib").value)
        return cam if (cam.width, cam.height) == (w, h) else cam.scaled(w, h)
    if p("focal_mm").value > 0 and p("sensor_w_mm").value > 0:
        return CameraModel.from_sensor(w, h, p("focal_mm").value, p("sensor_w_mm").value, name="specs")
    if p("hfov_deg").value > 0:
        return CameraModel.from_fov(w, h, hfov_deg=p("hfov_deg").value, name="hfov")
    return CameraModel.from_fov(w, h, dfov_deg=p("dfov_deg").value, name="dfov")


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
        self.declare_parameter("frame_id", "camera")
        declare_camera_params(self)
        dev = str(self.get_parameter("device").value)
        self.cap = cv2.VideoCapture(int(dev) if dev.isdigit() else dev)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {dev}")
        self.is_file = not dev.isdigit() and not dev.startswith("/dev/")
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 720p30 on most webcams
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.get_parameter("width").value)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.get_parameter("height").value)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera returned no frames")
        h, w = frame.shape[:2]
        self.cam = camera_from_params(self, w, h)
        self.frame_id = self.get_parameter("frame_id").value
        self.info = camera_info_msg(self.cam, self.frame_id)
        self.get_logger().info(f"camera {dev}: {w}x{h}, fx={self.cam.fx:.1f}, HFOV {self.cam.hfov_deg:.1f} deg "
                               f"({self.cam.name})")
        self.pub_img = self.create_publisher(Image, "image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, "camera_info", 2)
        self.create_timer(1.0 / max(1.0, self.get_parameter("fps").value), self.tick)

    def tick(self):
        ok, frame = self.cap.read()
        if not ok and self.is_file:  # loop video files (handy for testing)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warning("frame grab failed", throttle_duration_sec=2.0)
            return
        stamp = self.get_clock().now().to_msg()
        msg = from_bgr(frame)
        msg.header.stamp, msg.header.frame_id = stamp, self.frame_id
        self.info.header.stamp = stamp
        self.pub_img.publish(msg)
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
