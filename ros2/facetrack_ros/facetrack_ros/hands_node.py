"""Hand signs from your own webcam, for a drone whose camera is somewhere else (the simulator).

    ros2 run facetrack_ros hands_node --ros-args -p device:=0

Publishes facetrack/sign (std_msgs/String) once each time a sign has been held: fist, follow (thumbs up),
video (two fingers) or photo (open palm).  The facetrack node acts on it with the drone's camera.
"""

from __future__ import annotations

import os

import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from facetrack.detectors import shrink
from facetrack.draw import draw_gestures
from facetrack.gestures import HOLD, GestureTracker
from facetrack.hands import try_make_hands

from .capture import open_camera


class HandsNode(Node):
    def __init__(self):
        super().__init__("hands")
        device, show = (self.declare_parameter(n, v).value for n, v in (("device", "0"), ("show_window", True)))
        self.show = show and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        self.hands = try_make_hands(log=self.get_logger().error)
        if self.hands is None:
            raise SystemExit(1)
        self.cap, _, how = open_camera(device, 640, 480, 30.0, log=self.get_logger().warning)
        self.is_file = how == "file"
        self.tracker = GestureTracker()
        self.msg, self.msg_until = "", 0.0
        self.pub = self.create_publisher(String, "facetrack/sign", 10)
        self.create_timer(1 / 30, self.tick)
        self.get_logger().info(f"watching your hands on webcam {device} ({how})")

    def tick(self):
        ok, img = self.cap.read()
        if not ok:
            if self.is_file:   # loop video files (handy for testing)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                self.get_logger().warning("no picture from the webcam", throttle_duration_sec=2.0)
            return
        img, _ = shrink(img, 640)
        t = self.get_clock().now().nanoseconds * 1e-9
        h, w = img.shape[:2]
        g = self.tracker.update(self.hands(img, t), (w, h), t, tuple(HOLD.values()))
        if g.fired:
            self.pub.publish(String(data=g.fired))
            self.get_logger().info(f"sign: {g.fired}")
            self.msg, self.msg_until = f"sent: {g.fired}", t + 2.0
        if self.show:
            draw_gestures(img, g, 0.0, self.msg if t < self.msg_until else "")
            cv2.imshow("your hands", img)
            cv2.waitKey(1)


def main():
    rclpy.init()
    node = HandsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cap.release()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
