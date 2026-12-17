"""ROS 2 node: image + camera_info in, aim / distance / rate command out.

Camera intrinsics come straight from ``camera_info`` (K and D), so any ROS
camera driver that publishes calibration "just works".  Without camera_info,
the ``hfov_deg`` parameter is used.

Subscribes
  image        sensor_msgs/Image
  camera_info  sensor_msgs/CameraInfo     (optional)
Publishes
  facetrack/result   std_msgs/String           full per-frame JSON (all faces, distances, group)
  facetrack/aim      geometry_msgs/Vector3Stamped  x=yaw_deg, y=pitch_deg, z=distance_m (NaN if unknown)
  facetrack/cmd      geometry_msgs/Twist       angular.z=yaw rate (rad/s, + = LEFT per REP-103),
                                               angular.y=pitch rate (rad/s), linear.x=forward m/s
  facetrack/debug_image  sensor_msgs/Image      annotated (if publish_debug_image)

Parameters: hfov_deg, detector (auto|yunet|haar), persons (bool), target_mode,
            hold_distance_m (<=0 disables), publish_debug_image
"""

from __future__ import annotations

import math

import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist, Vector3Stamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from facetrack import AimController, CameraModel, ControlConfig, FaceTrackPipeline, PipelineConfig
from facetrack.cli.common import result_json
from facetrack.detectors import make_detector
from facetrack.draw import draw


class FaceTrackNode(Node):
    def __init__(self):
        super().__init__("facetrack")
        self.declare_parameter("hfov_deg", 70.0)
        self.declare_parameter("detector", "auto")
        self.declare_parameter("persons", False)
        self.declare_parameter("target_mode", "sticky")
        self.declare_parameter("hold_distance_m", 0.0)
        self.declare_parameter("publish_debug_image", True)
        p = self.get_parameter
        self.detect = make_detector(p("detector").value, p("persons").value)
        self.cfg = PipelineConfig(target_mode=p("target_mode").value)
        hd = p("hold_distance_m").value
        self.ctl = AimController(ControlConfig(hold_distance_m=hd if hd > 0 else None))
        self.pipe = None
        self.info_cam = None
        self.bridge = CvBridge()
        self.create_subscription(Image, "image", self.on_image, 5)
        self.create_subscription(CameraInfo, "camera_info", self.on_info, 5)
        self.pub_json = self.create_publisher(String, "facetrack/result", 10)
        self.pub_aim = self.create_publisher(Vector3Stamped, "facetrack/aim", 10)
        self.pub_cmd = self.create_publisher(Twist, "facetrack/cmd", 10)
        self.pub_dbg = self.create_publisher(Image, "facetrack/debug_image", 2)

    def on_info(self, msg: CameraInfo):
        k = list(msg.k)
        if k[0] <= 0:
            return
        self.info_cam = CameraModel(msg.width, msg.height, k[0], k[4], k[2], k[5],
                                    tuple(msg.d[:5]) if msg.distortion_model in ("plumb_bob", "rational_polynomial") else (),
                                    "camera_info")

    def _camera(self, w, h):
        if self.info_cam is not None:
            c = self.info_cam
            return c if (c.width, c.height) == (w, h) else c.scaled(w, h)
        return CameraModel.from_fov(w, h, hfov_deg=self.get_parameter("hfov_deg").value)

    def on_image(self, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h, w = img.shape[:2]
        cam = self._camera(w, h)
        if self.pipe is None:
            self.pipe = FaceTrackPipeline(cam, self.cfg)
            self.get_logger().info(f"camera {cam.name}: {w}x{h} HFOV {cam.hfov_deg:.1f} deg")
        elif cam != self.pipe.camera:
            self.pipe.set_camera(cam)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        res = self.pipe.process(self.detect(img), t)
        cmd = self.ctl.update(res.target, res.target_distance_m, t)

        self.pub_json.publish(String(data=result_json(res, cmd)))
        if res.target is not None:
            v = Vector3Stamped()
            v.header = msg.header
            v.vector.x = res.target.yaw_deg
            v.vector.y = res.target.pitch_deg
            v.vector.z = res.target_distance_m if res.target_distance_m is not None else math.nan
            self.pub_aim.publish(v)
        tw = Twist()
        if cmd.valid:
            tw.angular.z = -math.radians(cmd.yaw_rate_dps)   # REP-103: +z yaw is counter-clockwise (left)
            tw.angular.y = -math.radians(cmd.pitch_rate_dps)  # REP-103: +y pitch tilts the nose down
            tw.linear.x = cmd.forward_mps
        self.pub_cmd.publish(tw)
        if self.get_parameter("publish_debug_image").value:
            out = self.bridge.cv2_to_imgmsg(draw(img, res, cam, cmd), "bgr8")
            out.header = msg.header
            self.pub_dbg.publish(out)


def main():
    rclpy.init()
    node = FaceTrackNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
