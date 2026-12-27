"""facetrack ROS 2 node: faces -> distance (2 methods) + aim angles + rate command.

Input (parameter ``input``):
  webcam read the camera directly inside this node (``device``, ``width``, ``height``):
         lowest latency, always processes the newest frame
  image  subscribe to ``image`` (sensor_msgs/Image) and ``camera_info``; detection
         runs here with OpenCV (YuNet / Haar, optional HOG bodies)
  grove  read a Seeed Grove Vision AI V2 over USB serial; detection runs on the
         module, no image needed (``grove_port``, ``grove_model``, ``grove_size``)

Two cameras (input webcam): ``right_device`` + ``stereo`` (file from facetrack-calibrate
--right-source) measure the real distance; ``device`` is the left camera.

Camera intrinsics: from ``camera_info`` when it is published, else from the
parameters calib / focal_mm+sensor_w_mm / hfov_deg / dfov_deg.

Method 2 (ground plane) needs camera height + tilt, from (first available):
  vehicle_pose     geometry_msgs/PoseStamped, e.g. /mavros/local_position/pose
                   (z = height, orientation = attitude; + param mount_tilt_deg)
  altitude_range   sensor_msgs/Range from a downward rangefinder (overrides z)
  camera_pose      geometry_msgs/Vector3: x = height m, y = tilt down deg, z = roll deg
  parameters       cam_height_m (> 0 enables), cam_tilt_deg, cam_roll_deg
Optional ``forward_range`` (sensor_msgs/Range) is used as the rangefinder cue.

Flight mode (parameter ``mode``, G key in the window, or a std_msgs/String on facetrack/set_mode):
  follow  lock onto the first person, follow them slowly at follow_distance_m, turn to search when lost
  tripod  one person, turn + up/down only; a pointing fingertip joins the shot
  group   centre everyone, turn + up/down only
Held hand gestures: fist = tripod mode, or group mode with several people in view; in tripod and
group thumbs up = follow me, two fingers = start/stop a video, open palm = photo.
std_msgs/Empty on facetrack/reset_lock (or R in the window): follow the next person seen.

Publishes (all under facetrack/):
  result       std_msgs/String               full JSON per frame (same as the laptop --json)
  aim          geometry_msgs/Vector3Stamped  x = yaw deg (+ right), y = pitch deg (+ up), z = distance m
  distance     geometry_msgs/Vector3Stamped  x = best distance (two cameras if used), y = method 1 (size),
                                             z = method 2 (ground); NaN = n/a
  cmd          geometry_msgs/Twist           angular.z yaw rate rad/s (+ = LEFT, REP-103), linear.z climb m/s
                                             (+ = up), linear.x forward m/s (follow mode only),
                                             angular.y gimbal pitch rate rad/s (+ = DOWN; vertical:=gimbal)
  debug_image  sensor_msgs/Image             annotated frame, scaled by debug_scale (webcam/image input)
  debug_image/compressed  sensor_msgs/CompressedImage  same, JPEG (much lighter for rqt_image_view)
  finger       geometry_msgs/Vector3Stamped  x = yaw deg, y = pitch deg of a pointing fingertip (tripod)
  photo        std_msgs/String               path of each photo taken with the open-palm gesture

Parameter ``show_window`` (webcam/image input) opens an OpenCV window with the
annotated live view: no ROS image transport involved.
"""

from __future__ import annotations

import math
import os
import threading
import time

import cv2
import rclpy
import rclpy.parameter
from geometry_msgs.msg import PoseStamped, Twist, Vector3, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Range
from std_msgs.msg import Empty, Header, String

from facetrack import AimController, CameraModel, ControlConfig, FaceTrackPipeline, PipelineConfig
from facetrack.capture import StereoCamera
from facetrack.cli.common import result_json
from facetrack.detectors import make_detector, shrink
from facetrack.draw import MODE_KEYS, draw, draw_mode_bar
from facetrack.faceid import FaceId
from facetrack.geometry import CameraPose, pose_from_flight_controller
from facetrack.hands import GestureEngine, try_make_hands
from facetrack.pipeline import next_mode
from facetrack.sscma import LABELS, SSCMASerial, parse_invoke
from facetrack.stereo import StereoDepth, StereoRig

from .capture import open_camera
from .img import from_bgr, to_bgr
from .webcam_node import camera_from_params, declare_camera_params

STALE_S = 1.0
NAN = float("nan")


def _quat_to_pitch_roll(q):
    """ENU/FLU quaternion -> (nose-up pitch deg, right-down roll deg)."""
    w, x, y, z = q.w, q.x, q.y, q.z
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    # FLU: +pitch about the left axis is nose DOWN; +roll about forward is right side DOWN
    return -math.degrees(pitch), math.degrees(roll)


def _stamp_s(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _vec(header, *xyz) -> Vector3Stamped:
    """Vector3Stamped from three numbers; None becomes NaN (not available)."""
    v = Vector3Stamped()
    v.header = header
    v.vector.x, v.vector.y, v.vector.z = (NAN if x is None else float(x) for x in xyz)
    return v


class FaceTrackNode(Node):
    def __init__(self):
        super().__init__("facetrack")
        d = self.declare_parameter
        d("input", "image")
        d("detector", "auto")             # auto | yunet | haar
        d("yunet_model", "")
        d("persons", False)               # HOG body detector: body-height cue + feet for method 2
        d("mode", "tripod")               # follow | tripod | group
        d("face_width_m", 0.150)
        d("ipd_m", 0.063)
        d("person_height_m", 1.70)
        d("follow_distance_m", 4.0)       # follow mode keeps this distance
        d("follow_speed_mps", 0.5)        # follow mode top speed (slow)
        d("accel_mps2", 0.5)              # how fast speeds may change (smaller = smoother)
        d("search_yaw_dps", 20.0)         # follow mode: turn rate while looking for a lost person (0 = off)
        d("vertical", "climb")            # climb | gimbal | off: what up/down error drives
        d("max_yaw_rate_dps", 30.0)
        d("cam_height_m", 0.0)
        d("cam_tilt_deg", 0.0)
        d("cam_roll_deg", 0.0)
        d("mount_tilt_deg", 0.0)
        d("publish_debug_image", True)
        d("debug_scale", 0.5)             # shrink the debug image (raw 720p images are heavy on DDS)
        d("show_window", False)           # OpenCV window with the live annotated view
        d("image_qos", "reliable")        # reliable | best_effort  (must match the camera publisher)
        d("detect_width", 640)            # run the detector on a frame this wide (faster); 0 = full size
        d("device", "0")                  # input:=webcam
        d("width", 1280)
        d("height", 720)
        d("fps", 30.0)
        d("gestures", True)               # hand gestures (needs mediapipe), see above
        d("photo_dir", "~/facetrack_photos")
        d("gesture_model", "")
        d("fourcc", "")                   # webcam pixel format: "" = try MJPG first, or MJPG / YUYV
        d("right_device", "")             # second camera (with stereo): real distance, see docs/STEREO.md
        d("stereo", "")                   # two-camera calibration file
        d("grove_port", "/dev/ttyACM0")
        d("grove_model", "face")          # face | person | pose | coco
        d("grove_size", "240x240")
        declare_camera_params(self)
        p = self._p

        cfg = PipelineConfig(mode=p("mode"))
        cfg.distance.face_width_m = p("face_width_m")
        cfg.distance.ipd_m = p("ipd_m")
        cfg.distance.person_height_m = p("person_height_m")
        if p("cam_height_m") > 0:
            cfg.default_pose = CameraPose(p("cam_height_m"), p("cam_tilt_deg"), p("cam_roll_deg"))
        self.cfg = cfg
        self.ctl = AimController(ControlConfig(
            follow_distance_m=p("follow_distance_m"), max_speed_mps=p("follow_speed_mps"),
            max_accel_mps2=p("accel_mps2"), search_yaw_dps=p("search_yaw_dps"), vertical=p("vertical"),
            max_yaw_rate_dps=p("max_yaw_rate_dps")))
        self.pipe = FaceTrackPipeline(None, cfg)   # each frame brings its camera
        self.image_cam = None             # input:=image: from camera_info, else from the parameters
        self.dev = self.cap = None        # the Grove or webcam, when this node reads it directly
        self.v = {}   # live inputs: name -> (value, time)

        pub = self.create_publisher
        self.pub_json = pub(String, "facetrack/result", 10)
        self.pub_aim = pub(Vector3Stamped, "facetrack/aim", 10)
        self.pub_dist = pub(Vector3Stamped, "facetrack/distance", 10)
        self.pub_cmd = pub(Twist, "facetrack/cmd", 10)
        self.pub_dbg = pub(Image, "facetrack/debug_image", 1)
        self.pub_dbg_c = pub(CompressedImage, "facetrack/debug_image/compressed", 1)
        self.pub_finger = pub(Vector3Stamped, "facetrack/finger", 10)
        self.pub_photo = pub(String, "facetrack/photo", 10)
        self.stats = {"n": 0, "det_ms": 0.0, "t0": time.monotonic()}
        self.gest = None
        self.face_id = FaceId(log=self.get_logger().warning)
        self._switched_at = -99.0         # time of the last mode change
        self._warned_display = False

        sub = self.create_subscription
        sub(String, "facetrack/set_mode", lambda m: self.set_mode(m.data.strip()), 10)
        sub(Empty, "facetrack/reset_lock", lambda m: self.reset_lock(), 10)
        sub(PoseStamped, "vehicle_pose", self.on_vehicle_pose, qos_profile_sensor_data)
        sub(Range, "altitude_range", lambda m: self._range("agl", m), qos_profile_sensor_data)
        sub(Range, "forward_range", lambda m: self._range("fwd", m), qos_profile_sensor_data)
        sub(Vector3, "camera_pose", lambda m: self._set("cam_pose", CameraPose(m.x, m.y, m.z)), 10)

        source = p("input")
        if source in ("image", "webcam"):
            self.detect = make_detector(p("detector"), p("persons"), p("yunet_model") or None)
            cfg.distance.face_height_m = cfg.distance.face_width_m * self.detect.face_box_aspect
            if p("gestures"):
                hands = try_make_hands(p("gesture_model") or None, log=self.get_logger().warning)
                if hands is not None:
                    self.gest = GestureEngine(hands, p("photo_dir"), self.get_logger().info, p("detect_width"))
                    self.get_logger().info(f"hand gestures on (photos and videos go to {self.gest.photo_dir})")
        if source == "image":
            # Keep only the newest frame: if detection is slower than the camera we skip
            # frames instead of falling behind.  Reliable by default: big raw images are
            # split into many network fragments, and a best-effort reader drops the whole
            # frame when any fragment is lost (it can end up receiving almost nothing).
            rel = (ReliabilityPolicy.BEST_EFFORT if p("image_qos") == "best_effort"
                   else ReliabilityPolicy.RELIABLE)
            latest_only = QoSProfile(depth=1, reliability=rel, history=HistoryPolicy.KEEP_LAST)
            sub(Image, "image", self.on_image, latest_only)
            sub(CameraInfo, "camera_info", self.on_info, qos_profile_sensor_data)
        elif source == "webcam":
            self._open_webcam()
        elif source == "grove":
            self.labels, self.default_label = LABELS[p("grove_model")]
            mw, mh = (int(x) for x in p("grove_size").lower().split("x"))
            self.grove_cam = self._grove_camera(mw, mh)
            self.dev = SSCMASerial(p("grove_port"))
            self.dev.start()
            self.create_timer(0.01, self.on_grove)
            self.get_logger().info(f"Grove Vision AI V2 on {p('grove_port')}, model coords {mw}x{mh}, "
                                   f"HFOV {self.grove_cam.hfov_deg:.1f} deg")
        else:
            raise ValueError("input must be 'webcam', 'image' or 'grove'")

    # ------------------------------------------------------------ live inputs
    def _p(self, name):
        return self.get_parameter(name).value

    def _set(self, k, val):
        self.v[k] = (val, time.monotonic())

    def _get(self, k):
        item = self.v.get(k)
        return item[0] if item and time.monotonic() - item[1] < STALE_S else None

    def _range(self, key, m: Range):
        if m.min_range <= m.range <= m.max_range and math.isfinite(m.range):
            self._set(key, float(m.range))

    def on_vehicle_pose(self, m: PoseStamped):
        pitch, roll = _quat_to_pitch_roll(m.pose.orientation)
        self._set("vehicle", (float(m.pose.position.z), pitch, roll))

    def current_pose(self):
        veh = self._get("vehicle")
        if veh is not None:
            agl = self._get("agl")
            return pose_from_flight_controller(agl if agl is not None else veh[0], veh[1], veh[2],
                                               self._p("mount_tilt_deg"))
        return self._get("cam_pose")

    # ------------------------------------------------------------------ image
    def on_info(self, msg: CameraInfo):
        k = list(msg.k)
        if k[0] <= 0:
            return
        dist = tuple(msg.d[:5]) if msg.distortion_model in ("plumb_bob", "rational_polynomial") else ()
        self.image_cam = CameraModel(msg.width, msg.height, k[0], k[4], k[2], k[5], dist, "camera_info")

    def _grove_camera(self, w, h):
        p = self._p
        if p("calib") or p("hfov_deg") > 0 or (p("focal_mm") > 0 and p("sensor_w_mm") > 0):
            return camera_from_params(self, w, h)
        return CameraModel.from_preset("grove_vai_v2_ov5647_62", w, h)

    def set_mode(self, mode: str) -> None:
        if mode == self.cfg.mode:
            return
        try:
            self.pipe.set_mode(mode)
        except ValueError as e:
            self.get_logger().error(str(e))
            return
        self._switched_at = time.monotonic()
        self.get_logger().info(f"mode: {mode}")

    def reset_lock(self) -> None:
        self.pipe.reset_lock()
        self.get_logger().info("lock cleared: following the next person seen")

    def _run(self, cam, dets, header, gres=None, face_sig=None, depth=None):
        if cam != self.pipe.camera:
            self.pipe.camera = cam
            self.get_logger().info(f"camera {cam.name}: {cam.width}x{cam.height}, HFOV {cam.hfov_deg:.1f} deg")
        t = _stamp_s(header)
        res = self.pipe.process(dets, t, self.current_pose(), self._get("fwd"),
                                gres.finger_px if gres else None, face_sig, depth)
        cmd = self.ctl.update(res.target, res.target_distance_m, t, res.mode, res.search_dir)
        self._publish(res, cmd, header, gres)
        return res, cmd

    def on_image(self, msg: Image):
        try:
            img = to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        h, w = img.shape[:2]
        if self.image_cam is None:
            self.image_cam = camera_from_params(self, w, h)
        self._process_frame(img, self.image_cam.scaled(w, h), msg.header)

    def _open_webcam(self):
        p = self._p
        dev, right_dev, warn = p("device"), p("right_device"), self.get_logger().warning
        if bool(right_dev) != bool(p("stereo")):
            raise ValueError("two cameras need both right_device and stereo (from facetrack-calibrate --right-source)")
        self.cap, frame, how = open_camera(dev, p("width"), p("height"), p("fps"), log=warn, fourcc=p("fourcc"))
        self.is_file = how == "file"
        h, w = frame.shape[:2]
        self.stereo = None
        if right_dev:
            right = open_camera(right_dev, p("width"), p("height"), p("fps"), log=warn, fourcc=p("fourcc"))[0]
            self.cap = StereoCamera(self.cap, right, warn)
            self.stereo = StereoDepth(StereoRig.load(p("stereo")).scaled(w, h), warn)
            self.webcam_cam = self.stereo.rig.left
            self.get_logger().info(f"two cameras, {self.stereo.rig.baseline_m * 100:.1f} cm apart")
        else:
            self.webcam_cam = camera_from_params(self, w, h)
        self.get_logger().info(f"webcam {dev} ({how}): {w}x{h} @ {self.cap.get(cv2.CAP_PROP_FPS):.0f} fps reported, "
                               f"HFOV {self.webcam_cam.hfov_deg:.1f} deg ({self.webcam_cam.name})")
        self._frame = None                # the newest one (a pair with two cameras), until it is processed
        self._lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._grab_loop, daemon=True).start()
        self.create_timer(1.0 / max(1.0, p("fps")), self._on_webcam_tick)

    def _grab_loop(self):
        """Read frames as fast as the camera delivers them; keep only the newest."""
        period = 1.0 / max(1.0, self._p("fps"))
        while self._running:
            ok, frame = self.cap.read()
            if not ok and self.is_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
            if self.is_file:
                time.sleep(period)  # play files at real speed

    def _on_webcam_tick(self):
        with self._lock:
            frame, self._frame = self._frame, None
        if frame is None:
            return
        depth = None
        if self.stereo is not None:
            frame, right = frame
            depth = self.stereo.on(frame, right)
        self._process_frame(frame, self.webcam_cam, self._header("camera"), depth)

    def _header(self, frame_id) -> Header:
        return Header(stamp=self.get_clock().now().to_msg(), frame_id=frame_id)

    def _detect(self, img):
        small, k = shrink(img, self._p("detect_width"))
        dets = self.detect(small)
        for d in dets:
            d.bbox = d.bbox.scaled(k, k)
            d.landmarks = {n: (x * k, y * k) for n, (x, y) in d.landmarks.items()}
        return dets

    def _process_frame(self, img, cam, header, depth=None):
        t0 = time.monotonic()
        dets = self._detect(img)
        mode = self.cfg.mode
        face_sig = self.face_id.on(img, dets) if mode == "follow" else None
        gres = None
        if self.gest is not None:
            gres = self.gest.step(img, _stamp_s(header), self.pipe)
            if self.cfg.mode != mode:
                self._switched_at = time.monotonic()
        self.stats["det_ms"] += (time.monotonic() - t0) * 1000
        res, cmd = self._run(cam, dets, header, gres, face_sig, depth)
        self._debug_outputs(img, res, cmd, header, gres)
        st = self.stats
        st["n"] += 1
        el = time.monotonic() - st["t0"]
        if el >= 5.0:
            self.get_logger().info(f"processing {st['n'] / el:.1f} fps, detector {st['det_ms'] / st['n']:.0f} ms/frame")
            self.stats = {"n": 0, "det_ms": 0.0, "t0": time.monotonic()}

    def _has_display(self):
        if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            return True
        if not self._warned_display:
            self.get_logger().warning("show_window: no display found, window disabled")
            self._warned_display = True
        return False

    def _debug_outputs(self, img, res, cmd, header, gres):
        publish = self._p("publish_debug_image")
        want_raw = publish and self.pub_dbg.get_subscription_count() > 0
        want_jpg = publish and self.pub_dbg_c.get_subscription_count() > 0
        show = self._p("show_window") and self._has_display()
        if not (show or want_raw or want_jpg):
            return
        vis = img.copy()
        draw(vis, res, self.pipe.camera, cmd)
        draw_mode_bar(vis, self.cfg.mode, time.monotonic() - self._switched_at,
                      "R new person  Q close" if show else "")
        if gres is not None:
            self.gest.overlay(vis, gres, _stamp_s(header))
        if show:
            cv2.imshow("facetrack", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in MODE_KEYS:
                self.set_mode(MODE_KEYS[key])
            elif key in (ord("g"), ord("G")):
                self.set_mode(next_mode(self.cfg.mode))
            elif key in (ord("r"), ord("R")):
                self.reset_lock()
            elif key in (ord("q"), ord("Q")):
                cv2.destroyAllWindows()
                self.set_parameters([rclpy.parameter.Parameter("show_window", value=False)])
        if not (want_raw or want_jpg):
            return
        sc = self._p("debug_scale")
        if 0 < sc < 1:
            vis = cv2.resize(vis, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        if want_raw:
            self.pub_dbg.publish(from_bgr(vis, header))
        if want_jpg:
            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                cm = CompressedImage()
                cm.header, cm.format, cm.data = header, "jpeg", buf.tobytes()
                self.pub_dbg_c.publish(cm)

    # ------------------------------------------------------------------ grove
    def on_grove(self):
        for ev in self.dev.read_invokes():
            dets, res_wh = parse_invoke(ev, self.labels, self.default_label)
            if res_wh and res_wh != (self.grove_cam.width, self.grove_cam.height):
                self.grove_cam = self._grove_camera(*res_wh)
            self._run(self.grove_cam, dets, self._header("grove_camera"))

    # ---------------------------------------------------------------- outputs
    def _publish(self, res, cmd, header, gres):
        self.pub_json.publish(String(data=result_json(res, cmd, gres)))
        if res.finger is not None:
            self.pub_finger.publish(_vec(header, res.finger.yaw_deg, res.finger.pitch_deg, None))
        if gres is not None and gres.photo:
            self.pub_photo.publish(String(data=gres.photo))
        if res.target is not None:
            self.pub_aim.publish(_vec(header, res.target.yaw_deg, res.target.pitch_deg, res.target_distance_m))
        self.pub_dist.publish(_vec(header, res.target_distance_m, res.target_distance_size_m,
                                   res.target_distance_ground_m))
        tw = Twist()                                      # stays all zeros when there is no command
        if cmd.valid:
            tw.angular.z = -math.radians(cmd.yaw_rate_dps)    # REP-103: +z = counter-clockwise (turn left)
            tw.angular.y = -math.radians(cmd.pitch_rate_dps)  # REP-103: +y = nose down
            tw.linear.x = cmd.forward_mps
            tw.linear.z = cmd.climb_mps
        self.pub_cmd.publish(tw)

    def destroy_node(self):
        if self.dev is not None:
            self.dev.stop()
        if self.cap is not None:
            self._running = False
            time.sleep(0.05)
            self.cap.release()
        super().destroy_node()


def main():
    rclpy.init()
    node = FaceTrackNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
