"""facetrack ROS 2 node: faces -> distance (2 methods) + aim angles + rate command.

Input (parameter ``input``):
  webcam read the camera directly inside this node (``device``, ``width``, ``height``):
         lowest latency, always processes the newest frame
  image  subscribe to ``image`` (sensor_msgs/Image) and ``camera_info``; detection
         runs here with OpenCV (YuNet / Haar, optional HOG bodies)
  grove  read a Seeed Grove Vision AI V2 over USB serial; detection runs on the
         module, no image needed (``grove_port``, ``grove_model``, ``grove_size``)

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
  tripod  one person, turn + up/down only; hand gestures (fingertip target, open-palm photo)
  group   centre everyone, turn + up/down only; open-palm photo
std_msgs/Empty on facetrack/reset_lock (or R in the window): follow the next person seen.

Publishes (all under facetrack/):
  result       std_msgs/String               full JSON per frame (same as the laptop --json)
  aim          geometry_msgs/Vector3Stamped  x = yaw deg (+ right), y = pitch deg (+ up), z = distance m
  distance     geometry_msgs/Vector3Stamped  x = best distance, y = method 1 (size), z = method 2 (ground); NaN = n/a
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
import threading
import time

import rclpy
import rclpy.parameter
from geometry_msgs.msg import PoseStamped, Twist, Vector3, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Range
from std_msgs.msg import Empty, String

from facetrack import AimController, CameraModel, ControlConfig, FaceTrackPipeline, PipelineConfig
from facetrack.cli.common import result_json
from facetrack.geometry import CameraPose, pose_from_flight_controller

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


class FaceTrackNode(Node):
    def __init__(self):
        super().__init__("facetrack")
        d = self.declare_parameter
        d("input", "image")
        d("detector", "auto")             # auto | yunet | haar
        d("yunet_model", "")
        d("persons", False)               # HOG body detector: body-height cue + feet for method 2
        d("mode", "tripod")               # follow | tripod | group
        d("target_mode", "")              # old name for mode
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
        d("gestures", True)               # hand gestures (needs mediapipe), per mode: tripod point+photo, group photo
        d("photo_dir", "~/facetrack_photos")
        d("gesture_model", "")
        d("fourcc", "")                   # webcam pixel format: "" = try MJPG first, or MJPG / YUYV
        d("grove_port", "/dev/ttyACM0")
        d("grove_model", "face")          # face | person | pose | coco
        d("grove_size", "240x240")
        declare_camera_params(self)
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        cfg = PipelineConfig(mode=p("target_mode") or p("mode"))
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
        self.pipe = None
        self.info_cam = None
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

        sub = self.create_subscription
        sub(String, "facetrack/set_mode", lambda m: self.set_mode(m.data.strip()), 10)
        sub(Empty, "facetrack/reset_lock", lambda m: self.reset_lock(), 10)
        sub(PoseStamped, "vehicle_pose", self.on_vehicle_pose, qos_profile_sensor_data)
        sub(Range, "altitude_range", lambda m: self._range("agl", m), qos_profile_sensor_data)
        sub(Range, "forward_range", lambda m: self._range("fwd", m), qos_profile_sensor_data)
        sub(Vector3, "camera_pose", lambda m: self._set("cam_pose", CameraPose(m.x, m.y, m.z)), 10)

        self.mode = p("input")
        if self.mode in ("image", "webcam"):
            from facetrack.detectors import make_detector
            self.detect = make_detector(p("detector"), p("persons"), p("yunet_model") or None)
            aspect = getattr(self.detect, "face_box_aspect", None)
            if aspect:
                cfg.distance.face_height_m = cfg.distance.face_width_m * aspect
            if p("gestures"):
                from facetrack.hands import GestureEngine, try_make_hands
                hands = try_make_hands(p("gesture_model") or None, log=self.get_logger().warning)
                if hands is not None:
                    self.gest = GestureEngine(hands, p("photo_dir"), p("detect_width"))
                    self.get_logger().info(f"hand gestures on (tripod: point + palm photo, group: palm photo) "
                                           f"(saved to {self.gest.photo_dir})")
        if self.mode == "image":
            # Keep only the newest frame: if detection is slower than the camera we skip
            # frames instead of falling behind.  Reliable by default: big raw images are
            # split into many network fragments, and a best-effort reader drops the whole
            # frame when any fragment is lost (it can end up receiving almost nothing).
            rel = (ReliabilityPolicy.BEST_EFFORT if p("image_qos") == "best_effort"
                   else ReliabilityPolicy.RELIABLE)
            latest_only = QoSProfile(depth=1, reliability=rel, history=HistoryPolicy.KEEP_LAST)
            sub(Image, "image", self.on_image, latest_only)
            sub(CameraInfo, "camera_info", self.on_info, qos_profile_sensor_data)
        elif self.mode == "webcam":
            self._open_webcam()
        elif self.mode == "grove":
            from facetrack.cli.grove_usb import LABELS
            from facetrack.sscma import SSCMASerial
            self.labels, self.default_label = LABELS[p("grove_model")]
            mw, mh = (int(x) for x in p("grove_size").lower().split("x"))
            self.grove_cam = self._grove_camera(mw, mh)
            self.dev = SSCMASerial(p("grove_port"))
            self.dev.stop()
            time.sleep(0.2)
            self.dev.start(with_image=False)
            self.create_timer(0.01, self.on_grove)
            self.get_logger().info(f"Grove Vision AI V2 on {p('grove_port')}, model coords {mw}x{mh}, "
                                   f"HFOV {self.grove_cam.hfov_deg:.1f} deg")
        elif self.mode != "image":
            raise ValueError("input must be 'webcam', 'image' or 'grove'")

    # ------------------------------------------------------------ live inputs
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
                                               self.get_parameter("mount_tilt_deg").value)
        cp = self._get("cam_pose")
        if cp is not None:
            return cp
        return self.cfg.default_pose

    # ------------------------------------------------------------------ image
    def on_info(self, msg: CameraInfo):
        k = list(msg.k)
        if k[0] <= 0:
            return
        dist = tuple(msg.d[:5]) if msg.distortion_model in ("plumb_bob", "rational_polynomial") else ()
        self.info_cam = CameraModel(msg.width, msg.height, k[0], k[4], k[2], k[5], dist, "camera_info")

    def _camera(self, w, h):
        if self.info_cam is not None:
            c = self.info_cam
            return c if (c.width, c.height) == (w, h) else c.scaled(w, h)
        return camera_from_params(self, w, h)

    def _grove_camera(self, w, h):
        p = self.get_parameter
        if p("calib").value or p("hfov_deg").value > 0 or (p("focal_mm").value > 0 and p("sensor_w_mm").value > 0):
            return camera_from_params(self, w, h)
        return CameraModel.from_preset("grove_vai_v2_ov5647_62", w, h)

    def set_mode(self, mode: str) -> None:
        from facetrack.pipeline import normalize_mode
        try:
            mode = normalize_mode(mode)
        except ValueError as e:
            self.get_logger().error(str(e))
            return
        if mode == self.cfg.mode:
            return
        if self.pipe is not None:
            self.pipe.set_mode(mode)
        else:
            self.cfg.mode = mode
        self.ctl.reset()
        self._switched_at = time.monotonic()
        self.get_logger().info(f"mode: {mode}")

    def reset_lock(self) -> None:
        if self.pipe is not None:
            self.pipe.reset_lock()
        self.get_logger().info("lock cleared: following the next person seen")

    def _run(self, cam, dets, header, finger_px=None, gres=None, photo=None):
        if self.pipe is None:
            self.pipe = FaceTrackPipeline(cam, self.cfg)
            self.get_logger().info(f"camera {cam.name}: {cam.width}x{cam.height}, HFOV {cam.hfov_deg:.1f} deg")
        elif cam != self.pipe.camera:
            self.pipe.set_camera(cam)
        t = header.stamp.sec + header.stamp.nanosec * 1e-9
        pose = self.current_pose()
        res = self.pipe.process(dets, t, pose, self._get("fwd"), finger_px)
        cmd = self.ctl.update(res.target, res.target_distance_m, t, res.mode, res.search_dir)
        self._publish(res, cmd, header, gres, photo)
        return res, cmd

    def on_image(self, msg: Image):
        try:
            img = to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        h, w = img.shape[:2]
        self._process_frame(img, self._camera(w, h), msg.header)

    def _open_webcam(self):
        import cv2
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        dev = str(p("device"))
        from .capture import open_camera
        self.cap, frame, how = open_camera(dev, p("width"), p("height"), p("fps"),
                                           log=self.get_logger().warning, fourcc=p("fourcc"))
        self.is_file = how == "file"
        h, w = frame.shape[:2]
        self.webcam_cam = camera_from_params(self, w, h)
        self.get_logger().info(f"webcam {dev} ({how}): {w}x{h} @ {self.cap.get(cv2.CAP_PROP_FPS):.0f} fps reported, "
                               f"HFOV {self.webcam_cam.hfov_deg:.1f} deg ({self.webcam_cam.name})")
        self._frame, self._frame_id, self._done_id = frame, 1, 0
        self._lock = threading.Lock()
        self._running = True
        threading.Thread(target=self._grab_loop, daemon=True).start()
        self.create_timer(1.0 / max(1.0, p("fps")), self._on_webcam_tick)

    def _grab_loop(self):
        """Read frames as fast as the camera delivers them; keep only the newest."""
        import cv2
        period = 1.0 / max(1.0, self.get_parameter("fps").value)
        while self._running:
            ok, frame = self.cap.read()
            if not ok and self.is_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._frame_id = frame, self._frame_id + 1
            if self.is_file:
                time.sleep(period)  # play files at real speed

    def _on_webcam_tick(self):
        with self._lock:
            if self._frame_id == self._done_id:
                return
            frame, self._done_id = self._frame, self._frame_id
        from std_msgs.msg import Header
        hdr = Header()
        hdr.stamp = self.get_clock().now().to_msg()
        hdr.frame_id = "camera"
        self._process_frame(frame, self.webcam_cam, hdr)

    def _detect(self, img):
        import cv2
        dw = self.get_parameter("detect_width").value
        h, w = img.shape[:2]
        if not dw or w <= dw:
            return self.detect(img)
        s = dw / w
        dets = self.detect(cv2.resize(img, (dw, int(round(h * s))), interpolation=cv2.INTER_AREA))
        k = 1.0 / s
        for d in dets:
            d.bbox = d.bbox.scaled(k, k)
            d.landmarks = {n: (x * k, y * k) for n, (x, y) in d.landmarks.items()}
        return dets

    def _process_frame(self, img, cam, header):
        t0 = time.monotonic()
        dets = self._detect(img)
        if self.cfg.mode == "follow":
            from facetrack.appearance import add_signatures
            add_signatures(img, dets)   # clothes colours: recognise the followed person after a loss
        gres = photo = None
        if self.gest is not None:
            from facetrack.pipeline import mode_gestures
            t = header.stamp.sec + header.stamp.nanosec * 1e-9
            gres, photo = self.gest.step(img, t, mode_gestures(self.cfg.mode))
        self.stats["det_ms"] += (time.monotonic() - t0) * 1000
        res, cmd = self._run(cam, dets, header, gres.finger_px if gres else None, gres, photo)
        self._debug_outputs(img, res, cmd, header, gres)
        st = self.stats
        st["n"] += 1
        el = time.monotonic() - st["t0"]
        if el >= 5.0:
            self.get_logger().info(f"processing {st['n'] / el:.1f} fps, detector {st['det_ms'] / st['n']:.0f} ms/frame")
            self.stats = {"n": 0, "det_ms": 0.0, "t0": time.monotonic()}

    def _has_display(self):
        import os
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            if not getattr(self, "_warned_display", False):
                self.get_logger().warning("show_window: no display found, window disabled")
                self._warned_display = True
            return False
        return True

    def _debug_outputs(self, img, res, cmd, header, gres=None):
        p = self.get_parameter
        want_raw = self.pub_dbg.get_subscription_count() > 0
        want_jpg = self.pub_dbg_c.get_subscription_count() > 0
        show = p("show_window").value and self._has_display()
        if not (show or (p("publish_debug_image").value and (want_raw or want_jpg))):
            return
        import cv2
        from facetrack.draw import draw
        vis = draw(img.copy(), res, self.pipe.camera, cmd)
        from facetrack.draw import MODE_KEYS, draw_mode_bar
        draw_mode_bar(vis, self.cfg.mode, time.monotonic() - getattr(self, "_switched_at", -99.0),
                      "R new person  Q close" if show else "")
        if self.gest is not None:
            self.gest.overlay(vis, gres, header.stamp.sec + header.stamp.nanosec * 1e-9)
        if show:
            cv2.imshow("facetrack", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in MODE_KEYS:
                self.set_mode(MODE_KEYS[key])
            elif key in (ord("g"), ord("G")):
                from facetrack.pipeline import MODES
                self.set_mode(MODES[(MODES.index(self.cfg.mode) + 1) % len(MODES)])
            elif key in (ord("r"), ord("R")):
                self.reset_lock()
            elif key in (ord("q"), ord("Q")):
                cv2.destroyAllWindows()
                self.set_parameters([rclpy.parameter.Parameter("show_window", value=False)])
        if not p("publish_debug_image").value:
            return
        sc = p("debug_scale").value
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
        from facetrack.sscma import parse_invoke
        from std_msgs.msg import Header
        for ev in self.dev.read_events():
            if ev.get("name") != "INVOKE" or ev.get("type") != 1:
                continue
            dets, res_wh = parse_invoke(ev, self.labels, self.default_label)
            if res_wh and res_wh != (self.grove_cam.width, self.grove_cam.height):
                self.grove_cam = self._grove_camera(*res_wh)
            hdr = Header()
            hdr.stamp = self.get_clock().now().to_msg()
            hdr.frame_id = "grove_camera"
            self._run(self.grove_cam, dets, hdr)

    # ---------------------------------------------------------------- outputs
    def _publish(self, res, cmd, header, gres=None, photo=None):
        self.pub_json.publish(String(data=result_json(res, cmd, gres, photo)))
        if res.finger is not None:
            v = Vector3Stamped()
            v.header = header
            v.vector.x, v.vector.y, v.vector.z = res.finger.yaw_deg, res.finger.pitch_deg, NAN
            self.pub_finger.publish(v)
        if photo:
            self.pub_photo.publish(String(data=photo))
            self.get_logger().info(f"photo saved: {photo}")

        def f(x):
            return NAN if x is None else float(x)
        if res.target is not None:
            v = Vector3Stamped()
            v.header = header
            v.vector.x, v.vector.y, v.vector.z = res.target.yaw_deg, res.target.pitch_deg, f(res.target_distance_m)
            self.pub_aim.publish(v)
        dmsg = Vector3Stamped()
        dmsg.header = header
        dmsg.vector.x = f(res.target_distance_m)
        dmsg.vector.y = f(res.target_distance_size_m)
        dmsg.vector.z = f(res.target_distance_ground_m)
        self.pub_dist.publish(dmsg)
        tw = Twist()
        if cmd.valid:
            tw.angular.z = -math.radians(cmd.yaw_rate_dps)    # REP-103: +z = counter-clockwise (turn left)
            tw.angular.y = -math.radians(cmd.pitch_rate_dps)  # REP-103: +y = nose down
            tw.linear.x = cmd.forward_mps
            tw.linear.z = cmd.climb_mps
        self.pub_cmd.publish(tw)

    def destroy_node(self):
        if getattr(self, "dev", None) is not None:
            self.dev.stop()
        if getattr(self, "cap", None) is not None:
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
