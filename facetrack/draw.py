"""Overlay drawing for the laptop app (OpenCV)."""

from __future__ import annotations

import cv2

from .types import FrameResult


def _a(text):
    # OpenCV's Hershey fonts are ASCII only
    return text.replace("°", " deg")


def _i(p):
    return int(round(p[0])), int(round(p[1]))


def draw(img, res: FrameResult, cam=None, command=None):
    h, w = img.shape[:2]
    cx, cy = (cam.cx, cam.cy) if cam is not None else (w / 2, h / 2)
    c = _i((cx, cy))
    cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, 24, 1)
    for f in res.faces:
        b = f.bbox
        color = (0, 200, 255) if f.derived_from_person else (0, 255, 0)
        if res.target_kind.split("+")[0] == f"face:{f.track_id}":
            color = (0, 0, 255)
        cv2.rectangle(img, _i((b.x, b.y)), _i((b.x2, b.y2)), color, 2)
        if f.person_bbox is not None:
            p = f.person_bbox
            cv2.rectangle(img, _i((p.x, p.y)), _i((p.x2, p.y2)), (160, 160, 160), 1)
        for pt in f.landmarks.values():
            cv2.circle(img, _i(pt), 2, (255, 255, 0), -1)
        cv2.circle(img, _i(f.aim.center_px), 4, color, -1)
        lines = [_a(f"#{f.track_id} {f.aim.direction}")]
        if f.distance_size_m is not None:
            lines.append(f"1 size: {f.distance_size_m:.2f} m")
        if f.distance_ground_m is not None:
            lines.append(f"2 ground: {f.distance_ground_m:.2f} m")
        if f.distance_range_m is not None:
            lines.append(f"range: {f.distance_range_m:.2f} m")
        if f.distance_m is not None:
            lines.append(f"best: {f.distance_m:.2f} m")
        y = int(b.y) - 6 - 16 * (len(lines) - 1)
        for ln in lines:
            cv2.putText(img, ln, (int(b.x), max(14, y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            y += 16
    if res.group is not None and (res.group.count > 1 or res.target_kind == "group"):
        g = res.group
        is_target = res.target_kind == "group"
        cv2.rectangle(img, _i((g.bbox.x, g.bbox.y)), _i((g.bbox.x2, g.bbox.y2)), (255, 0, 255), 3 if is_target else 1)
        cv2.drawMarker(img, _i(g.aim.center_px), (255, 0, 255), cv2.MARKER_DIAMOND, 16, 2)
        if is_target:
            cv2.putText(img, f"group of {g.count}", (int(g.bbox.x), int(g.bbox.y2) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)
    if res.finger is not None:
        p = _i(res.finger.center_px)
        cv2.circle(img, p, 10, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 16, (0, 0, 0), 2, cv2.LINE_AA)
    if res.target_bbox is not None and res.target_kind.endswith("+finger"):
        tb = res.target_bbox
        cv2.rectangle(img, _i((tb.x, tb.y)), _i((tb.x2, tb.y2)), (0, 255, 255), 2)
        cv2.putText(img, "person + finger", (int(tb.x), int(tb.y2) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 2, cv2.LINE_AA)
    if res.target_kind == "lost":
        side = "right" if res.search_dir > 0 else "left"
        cv2.putText(img, f"LOST - searching {side}", (w // 2 - 120, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255), 2, cv2.LINE_AA)
    if res.target is not None:
        cv2.arrowedLine(img, c, _i(res.target.center_px), (0, 0, 255), 2, tipLength=0.08)
        t = res.target
        txt = f"target {res.target_kind}: yaw {t.yaw_deg:+.1f} pitch {t.pitch_deg:+.1f}"
        if res.target_distance_m is not None:
            txt += f"  dist {res.target_distance_m:.2f} m"
        cv2.putText(img, txt, (8, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    if command is not None and command.valid:
        txt = f"cmd yaw {command.yaw_rate_dps:+.1f} dps  up {command.climb_mps:+.2f} m/s  fwd {command.forward_mps:+.2f} m/s"
        if command.pitch_rate_dps:
            txt += f"  gimbal {command.pitch_rate_dps:+.1f} dps"
        cv2.putText(img, txt, (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw_gestures(img, g, flash: float = 0.0, photo_text: str = ""):
    """Hands, open-palm progress and a photo flash (the fingertip target is drawn by draw())."""
    if g is None:
        return img
    for hand, kind in zip(g.hands, g.gestures):
        col = (0, 255, 255) if kind == "point" else ((255, 200, 0) if kind == "open_palm" else (200, 200, 200))
        lm = hand.landmarks
        for a, b in HAND_EDGES:
            cv2.line(img, _i(lm[a]), _i(lm[b]), col, 2, cv2.LINE_AA)
        if kind:
            cv2.putText(img, kind.replace("_", " "), _i((lm[0][0], lm[0][1] + 20)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, col, 2, cv2.LINE_AA)
    if 0 < g.palm_progress < 1:
        h, w = img.shape[:2]
        cv2.rectangle(img, (w // 2 - 100, 40), (w // 2 - 100 + int(200 * g.palm_progress), 52), (255, 200, 0), -1)
        cv2.putText(img, "hold for photo", (w // 2 - 80, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2,
                    cv2.LINE_AA)
    if flash > 0:
        white = img.copy()
        white[:] = 255
        cv2.addWeighted(white, min(0.8, flash), img, 1 - min(0.8, flash), 0, dst=img)
    if photo_text:
        cv2.putText(img, photo_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return img
