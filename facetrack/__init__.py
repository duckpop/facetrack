"""facetrack: camera-agnostic face finding, distance and aim angles.

Core (pure Python, no dependencies): camera, geometry, tracker, control,
pipeline, sscma, types.  Everything else works on images and needs OpenCV.
"""

from .camera import PRESETS, CameraModel
from .control import AimController, Command, ControlConfig
from .geometry import DistanceConfig
from .pipeline import FaceTrackPipeline, PipelineConfig
from .tracker import TrackerConfig
from .types import Aim, BBox, Detection, FaceResult, FrameResult

__all__ = [
    "PRESETS", "CameraModel", "AimController", "Command", "ControlConfig", "DistanceConfig",
    "FaceTrackPipeline", "PipelineConfig", "TrackerConfig", "Aim", "BBox", "Detection",
    "FaceResult", "FrameResult",
]
