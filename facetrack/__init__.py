"""facetrack: camera-agnostic face finding, distance and aim angles.

Core (pure Python, no dependencies): camera, geometry, tracker, control,
pipeline, sscma, types.  OpenCV is only used by ``detectors``, ``draw`` and
the CLI tools.
"""

from .camera import PRESETS, CameraModel
from .control import AimController, Command, ControlConfig
from .geometry import DistanceConfig
from .pipeline import FaceTrackPipeline, PipelineConfig
from .tracker import TrackerConfig
from .types import Aim, BBox, Detection, FaceResult, FrameResult

__version__ = "0.1.0"
__all__ = [
    "PRESETS", "CameraModel", "AimController", "Command", "ControlConfig", "DistanceConfig",
    "FaceTrackPipeline", "PipelineConfig", "TrackerConfig", "Aim", "BBox", "Detection",
    "FaceResult", "FrameResult",
]
