"""Detector back-ends.  Each one is a callable: ``detect(image_bgr) -> List[Detection]``.

Only this package (and the CLI) needs OpenCV; the core does not.
"""

from .opencv_detectors import make_detector

__all__ = ["make_detector"]
