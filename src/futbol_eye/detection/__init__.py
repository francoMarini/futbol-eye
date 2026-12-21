"""Object detection: protocol, class mapping and the YOLO adapter."""

from futbol_eye.detection.class_map import map_classes
from futbol_eye.detection.protocols import Detector

__all__ = ["Detector", "map_classes"]
