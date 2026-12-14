"""CPU-only visual environment analysis, small-target detection, and tracking."""

from aerial_detect.visual.detector import VisualDetector
from aerial_detect.visual.environment import VisualEnvironmentAnalyzer
from aerial_detect.visual.tracker import MultiTargetTracker, annotate_frame

__all__ = [
    "MultiTargetTracker",
    "VisualDetector",
    "VisualEnvironmentAnalyzer",
    "annotate_frame",
]
