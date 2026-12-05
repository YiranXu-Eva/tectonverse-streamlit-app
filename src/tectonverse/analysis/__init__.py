
from .data_quality import inspect_data_quality
from .outlier_detector import detect_statistical_extremes
from .profiler import profile_data
from .style_advisor import recommend_palette

__all__ = [
    "detect_statistical_extremes",
    "inspect_data_quality",
    "profile_data",
    "recommend_palette",
]
