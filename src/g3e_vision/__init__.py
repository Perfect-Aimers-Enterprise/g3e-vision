"""G3E Vision
Lightweight visual anomaly and event detection framework.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

__version__ = "0.1.0"
__author__ = "Godsave Ogbidor Kawurem"
__copyright__ = "Copyright (c) 2026 Godsave Ogbidor Kawurem."
PROJECT_NAME = "G3E Vision"

from g3e_vision.inference.detector import VideoDetector  # noqa: E402
from g3e_vision.inference.loader import LoadedModel, load_model  # noqa: E402

__all__ = [
    "__version__",
    "__author__",
    "PROJECT_NAME",
    "load_model",
    "LoadedModel",
    "VideoDetector",
]
