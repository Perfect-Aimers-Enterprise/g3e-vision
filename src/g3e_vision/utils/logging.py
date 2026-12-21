"""G3E Vision
Package logging helper.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import logging


def get_logger(name: str = "g3e_vision") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
