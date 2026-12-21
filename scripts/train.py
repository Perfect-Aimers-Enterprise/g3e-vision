"""Thin wrapper: python scripts/train.py --config configs/train.yaml  (same as `g3e-vision train`).

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""
import sys

from g3e_vision.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
