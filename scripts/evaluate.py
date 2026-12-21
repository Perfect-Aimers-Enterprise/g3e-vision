"""Thin wrapper: python scripts/evaluate.py --model M --manifest X  (same as `g3e-vision evaluate`).

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""
import sys

from g3e_vision.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate", *sys.argv[1:]]))
