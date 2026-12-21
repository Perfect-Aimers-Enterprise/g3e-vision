"""Thin wrapper: python scripts/benchmark.py --model M  (same as `g3e-vision benchmark`).

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""
import sys

from g3e_vision.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
