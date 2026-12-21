"""Create anonymised copies of paper sources for double-blind submission.

Master files (paper/*.md) keep author blocks wrapped in <!--AUTHOR-->...<!--/AUTHOR-->.
Blocks wrapped in <!--ANON-->...<!--/ANON--> appear only in the anonymous copy.
The script fails if any identifying string remains.

Usage: python scripts/make_anonymous.py [--paper-dir paper] [--out paper/anonymous]

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""
import argparse
import re
from pathlib import Path

IDENTIFYING = ["Kawurem", "Godsave", "Ogbidor", "github.com/", "REPLACE_WITH_GITHUB"]


def anonymise(text: str) -> str:
    text = re.sub(r"<!--AUTHOR-->.*?<!--/AUTHOR-->\n?", "", text, flags=re.S)
    return re.sub(r"<!--/?ANON-->\n?", "", text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default="paper")
    ap.add_argument("--out", default="paper/anonymous")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for f in sorted(Path(a.paper_dir).glob("*.md")):
        t = anonymise(f.read_text(encoding="utf-8"))
        hits = [s for s in IDENTIFYING if s.lower() in t.lower()]
        if hits:
            print(f"FAIL {f.name}: still contains {hits}")
            bad += 1
            continue
        (out / f.name).write_text(t, encoding="utf-8")
        print(f"ok   {f.name} -> {out / f.name}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
