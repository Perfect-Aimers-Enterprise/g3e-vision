"""Authorship / attribution audit for G3E Vision. Exit code 1 if any check fails.

Usage: python scripts/audit_attribution.py

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
NAME, COPY = "Godsave Ogbidor Kawurem", "Copyright (c) 2026 Godsave Ogbidor Kawurem"
results: list[tuple[str, bool, str]] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    results.append((label, bool(ok), detail))


def text(p: str) -> str:
    return (ROOT / p).read_text(encoding="utf-8")


textfiles = [p for p in ROOT.rglob("*")
             if p.is_file() and p.suffix in {".py", ".md", ".toml", ".yaml", ".yml", ".cff", ".bib",
                                             ".txt", ".ipynb"}
             and not any(x in p.parts for x in (".git", "dist", "build", "results", "anonymous",
                                                "g3e_vision.egg-info", "__pycache__", ".pytest_cache"))
             and not p.name.endswith(".egg-info")]
blob = {p: p.read_text(encoding="utf-8", errors="ignore") for p in textfiles}

# 1. name spelled correctly everywhere it appears
bad = [str(p.relative_to(ROOT)) for p, t in blob.items()
       if re.search(r"(Godsave|Ogbidor|Kawurem)", t)
       and re.search(r"(Godsav\b|Godsaev|Ogbider|Ogbidor Kawurem(?<!Godsave Ogbidor Kawurem))", t)
       and NAME not in t.replace("Godsave Ogbidor Kawurem", "Godsave Ogbidor Kawurem")]
variants = [str(p.relative_to(ROOT)) for p, t in blob.items()
            if re.search(r"Kawur(?!em)|Kawurem[a-z]|Godsave Kawurem(?! \()", t)
            and p.name not in ("audit_attribution.py", "AUTHOR.md", "STUDY_GUIDE.md")]
check("1 full author name consistent (no misspelt variants)", not bad and not variants,
      f"{bad + variants}")
# 2 package metadata
meta = tomllib.loads(text("pyproject.toml"))
check("2 pyproject author", meta["project"]["authors"][0]["name"] == NAME)
check("2 pyproject urls are placeholders", all(v.startswith("REPLACE_WITH_")
      for v in meta["project"]["urls"].values()), str(meta["project"]["urls"]))
# 3 CITATION.cff
cff = text("CITATION.cff")
r = subprocess.run(["cffconvert", "--validate"], cwd=ROOT, capture_output=True, text=True, check=False)
check("3 CITATION.cff valid + author", r.returncode == 0 and "Kawurem" in cff and "Godsave Ogbidor" in cff,
      (r.stdout + r.stderr).strip()[-120:])
check("3 CITATION has no invented DOI/date/url", not re.search(r"^(doi|date-released|url|repository-code):", cff, re.M))
# 4 README, 5 AUTHOR.md
check("4 README attribution + copyright", NAME in text("README.md") and COPY in text("README.md"))
check("5 AUTHOR.md exists", (ROOT / "AUTHOR.md").is_file() and "Independent" in text("AUTHOR.md"))
# 6 research sources
check("6 paper master files carry the author", all(NAME in text(f"paper/{f}") for f in ("abstract.md", "methodology.md")))
# 7 provenance in artifacts (code + test)
check("7 artifact provenance code", '"author": g3e_vision.__author__' in text("src/g3e_vision/artifact.py"))
check("7 provenance tests exist", "Godsave Ogbidor Kawurem" in text("tests/test_training_and_artifacts.py"))
# 8 no invented URLs
urls = set()
for p, t in blob.items():
    if p.name in ("audit_attribution.py",) or p.suffix == ".bib":
        continue
    urls |= set(re.findall(r"https?://github\.com/[^\s)\"'>]+", t))
ok_urls = {u for u in urls if re.search(r"(USERNAME|<your-username|<you|pytorch/|gaiasd|WaqasSultani)", u)}
check("8 GitHub URLs are placeholders or third-party", urls <= ok_urls, str(sorted(urls - ok_urls)))
# 9 no invented e-mail / ORCID / institution
emails = {m for t in blob.values() for m in re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", t)}
emails = {m for p, t in blob.items() if "tests" not in p.parts for m in re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", t)}  # test fixtures excluded
emails -= {"noreply@anthropic.com"}
orcid = [str(p.relative_to(ROOT)) for p, t in blob.items() if re.search(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", t)]
check("9 no invented e-mail/ORCID", not emails and not orcid, f"{emails} {orcid}")
# 10 no AI authorship
ai = [str(p.relative_to(ROOT)) for p, t in blob.items()
      if re.search(r"(author[s]?\s*[:=].{0,40}(Claude|Anthropic|OpenAI|ChatGPT))", t, re.I)]
check("10 no AI listed as author", not ai, str(ai))
# 11 double blind
r = subprocess.run([sys.executable, "scripts/make_anonymous.py", "--out", tempfile.mkdtemp()],
                   cwd=ROOT, capture_output=True, text=True, check=False)
check("11 anonymised paper copies contain no identity", r.returncode == 0, r.stdout.strip().replace("\n", "; "))
# 12 copyright consistent
lic = text("LICENSE")
cff_ok = "MIT" in lic and COPY in lic
wrong = [str(p.relative_to(ROOT)) for p, t in blob.items()
         if re.search(r"Copyright \(c\) (?!2026 Godsave Ogbidor Kawurem)", t) and p.name != "audit_attribution.py"]
check("12 copyright notices consistent", cff_ok and not wrong, str(wrong))
# 13 module headers
missing = [str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")
           if p.name != "__init__.py" and NAME not in p.read_text(encoding="utf-8")]
check("13 every source module carries the author header", not missing, str(missing))
# 14 third-party attribution
check("14 third-party work credited, not claimed",
      "Temporal Shift Module (Lin, Gan, Han" in text("src/g3e_vision/models/backbone.py")
      and "remain under their own" in lic)

width = max(len(name) for name, _, _ in results)
for label, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {label.ljust(width)}  {'' if ok else detail}")
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
