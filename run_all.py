"""
Run full misinformation text-mining pipeline: preprocess → RQ1 → RQ2 → RQ3.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    ("Preprocessing", ROOT / "preprocess.py"),
    ("RQ1 — Thematic shift", ROOT / "rq1_analysis.py"),
    ("RQ2 — Platform focus", ROOT / "rq2_analysis.py"),
    ("RQ3 — Integration/siloing", ROOT / "rq3_analysis.py"),
]


def run(script: Path) -> None:
    print(f"\n{'=' * 60}\n  {script.name}\n{'=' * 60}")
    result = subprocess.run([sys.executable, str(script)], cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"Failed: {script.name} (exit {result.returncode})")


def main() -> None:
    for label, script in STEPS:
        print(f"\n>>> {label}")
        run(script)
    print(f"\n{'=' * 60}")
    print("All steps complete.")
    print(f"  Combined report: {ROOT / 'results' / 'COMBINED_REPORT.md'}")
    print(f"  LaTeX tables:    {ROOT / 'results' / 'tables_latex.tex'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
