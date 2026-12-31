"""Reproduce the final experiments and report from official inputs."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Fetch missing TLC monthly files")
    parser.add_argument("--pdf", action="store_true", help="Also render PDF with Pandoc and Chromium")
    args = parser.parse_args()
    steps = [["prepare_data.py", *(["--download"] if args.download else [])],
             ["../phase4/advanced_analysis.py"], ["experiments.py"], ["build_report.py"]]
    if args.pdf:
        steps.extend([["../phase4/render_report.py"], ["render_pdf.py"]])
    for script, *options in steps:
        subprocess.run([sys.executable, str(ROOT / "src/phase5" / script), *options],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
