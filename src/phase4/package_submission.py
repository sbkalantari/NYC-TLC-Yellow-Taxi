"""Build the phase-four submission archive from the current workspace."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]


def main():
    paths = [
        ROOT / "README_PHASE4.md", ROOT / "AI_USAGE.md", ROOT / "requirements-phase4.txt",
        ROOT / "configs/phase4_config.json",
        ROOT / "notebooks/phase4_advanced_analysis.ipynb",
        ROOT / "outputs/tables/daily_demand_2026_jan_apr.csv",
        ROOT / "outputs/reports/phase_4_report.md", ROOT / "outputs/reports/phase_4_report.pdf",
        *sorted((ROOT / "outputs/phase4").glob("*")),
        *sorted((ROOT / "outputs/figures/phase4").glob("*.png")),
        *sorted((ROOT / "src/phase4").glob("*.py")),
    ]
    with ZipFile(ROOT / "outputs/phase4_submission.zip", "w", ZIP_DEFLATED) as archive:
        for path in paths:
            if path.is_file():
                archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("PHASE4_GIT_REFERENCE.txt", "برچسب فاز چهارم در مخزن GitHub: phase-4\n")


if __name__ == "__main__":
    main()
