"""Print the final Persian report with Pandoc and Chromium."""
from pathlib import Path
import importlib.util
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/reports/final_report_fa.md"
spec = importlib.util.spec_from_file_location("phase4_render", ROOT / "src/phase4/render_report.py")
phase4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase4)


def main():
    pandoc = shutil.which("pandoc")
    browser = next((str(p) for p in (
        Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
        Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
    ) if p.exists()), None) or shutil.which("chromium") or shutil.which("google-chrome")
    if not pandoc or not browser:
        raise SystemExit("Pandoc and Edge/Chromium are required.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        folder = Path(folder)
        html, pdf = folder / "report.html", folder / "report.pdf"
        subprocess.run([pandoc, str(REPORT), "-s", "-t", "html5", "-o", str(html),
                        "-M", "lang=fa", "-M", "title=گزارش نهایی پروژه"], check=True)
        content = html.read_text(encoding="utf-8").replace(
            "<head>", f'<head>\n<base href="{REPORT.parent.as_uri()}/">\n{phase4.CSS}', 1)
        html.write_text(content, encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={folder / 'profile'}", f"--print-to-pdf={pdf}",
                        html.as_uri()], check=True, capture_output=True)
        for _ in range(120):
            if pdf.exists() and pdf.stat().st_size > 1000:
                time.sleep(1)
                break
            time.sleep(.5)
        if not pdf.exists() or pdf.stat().st_size < 1000:
            raise RuntimeError("PDF was not produced.")
        shutil.copyfile(pdf, REPORT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
