"""Render the Persian Markdown report with Pandoc and a Chromium browser."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "outputs/reports/phase_4_report.md"
CSS = """
<style>
@page { size: A4; margin: 16mm 17mm; }
html { direction: rtl; }
body { font-family: Tahoma, 'Segoe UI', sans-serif; font-size: 10.5pt;
       line-height: 1.75; color: #172a3a; }
header#title-block-header { display: none; }
h1, h2 { color: #164e63; line-height: 1.5; break-after: avoid; }
h1 { font-size: 19pt; } h2 { font-size: 14pt; margin-top: 1.1em; }
p { orphans: 3; widows: 3; }
img { max-width: 100%; max-height: 105mm; object-fit: contain; }
figure { break-inside: avoid; margin: 1em 0; }
table { border-collapse: collapse; width: 100%; font-size: 8pt;
        direction: ltr; overflow-wrap: anywhere; break-inside: avoid; }
th, td { border: 1px solid #b8c8d0; padding: 4px; }
tr { break-inside: avoid; } th { background: #e6f1f4; }
pre, code { direction: ltr; unicode-bidi: isolate; font-family: Consolas, monospace;
            overflow-wrap: anywhere; }
</style>
"""


def main():
    pandoc = shutil.which("pandoc")
    browser = next((str(p) for p in (
        Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
        Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
    ) if p.exists()), None) or shutil.which("chromium") or shutil.which("google-chrome")
    if not pandoc or not browser:
        raise SystemExit("Pandoc and Edge/Chromium are required to render the PDF.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        folder = Path(temp)
        html = folder / "report.html"
        subprocess.run([pandoc, str(REPORT), "-s", "-t", "html5", "-o", str(html),
                        "-M", "lang=fa", "-M", "title=گزارش فاز چهارم"], check=True)
        content = html.read_text(encoding="utf-8").replace(
            "<head>", f'<head>\n<base href="{REPORT.parent.as_uri()}/">\n{CSS}', 1)
        html.write_text(content, encoding="utf-8")
        pdf = folder / "report.pdf"
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={folder / 'profile'}", f"--print-to-pdf={pdf}",
                        html.as_uri()], check=True, capture_output=True)
        for _ in range(120):
            if pdf.exists() and pdf.stat().st_size > 1000:
                time.sleep(1)
                break
            time.sleep(0.5)
        if not pdf.exists() or pdf.stat().st_size < 1000:
            raise RuntimeError("Browser did not produce a valid PDF.")
        shutil.copyfile(pdf, REPORT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
