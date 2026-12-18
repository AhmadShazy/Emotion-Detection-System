"""
scripts/build_technical_reference.py
====================================
Rebuilds docs/Technical-Reference.pdf from docs/TECHNICAL_REFERENCE.md.

The Markdown file is the source of truth; the PDF is only a printable copy.
Before FYP 2 Phase 4 (flaw #18) the PDF had no source in the repository and
had drifted to contract v1.2 while the code was at v1.6.2.

Needs:
  - pandoc on PATH (Markdown -> HTML)
  - Playwright with Chromium (HTML -> PDF):  pip install playwright
                                             python -m playwright install chromium

Run from the repo root:
    python scripts/build_technical_reference.py
"""

import os
import subprocess
import sys
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(PROJECT_ROOT, "docs", "TECHNICAL_REFERENCE.md")
TARGET = os.path.join(PROJECT_ROOT, "docs", "Technical-Reference.pdf")

# Plain, print-friendly styling. Kept here so the build needs no other file.
CSS = """
body { font-family: Helvetica, Arial, sans-serif; font-size: 10pt;
       line-height: 1.4; color: #222; }
header#title-block-header h1.title { font-size: 20pt; margin-bottom: 2pt; }
header#title-block-header p.subtitle { font-size: 11pt; color: #555;
       margin-top: 0; }
h2 { font-size: 13pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt;
     margin-top: 18pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin-top: 12pt; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt 0;
        font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 3pt 5pt; text-align: left;
         vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: Consolas, Menlo, monospace; font-size: 8.5pt;
       background: #f5f5f5; padding: 0 2pt; }
"""


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        css_path = os.path.join(tmp, "style.css")
        html_path = os.path.join(tmp, "reference.html")
        with open(css_path, "w", encoding="utf-8") as fh:
            fh.write(CSS)

        subprocess.run(
            ["pandoc", SOURCE, "--standalone", "--embed-resources",
             "--css", css_path, "-o", html_path],
            check=True,
        )

        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            # CHROMIUM_PATH lets a machine use an already installed Chromium.
            executable = os.environ.get("CHROMIUM_PATH") or None
            browser = p.chromium.launch(executable_path=executable)
            page = browser.new_page()
            page.goto("file://" + html_path)
            page.pdf(
                path=TARGET, format="A4", print_background=True,
                margin={"top": "16mm", "bottom": "16mm",
                        "left": "14mm", "right": "14mm"},
                display_header_footer=True,
                header_template="<span></span>",
                footer_template=(
                    "<div style='font-size:8px;width:100%;text-align:center;"
                    "color:#777'>Emotion Detection System | Technical Reference"
                    " | Page <span class='pageNumber'></span> of "
                    "<span class='totalPages'></span></div>"
                ),
            )
            browser.close()

    print(f"Wrote {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
