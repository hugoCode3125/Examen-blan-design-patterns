#!/usr/bin/env python3
"""Génère le rapport HTML puis PDF du projet NeuralNetwork-DesignPatterns.

Pipeline : README.md -> HTML (Markdown + diagrammes Mermaid locaux) -> PDF (Chrome headless).
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

PROJECT_DIR = Path(__file__).resolve().parent.parent
README = PROJECT_DIR / "README.md"
RAPPORT_DIR = PROJECT_DIR / "rapport"
HTML_OUT = RAPPORT_DIR / "rapport.html"
PDF_OUT = PROJECT_DIR / "Rapport-Examen-Design-Pattern-NeuralNetwork.pdf"
MERMAID_JS = RAPPORT_DIR / "mermaid.min.js"

TITLE = "Examen Design Pattern"
SUBTITLE = "Réseau de neurones artificiels en Java"
AUTHOR = "Hugues Ouedraogo"
DETAILS = [
    "Filière GLSID — ENSET Mohammedia",
    "Projet Maven : NeuralNetwork-DesignPatterns",
    "Java 21 · Spring Boot 4.1.1 · Spring AOP / AspectJ",
    "17 décembre 2026",
]
PATTERNS = "Strategy · Adapter · State · Observer · Decorator · Aspects AOP · Builder · Factory Method · Template Method"

CSS = """
@page {
    size: A4 portrait;
    margin: 18mm 16mm 18mm 16mm;
}
@page landscape {
    size: A4 landscape;
    margin: 12mm 14mm 12mm 14mm;
}
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
    margin: 0;
    font-family: "Segoe UI", Calibri, Arial, sans-serif;
    color: #1f2937;
    font-size: 10.2pt;
    line-height: 1.48;
    background: #ffffff;
}
.cover {
    height: 263mm;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 8mm 8mm 12mm 8mm;
    page-break-after: always;
    background: linear-gradient(140deg, #eff6ff 0%, #ffffff 55%, #ecfeff 100%);
    border-top: 10px solid #1d4ed8;
    border-bottom: 6px solid #0e7490;
}
.cover .kicker {
    color: #0e7490;
    font-weight: 700;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    font-size: 10pt;
    margin-bottom: 10mm;
}
.cover h1 {
    font-size: 34pt;
    line-height: 1.08;
    color: #1e3a8a;
    margin: 0 0 5mm 0;
    border: none;
    padding: 0;
}
.cover .subtitle {
    font-size: 17pt;
    color: #0f766e;
    font-weight: 600;
    margin-bottom: 14mm;
}
.cover .rule {
    width: 55mm;
    height: 3px;
    background: #f59e0b;
    margin-bottom: 12mm;
}
.cover .author {
    font-size: 14pt;
    font-weight: 700;
    color: #111827;
    margin-bottom: 4mm;
}
.cover .details p {
    margin: 1mm 0;
    font-size: 10.5pt;
    color: #374151;
}
.cover .patterns {
    margin-top: 16mm;
    padding: 5mm 6mm;
    background: rgba(255, 255, 255, 0.75);
    border-left: 4px solid #1d4ed8;
    font-size: 9.5pt;
    color: #1f2937;
}
.cover .patterns strong { color: #1e3a8a; }
.content h1 { display: none; }
h2 {
    font-size: 17pt;
    color: #1e3a8a;
    border-bottom: 2px solid #bfdbfe;
    padding-bottom: 2mm;
    margin: 0 0 4mm 0;
    page-break-before: always;
    page-break-after: avoid;
}
h2:first-of-type { page-break-before: auto; }
h3 {
    font-size: 12.5pt;
    color: #0e7490;
    margin: 6mm 0 2mm 0;
    page-break-after: avoid;
}
h4 { font-size: 11pt; color: #1e3a8a; page-break-after: avoid; }
p { margin: 0 0 2.6mm 0; text-align: justify; }
ul, ol { margin: 0 0 3mm 0; padding-left: 5.5mm; }
li { margin-bottom: 1.2mm; }
strong { color: #111827; }
code {
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    padding: 0.3mm 1mm;
    border-radius: 2px;
    color: #0f172a;
}
pre {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #0e7490;
    border-radius: 3px;
    padding: 3mm 4mm;
    overflow: hidden;
    white-space: pre-wrap;
    word-wrap: break-word;
    font-size: 8.1pt;
    line-height: 1.38;
    margin: 2mm 0 4mm 0;
    page-break-inside: avoid;
}
pre code { background: transparent; padding: 0; font-size: inherit; color: #0f172a; }
table {
    width: 100%;
    border-collapse: collapse;
    margin: 2mm 0 4.5mm 0;
    font-size: 8.9pt;
    page-break-inside: auto;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th {
    background: #1e3a8a;
    color: #ffffff;
    text-align: left;
    padding: 2mm 2.2mm;
    border: 1px solid #1e3a8a;
    font-weight: 600;
}
td {
    padding: 1.7mm 2.2mm;
    border: 1px solid #cbd5e1;
    vertical-align: top;
}
tbody tr:nth-child(even) td { background: #f8fafc; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 5mm 0; }
.mermaid {
    text-align: center;
    margin: 3mm 0 5mm 0;
    page-break-inside: avoid;
}
.mermaid svg {
    max-width: 100%;
    height: auto;
}
p:has(+ .mermaid) {
    page-break-after: avoid;
    break-after: avoid;
}
@page landscape {
    size: A4 landscape;
    margin: 12mm 14mm 12mm 14mm;
}
.landscape {
    page: landscape;
    page-break-before: always;
}
.landscape h2 {
    page-break-before: auto;
    margin-bottom: 3mm;
    text-align: left;
}
.landscape p {
    margin-bottom: 2mm;
}
.landscape .mermaid {
    margin: 1.5mm 0 2.5mm 0;
}
.landscape .mermaid svg {
    width: auto !important;
    height: auto !important;
    max-width: 100% !important;
    max-height: 131mm !important;
    display: block;
    margin: 0 auto;
}
"""


def find_chrome() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("Chrome ou Edge introuvable pour générer le PDF.")


def build_html() -> str:
    readme_text = README.read_text(encoding="utf-8")

    # Retire le bloc de titre/métadonnées du README : la page de garde le reprend.
    body_source = readme_text
    if "\n---\n" in body_source:
        body_source = body_source.split("\n---\n", 1)[1]

    mermaid_blocks: list[str] = []

    def stash_mermaid(match: re.Match[str]) -> str:
        mermaid_blocks.append(html.escape(match.group(1).strip(), quote=False))
        return f"\n\n@@MERMAID_{len(mermaid_blocks) - 1}@@\n\n"

    body_source = re.sub(r"```mermaid\s*\n(.*?)```", stash_mermaid, body_source, flags=re.DOTALL)
    body_html = markdown.markdown(
        body_source,
        extensions=["extra", "sane_lists", "smarty"],
        output_format="html5",
    )

    def restore_mermaid(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return f'<div class="mermaid">\n{mermaid_blocks[index]}\n</div>'

    body_html = re.sub(
        r"<p>\s*@@MERMAID_(\d+)@@\s*</p>", restore_mermaid, body_html
    )
    if "@@MERMAID_" in body_html:
        raise SystemExit("Bloc Mermaid non restauré dans le HTML.")
    if body_html.count('class="mermaid"') != len(mermaid_blocks):
        raise SystemExit(
            f"Diagrammes Mermaid perdus : {body_html.count('class=\"mermaid\"')} au lieu de {len(mermaid_blocks)}."
        )

    # Le diagramme de classes global passe sur une page paysage.
    landscape_re = re.compile(
        r'(<h2[^>]*>3\. Diagramme de classes du mod.*?</h2>.*?)(?=<h2[^>]*>4\.)',
        re.IGNORECASE | re.DOTALL,
    )
    body_html, wrapped = landscape_re.subn(
        r'<section class="landscape">\1</section>', body_html, count=1
    )
    if wrapped != 1:
        raise SystemExit("Section du diagramme de classes global introuvable dans le HTML.")

    cover = f"""
<section class="cover">
  <div class="kicker">Rapport de TD — Design Patterns</div>
  <h1>{html.escape(TITLE)}</h1>
  <div class="subtitle">{html.escape(SUBTITLE)}</div>
  <div class="rule"></div>
  <div class="author">{html.escape(AUTHOR)}</div>
  <div class="details">
    {''.join(f'<p>{html.escape(detail)}</p>' for detail in DETAILS)}
  </div>
  <div class="patterns"><strong>Design patterns :</strong> {html.escape(PATTERNS)}</div>
</section>
"""

    mermaid_script = '<script src="mermaid.min.js"></script>'
    html_text = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>{html.escape(TITLE)} — {html.escape(SUBTITLE)}</title>
<style>{CSS}</style>
</head>
<body>
{cover}
<section class="content">
{body_html}
</section>
{mermaid_script}
<script>
  mermaid.initialize({{
    startOnLoad: true,
    theme: 'default',
    securityLevel: 'loose',
    class: {{ useMaxWidth: true }},
    flowchart: {{ useMaxWidth: true }}
  }});
</script>
</body>
</html>
"""
    HTML_OUT.write_text(html_text, encoding="utf-8")
    return html_text


def chrome_base(chrome: str) -> list[str]:
    return [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        "--hide-scrollbars",
        "--disable-extensions",
        "--disable-background-networking",
    ]


def render_with_chrome(html_text: str) -> None:
    chrome = find_chrome()
    with tempfile.TemporaryDirectory() as profile:
        try:
            result = subprocess.run(
                chrome_base(chrome) + [f"--user-data-dir={profile}", "--virtual-time-budget=20000", "--dump-dom", HTML_OUT.as_uri()],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
        except subprocess.TimeoutExpired as exc:
            raise SystemExit("Délai dépassé pendant le rendu des diagrammes.") from exc
    dom = result.stdout
    expected = html_text.count('class="mermaid"')
    svg_count = dom.count("<svg")
    if svg_count < expected:
        raise SystemExit(f"Diagrammes non rendus : {svg_count} SVG trouvés au lieu de {expected}.")
    if "Syntax error in text" in dom or "Syntax error in text" in result.stderr:
        raise SystemExit("Erreur de syntaxe Mermaid détectée dans un diagramme.")

    with tempfile.TemporaryDirectory() as profile:
        try:
            result = subprocess.run(
                chrome_base(chrome)
                + [
                    f"--user-data-dir={profile}",
                    "--virtual-time-budget=20000",
                    "--run-all-compositor-stages-before-draw",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF_OUT}",
                    HTML_OUT.as_uri(),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise SystemExit("Délai dépassé pendant l'impression PDF.") from exc
    if result.returncode != 0 or not PDF_OUT.exists() or PDF_OUT.stat().st_size < 10_000:
        raise SystemExit("Échec de la génération du PDF :\n" + result.stderr)


def main() -> None:
    html_text = build_html()
    print(f"HTML : {HTML_OUT}")
    render_with_chrome(html_text)
    print(f"PDF  : {PDF_OUT} ({PDF_OUT.stat().st_size} octets)")


if __name__ == "__main__":
    main()
