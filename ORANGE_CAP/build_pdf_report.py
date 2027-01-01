"""Convert COMPREHENSIVE_REPORT.md into a styled, print-ready PDF using Chrome/Edge headless.

Usage (from project root):
    .\\.venv\\Scripts\\python.exe build_pdf_report.py
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "COMPREHENSIVE_REPORT.md"
HTML_PATH = ROOT / "outputs" / "COMPREHENSIVE_REPORT.html"
PDF_PATH = ROOT / "COMPREHENSIVE_REPORT.pdf"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def slugify(text: str) -> str:
    s = re.sub(r"[`*_]", "", text).strip().lower()
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    return s


def inline_md(text: str) -> str:
    """Convert inline Markdown (code, bold, italic, links, escaped chars) safely to HTML."""
    # Protect inline code first using placeholders
    codes: list[str] = []

    def save_code(m: re.Match) -> str:
        idx = len(codes)
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"`([^`]+)`", save_code, text)
    # Protect escaped asterisks \* so they render as literal '*'
    text = text.replace(r"\*", "\x00STAR\x00")
    text = html.escape(text)

    # Links [label](url)
    def repl_link(m: re.Match) -> str:
        label, url = m.group(1), m.group(2)
        return f'<a href="{url}">{label}</a>'

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)
    # Bold + italic
    text = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", text)
    # Bold
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    # Italic
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)

    # Restore escaped literal asterisks and code spans
    text = text.replace("\x00STAR\x00", "*")
    for idx, code_html in enumerate(codes):
        text = text.replace(f"\x00CODE{idx}\x00", code_html)
    return text


def md_to_html_body(md: str) -> tuple[str, str]:
    """Convert Markdown document to HTML body and extract title."""
    lines = md.splitlines()
    out: list[str] = []
    title = "IPL 2027 Orange Cap Prediction"
    i = 0
    in_cover_meta = False
    cover_meta_lines: list[str] = []
    first_h1_done = False

    def is_table_sep(line: str) -> bool:
        return bool(re.match(r"^\s*\|[\s:\-|]+\|\s*$", line))

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            if in_cover_meta and cover_meta_lines:
                in_cover_meta = False
                out.append(
                    '<div class="cover-meta">'
                    + "".join(f"<div>{inline_md(ml)}</div>" for ml in cover_meta_lines)
                    + "</div></div>"
                )
                cover_meta_lines = []
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}\s*$", stripped):
            out.append("<hr>")
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            code_html = html.escape("\n".join(code_lines))
            cls = f' class="lang-{html.escape(lang)}"' if lang else ""
            out.append(f"<pre><code{cls}>{code_html}</code></pre>")
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", line)
        if hm:
            level = len(hm.group(1))
            htext = hm.group(2).strip()
            slug = slugify(htext)
            if level == 1 and not first_h1_done:
                first_h1_done = True
                title = htext
                out.append(
                    '<div class="cover-banner">'
                    '<div class="cover-eyebrow">CRICKET ANALYTICS &amp; MACHINE LEARNING PROJECT</div>'
                    f"<h1>{inline_md(htext)}</h1>"
                )
                in_cover_meta = True
                i += 1
                continue
            cls = ' class="section-heading"' if level == 2 else ""
            out.append(f'<h{level} id="{slug}"{cls}>{inline_md(htext)}</h{level}>')
            i += 1
            continue

        # Cover metadata lines right after H1
        if in_cover_meta:
            cover_meta_lines.append(stripped)
            i += 1
            continue

        # Standalone image ![caption](path)
        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if im:
            alt, src = im.group(1), im.group(2)
            abs_path = (ROOT / src).resolve()
            img_uri = abs_path.as_uri() if abs_path.exists() else src
            out.append(
                f'<figure class="chart-card">'
                f'<img src="{img_uri}" alt="{html.escape(alt)}">'
                f'<figcaption>{html.escape(alt)}</figcaption>'
                f"</figure>"
            )
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            bq_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                bq_lines.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(f'<blockquote class="callout">{inline_md(" ".join(bq_lines))}</blockquote>')
            continue

        # Markdown table
        if "|" in line and i + 1 < len(lines) and is_table_sep(lines[i + 1]):
            header_cells = [c.strip() for c in line.strip().strip("|").split("|")]
            sep_cells = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for sc in sep_cells:
                if sc.startswith(":") and sc.endswith(":"):
                    aligns.append("center")
                elif sc.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows_html = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tds = []
                for idx, cell in enumerate(cells):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    tds.append(f'<td style="text-align:{al}">{inline_md(cell)}</td>')
                rows_html.append("<tr>" + "".join(tds) + "</tr>")
                i += 1
            ths = [
                f'<th style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{inline_md(c)}</th>'
                for idx, c in enumerate(header_cells)
            ]
            # Add compact class for wide tables (10+ columns)
            tbl_cls = "data-table wide-table" if len(header_cells) >= 10 else "data-table"
            out.append(
                f'<div class="table-wrap"><table class="{tbl_cls}">'
                f"<thead><tr>{''.join(ths)}</tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody>"
                f"</table></div>"
            )
            continue

        # Unordered list (clean 1-level nesting without duplicate replacement)
        if re.match(r"^\s*[-*]\s+", line):
            grouped: list[tuple[str, list[str]]] = []
            while i < len(lines) and (re.match(r"^\s*[-*]\s+", lines[i]) or lines[i].strip() == ""):
                if not lines[i].strip():
                    if i + 1 < len(lines) and re.match(r"^\s*[-*]\s+", lines[i + 1]):
                        i += 1
                        continue
                    break
                cur = lines[i]
                indent = len(cur) - len(cur.lstrip(" "))
                text = re.sub(r"^\s*[-*]\s+", "", cur)
                if indent >= 2 and grouped:
                    grouped[-1][1].append(inline_md(text))
                else:
                    grouped.append((inline_md(text), []))
                i += 1
            lis = []
            for main_html, subs in grouped:
                if subs:
                    sub_html = '<ul class="sub-list">' + "".join(f"<li>{s}</li>" for s in subs) + "</ul>"
                    lis.append(f"<li>{main_html}{sub_html}</li>")
                else:
                    lis.append(f"<li>{main_html}</li>")
            out.append("<ul>" + "".join(lis) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\s*\d+\.\s+", line):
            items_html = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                text = re.sub(r"^\s*\d+\.\s+", "", lines[i])
                items_html.append(f"<li>{inline_md(text)}</li>")
                i += 1
            out.append("<ol>" + "".join(items_html) + "</ol>")
            continue

        # Regular paragraph (collect contiguous non-special lines)
        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith(">")
                or nxt.startswith("```")
                or nxt.startswith("![")
                or re.match(r"^-{3,}\s*$", nxt)
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or (nxt.startswith("|") and i + 1 < len(lines) and is_table_sep(lines[i + 1]))
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{inline_md(' '.join(para_lines))}</p>")

    if in_cover_meta and cover_meta_lines:
        out.append(
            '<div class="cover-meta">'
            + "".join(f"<div>{inline_md(ml)}</div>" for ml in cover_meta_lines)
            + "</div></div>"
        )

    return title, "\n".join(out)


CSS = """
@page {
    size: A4;
    margin: 15mm 13mm 17mm 13mm;
    @bottom-center {
        content: "IPL 2027 Orange Cap Prediction — Page " counter(page) " of " counter(pages);
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 7.5pt;
        color: #6B7C93;
    }
}
@page :first {
    margin-top: 12mm;
}

* { box-sizing: border-box; }

body {
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    font-size: 9.2pt;
    line-height: 1.5;
    color: #1F2D3D;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
}

.cover-banner {
    background: linear-gradient(135deg, #1B2A4A 0%, #263E6C 62%, #FF6B00 100%);
    color: #FFFFFF;
    padding: 22px 24px 18px 24px;
    border-radius: 10px;
    margin-bottom: 14px;
    border-bottom: 4px solid #F2B705;
}
.cover-eyebrow {
    font-size: 7.6pt;
    font-weight: 700;
    letter-spacing: 1.6px;
    color: #FFD09E;
    margin-bottom: 6px;
}
.cover-banner h1 {
    font-size: 19pt;
    line-height: 1.22;
    margin: 0 0 12px 0;
    color: #FFFFFF;
    font-weight: 800;
}
.cover-meta {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px 18px;
    font-size: 8.2pt;
    color: #EDF2F8;
    border-top: 1px solid rgba(255,255,255,0.28);
    padding-top: 9px;
}
.cover-meta code {
    background: rgba(255,255,255,0.18);
    color: #FFFFFF;
    border: none;
    padding: 1px 4px;
    font-size: 7.6pt;
}

h2 {
    font-size: 13pt;
    font-weight: 800;
    color: #1B2A4A;
    border-left: 4.5px solid #FF6B00;
    padding: 3px 0 3px 10px;
    margin: 18px 0 8px 0;
    background: #FFF7F1;
    border-radius: 0 4px 4px 0;
    page-break-after: avoid;
    break-after: avoid;
}
h3 {
    font-size: 10.2pt;
    font-weight: 700;
    color: #C44D00;
    margin: 12px 0 5px 0;
    page-break-after: avoid;
    break-after: avoid;
}
p {
    margin: 5px 0 7px 0;
}
hr {
    border: none;
    border-top: 1px solid #E1E7EF;
    margin: 13px 0;
}
a {
    color: #1F5FAD;
    text-decoration: none;
}
code {
    font-family: Consolas, 'Courier New', monospace;
    font-size: 8.1pt;
    background: #F1F4F8;
    color: #B44200;
    padding: 1px 4px;
    border-radius: 3px;
    border: 1px solid #E2E8F0;
}
pre {
    background: #1B2A4A;
    color: #F4F7FA;
    padding: 11px 14px;
    border-radius: 6px;
    overflow-x: auto;
    font-size: 8.3pt;
    line-height: 1.48;
    margin: 8px 0 11px 0;
    border-left: 4px solid #FF6B00;
    page-break-inside: avoid;
    break-inside: avoid;
}
pre code {
    background: transparent;
    color: #F4F7FA;
    border: none;
    padding: 0;
    font-size: 8.2pt;
}

.callout {
    background: #FFF6EE;
    border-left: 4px solid #FF6B00;
    border-radius: 0 6px 6px 0;
    padding: 8px 12px;
    margin: 8px 0 11px 0;
    font-size: 8.6pt;
    color: #3B2818;
    page-break-inside: avoid;
    break-inside: avoid;
}

ul, ol {
    margin: 4px 0 8px 0;
    padding-left: 19px;
}
li {
    margin-bottom: 3.5px;
}
.sub-list {
    margin: 2px 0 2px 0;
    padding-left: 16px;
}

.table-wrap {
    margin: 8px 0 12px 0;
    page-break-inside: avoid;
    break-inside: avoid;
}
.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    line-height: 1.32;
}
.data-table.wide-table {
    font-size: 6.9pt;
    line-height: 1.25;
}
.data-table th {
    background: #1B2A4A;
    color: #FFFFFF;
    font-weight: 700;
    padding: 5px 5.5px;
    border: 1px solid #1B2A4A;
    white-space: nowrap;
}
.data-table.wide-table th {
    padding: 4px 3.5px;
}
.data-table td {
    padding: 4px 5.5px;
    border-bottom: 1px solid #DFE5EC;
    border-left: 1px solid #EEF2F6;
    border-right: 1px solid #EEF2F6;
    vertical-align: top;
}
.data-table.wide-table td {
    padding: 3px 3.5px;
}
.data-table tbody tr:nth-child(even) {
    background: #F8FAFC;
}
.data-table tbody tr:last-child td {
    border-bottom: 2px solid #1B2A4A;
}

.chart-card {
    margin: 10px 0 13px 0;
    padding: 7px 8px 6px 8px;
    border: 1px solid #DCE3EC;
    border-radius: 7px;
    background: #FAFBFD;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
}
.chart-card img {
    max-width: 100%;
    max-height: 108mm;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
    border-radius: 3px;
}
.chart-card figcaption {
    margin-top: 4px;
    font-size: 7.5pt;
    font-style: italic;
    color: #54657A;
}

/* Keep small trailing sections readable */
#table-of-contents + ol {
    column-count: 2;
    column-gap: 24px;
    font-size: 8.6pt;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 8px 16px 8px 28px;
}
#table-of-contents + ol li {
    margin-bottom: 2px;
}
"""


def build_html() -> Path:
    md_text = MD_PATH.read_text(encoding="utf-8")
    title, body = md_to_html_body(md_text)
    full_html = (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>"
    )
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(full_html, encoding="utf-8")
    return HTML_PATH


def render_pdf(html_file: Path, pdf_file: Path):
    browser = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if browser is None:
        raise FileNotFoundError("Neither Chrome nor Edge was found for headless PDF rendering.")

    html_uri = html_file.resolve().as_uri()
    profile_dir = ROOT / ".pdfprofile"
    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        f"--user-data-dir={profile_dir}",
        "--no-pdf-header-footer",
        "--allow-file-access-from-files",
        f"--print-to-pdf={pdf_file}",
        html_uri,
    ]
    print(f"Rendering PDF with: {browser.name}")
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_file.exists():
        print("STDERR:", res.stderr)
        print("STDOUT:", res.stdout)
        sys.exit(res.returncode or 1)
    size_mb = pdf_file.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Created {pdf_file} ({size_mb:.2f} MB)")


def main():
    html_file = build_html()
    print(f"Built HTML: {html_file}")
    render_pdf(html_file, PDF_PATH)


if __name__ == "__main__":
    main()
