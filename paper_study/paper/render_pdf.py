"""Render Camera-Ready Two-Column Academic PDF via Headless Chrome from paper.md + Embedded 300-DPI Figures.

Produces `paper_study/paper/defensive_tds_rlaif_paper.pdf` styled in IEEE/ACM two-column format:
  - 8.5 x 11 in (US Letter), 0.65in margins, crisp serif typography (Times New Roman / Georgia)
  - Spanning title/author/abstract header, 2-column body prose, spanning full-width wide tables & figures
  - Base64-embedded 300-DPI matplotlib PNG figures (100% self-contained HTML -> PDF)
"""

from __future__ import annotations

import base64
import html
import re
import shutil
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR.parent / "figures"
MD_PATH = PAPER_DIR / "paper.md"
HTML_PATH = PAPER_DIR / "paper_print.html"
PDF_PATH = PAPER_DIR / "defensive_tds_rlaif_paper.pdf"


def _find_chrome() -> str:
    for candidate in (
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise FileNotFoundError("Chrome/Chromium executable not found on PATH.")


def _embed_img(rel_path: str) -> str:
    img_path = (PAPER_DIR / rel_path).resolve()
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _inline_fmt(text: str) -> str:
    # Escape HTML first
    t = html.escape(text, quote=False)
    # Unescape markdown escaped dollar \$ -> $
    t = t.replace(r"\$", "$")
    # Convert simple inline LaTeX expressions to clean HTML math
    t = t.replace(r"$\Delta = +0.3217$", "<i>&Delta;</i> = +0.3217")
    t = t.replace(r"$\Delta = +0.0181$", "<i>&Delta;</i> = +0.0181")
    t = t.replace(r"$[+0.2737, +0.3707]$", "[+0.2737, +0.3707]")
    t = t.replace(r"$[0.9620, 0.9940]$", "[0.9620, 0.9940]")
    t = t.replace(r"$p = 1.71 \times 10^{-9}$", "<i>p</i> = 1.71 &times; 10<sup>&minus;9</sup>")
    t = t.replace(r"$p = 1.66 \times 10^{-8}$", "<i>p</i> = 1.66 &times; 10<sup>&minus;8</sup>")
    t = t.replace(r"$p = 1.59 \times 10^{-9}$", "<i>p</i> = 1.59 &times; 10<sup>&minus;9</sup>")
    t = t.replace(r"$p = 0.00298$", "<i>p</i> = 0.00298")
    t = t.replace(r"$p = 0.00269$", "<i>p</i> = 0.00269")
    t = t.replace(r"$p=5.31\times10^{-11}$", "<i>p</i> = 5.31 &times; 10<sup>&minus;11</sup>")
    t = t.replace(r"$p=1.30\times10^{-8}$", "<i>p</i> = 1.30 &times; 10<sup>&minus;8</sup>")
    t = t.replace(r"$p=1.59\times10^{-5}$", "<i>p</i> = 1.59 &times; 10<sup>&minus;5</sup>")
    t = t.replace(r"$p=9.62\times10^{-5}$", "<i>p</i> = 9.62 &times; 10<sup>&minus;5</sup>")
    t = t.replace(r"$p=0.497$", "<i>p</i> = 0.497")
    t = t.replace(r"$1.71 \times 10^{-9}$", "1.71 &times; 10<sup>&minus;9</sup>")
    t = t.replace(r"$1.66 \times 10^{-8}$", "1.66 &times; 10<sup>&minus;8</sup>")
    t = t.replace(r"$3.67 \times 10^{-7}$", "3.67 &times; 10<sup>&minus;7</sup>")
    t = t.replace(r"$3.66 \times 10^{-7}$", "3.66 &times; 10<sup>&minus;7</sup>")
    t = t.replace(r"$2.75 \times 10^{-9}$", "2.75 &times; 10<sup>&minus;9</sup>")
    t = t.replace(r"$d = 1.793$", "<i>d</i> = 1.793")
    t = t.replace(r"$d = 1.837$", "<i>d</i> = 1.837")
    t = t.replace(r"$d = 1.244$", "<i>d</i> = 1.244")
    t = t.replace(r"$d$", "<i>d</i>")
    t = t.replace(r"$W = 0.0$", "<i>W</i> = 0.0")
    t = t.replace(r"$p$-values", "<i>p</i>-values")
    t = t.replace(r"$p$", "<i>p</i>")
    t = t.replace(r"$N = 50$", "<i>N</i> = 50")
    t = t.replace(r"$N=50$", "<i>N</i> = 50")
    t = t.replace(r"$N = 200$", "<i>N</i> = 200")
    t = t.replace(r"$\le$", "&le;")
    t = t.replace(r"$\ge$", "&ge;")
    t = t.replace(r"$\times$", "&times;")
    t = t.replace(r"$\to$", "&rarr;")
    t = t.replace(r"$\Delta$", "&Delta;")
    t = t.replace(r"$\beta=0.1$", "&beta; = 0.1")
    t = t.replace(r"$\rho = 0.2111$", "&rho; = 0.2111")
    t = t.replace(r"$r = 8$", "<i>r</i> = 8")
    t = t.replace(r"$\alpha = 16$", "&alpha; = 16")
    t = t.replace(r"$0.05$", "0.05")
    t = t.replace(r"$0.12$", "0.12")
    t = t.replace(r"$0.10$", "0.10")
    t = t.replace(r"$0.04$", "0.04")
    t = t.replace(r"$0.02$", "0.02")
    t = t.replace(r"$(x, y_w, y_l)$", "(<i>x</i>, <i>y<sub>w</sub></i>, <i>y<sub>l</sub></i>)")
    t = t.replace(r"$\pi_{\text{ref}}$", "&pi;<sub>ref</sub>")
    t = t.replace(r"$\pi_{\text{SFT}}$", "&pi;<sub>SFT</sub>")
    t = t.replace(r"$\pi_{\text{ref}} = \pi_{\text{SFT}}$", "&pi;<sub>ref</sub> = &pi;<sub>SFT</sub>")
    t = t.replace(r"$\pi_{\text{ref}}=\pi_{\text{SFT}}$", "&pi;<sub>ref</sub> = &pi;<sub>SFT</sub>")
    t = t.replace(r"$\pi_\theta$", "&pi;<sub>&theta;</sub>")
    t = t.replace(r"$R_{\text{RLVR}}(y, x) \in [0, 1]$", "<i>R</i><sub>RLVR</sub>(<i>y</i>, <i>x</i>) &isin; [0, 1]")
    t = t.replace(r"$H \in [0,1]$", "<i>H</i> &isin; [0, 1]")
    t = t.replace(r"$F \in [0,1]$", "<i>F</i> &isin; [0, 1]")
    t = t.replace(r"$L \in [0,1]$", "<i>L</i> &isin; [0, 1]")
    t = t.replace(r"$S \in \{0.0, 0.3, 0.4, 1.0\}$", "<i>S</i> &isin; {0.0, 0.3, 0.4, 1.0}")
    t = t.replace(r"$C \in [0,1]$", "<i>C</i> &isin; [0, 1]")
    t = t.replace(r"$P_{\text{pen}} \in [0, 0.25]$", "<i>P</i><sub>pen</sub> &isin; [0, 0.25]")
    t = t.replace(r"$0.6\,R_{\text{RLVR}} + 0.4\,R_{\text{RLAIF}}$", "0.6&thinsp;<i>R</i><sub>RLVR</sub> + 0.4&thinsp;<i>R</i><sub>RLAIF</sub>")
    # Inline code (handle double-backtick spans first, then single-backtick spans)
    t = re.sub(r"``\s*([^`]+?`[^`]*?)\s*``", r"<code>\1</code>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    # Bold + italic
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
    # Links (bare https://doi.org/...)
    t = re.sub(r"(https://doi\.org/[^\s<]+)", r'<a href="\1">\1</a>', t)
    return t


def build_html(md_text: str) -> str:
    lines = md_text.splitlines()
    title = ""
    abstract_paras: list[str] = []
    keywords = ""
    body_blocks: list[str] = []

    i = 0
    in_abstract = False
    in_refs = False
    list_buf: list[tuple[str, str]] = []  # ("ul"|"ol", html_item)

    def flush_list() -> None:
        nonlocal list_buf
        if not list_buf:
            return
        tag = list_buf[0][0]
        cls = ' class="refs"' if in_refs else ""
        items = "".join(f"<li>{item}</li>" for _, item in list_buf)
        body_blocks.append(f"<{tag}{cls}>{items}</{tag}>")
        list_buf = []

    while i < len(lines):
        raw = lines[i]
        s = raw.strip()

        if not s or s == "---":
            flush_list()
            i += 1
            continue

        if s.startswith("# ") and not title:
            title = _inline_fmt(s[2:].strip())
            i += 1
            continue

        if s.startswith("**Author:**") or s.startswith("**Authors:**") or s.startswith("**Affiliation:**") or s.startswith("**Artifact & Code:**"):
            i += 1
            continue

        if s == "## Abstract":
            in_abstract = True
            i += 1
            continue

        if in_abstract:
            if s.startswith("**Keywords:**"):
                keywords = _inline_fmt(s)
                in_abstract = False
                i += 1
                continue
            if s.startswith("## "):
                in_abstract = False
            else:
                abstract_paras.append(_inline_fmt(s))
                i += 1
                continue

        # Display equation
        if s.startswith("$$") and s.endswith("$$"):
            flush_list()
            body_blocks.append(
                '<div class="equation">'
                '<span><i>R</i><sub>RLVR</sub>(<i>y</i>, <i>x</i>) = clip<sub>[0,1]</sub>'
                '(0.40<i>H</i> + 0.25<i>F</i> + 0.15<i>L</i> + 0.10<i>S</i> + 0.10<i>C</i> &minus; <i>P</i><sub>pen</sub>)</span>'
                '<span class="eqno">(1)</span></div>'
            )
            i += 1
            continue

        # Image + caption on next line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            flush_list()
            alt, rel = m_img.group(1), m_img.group(2)
            caption = ""
            if i + 1 < len(lines) and lines[i + 1].strip().startswith("*Figure"):
                caption = _inline_fmt(lines[i + 1].strip().strip("*"))
                i += 1
            data_uri = _embed_img(rel)
            body_blocks.append(
                f'<figure class="span-all"><img src="{data_uri}" alt="{html.escape(alt)}" />'
                f'<figcaption>{caption}</figcaption></figure>'
            )
            i += 1
            continue

        # Headings
        if s.startswith("## "):
            flush_list()
            heading = _inline_fmt(s[3:].strip())
            in_refs = heading.strip().lower() == "references"
            body_blocks.append(f"<h2>{heading}</h2>")
            i += 1
            continue
        if s.startswith("### "):
            flush_list()
            body_blocks.append(f"<h3>{_inline_fmt(s[4:].strip())}</h3>")
            i += 1
            continue

        # Table title + markdown table block
        if s.startswith("**Table ") and i + 2 < len(lines) and lines[i + 2].strip().startswith("|"):
            flush_list()
            cap = _inline_fmt(s.strip("*"))
            i += 2
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            headers = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
            rows = []
            for tl in tbl_lines[2:]:
                rows.append([c.strip() for c in tl.strip("|").split("|")])
            wide = len(headers) >= 6
            cls = "table-wrap span-all" if wide else "table-wrap"
            thead = "".join(f"<th>{_inline_fmt(h)}</th>" for h in headers)
            tbody = "".join(
                "<tr>" + "".join(f"<td>{_inline_fmt(c)}</td>" for c in r) + "</tr>"
                for r in rows
            )
            body_blocks.append(
                f'<div class="{cls}"><div class="table-caption">{cap}</div>'
                f'<table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></div>'
            )
            continue

        # Unordered list
        if s.startswith("- "):
            if list_buf and list_buf[0][0] != "ul":
                flush_list()
            list_buf.append(("ul", _inline_fmt(s[2:].strip())))
            i += 1
            continue

        # Ordered list
        m_ol = re.match(r"^\d+\.\s+(.*)$", s)
        if m_ol:
            if list_buf and list_buf[0][0] != "ol":
                flush_list()
            list_buf.append(("ol", _inline_fmt(m_ol.group(1).strip())))
            i += 1
            continue

        # Regular paragraph
        flush_list()
        body_blocks.append(f"<p>{_inline_fmt(s)}</p>")
        i += 1

    flush_list()
    abs_html = "".join(f"<p>{p}</p>" for p in abstract_paras)
    body_html = "\n".join(body_blocks)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(re.sub(r'<[^>]+>', '', title))}</title>
<style>
  @page {{
    size: letter;
    margin: 0.62in 0.58in 0.68in 0.58in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Georgia, serif;
      font-size: 9pt;
      color: #444;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 9.2pt;
    line-height: 1.32;
    color: #111;
    margin: 0;
  }}
  header.paper-header {{
    text-align: center;
    margin-bottom: 11pt;
    padding-bottom: 8pt;
    border-bottom: 1.2pt solid #222;
  }}
  header.paper-header h1 {{
    font-size: 15.2pt;
    line-height: 1.18;
    margin: 0 0 7pt 0;
    font-weight: 700;
    letter-spacing: -0.1pt;
  }}
  .author-block {{
    font-size: 9.6pt;
    line-height: 1.35;
    color: #222;
  }}
  .author-block .author-name {{ font-weight: 700; font-size: 10.2pt; }}
  .author-block .email {{ font-family: "Consolas", "Courier New", monospace; font-size: 8.6pt; color: #333; }}
  .abstract-box {{
    background: #f7f8fa;
    border-left: 2.5pt solid #005b96;
    padding: 7pt 10pt;
    margin: 0 0 11pt 0;
    text-align: justify;
    font-size: 8.6pt;
    line-height: 1.3;
  }}
  .abstract-box .abs-title {{
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    font-size: 8.4pt;
    margin-bottom: 3pt;
    color: #004675;
  }}
  .abstract-box p {{ margin: 0 0 4pt 0; }}
  .abstract-box .kw {{ margin-top: 4pt; font-size: 8.2pt; color: #333; }}

  main.two-col {{
    column-count: 2;
    column-gap: 0.22in;
    text-align: justify;
    hyphens: auto;
  }}
  h2 {{
    font-size: 10.6pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.2pt;
    text-align: left;
    border-bottom: 0.6pt solid #888;
    padding-bottom: 1.5pt;
    margin: 10pt 0 4.5pt 0;
    break-after: avoid;
    color: #0d2b45;
  }}
  h3 {{
    font-size: 9.5pt;
    font-weight: 700;
    text-align: left;
    margin: 7pt 0 3pt 0;
    break-after: avoid;
    color: #1f3b53;
  }}
  p {{ margin: 0 0 5pt 0; }}
  ul, ol {{
    margin: 2pt 0 5.5pt 0;
    padding-left: 14pt;
  }}
  li {{ margin-bottom: 2.5pt; }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.9pt;
    background: #f1f4f8;
    padding: 0.5pt 2pt;
    border-radius: 2pt;
  }}
  .equation {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #fafafa;
    border: 0.5pt solid #ddd;
    padding: 4.5pt 7pt;
    margin: 5.5pt 0;
    font-size: 8.6pt;
    break-inside: avoid;
  }}
  .equation .eqno {{ color: #444; font-weight: 600; }}
  .span-all {{
    column-span: all;
    break-inside: avoid;
  }}
  figure {{
    margin: 7pt 0 8pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    max-width: 97%;
    max-height: 2.75in;
    object-fit: contain;
    display: block;
    margin: 0 auto 3.5pt auto;
  }}
  figcaption {{
    font-size: 8.1pt;
    color: #2d3748;
    text-align: left;
    line-height: 1.25;
    padding: 0 4pt;
  }}
  .table-wrap {{
    margin: 6pt 0 8pt 0;
    break-inside: avoid;
  }}
  .table-caption {{
    font-size: 8.2pt;
    font-weight: 700;
    color: #1a202c;
    margin-bottom: 3pt;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.5pt;
    line-height: 1.22;
    text-align: left;
  }}
  thead th {{
    border-top: 1.2pt solid #1a202c;
    border-bottom: 0.8pt solid #1a202c;
    padding: 3pt 3.5pt;
    background: #f4f6f9;
    font-weight: 700;
  }}
  tbody td {{
    border-bottom: 0.4pt solid #d8dee6;
    padding: 2.5pt 3.5pt;
    vertical-align: top;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.2pt solid #1a202c;
  }}
  ul.refs {{
    list-style: none;
    padding-left: 12pt;
    text-indent: -12pt;
    font-size: 7.8pt;
    line-height: 1.26;
  }}
  ul.refs li {{ margin-bottom: 3.5pt; }}
  a {{ color: #004b87; text-decoration: none; }}
</style>
</head>
<body>
  <header class="paper-header">
    <h1>{title}</h1>
    <div class="author-block" style="display:flex;justify-content:center;gap:28pt;margin-top:4pt;">
      <div>
        <div class="author-name">hobby-programmer-5000</div>
        <div>Independent Researcher</div>
        <div class="email">hobbyprogrammer5000@gmail.com</div>
      </div>
      <div>
        <div class="author-name">Antigravity</div>
        <div>AI Co-Author (Google DeepMind AI Assistant)</div>
        <div class="email">CRediT disclosure in CONTRIBUTORS.md</div>
      </div>
    </div>
    <div style="font-size:8.1pt;color:#555;margin-top:5pt;">Preprint &middot; Defensive TDS Polyglot Security Study &middot; MIT License &middot; Human&ndash;AI Co-Authored Open Artifact</div>
  </header>

  <section class="abstract-box">
    <div class="abs-title">Abstract</div>
    {abs_html}
    <div class="kw">{keywords}</div>
  </section>

  <main class="two-col">
    {body_html}
  </main>
</body>
</html>
"""


def build_ko_summary_html(md_text: str) -> str:
    """Render clean single-column Korean executive summary PDF matching Zenodo archival style."""
    lines = md_text.splitlines()
    title = ""
    blocks: list[str] = []
    list_buf: list[str] = []
    i = 0

    def flush_ul() -> None:
        nonlocal list_buf
        if list_buf:
            blocks.append("<ul>" + "".join(f"<li>{x}</li>" for x in list_buf) + "</ul>")
            list_buf = []

    while i < len(lines):
        s = lines[i].strip()
        if not s or s == "---":
            flush_ul()
            i += 1
            continue
        if s.startswith("# ") and not title:
            title = _inline_fmt(s[2:].strip())
            i += 1
            continue
        if s.startswith("## "):
            flush_ul()
            blocks.append(f"<h2>{_inline_fmt(s[3:].strip())}</h2>")
            i += 1
            continue
        if s.startswith("### "):
            flush_ul()
            blocks.append(f"<h3>{_inline_fmt(s[4:].strip())}</h3>")
            i += 1
            continue
        if s.startswith("|"):
            flush_ul()
            tbl: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i].strip())
                i += 1
            headers = [c.strip() for c in tbl[0].strip("|").split("|")]
            rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in tbl[2:]]
            th = "".join(f"<th>{_inline_fmt(h)}</th>" for h in headers)
            tb = "".join("<tr>" + "".join(f"<td>{_inline_fmt(c)}</td>" for c in r) + "</tr>" for r in rows)
            blocks.append(f"<table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>")
            continue
        if s.startswith("- "):
            list_buf.append(_inline_fmt(s[2:].strip()))
            i += 1
            continue
        flush_ul()
        blocks.append(f"<p>{_inline_fmt(s)}</p>")
        i += 1
    flush_ul()

    fig2_uri = _embed_img("../figures/fig2_ablation_ci.png")
    fig4_uri = _embed_img("../figures/fig4_stack_and_pareto.png")
    blocks.append(
        f'<figure><img src="{fig2_uri}" alt="Ablation CI" />'
        '<figcaption>그림 1. 50개 완전 분리 홀드아웃 저장소(640토큰 엣지 예산) 대상 5종 1.5B Ablation 및 7B/프론티어 비교 (95% Bootstrap CI).</figcaption></figure>'
    )
    blocks.append(
        f'<figure><img src="{fig4_uri}" alt="Cross-stack and Pareto" />'
        '<figcaption>그림 2. (a) 8개 백엔드 스택 및 실제 오픈소스 6개 저장소 일반화 성능, (b) 추론 지연–정확도 및 1,000건당 비용 트레이드오프.</figcaption></figure>'
    )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<title>Defensive TDS Korean Executive Summary</title>
<style>
  @page {{
    size: A4;
    margin: 0.68in 0.65in 0.72in 0.65in;
    @bottom-center {{ content: counter(page); font-family: "Malgun Gothic", sans-serif; font-size: 8.5pt; color: #555; }}
  }}
  body {{
    font-family: "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
    font-size: 9.5pt;
    line-height: 1.52;
    color: #1a202c;
    margin: 0;
  }}
  header {{
    border-bottom: 1.6pt solid #0d2b45;
    padding-bottom: 8pt;
    margin-bottom: 12pt;
  }}
  header h1 {{ font-size: 14.2pt; line-height: 1.32; margin: 0 0 4pt 0; color: #0d2b45; }}
  header .sub {{ font-size: 8.8pt; color: #4a5568; }}
  h2 {{ font-size: 11pt; color: #0d2b45; border-bottom: 0.6pt solid #cbd5e0; padding-bottom: 2pt; margin: 12pt 0 5pt 0; break-after: avoid; }}
  h3 {{ font-size: 9.8pt; color: #2b4c7e; margin: 8pt 0 4pt 0; break-after: avoid; }}
  p {{ margin: 0 0 6pt 0; }}
  ul {{ margin: 2pt 0 7pt 0; padding-left: 16pt; }}
  li {{ margin-bottom: 3pt; }}
  code {{ font-family: "Consolas", monospace; font-size: 8.4pt; background: #edf2f7; padding: 0.5pt 3pt; border-radius: 2pt; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 8.0pt; margin: 7pt 0 9pt 0; break-inside: avoid; }}
  th {{ background: #f1f5f9; border-top: 1.2pt solid #1a202c; border-bottom: 0.8pt solid #1a202c; padding: 4pt; text-align: left; }}
  td {{ border-bottom: 0.4pt solid #cbd5e0; padding: 3.5pt 4pt; }}
  tbody tr:last-child td {{ border-bottom: 1.2pt solid #1a202c; }}
  figure {{ margin: 9pt 0; text-align: center; break-inside: avoid; }}
  figure img {{ max-width: 96%; max-height: 2.8in; object-fit: contain; }}
  figcaption {{ font-size: 8.2pt; color: #4a5568; margin-top: 3pt; text-align: left; }}
</style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <div class="sub">Korean Executive Summary &middot; hobby-programmer-5000 &amp; Antigravity (Google DeepMind AI Assistant) &middot; MIT License</div>
  </header>
  {"".join(blocks)}
</body>
</html>
"""


def _chrome_print(html_path: Path, pdf_path: Path) -> None:
    cmd = [
        _find_chrome(),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome PDF export failed (rc={res.returncode}): {res.stderr}")


def main() -> int:
    md_text = MD_PATH.read_text(encoding="utf-8")
    html_out = build_html(md_text)
    HTML_PATH.write_text(html_out, encoding="utf-8")
    _chrome_print(HTML_PATH, PDF_PATH)
    manuscript_copy = PAPER_DIR / "manuscript_en.pdf"
    manuscript_copy.write_bytes(PDF_PATH.read_bytes())
    print(f"[render_pdf] Wrote {PDF_PATH.name} & {manuscript_copy.name} ({PDF_PATH.stat().st_size / 1024.0:.1f} KB).")

    ko_md = PAPER_DIR / "summary_ko.md"
    if ko_md.exists():
        ko_html = PAPER_DIR / "summary_ko_print.html"
        ko_pdf = PAPER_DIR / "executive_summary_ko.pdf"
        ko_html.write_text(build_ko_summary_html(ko_md.read_text(encoding="utf-8")), encoding="utf-8")
        _chrome_print(ko_html, ko_pdf)
        ko_html.unlink(missing_ok=True)
        print(f"[render_pdf] Wrote {ko_pdf.name} ({ko_pdf.stat().st_size / 1024.0:.1f} KB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
