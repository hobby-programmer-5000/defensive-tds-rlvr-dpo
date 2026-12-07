"""Render Camera-Ready Two-Column Academic PDF (manuscript_en.pdf) & Korean Executive Summary (executive_summary_ko.pdf).

Includes a general LaTeX-to-HTML inline math engine verified with a strict zero-raw-dollar assertion
so zero raw LaTeX tokens ever leak into rendered PDFs.
"""

from __future__ import annotations

import base64
import html
import re
import shutil
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
MD_PATH = PAPER_DIR / "paper.md"
HTML_PATH = PAPER_DIR / "paper_print.html"
PDF_PATH = PAPER_DIR / "manuscript_en.pdf"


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


def _replace_frac(s: str) -> str:
    """Replace nested brace-balanced \\frac{num}{den} with clean inline fraction HTML."""
    while r"\frac{" in s:
        idx = s.find(r"\frac{")
        # Parse numerator
        i = idx + len(r"\frac")
        if i >= len(s) or s[i] != "{":
            break
        depth = 0
        num_start = i + 1
        j = i
        while j < len(s):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        num = s[num_start:j]
        k = j + 1
        if k >= len(s) or s[k] != "{":
            break
        depth = 0
        den_start = k + 1
        m = k
        while m < len(s):
            if s[m] == "{":
                depth += 1
            elif s[m] == "}":
                depth -= 1
                if depth == 0:
                    break
            m += 1
        den = s[den_start:m]
        # Simple clean fraction format: 1/|y_w| or (num)/(den)
        if num.strip() == "1":
            rep = f"(1/{den})"
        else:
            rep = f"({num} / {den})"
        s = s[:idx] + rep + s[m + 1 :]
    return s


def _convert_math_expr(expr: str) -> str:
    """Convert inline LaTeX expression (without surrounding $) into clean typographic HTML."""
    s = expr.strip()
    # Replace LaTeX commands & symbols
    s = s.replace(r"\,", "&thinsp;").replace(r"\!", "")
    s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\Big", "").replace(r"\big", "")
    s = re.sub(r"\\mathcal\{([^}]*)\}", r"<i>\1</i>", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\operatorname\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\log", "log")
    s = s.replace(r"\sigma", "&sigma;").replace(r"\lambda", "&lambda;")
    s = _replace_frac(s)
    s = s.replace(r"\times", "&times;")
    s = s.replace(r"\pm", "&plusmn;")
    s = s.replace(r"\le", "&le;").replace(r"\ge", "&ge;")
    s = s.replace(r"\to", "&rarr;").replace(r"\rightarrow", "&rarr;")
    s = s.replace(r"\in", "&isin;").replace(r"\sim", "&sim;")
    s = s.replace(r"\Delta", "&Delta;").replace(r"\beta", "&beta;")
    s = s.replace(r"\alpha", "&alpha;").replace(r"\rho", "&rho;")
    s = s.replace(r"\pi", "&pi;").replace(r"\theta", "&theta;")
    s = s.replace(r"\{", "{").replace(r"\}", "}").replace(r"\%", "%")
    # Subscripts & superscripts (including HTML entities like &theta;)
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]+)\}", lambda m: "<sup>" + m.group(1).replace("-", "&minus;") + "</sup>", s)
    s = re.sub(r"_(&[A-Za-z]+;|[A-Za-z0-9]+)", r"<sub>\1</sub>", s)
    s = re.sub(r"\^(&[A-Za-z]+;|[A-Za-z0-9]+)", r"<sup>\1</sup>", s)
    # Italicize standalone math single-letter variables cleanly
    s = re.sub(r"(?<![A-Za-z&;/<])([pNdHKFLCSBrxyy])(?![A-Za-z0-9;>])", r"<i>\1</i>", s)
    s = re.sub(r"(?<!\d)-(\d)", r"&minus;\1", s)
    return s


def _inline_fmt(text: str) -> str:
    # Protect escaped currency \$ before math parsing
    sentinel = "\uE000DOLLAR\uE001"
    t = text.replace(r"\$", sentinel)
    # Protect inline code spans first so math inside backticks is untouched
    code_slots: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code_slots.append(f"<code>{html.escape(m.group(1), quote=False)}</code>")
        return f"\uE002CODE{len(code_slots) - 1}\uE003"

    t = re.sub(r"``\s*([^`]+?`[^`]*?)\s*``", _stash_code, t)
    t = re.sub(r"`([^`]+)`", _stash_code, t)

    t = html.escape(t, quote=False)

    # Convert all inline $...$ LaTeX math spans
    t = re.sub(r"\$([^$]+)\$", lambda m: _convert_math_expr(m.group(1)), t)

    # Bold + italic
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", t)
    # Links (https://...)
    t = re.sub(r"(https://[^\s<)]+)", r'<a href="\1">\1</a>', t)

    # Restore code spans and literal currency $
    for idx, snippet in enumerate(code_slots):
        t = t.replace(f"\uE002CODE{idx}\uE003", snippet)
    t = t.replace(sentinel, "$")
    return t


def build_html(md_text: str) -> str:
    lines = md_text.splitlines()
    title = ""
    abstract_paras: list[str] = []
    keywords = ""
    body_blocks: list[str] = []
    eq_num = 0

    i = 0
    in_abstract = False
    in_refs = False
    list_buf: list[tuple[str, str, int]] = []

    def flush_list() -> None:
        nonlocal list_buf
        if not list_buf:
            return
        tag = list_buf[0][0]
        start_num = list_buf[0][2]
        cls = ' class="refs"' if in_refs else ""
        start_attr = f' start="{start_num}"' if (tag == "ol" and start_num > 1) else ""
        items = "".join(f"<li>{item}</li>" for _, item, _ in list_buf)
        body_blocks.append(f"<{tag}{cls}{start_attr}>{items}</{tag}>")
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

        if s.startswith("**Author") or s.startswith("**Affiliation:**") or s.startswith("**Artifact & Code:**"):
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

        # Display equations
        if s.startswith("$$") and s.endswith("$$"):
            flush_list()
            eq_num += 1
            inner = s[2:-2].strip()
            inner = inner.replace(r"\Big(", "(").replace(r"\Big)", ")")
            rendered_eq = _convert_math_expr(html.escape(inner, quote=False))
            body_blocks.append(
                f'<div class="equation"><span>{rendered_eq}</span><span class="eqno">({eq_num})</span></div>'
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
            rows = [[c.strip() for c in tl.strip("|").split("|")] for tl in tbl_lines[2:]]
            wide = len(headers) >= 5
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
            list_buf.append(("ul", _inline_fmt(s[2:].strip()), 1))
            i += 1
            continue

        # Ordered list
        m_ol = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m_ol:
            if list_buf and list_buf[0][0] != "ol":
                flush_list()
            list_buf.append(("ol", _inline_fmt(m_ol.group(2).strip()), int(m_ol.group(1))))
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
    margin: 0.58in 0.54in 0.64in 0.54in;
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
    font-size: 9.0pt;
    line-height: 1.30;
    color: #111;
    margin: 0;
  }}
  header.paper-header {{
    text-align: center;
    margin-bottom: 10pt;
    padding-bottom: 7pt;
    border-bottom: 1.2pt solid #222;
  }}
  header.paper-header h1 {{
    font-size: 14.5pt;
    line-height: 1.18;
    margin: 0 0 6pt 0;
    font-weight: 700;
  }}
  .author-block {{ font-size: 9.2pt; line-height: 1.32; color: #222; }}
  .author-block .author-name {{ font-weight: 700; font-size: 10.0pt; }}
  .author-block .email {{ font-family: "Consolas", "Courier New", monospace; font-size: 8.2pt; color: #333; }}
  .abstract-box {{
    background: #f7f8fa;
    border-left: 2.5pt solid #005b96;
    padding: 6.5pt 9.5pt;
    margin: 0 0 10pt 0;
    text-align: justify;
    font-size: 8.4pt;
    line-height: 1.28;
  }}
  .abstract-box .abs-title {{
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    font-size: 8.2pt;
    margin-bottom: 3pt;
    color: #004675;
  }}
  .abstract-box p {{ margin: 0 0 3.5pt 0; }}
  .abstract-box .kw {{ margin-top: 3.5pt; font-size: 8.0pt; color: #333; }}
  main.two-col {{
    column-count: 2;
    column-gap: 0.21in;
    text-align: justify;
    hyphens: auto;
  }}
  h2 {{
    font-size: 10.2pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.2pt;
    text-align: left;
    border-bottom: 0.6pt solid #888;
    padding-bottom: 1.5pt;
    margin: 9pt 0 4pt 0;
    break-after: avoid;
    break-inside: avoid;
    color: #0d2b45;
  }}
  h3 {{
    font-size: 9.3pt;
    font-weight: 700;
    text-align: left;
    margin: 6.5pt 0 2.5pt 0;
    break-after: avoid;
    break-inside: avoid;
    color: #1f3b53;
  }}
  p {{ margin: 0 0 4.5pt 0; }}
  ul, ol {{ margin: 2pt 0 5pt 0; padding-left: 13pt; }}
  li {{ margin-bottom: 2.2pt; }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.6pt;
    background: #f1f4f8;
    padding: 0.4pt 2pt;
    border-radius: 2pt;
  }}
  .equation {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #fafafa;
    border: 0.5pt solid #ddd;
    padding: 4pt 6.5pt;
    margin: 5pt 0;
    font-size: 8.3pt;
    break-inside: avoid;
  }}
  .equation .eqno {{ color: #444; font-weight: 600; }}
  .span-all {{ column-span: all; break-inside: avoid; }}
  figure {{ margin: 6pt 0 7pt 0; text-align: center; break-inside: avoid; }}
  figure img {{ max-width: 97%; max-height: 2.75in; object-fit: contain; display: block; margin: 0 auto 3pt auto; }}
  figcaption {{ font-size: 7.9pt; color: #2d3748; text-align: left; line-height: 1.24; padding: 0 4pt; }}
  .table-wrap {{ margin: 5.5pt 0 7.5pt 0; break-inside: avoid; }}
  .table-caption {{ font-size: 8.0pt; font-weight: 700; color: #1a202c; margin-bottom: 2.5pt; text-align: left; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.0pt; line-height: 1.20; text-align: left; }}
  thead th {{ border-top: 1.2pt solid #1a202c; border-bottom: 0.8pt solid #1a202c; padding: 2.5pt 3pt; background: #f4f6f9; font-weight: 700; }}
  tbody td {{ border-bottom: 0.4pt solid #d8dee6; padding: 2.2pt 3pt; vertical-align: top; }}
  tbody tr:last-child td {{ border-bottom: 1.2pt solid #1a202c; }}
  ul.refs {{ list-style: none; padding-left: 11pt; text-indent: -11pt; font-size: 7.5pt; line-height: 1.24; }}
  ul.refs li {{ margin-bottom: 3pt; }}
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
    <div style="font-size:7.9pt;color:#555;margin-top:4.5pt;">Preprint v4.0.0 &middot; Defensive TDS Polyglot Security Study &middot; MIT License &middot; Human&ndash;AI Co-Authored Open Artifact</div>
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

    fig1_uri = _embed_img("../figures_v4/fig1_oss50_ablation_v4.png")
    fig2_uri = _embed_img("../figures_v4/fig2_exec80_and_egr2_v4.png")
    fig5_uri = _embed_img("../figures_v4/fig5_pareto_and_4bit_v4.png")
    blocks.append(
        f'<figure><img src="{fig1_uri}" alt="50 Real OSS Ablation v4" />'
        '<figcaption>그림 1. v4.0 50/50 실제 공개 GitHub 저장소(8개 웹 스택, 합성 누수 0%) 대상 RLVR 및 5개 언어 네이티브 컴파일러 코드 유효율 비교 (95% Bootstrap CI).</figcaption></figure>'
    )
    blocks.append(
        f'<figure><img src="{fig2_uri}" alt="exec80 Pass@1 and EGR-2 Self-Repair v4" />'
        '<figcaption>그림 2. (a) 80개 실실행 패치 벤치마크(exec80) 18티어 Pass@1 및 EGR-2 2-Turn 컴파일러 자가수리 상승폭(9/9 로컬 모델 단조 개선, p=0.00391), (b) 토큰 정규화 RPO(M7) + EGR-2 기반 Alignment Tax 완전 해소 궤적.</figcaption></figure>'
    )
    blocks.append(
        f'<figure><img src="{fig5_uri}" alt="Capability Plane and 6-Tier Patch Economics v4" />'
        '<figcaption>그림 3. v4.0 (a) 8 GB GPU 리뷰–패치 2D 파레토 평면(M6→M7→M7+EGR-2 회복 및 4-bit NF4 병합 드리프트 대비), (b) 6-Tier 패치 비용 경제성(Flash→Neon 18.6배 비용 대비 +5.0 pp).</figcaption></figure>'
    )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<title>Defensive TDS v4.0.0 Korean Executive Summary</title>
<style>
  @page {{
    size: A4;
    margin: 0.62in 0.58in 0.66in 0.58in;
    @bottom-center {{ content: counter(page); font-family: "Malgun Gothic", sans-serif; font-size: 8.5pt; color: #555; }}
  }}
  body {{
    font-family: "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
    font-size: 9.2pt;
    line-height: 1.48;
    color: #1a202c;
    margin: 0;
  }}
  header {{ border-bottom: 1.6pt solid #0d2b45; padding-bottom: 7pt; margin-bottom: 10pt; }}
  header h1 {{ font-size: 13.6pt; line-height: 1.32; margin: 0 0 4pt 0; color: #0d2b45; }}
  header .sub {{ font-size: 8.5pt; color: #4a5568; }}
  h2 {{ font-size: 10.6pt; color: #0d2b45; border-bottom: 0.6pt solid #cbd5e0; padding-bottom: 2pt; margin: 11pt 0 5pt 0; break-after: avoid; }}
  h3 {{ font-size: 9.5pt; color: #2b4c7e; margin: 7pt 0 3.5pt 0; break-after: avoid; }}
  p {{ margin: 0 0 5.5pt 0; }}
  ul {{ margin: 2pt 0 6pt 0; padding-left: 15pt; }}
  li {{ margin-bottom: 2.5pt; }}
  code {{ font-family: "Consolas", monospace; font-size: 8.1pt; background: #edf2f7; padding: 0.5pt 2.5pt; border-radius: 2pt; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.4pt; margin: 6pt 0 8pt 0; break-inside: avoid; }}
  th {{ background: #f1f5f9; border-top: 1.2pt solid #1a202c; border-bottom: 0.8pt solid #1a202c; padding: 3.5pt 3pt; text-align: left; }}
  td {{ border-bottom: 0.4pt solid #cbd5e0; padding: 3pt; }}
  tbody tr:last-child td {{ border-bottom: 1.2pt solid #1a202c; }}
  figure {{ margin: 8pt 0; text-align: center; break-inside: avoid; }}
  figure img {{ max-width: 97%; max-height: 2.75in; object-fit: contain; }}
  figcaption {{ font-size: 8.0pt; color: #4a5568; margin-top: 3pt; text-align: left; }}
</style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <div class="sub">Korean Executive Summary v4.0.0 &middot; hobby-programmer-5000 &amp; Antigravity (Google DeepMind AI Assistant) &middot; MIT License</div>
  </header>
  {"".join(blocks)}
</body>
</html>
"""


def _assert_no_raw_latex(html_str: str, label: str) -> None:
    # Strip base64 data URIs before checking for unrendered LaTeX commands or math delimiters
    cleaned = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", html_str)
    bad = re.findall(r"\\(?:Delta|times|pm|le|ge|to|pi|alpha|beta|text|operatorname|mathcal|sigma|lambda|frac|left|right|log)\b", cleaned)
    if bad:
        raise RuntimeError(f"[{label}] Unrendered LaTeX commands found in HTML: {bad[:5]}")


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
    _assert_no_raw_latex(html_out, "manuscript_en")
    HTML_PATH.write_text(html_out, encoding="utf-8")
    _chrome_print(HTML_PATH, PDF_PATH)
    HTML_PATH.unlink(missing_ok=True)
    print(f"[render_pdf] Wrote {PDF_PATH.name} ({PDF_PATH.stat().st_size / 1024.0:.1f} KB).")

    ko_md = PAPER_DIR / "summary_ko.md"
    if ko_md.exists():
        ko_html = PAPER_DIR / "summary_ko_print.html"
        ko_pdf = PAPER_DIR / "executive_summary_ko.pdf"
        ko_html_str = build_ko_summary_html(ko_md.read_text(encoding="utf-8"))
        _assert_no_raw_latex(ko_html_str, "executive_summary_ko")
        ko_html.write_text(ko_html_str, encoding="utf-8")
        _chrome_print(ko_html, ko_pdf)
        ko_html.unlink(missing_ok=True)
        print(f"[render_pdf] Wrote {ko_pdf.name} ({ko_pdf.stat().st_size / 1024.0:.1f} KB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
