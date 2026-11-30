"""CSS and small HTML builders for the VeriCite app, round 2 (plan §9.1, D23).

The look follows T3 Code: a dark theme (``.streamlit/config.toml``), a quiet sidebar list whose
rows only show a box on hover, tiles for counts and small visuals (bars, dots, a cost range)
instead of long lines of text. Everything that reaches HTML is escaped here.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

COLORS = {
    "red": "#f87171",
    "amber": "#fbbf24",
    "green": "#4ade80",
    "blue": "#60a5fa",
    "violet": "#a78bfa",
    "gray": "#8b8b8b",
    "teal": "#2dd4bf",
}

CSS = """
<style>
:root {
  --vc-line: rgba(255, 255, 255, 0.08);
  --vc-hover: rgba(255, 255, 255, 0.06);
  --vc-active: rgba(255, 255, 255, 0.09);
  --vc-muted: #8f8f8f;
  --vc-faint: rgba(255, 255, 255, 0.04);
  --vc-red: #f87171; --vc-amber: #fbbf24; --vc-green: #4ade80;
  --vc-blue: #60a5fa; --vc-violet: #a78bfa; --vc-gray: #8b8b8b;
}
.block-container { padding-top: 2.6rem; max-width: 1080px; }
h1 { font-size: 1.75rem !important; font-weight: 600 !important; letter-spacing: -0.01em; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { height: 2.4rem; }
/*LOGO_FONT*/
.vc-logo { font-family: "VeriCite LM", "Latin Modern Roman", "CMU Serif", "Computer Modern", Georgia, serif; font-size: 1.6rem; line-height: 1; padding-left: 4px; letter-spacing: 0.01em; }
.vc-logo .c { display: inline-block; transform: translateY(0.14em); margin: 0 -0.02em 0 -0.05em; }
.vc-divider { border-top: 1px solid var(--vc-line); margin: 0.45rem 0.4rem; }
[class*="st-key-row-draft-"] [class*="st-key-opendraft-"] button { background: rgba(251, 191, 36, 0.025) !important; border-color: rgba(251, 191, 36, 0.05) !important; }
[class*="st-key-row-draft-"] [class*="st-key-opendraft-"] button:hover { background: rgba(251, 191, 36, 0.05) !important; }
[class*="st-key-row-draft-"] [class*="st-key-opendraft-"] button [data-testid="stIconMaterial"] { color: var(--vc-amber); align-self: flex-start; margin-top: 0.1rem; }
.vc-files { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.vc-file { border: 1px solid var(--vc-line); background: var(--vc-faint); border-radius: 8px; padding: 0.35rem 0.65rem; font-size: 0.88rem; }
.vc-file i { font-style: normal; color: var(--vc-muted); font-size: 0.78rem; margin-left: 0.35rem; }
.st-key-sb-top { gap: 0.25rem; }
.st-key-sb-top button { color: var(--vc-muted); }
.st-key-sb-top button p { font-size: 1.15rem; }
.st-key-sb-top button:hover { color: inherit; }
.vc-section { font-size: 0.75rem; color: var(--vc-muted); padding: 0.6rem 0 0.1rem 12px; }
.vc-empty { font-size: 0.85rem; color: var(--vc-muted); padding: 0.3rem 12px; }

[class*="st-key-row-"] { position: relative; gap: 0 !important; }
[class*="st-key-row-"] button {
  background: transparent !important; border: 1px solid transparent !important;
  border-radius: 10px !important; padding: 0.5rem 3rem 0.5rem 0.75rem !important;
  justify-content: flex-start !important; text-align: left !important; min-height: 0 !important;
  box-shadow: none !important;
}
[class*="st-key-row-"] button:hover { background: var(--vc-hover) !important; }
[class*="st-key-row-"] button:focus:not(:hover) { background: transparent !important; }
[class*="st-key-row-"] button > div,
[class*="st-key-row-"] button [data-testid="stMarkdownContainer"] {
  width: 100%; min-width: 0; text-align: left; justify-content: flex-start;
}
[class*="st-key-row-"] button p {
  margin: 0 !important; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  font-size: 0.9rem; line-height: 1.35;
}
[class*="st-key-row-"] button p + p { font-size: 0.78rem; color: var(--vc-muted); margin-top: 2px !important; }
[class*="st-key-row-"] [data-testid="stElementContainer"]:has(.vc-ago) {
  position: absolute; top: 0.55rem; right: 0.8rem; width: auto !important; pointer-events: none;
}
.vc-ago { font-size: 0.75rem; color: var(--vc-muted); }
[class*="st-key-row-"] :is([class*="st-key-settle-"], [class*="st-key-discard-"]) {
  position: absolute; right: 0.35rem; bottom: 0.3rem; width: auto !important;
  opacity: 0; transition: opacity 0.12s; z-index: 2;
}
[class*="st-key-row-"]:hover :is([class*="st-key-settle-"], [class*="st-key-discard-"]) { opacity: 1; }
[class*="st-key-row-"]:hover [data-testid="stElementContainer"]:has(.vc-ago) { opacity: 0; }
[class*="st-key-row-"] :is([class*="st-key-settle-"], [class*="st-key-discard-"]) button {
  padding: 0.1rem 0.45rem !important; border-radius: 6px !important;
  background: rgba(30, 30, 30, 0.9) !important;
}
[class*="st-key-row-"] :is([class*="st-key-settle-"], [class*="st-key-discard-"]) button p { font-size: 0.75rem; color: var(--vc-muted); }
[class*="st-key-row-"] :is([class*="st-key-settle-"], [class*="st-key-discard-"]) button:hover p { color: inherit; }

[data-testid="stSidebarUserContent"] { padding-bottom: 1rem !important; }
[data-testid="stSidebarUserContent"] > div { min-height: calc(100vh - 4.4rem); display: flex; flex-direction: column; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { flex: 1; }
[data-testid="stLayoutWrapper"]:has(> .st-key-sb-bottom) { margin-top: auto; }
.st-key-sb-bottom { border-top: 1px solid var(--vc-line); padding-top: 0.5rem; margin-top: 1.5rem; gap: 0.1rem; }
.st-key-sb-bottom [data-testid="stExpander"] details { border: none !important; background: transparent !important; }
.st-key-sb-bottom [data-testid="stExpander"] summary { padding: 0.4rem 0.75rem; border-radius: 10px; }
.st-key-sb-bottom [data-testid="stExpander"] summary:hover { background: var(--vc-hover); }
.st-key-sb-bottom [data-testid="stExpander"] summary p { font-size: 0.85rem; color: var(--vc-muted); }
.vc-privacy { font-size: 0.8rem; color: var(--vc-muted); line-height: 1.45; }

/* ---------- shared ---------- */
.vc-date { color: var(--vc-muted); font-size: 0.9rem; margin: -0.6rem 0 1.2rem 0; }
.vc-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 0.6rem; margin: 0.2rem 0 1.4rem 0; }
.vc-tile {
  border: 1px solid var(--vc-line); border-radius: 12px; padding: 0.75rem 0.9rem;
  background: var(--vc-faint); min-width: 0;
}
.vc-tile-label { font-size: 0.78rem; color: var(--vc-muted); display: flex; align-items: center; gap: 0.4rem; }
.vc-tile-value { font-size: 1.65rem; font-weight: 600; line-height: 1.25; margin-top: 0.2rem; white-space: nowrap; }
.vc-tile-value.small { font-size: 1.05rem; padding-top: 0.45rem; }
.vc-tile-sub { font-size: 0.75rem; color: var(--vc-muted); margin-top: 0.15rem; }
.vc-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: none; }
.vc-h { font-size: 1.05rem; font-weight: 600; margin: 0.4rem 0 0.6rem 0; display: flex; align-items: center; gap: 0.5rem; }
.vc-count { font-size: 0.8rem; font-weight: 500; color: var(--vc-muted); background: var(--vc-hover); border-radius: 999px; padding: 0.05rem 0.5rem; }
.vc-label { font-size: 0.72rem; color: var(--vc-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.2rem; }

.vc-bar { height: 8px; border-radius: 999px; background: var(--vc-hover); overflow: hidden; display: flex; }
.vc-bar > span { display: block; height: 100%; }
.vc-legend { display: flex; flex-wrap: wrap; gap: 0.35rem 1rem; margin-top: 0.55rem; font-size: 0.8rem; }
.vc-legend span { display: inline-flex; align-items: center; gap: 0.35rem; color: var(--vc-muted); }
.vc-legend b { color: inherit; font-weight: 600; color: #e8e8e8; }

/* ---------- citation cards ---------- */
.vc-card-head { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; margin-bottom: 0.75rem; }
.vc-pill { font-size: 0.78rem; font-weight: 600; border-radius: 999px; padding: 0.12rem 0.6rem; white-space: nowrap; }
.vc-pill.ghost { font-weight: 500; color: #cfcfcf; border: 1px solid var(--vc-line); background: transparent; }
.vc-key { margin-left: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; color: var(--vc-muted); }
.vc-claim { font-size: 0.95rem; line-height: 1.55; margin-bottom: 0.8rem; }
.vc-cite { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; border-radius: 5px; padding: 0.05rem 0.35rem; background: rgba(96, 165, 250, 0.16); color: var(--vc-blue); }
.vc-other { color: var(--vc-muted); }
.vc-why { font-size: 0.92rem; line-height: 1.55; border-left: 2px solid var(--vc-line); padding-left: 0.75rem; margin-bottom: 0.9rem; color: #d6d6d6; }
.vc-scores { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 0.9rem; border-top: 1px solid var(--vc-line); padding-top: 0.75rem; }
.vc-score-val { font-size: 0.95rem; font-weight: 600; margin-bottom: 0.3rem; }
.vc-dots { display: flex; gap: 3px; }
.vc-dots span { width: 9px; height: 9px; border-radius: 2px; background: var(--vc-hover); }
[class*="st-key-card-"] { gap: 0.4rem !important; }
[class*="st-key-card-"] [data-testid="stExpander"] details { border-color: var(--vc-line) !important; }
[class*="st-key-card-"] [data-testid="stExpander"] summary p { font-size: 0.85rem; color: var(--vc-muted); }
.st-key-show-all [data-testid="stExpander"] details,
.st-key-quote-details [data-testid="stExpander"] details { border: none !important; }
.st-key-show-all summary, .st-key-quote-details summary { padding-left: 0 !important; }
.st-key-show-all summary p, .st-key-quote-details summary p { font-weight: 600; }

/* ---------- quote ---------- */
.vc-two { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 0.8rem; }
.vc-panel { border: 1px solid var(--vc-line); border-radius: 12px; padding: 0.9rem 1rem; background: var(--vc-faint); height: 100%; }
.vc-range { position: relative; height: 10px; border-radius: 999px; background: repeating-linear-gradient(45deg, rgba(96,165,250,0.22) 0 6px, rgba(96,165,250,0.10) 6px 12px); margin: 1.9rem 0 0.4rem 0; }
.vc-range > .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; background: var(--vc-blue); }
.vc-range > .mark { position: absolute; top: -1.55rem; transform: translateX(-50%); font-size: 0.78rem; white-space: nowrap; }
.vc-range > .mark b { font-weight: 600; }
.vc-range > .tick { position: absolute; top: -4px; width: 2px; height: 18px; background: #e8e8e8; border-radius: 2px; transform: translateX(-1px); }
.vc-range-ends { display: flex; justify-content: space-between; font-size: 0.78rem; color: var(--vc-muted); }
.vc-month { margin-top: 1rem; }
.vc-month .vc-bar { height: 6px; }

.vc-steps { display: flex; align-items: stretch; gap: 0; margin: 0.2rem 0 0.4rem 0; overflow-x: auto; }
.vc-step { flex: 1 1 0; min-width: 140px; border: 1px solid var(--vc-line); border-radius: 12px; padding: 0.75rem 0.85rem; background: var(--vc-faint); }
.vc-step.free { border-style: dashed; }
.vc-step.off { opacity: 0.45; }
.vc-arrow { flex: none; align-self: center; color: var(--vc-muted); padding: 0 0.35rem; font-size: 1rem; }
.vc-step-n { font-size: 0.72rem; color: var(--vc-muted); }
.vc-step-name { font-weight: 600; font-size: 0.92rem; margin: 0.1rem 0 0.45rem 0; }
.vc-step-calls { font-size: 0.8rem; color: var(--vc-muted); }
.vc-step-cost { font-size: 1.05rem; font-weight: 600; margin-top: 0.35rem; }
.vc-step .vc-bar { height: 4px; margin-top: 0.45rem; }

.vc-switch { display: inline-flex; align-items: center; gap: 0.5rem; }
.vc-switch i { width: 30px; height: 17px; border-radius: 999px; background: var(--vc-hover); position: relative; display: inline-block; }
.vc-switch i::after { content: ""; position: absolute; top: 2px; left: 2px; width: 13px; height: 13px; border-radius: 50%; background: #9a9a9a; }
.vc-switch.on i { background: var(--vc-blue); }
.vc-switch.on i::after { left: 15px; background: #fff; }

.vc-approve { border: 1px solid rgba(251, 191, 36, 0.35); background: rgba(251, 191, 36, 0.07); border-radius: 12px; padding: 0.7rem 1rem; font-size: 0.9rem; display: flex; align-items: center; gap: 0.6rem; }
.vc-ico { flex: none; display: inline-flex; align-items: center; justify-content: center; width: 1.15rem; height: 1.15rem; border-radius: 50%; font-size: 0.72rem; font-weight: 700; line-height: 1; margin-right: 0.4rem; }
.vc-approve .vc-ico, .vc-h .vc-ico { margin-right: 0; }
.vc-ico.ok { background: rgba(74, 222, 128, 0.18); color: var(--vc-green); }
.vc-ico.warn { background: rgba(251, 191, 36, 0.2); color: var(--vc-amber); }
.vc-step-n { display: flex; align-items: center; }
.vc-step-n .vc-ico { width: 1rem; height: 1rem; font-size: 0.62rem; }
.vc-approve.ok { border-color: rgba(74, 222, 128, 0.35); background: rgba(74, 222, 128, 0.07); }
.vc-note { color: var(--vc-muted); font-size: 0.85rem; }

/* ---------- missing sources (bring your own PDF) ---------- */
.st-key-unreachable, .st-key-add-sources { border: 1px solid rgba(251, 191, 36, 0.35); background: rgba(251, 191, 36, 0.04); border-radius: 12px; padding: 0.9rem 1rem; margin: 0.4rem 0 1rem 0; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35); }
.vc-unreach-h { display: flex; align-items: center; gap: 0.5rem; color: var(--vc-amber); font-weight: 600; font-size: 0.95rem; }
.vc-unreach-h .vc-ico { margin-right: 0; }
.vc-count { color: var(--vc-muted); font-weight: 400; font-size: 0.85rem; }
.vc-unreach-tiles { display: grid; grid-template-columns: 1.6fr 1fr; gap: 0.6rem; margin: 0.7rem 0 0.2rem 0; }
.vc-unreach-tiles .vc-tile-value { font-size: 2rem; }
.vc-unreach-tiles .vc-tile-sub { display: flex; align-items: center; gap: 0.1rem; }
.vc-unreach-tiles .vc-tile-sub .vc-ico { width: 0.95rem; height: 0.95rem; font-size: 0.6rem; margin-right: 0.3rem; }
.st-key-unreach-actions { gap: 0.5rem !important; flex-wrap: wrap !important; }
.st-key-sources-head { gap: 0.2rem !important; }
.st-key-sources-head [class*="st-key-src-back"] button { padding: 0 0.3rem; min-height: 0; }
.st-key-sources-rows { margin: 0.4rem 0 0.2rem 0; }
.st-key-unreach-strip { gap: 0.4rem !important; margin: 0.2rem 0 0.6rem 0; }
.st-key-unreach-strip button p { font-size: 0.8rem; color: var(--vc-muted); }
.vc-unreach-line { display: flex; align-items: center; flex-wrap: wrap; gap: 0.45rem; font-size: 0.85rem; color: var(--vc-amber); }
.vc-unreach-line .vc-ico { margin-right: 0; }
.vc-unreach-line .vc-pill { font-size: 0.72rem; }
@media (max-width: 640px) { .vc-unreach-tiles { grid-template-columns: 1fr 1fr; } }
[class*="st-key-src-row-"] { border-top: 1px solid var(--vc-line); padding: 0.35rem 0; gap: 0.6rem !important; flex-wrap: nowrap !important; }
[class*="st-key-src-row-"]:first-child { border-top: none; }
[class*="st-key-src-row-"] [data-testid="stElementContainer"]:has(.vc-src) { flex: 1 1 0; min-width: 0; }
.vc-src { min-width: 0; }
.vc-src-title { font-size: 0.9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.vc-src-sub { font-size: 0.78rem; color: var(--vc-muted); display: flex; align-items: center; gap: 0.45rem; margin-top: 2px; }
.vc-src-sub .vc-pill { font-size: 0.68rem; padding: 0.02rem 0.45rem; }
.vc-src-pdf { display: flex; align-items: center; gap: 0.5rem; font-size: 0.8rem; white-space: nowrap; }
.vc-src-pdf .vc-file { max-width: 14rem; overflow: hidden; text-overflow: ellipsis; padding: 0.2rem 0.5rem; font-size: 0.8rem; }
.vc-src-match { display: inline-flex; align-items: center; color: var(--vc-amber); }
[class*="st-key-src-row-"] [data-testid="stFileUploader"] { width: 15rem; flex: none; }
[class*="st-key-src-row-"] [data-testid="stFileUploaderDropzone"] { padding: 0.3rem 0.6rem; }
[class*="st-key-src-row-"] [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[class*="st-key-src-row-"] [class*="st-key-src-missing-"] button p,
[class*="st-key-src-row-"] [class*="st-key-src-remove-"] button p { font-size: 0.8rem; color: var(--vc-muted); }
.st-key-sources-actions { margin-top: 0.5rem; }
</style>
"""


# The logo font: Latin Modern Roman (GUST Font License), subset to the letters of "VeriCite".
_FONT = base64.b64encode(
    (Path(__file__).parent / "assets" / "latin-modern-logo.woff2").read_bytes()
).decode()
CSS = CSS.replace(
    "/*LOGO_FONT*/",
    "@font-face { font-family: 'VeriCite LM'; "
    f"src: url(data:font/woff2;base64,{_FONT}) format('woff2'); }}",
)
CHECK = '<span class="vc-ico ok">&#10003;</span>'
ALERT = '<span class="vc-ico warn">!</span>'

# TeX-style logo: the C dropped below the baseline and kerned in, like the E in TeX.
LOGO = '<div class="vc-logo">Veri<span class="c">C</span>ite</div>'


def esc(text: object) -> str:
    """HTML-escape (``$`` too, so nothing is read as math)."""
    return html.escape("" if text is None else str(text), quote=True).replace("$", "&#36;")


def dot(color: str) -> str:
    return f'<span class="vc-dot" style="background:{COLORS[color]}"></span>'


def tile(label: str, value: object, color: str | None = None, sub: str = "", small=False) -> str:
    head = (dot(color) if color else "") + esc(label)
    value_style = f' style="color:{COLORS[color]}"' if color and not small else ""
    cls = "vc-tile-value small" if small else "vc-tile-value"
    sub_html = f'<div class="vc-tile-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="vc-tile"><div class="vc-tile-label">{head}</div>'
        f'<div class="{cls}"{value_style}>{value}</div>{sub_html}</div>'
    )


def tiles(*items: str) -> str:
    return f'<div class="vc-tiles">{"".join(items)}</div>'


def pill(text: str, color: str | None = None) -> str:
    if color is None:
        return f'<span class="vc-pill ghost">{esc(text)}</span>'
    c = COLORS[color]
    return f'<span class="vc-pill" style="color:{c};background:{c}22">{esc(text)}</span>'


def stacked_bar(segments: list[tuple[str, int, str]]) -> str:
    """``[(label, count, color)]`` -> a segmented bar with a legend (zero counts left out)."""
    total = sum(n for _, n, _ in segments) or 1
    bar = "".join(
        f'<span style="width:{100 * n / total:.2f}%;background:{COLORS[c]}"></span>'
        for _, n, c in segments
        if n
    )
    legend = "".join(
        f"<span>{dot(c)}{esc(label)} <b>{n}</b></span>" for label, n, c in segments if n
    )
    return f'<div class="vc-bar">{bar}</div><div class="vc-legend">{legend}</div>'


def dots(filled: int, total: int, color: str) -> str:
    cells = "".join(
        f'<span style="background:{COLORS[color]}"></span>' if i < filled else "<span></span>"
        for i in range(total)
    )
    return f'<div class="vc-dots">{cells}</div>'


def meter(fraction: float, color: str) -> str:
    pct = max(0.0, min(1.0, fraction)) * 100
    return f'<div class="vc-bar"><span style="width:{pct:.1f}%;background:{COLORS[color]}"></span></div>'


def switch(on: bool) -> str:
    return f'<span class="vc-switch{" on" if on else ""}"><i></i>{"On" if on else "Off"}</span>'


def money(x: float) -> str:
    if x == 0:
        return "$0"
    return f"${x:.2f}" if x >= 1 else f"${x:.3f}"
