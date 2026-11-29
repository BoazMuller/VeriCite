"""Full text -> plain text with Markdown headings (pipeline step 3; Appendix A1).

The fetch chain (``fetch/sources.py``) gets papers as JATS XML (PMC), HTML (arXiv, publisher
pages), PDF or LaTeX source (arXiv). Each converter here returns the form
``fetch/segment.py`` expects: a ``# Title`` line, ``## Section`` headings and blank-line-
separated paragraphs. A1 cleaning that depends on the format happens here:

* the reference list, acknowledgements, footnotes and author/affiliation blocks are left out
  wherever the markup identifies them (JATS ``<back>``, ``<ref-list>``, ``<ack>``; HTML
  bibliography, navigation, header and footer elements);
* figure and table captions are kept as their own paragraphs ("Figure 1. ..."); table cells are
  not (figure and table content is out of scope, plan §1.3);
* inline math is kept as its source string (``$\\sigma^2$``): JATS ``<tex-math>`` or MathML
  ``alttext``, HTML ``<math alttext>``, LaTeX ``$...$`` verbatim.

``segment.py`` then drops whatever back matter is left by section name, splits sentences and
builds passages. PDF text has no structure, so known section names on their own line become
headings and everything after a "References" line is dropped there.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

from pylatexenc.latex2text import LatexNodes2Text

from vericite.fetch.segment import heading_name

# --------------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------------


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def assemble(title: str | None, sections: list[tuple[str | None, list[str]]]) -> str:
    """'# title', then '## heading' + paragraphs per section (None heading: no heading line)."""
    out: list[str] = []
    if title:
        out.append(f"# {squash(title)}")
    for heading, paras in sections:
        paras = [squash(p) for p in paras if squash(p)]
        if not paras:
            continue
        if heading:
            out.append(f"## {squash(heading)}")
        out.extend(paras)
    return "\n\n".join(out)


def body_chars(text: str, abstract_max: int = 2500) -> int:
    """Characters of non-heading paragraphs outside an Abstract section. An "abstract" longer
    than ``abstract_max`` (a PDF whose next heading was not recognised) counts beyond that."""
    n, in_abstract, abstract = 0, False, 0
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if b.startswith("#"):
            in_abstract = bool(re.match(r"#+\s*abstract\b", b, re.IGNORECASE))
            continue
        if in_abstract:
            abstract += len(b)
        else:
            n += len(b)
    return n + max(0, abstract - abstract_max)


# --------------------------------------------------------------------------------------------
# JATS XML (PMC / Europe PMC)
# --------------------------------------------------------------------------------------------

_JATS_SKIP = {
    "ref-list",
    "ack",
    "fn-group",
    "supplementary-material",
    "table",
    "table-wrap-foot",
    "graphic",
    "media",
    "alternatives",
    "object-id",
    "label",
}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _formula_source(node: ET.Element) -> str:
    """``$tex$`` of a JATS formula (``<tex-math>``, else MathML ``alttext`` or its text)."""
    tex = next((n for n in node.iter() if _local(n.tag) == "tex-math"), None)
    math = next((n for n in node.iter() if _local(n.tag) == "math"), None)
    src = ""
    if tex is not None:
        src = "".join(tex.itertext())
        src = re.sub(
            r"\\documentclass.*?\\begin\{document\}|\\end\{document\}", "", src, flags=re.S
        )
        src = src.strip().strip("$").strip()
    elif math is not None:
        src = math.get("alttext") or "".join(math.itertext())
    return f" ${squash(src)}$ " if squash(src) else " "


def _jats_inline(el: ET.Element) -> str:
    """Text of an element, inline formulas as ``$tex$``; nested figures/tables/labels skipped."""
    parts: list[str] = []

    def walk(node: ET.Element, top: bool) -> None:
        tag = _local(node.tag)
        if tag in ("inline-formula", "disp-formula"):
            parts.append(_formula_source(node))
            return
        if not top and tag in ("table", "graphic", "media", "label", "fig", "table-wrap"):
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child, False)
            if child.tail:
                parts.append(child.tail)

    walk(el, True)
    return squash("".join(parts))


def _caption(el: ET.Element) -> str | None:
    label = next((c for c in el if _local(c.tag) == "label"), None)
    cap = next((c for c in el if _local(c.tag) == "caption"), None)
    if cap is None:
        return None
    text = " ".join(_jats_inline(c) for c in cap)
    if label is not None:
        text = f"{squash(''.join(label.itertext()))}. {text}"
    return squash(text) or None


def _jats_blocks(el: ET.Element) -> list[str]:
    """Paragraph texts of a container (p, lists, boxed text, figure/table captions)."""
    out: list[str] = []
    for child in el:
        tag = _local(child.tag)
        if tag in _JATS_SKIP or tag in ("sec", "title"):
            continue
        if tag == "p":
            # A paragraph may hold a figure or table: caption separately, then the text.
            nested = [c for c in child if _local(c.tag) in ("fig", "table-wrap")]
            for n in nested:
                child.remove(n)
            text = _jats_inline(child)
            if text:
                out.append(text)
            out.extend(c for c in (_caption(n) for n in nested) if c)
        elif tag in ("fig", "table-wrap", "fig-group", "table-wrap-group"):
            cap = _caption(child)
            if cap:
                out.append(cap)
            out.extend(_jats_blocks(child) if tag.endswith("group") else [])
        elif tag in ("list", "list-item", "boxed-text", "disp-quote", "statement", "def-list"):
            out.extend(_jats_blocks(child))
        elif tag == "disp-formula":
            text = _jats_inline(child)
            if text:
                out.append(text)
    return out


def _jats_secs(el: ET.Element, prefix: str | None) -> list[tuple[str | None, list[str]]]:
    out: list[tuple[str | None, list[str]]] = []
    for sec in (c for c in el if _local(c.tag) == "sec"):
        if sec.get("sec-type") in ("supplementary-material", "COI-statement", "data-availability"):
            continue
        title_el = next((c for c in sec if _local(c.tag) == "title"), None)
        title = squash("".join(title_el.itertext())) if title_el is not None else ""
        name = f"{prefix}: {title}" if prefix and title else (title or prefix)
        out.append((name, _jats_blocks(sec)))
        out.extend(_jats_secs(sec, name))
    return out


def jats_to_text(xml: str | bytes) -> tuple[str | None, str]:
    """(article title, text) from a JATS article. Text = title, abstract, body; no back matter."""
    root = ET.fromstring(xml if isinstance(xml, bytes) else xml.encode())
    article = (
        root
        if _local(root.tag) == "article"
        else next((n for n in root.iter() if _local(n.tag) == "article"), root)
    )
    title_el = next((n for n in article.iter() if _local(n.tag) == "article-title"), None)
    title = squash("".join(title_el.itertext())) if title_el is not None else None
    sections: list[tuple[str | None, list[str]]] = []
    for ab in (n for n in article.iter() if _local(n.tag) == "abstract"):
        if ab.get("abstract-type") in ("graphical", "teaser", "toc"):
            continue
        paras = _jats_blocks(ab)
        for sec in (c for c in ab if _local(c.tag) == "sec"):
            if "kwd" in (sec.get("sec-type") or "") + (sec.get("id") or ""):
                continue
            t = next((c for c in sec if _local(c.tag) == "title"), None)
            head = squash("".join(t.itertext())) if t is not None else ""
            for p in _jats_blocks(sec):
                paras.append(f"{head}: {p}" if head else p)
        if paras:
            sections.append(("Abstract", paras))
            break
    body = next((n for n in article if _local(n.tag) == "body"), None)
    if body is not None:
        # Body text before the first section (short formats, unheaded introductions) gets its
        # own neutral heading so it is not filed under the abstract.
        sections.append(("Main text", _jats_blocks(body)))
        sections.extend(_jats_secs(body, None))
    return title, assemble(title, sections)


def jats_has_body(xml: str | bytes) -> bool:
    try:
        root = ET.fromstring(xml if isinstance(xml, bytes) else xml.encode())
    except ET.ParseError:
        return False
    body = next((n for n in root.iter() if _local(n.tag) == "body"), None)
    return body is not None and len(squash("".join(body.itertext()))) > 0


# --------------------------------------------------------------------------------------------
# HTML (arXiv HTML, publisher landing pages)
# --------------------------------------------------------------------------------------------

_HTML_SKIP_TAGS = {
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "svg",
    "select",
    "template",
    "iframe",
    "table",
}
_HTML_SKIP_CLASS = re.compile(
    r"ltx_bibliography|ltx_authors|ltx_page_footer|ltx_page_header|ltx_role_affiliation"
    r"|ltx_acknowledgement|ltx_tabular|\bref-?list\b|\breferences?\b|\bbibliography\b|\bcitation-list"
    r"|\bnav|\bmenu|\bcookie|\bbanner|\bsidebar|\bbreadcrumb|\bsocial|\bshare|\bfooter|\bheader"
    r"|\brelated|\bmodal|\badvert",
    re.IGNORECASE,
)
_HTML_BLOCKS = {"p", "li", "figcaption", "caption", "dd", "blockquote"}
_VOID = {"br", "img", "hr", "meta", "link", "input", "source", "wbr", "col", "area", "base"}


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title: str | None = None
        self.h1: str | None = None
        self.blocks: list[tuple[str, str]] = []  # ("h", text) / ("p", text)
        self._stack: list[tuple[str, bool]] = []  # (tag, skipping)
        self._buf: list[str] | None = None
        self._buf_kind = ""
        self._buf_depth = 0
        self._in_title = False
        self._title_buf: list[str] = []
        self._math_depth = 0

    @property
    def skipping(self) -> bool:
        return bool(self._stack) and self._stack[-1][1]

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in _VOID:
            if tag == "br" and self._buf is not None:
                self._buf.append(" ")
            return
        cls = (a.get("class") or "") + " " + (a.get("id") or "") + " " + (a.get("role") or "")
        skip = self.skipping or tag in _HTML_SKIP_TAGS or bool(_HTML_SKIP_CLASS.search(cls))
        if a.get("aria-hidden") == "true" or "display:none" in (a.get("style") or "").replace(
            " ", ""
        ):
            skip = True
        self._stack.append((tag, skip))
        if tag == "title":
            self._in_title = True
        if skip:
            return
        if tag == "math":
            self._math_depth += 1
            if self._math_depth == 1 and self._buf is not None:
                alt = a.get("alttext")
                if alt:
                    self._buf.append(f" ${squash(alt)}$ ")
            return
        if self._buf is None and (tag in _HTML_BLOCKS or re.fullmatch(r"h[1-6]", tag)):
            self._buf = []
            self._buf_kind = "h" if tag.startswith("h") and tag != "hr" else "p"
            self._buf_depth = len(self._stack)

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        # Pop to the matching tag (tolerates unclosed children).
        idx = next(
            (i for i in range(len(self._stack) - 1, -1, -1) if self._stack[i][0] == tag), None
        )
        if idx is None:
            return
        for t, skip in self._stack[idx:]:
            if t == "math" and not skip:
                self._math_depth = max(0, self._math_depth - 1)
            if t == "title":
                self._in_title = False
        del self._stack[idx:]
        if self._buf is not None and len(self._stack) < self._buf_depth:
            text = squash("".join(self._buf))
            if text:
                if self._buf_kind == "h":
                    if self.h1 is None and tag == "h1":
                        self.h1 = text
                    self.blocks.append(("h", text))
                else:
                    self.blocks.append(("p", text))
            self._buf = None

    def handle_data(self, data):
        if self._in_title:
            self._title_buf.append(data)
        if self.skipping or self._math_depth:
            return
        if self._buf is not None:
            self._buf.append(data)

    def close(self):
        super().close()
        self.title = squash("".join(self._title_buf)) or None


def html_to_text(html: str) -> tuple[str | None, str]:
    """(title, text): headings as '## ...', paragraph-like elements as paragraphs."""
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    title = parser.h1 or parser.title
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for kind, text in parser.blocks:
        if kind == "h":
            if text == title and not sections[-1][1] and len(sections) == 1:
                continue
            sections.append((text, []))
        else:
            sections[-1][1].append(text)
    return title, assemble(title, sections)


# --------------------------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------------------------


def pdf_to_text(data: bytes) -> str | None:
    """Plain text of a PDF (pypdf), known section names on their own line as headings."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [p.extract_text() or "" for p in reader.pages]
    except Exception:  # noqa: BLE001 - pypdf raises many error types on broken or encrypted files
        return None
    out: list[str] = []
    for page in pages:
        lines = []
        for line in page.split("\n"):
            s = line.strip()
            name = heading_name(s) if len(s) < 60 else None
            if name and not s.endswith("."):
                lines.append(f"\n\n## {name}\n\n")
            else:
                lines.append(line)
        out.append("\n".join(lines))
    text = "\n\n".join(out)
    return text if text.strip() else None


# --------------------------------------------------------------------------------------------
# LaTeX source (arXiv e-print)
# --------------------------------------------------------------------------------------------

_L2T_VERBATIM = LatexNodes2Text(math_mode="verbatim", strict_latex_spaces=False)
_SECTION = re.compile(r"\\(section|subsection|subsubsection|paragraph)\*?\s*(?:\[[^\]]*\])?\s*\{")
_DROP_ENVS = ("table", "table*", "tabular", "tikzpicture", "algorithm", "lstlisting", "verbatim")
_DISPLAY_ENVS = (
    "equation",
    "equation*",
    "align",
    "align*",
    "eqnarray",
    "eqnarray*",
    "gather",
    "gather*",
    "multline",
    "multline*",
)


def _brace_end(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif c == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def _latex_plain(tex: str) -> str:
    tex = re.sub(
        r"\\(?:cite[a-zA-Z]*|ref|eqref|label|autoref|cref|Cref)\*?(?:\[[^\]]*\])*\{[^{}]*\}",
        "",
        tex,
    )
    try:
        text = _L2T_VERBATIM.latex_to_text(tex)
    except Exception:  # noqa: BLE001 - pylatexenc raises assorted errors on odd input
        text = re.sub(r"\\[A-Za-z]+\*?", " ", tex).replace("{", "").replace("}", "")
    return squash(text)


def latex_to_text(tex: str) -> tuple[str | None, str]:
    """(title, text) from a LaTeX paper: sections as headings, captions kept, math verbatim."""
    from vericite.latex.extract import document_body, strip_comments

    tex = strip_comments(tex)
    m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", tex)
    title = _latex_plain(tex[m.end() : _brace_end(tex, m.end() - 1) - 1]) if m else None
    body = document_body(tex)
    body = re.sub(r"\\maketitle|\\tableofcontents|\\appendix", "\n\n", body)
    # Captions survive as their own paragraphs; drop table/figure bodies.
    captions: list[str] = []

    def keep_caption(match: re.Match) -> str:
        env = match.group(0)
        caps = []
        for c in re.finditer(r"\\caption\s*(?:\[[^\]]*\])?\s*\{", env):
            caps.append(env[c.end() : _brace_end(env, c.end() - 1) - 1])
        kind = "Table" if match.group(1).startswith("table") else "Figure"
        captions.extend(caps)
        return "\n\n" + "\n\n".join(f"{kind}: {c}" for c in caps) + "\n\n"

    body = re.sub(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", keep_caption, body, flags=re.S)
    for env in _DROP_ENVS:
        body = re.sub(
            rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}", "", body, flags=re.S
        )
    for env in _DISPLAY_ENVS:
        body = re.sub(
            rf"\\begin\{{{re.escape(env)}\}}(.*?)\\end\{{{re.escape(env)}\}}",
            lambda mm: "\n\n$" + squash(mm.group(1)) + "$\n\n",
            body,
            flags=re.S,
        )
    body = re.sub(
        r"\\\[(.*?)\\\]", lambda mm: "\n\n$" + squash(mm.group(1)) + "$\n\n", body, flags=re.S
    )
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.S)
    sections: list[tuple[str | None, list[str]]] = []
    if abstract:
        sections.append(
            ("Abstract", [_latex_plain(p) for p in re.split(r"\n\s*\n", abstract.group(1))])
        )
        body = body[: abstract.start()] + body[abstract.end() :]
    pos, heading = 0, None
    for sm in _SECTION.finditer(body):
        end = _brace_end(body, sm.end() - 1)
        chunk = body[pos : sm.start()]
        sections.append((heading, [_latex_plain(p) for p in re.split(r"\n\s*\n", chunk)]))
        heading = _latex_plain(body[sm.end() : end - 1]) or None
        pos = end
    sections.append((heading, [_latex_plain(p) for p in re.split(r"\n\s*\n", body[pos:])]))
    return title, assemble(title, sections)


def main_tex_from_eprint(data: bytes, max_member_bytes: int = 5_000_000) -> str | None:
    """The main .tex of an arXiv e-print (gzipped tar or a single gzipped .tex), with
    ``\\input``/``\\include`` files inlined. Nothing is written to disk."""
    files: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
            for member in tar.getmembers()[:2000]:
                if (
                    member.isfile()
                    and member.name.endswith(".tex")
                    and member.size <= max_member_bytes
                ):
                    f = tar.extractfile(member)
                    if f is not None:
                        files[member.name] = f.read().decode("utf-8", errors="replace")
    except (tarfile.TarError, EOFError, OSError):
        try:
            text = gzip.decompress(data).decode("utf-8", errors="replace")
        except (OSError, EOFError):
            text = data.decode("utf-8", errors="replace") if data[:1] in (b"\\", b"%") else ""
        return text if "\\documentclass" in text or "\\begin{document}" in text else None
    mains = [n for n, t in files.items() if "\\documentclass" in t and "\\begin{document}" in t]
    if not mains:
        return None
    main = max(mains, key=lambda n: len(files[n]))
    base = main.rsplit("/", 1)[0] + "/" if "/" in main else ""

    def inline(text: str, depth: int = 0) -> str:
        if depth > 5:
            return text

        def sub(m: re.Match) -> str:
            name = m.group(1).strip()
            for cand in (base + name, base + name + ".tex", name, name + ".tex"):
                if cand in files:
                    return inline(files[cand], depth + 1)
            return ""

        return re.sub(r"\\(?:input|include)\s*\{([^{}]+)\}", sub, text)

    return inline(files[main])
