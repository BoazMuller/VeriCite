"""Citation extraction from a LaTeX draft (pipeline step 1; plan §2.2; D14).

    uv run python -m vericite.latex.extract main.tex refs.bib --labels-csv labels.csv

Steps:
1. Read the ``.tex`` (following ``\\input``/``\\include``), drop comments, keep the document body
   and cut the bibliography.
2. Replace every citation command with a placeholder token, recording its keys. Recognised:
   natbib ``\\cite \\citep \\citet \\citealp \\citealt \\citeauthor \\citeyear \\citeyearpar`` (and
   capitalised forms), biblatex ``\\autocite \\parencite \\textcite \\footcite \\smartcite
   \\supercite`` and the multi-cite forms ``\\autocites \\parencites \\textcites``; each with an
   optional ``*`` and up to two optional ``[...]`` arguments. ``\\nocite`` is ignored.
3. Footnotes become their own paragraphs (right after the paragraph they belong to); section
   headings become paragraph breaks.
4. Strip the remaining markup with pylatexenc and split each paragraph into sentences (pysbd).
5. One ``Instance`` per (citing sentence, cite key): multi-cites are split, and a key cited twice
   in one sentence (e.g. ``\\citeauthor{x} ... \\citeyear{x}``) gives one instance. Context is the
   sentence with +-1 neighbouring sentence in the same paragraph. Keys are looked up in the
   ``.bib``.

``Instance.statement``/``context`` use the corpus markers so the verifier sees the same format
as in the experiments: the target citation becomes ``<|cit|>`` and every other citation
``<|other_cit|>`` (author-year commands render like the corpus, e.g. ``(<|cit|>; <|other_cit|>)``).
The labelling sheet uses a readable form instead (``Black and Scholes (1973)``).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pylatexenc.latex2text import LatexNodes2Text

from vericite.fetch.segment import split_sentences
from vericite.latex.bib import Bibliography, last_name, parse_bib
from vericite.schemas import BibRef, Instance

TEXTUAL = {"citet", "citealt", "textcite", "textcites", "citeauthor", "smartcite"}
_CITE_NAMES = (
    r"cite|citep|citet|citealp|citealt|citeauthor|citeyear|citeyearpar|citenum"
    r"|autocite|parencite|textcite|footcite|smartcite|supercite|fullcite"
)
_MULTI_NAMES = r"autocites|parencites|textcites|footcites|smartcites|cites"
_OPT = r"(?:\s*\[[^\[\]]*\])"
_CITE_RE = re.compile(
    rf"\\(?P<name>(?:{_MULTI_NAMES}|{_CITE_NAMES}|[Cc]ite[pt]?|Citealp|Citealt|Citeauthor"
    rf"|Autocite|Parencite|Textcite|Smartcite))(?![A-Za-z])(?P<star>\*?)"
    rf"(?P<args>(?:{_OPT}{{0,2}}\s*\{{[^{{}}]*\}})+)"
)
_NOCITE_RE = re.compile(r"\\nocite\s*\{[^{}]*\}")
_GROUP_RE = re.compile(r"(?P<opts>(?:\s*\[[^\[\]]*\]){0,2})\s*\{(?P<keys>[^{}]*)\}")
_TOKEN_RE = re.compile(r"[zZ]citez(\d+)q")
_FN_TOKEN_RE = re.compile(r"zfnotez(\d+)q")
_SECTION_RE = re.compile(
    r"\\(?:part|chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?\s*(?:\[[^\]]*\])?\s*\{"
)
_REF_RE = re.compile(r"\\(?:eq|auto|c|C|page|name)?ref\*?\s*\{[^{}]*\}")
_DROP_CMD_RE = re.compile(r"\\(?:label|index|vspace|hspace|bibliographystyle)\*?\s*\{[^{}]*\}")
_BIB_CUT_RE = re.compile(
    r"\\bibliography\s*\{|\\printbibliography|\\begin\{thebibliography\}", re.IGNORECASE
)
_L2T = LatexNodes2Text(math_mode="text", strict_latex_spaces=False)


@dataclass
class CiteCommand:
    n: int
    name: str
    star: bool
    keys: list[str]
    notes: list[tuple[str, str]]  # (prenote, postnote) per key group

    @property
    def textual(self) -> bool:
        return self.name.lower() in TEXTUAL

    @property
    def kind(self) -> str:
        return self.name.lower()


@dataclass
class Sentence:
    idx: int  # global sentence number
    paragraph: int
    raw: str  # with placeholder tokens

    @property
    def cite_ids(self) -> list[int]:
        return [int(m) for m in _TOKEN_RE.findall(self.raw)]


@dataclass
class Extraction:
    instances: list[Instance]
    commands: list[CiteCommand]
    sentences: list[Sentence]
    missing_keys: list[str] = field(default_factory=list)
    nocite: int = 0

    def stats(self) -> dict:
        keys = [i.cite_key for i in self.instances]
        return {
            "cite_commands": len(self.commands),
            "commands_by_type": dict(Counter(c.kind for c in self.commands)),
            "key_mentions": sum(len(c.keys) for c in self.commands),
            "instances": len(self.instances),
            "distinct_keys": len(set(keys)),
            "citing_sentences": len({i.iid.rsplit(":", 1)[0] for i in self.instances}),
            "multi_key_commands": sum(len(c.keys) > 1 for c in self.commands),
            "keys_missing_from_bib": sorted(set(self.missing_keys)),
            "nocite_ignored": self.nocite,
        }


# --------------------------------------------------------------------------------------------
# Reading and pre-processing
# --------------------------------------------------------------------------------------------


def strip_comments(tex: str) -> str:
    out = []
    for line in tex.split("\n"):
        m = re.search(r"(?<!\\)%", line)
        if m:
            # A line that is only a comment disappears entirely (no paragraph break).
            if not line[: m.start()].strip():
                continue
            line = line[: m.start()]
        out.append(line)
    return "\n".join(out)


def read_tex(path: Path | str, _seen: set[Path] | None = None) -> str:
    """Read a .tex file, inlining ``\\input``/``\\include`` files (relative to its folder)."""
    path = Path(path).resolve()
    seen = _seen or set()
    if path in seen:
        return ""
    seen.add(path)
    tex = strip_comments(path.read_text(encoding="utf-8", errors="replace"))

    def sub(m: re.Match) -> str:
        name = m.group(1).strip()
        cand = path.parent / name
        for c in (cand, cand.with_name(cand.name + ".tex")):
            if c.is_file():
                return read_tex(c, seen)
        return ""

    return re.sub(r"\\(?:input|include|subfile)\s*\{([^{}]+)\}", sub, tex)


def document_body(tex: str) -> str:
    m = re.search(r"\\begin\{document\}", tex)
    if m:
        tex = tex[m.end() :]
    m = re.search(r"\\end\{document\}", tex)
    if m:
        tex = tex[: m.start()]
    m = _BIB_CUT_RE.search(tex)
    if m:
        tex = tex[: m.start()]
    return tex


def balanced_end(text: str, open_idx: int) -> int:
    """Index just past the brace group starting at ``text[open_idx] == '{'``."""
    depth = 0
    for i in range(open_idx, len(text)):
        c = text[i]
        if c == "\\":
            continue
        if c == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif c == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def parse_cite_args(name: str, args: str) -> tuple[list[str], list[tuple[str, str]]]:
    keys: list[str] = []
    notes: list[tuple[str, str]] = []
    for g in _GROUP_RE.finditer(args):
        opts = re.findall(r"\[([^\[\]]*)\]", g.group("opts"))
        pre, post = ("", opts[0]) if len(opts) == 1 else (opts + ["", ""])[:2]
        group_keys = [k.strip() for k in g.group("keys").split(",") if k.strip()]
        keys += group_keys
        notes += [(pre, post)] * len(group_keys)
    return keys, notes


def replace_citations(body: str) -> tuple[str, list[CiteCommand], int]:
    """Swap citation commands for placeholder tokens (``zcitez<n>q``; capitalised for textual
    commands, which usually start a clause, so pysbd still splits before them)."""
    nocite = len(_NOCITE_RE.findall(body))
    body = _NOCITE_RE.sub("", body)
    commands: list[CiteCommand] = []

    def sub(m: re.Match) -> str:
        name, args, rest = m.group("name"), m.group("args"), ""
        if not re.fullmatch(_MULTI_NAMES, name.lower()):
            # Single-group command: a following brace group is ordinary text, not keys.
            g = _GROUP_RE.match(args)
            args, rest = args[: g.end()], args[g.end() :]
        keys, notes = parse_cite_args(name, args)
        if not keys:
            return rest
        cmd = CiteCommand(len(commands), name, bool(m.group("star")), keys, notes)
        commands.append(cmd)
        prefix = "Zcitez" if cmd.textual else "zcitez"
        return f"{prefix}{cmd.n}q{rest}"

    return _CITE_RE.sub(sub, body), commands, nocite


def extract_footnotes(body: str) -> tuple[str, list[str]]:
    notes: list[str] = []
    out, pos = [], 0
    for m in re.finditer(r"\\footnote(?:text)?\s*(?:\[[^\]]*\])?\s*\{", body):
        if m.start() < pos:
            continue  # nested in a footnote already taken
        end = balanced_end(body, m.end() - 1)
        out.append(body[pos : m.start()])
        out.append(f"zfnotez{len(notes)}q")
        notes.append(body[m.end() : end - 1])
        pos = end
    out.append(body[pos:])
    return "".join(out), notes


def sections_to_breaks(body: str) -> str:
    out, pos = [], 0
    for m in _SECTION_RE.finditer(body):
        if m.start() < pos:
            continue
        end = balanced_end(body, m.end() - 1)
        out.append(body[pos : m.start()])
        out.append("\n\n")
        pos = end
    out.append(body[pos:])
    return "".join(out)


def latex_to_text(par: str) -> str:
    try:
        text = _L2T.latex_to_text(par)
    except Exception:  # noqa: BLE001 - pylatexenc raises assorted errors on odd input
        text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", par).replace("{", "").replace("}", "")
    text = text.replace("\xa0", " ").replace("<ref>", "(ref)")
    return re.sub(r"\s+", " ", text).strip()


def paragraphs(body: str, footnotes: list[str]) -> list[str]:
    """Plain-text paragraphs; footnote paragraphs follow the paragraph that cites them."""
    body = re.sub(r"\\par\b", "\n\n", body)
    out: list[str] = []
    for raw in re.split(r"\n\s*\n", body):
        fn_ids = [int(i) for i in _FN_TOKEN_RE.findall(raw)]
        raw = _FN_TOKEN_RE.sub("", raw)
        text = latex_to_text(raw)
        if text:
            out.append(text)
        for i in fn_ids:
            ft = latex_to_text(footnotes[i])
            if ft:
                out.append(ft)
    return out


# --------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------


def author_label(ref: BibRef | None, key: str, corporate: set[str] | None = None) -> str:
    if ref is None or not ref.authors:
        return key
    corporate = corporate or set()
    names = [last_name(a, a in corporate) for a in ref.authors]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{names[0]} et al."


def _year(ref: BibRef | None) -> str:
    return str(ref.year) if ref and ref.year else "n.d."


def _with_notes(text: str, pre: str, post: str) -> str:
    pre, post = latex_to_text(pre), latex_to_text(post)
    return f"{pre + ' ' if pre else ''}{text}{', ' + post if post else ''}"


def render_command(
    cmd: CiteCommand, bib: Bibliography | None, *, target: str | None, readable: bool
) -> str:
    """One citation command as text: corpus markers (``readable=False``) or author-year."""
    parts = []
    for key, (pre, post) in zip(cmd.keys, cmd.notes, strict=True):
        if readable:
            ref = bib.lookup(key) if bib else None
            who = author_label(ref, key, bib.corporate_authors if bib else None)
            if cmd.kind == "citeauthor":
                s = who
            elif cmd.kind in {"citeyear", "citeyearpar"}:
                s = _year(ref)
            elif cmd.textual:
                s = f"{who} ({_year(ref)})"
            else:
                s = f"{who}, {_year(ref)}"
        else:
            s = "<|cit|>" if key == target else "<|other_cit|>"
        parts.append(_with_notes(s, pre, post))
    joined = "; ".join(parts)
    if cmd.textual or cmd.kind in {"citeauthor", "citeyear"}:
        return joined
    return f"({joined})"


def render(
    raw: str,
    commands: list[CiteCommand],
    bib: Bibliography | None,
    *,
    target: tuple[int, str] | None = None,
    readable: bool = False,
) -> str:
    """Replace placeholder tokens; ``target`` = (command number, key) to mark as ``<|cit|>``."""

    def sub(m: re.Match) -> str:
        cmd = commands[int(m.group(1))]
        tkey = target[1] if target and target[0] == cmd.n else None
        return render_command(cmd, bib, target=tkey, readable=readable)

    text = _TOKEN_RE.sub(sub, raw)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------------------------


def split_into_sentences(paras: list[str]) -> list[Sentence]:
    out: list[Sentence] = []
    for p_idx, par in enumerate(paras):
        for s in split_sentences(par):
            out.append(Sentence(len(out), p_idx, s))
    return out


def context_window(sentences: list[Sentence], idx: int, window: int = 1) -> list[Sentence]:
    s = sentences[idx]
    lo, hi = max(0, idx - window), min(len(sentences), idx + window + 1)
    return [x for x in sentences[lo:hi] if x.paragraph == s.paragraph]


def extract_from_string(
    tex: str, bib: Bibliography | None = None, *, doc_name: str = "draft", window: int = 1
) -> Extraction:
    body = document_body(strip_comments(tex))
    body, commands, nocite = replace_citations(body)
    body, footnotes = extract_footnotes(body)
    body = sections_to_breaks(body)
    body = _REF_RE.sub("(ref)", _DROP_CMD_RE.sub("", body))
    sentences = split_into_sentences(paragraphs(body, footnotes))

    instances: list[Instance] = []
    missing: list[str] = []
    for s in sentences:
        seen: set[str] = set()
        for cid in s.cite_ids:
            cmd = commands[cid]
            for key in cmd.keys:
                if key in seen:
                    continue
                seen.add(key)
                ref = bib.lookup(key) if bib else None
                if bib is not None and ref is None:
                    missing.append(key)
                ctx = " ".join(
                    render(x.raw, commands, bib, target=(cid, key) if x.idx == s.idx else None)
                    for x in context_window(sentences, s.idx, window)
                )
                instances.append(
                    Instance(
                        iid=f"{doc_name}:{s.idx:04d}:{key}",
                        statement=render(s.raw, commands, bib, target=(cid, key)),
                        context=ctx,
                        cite_key=key,
                        bib=ref,
                    )
                )
    return Extraction(instances, commands, sentences, missing, nocite)


def extract(
    tex_path: Path | str, bib_path: Path | str | None = None, *, window: int = 1
) -> Extraction:
    tex_path = Path(tex_path)
    bib = parse_bib(bib_path) if bib_path else None
    return extract_from_string(read_tex(tex_path), bib, doc_name=tex_path.stem, window=window)


# --------------------------------------------------------------------------------------------
# Labelling sheet (plan §4.2, A2): no verdicts, only what a person needs to label by hand
# --------------------------------------------------------------------------------------------

LABEL_COLUMNS = [
    "iid",
    "cite_key",
    "statement",
    "context",
    "bib_title",
    "year",
    "doi",
    "my_label",
    "problem_type",
    "minutes",
]


def readable_rows(ex: Extraction, bib: Bibliography | None, window: int = 1) -> list[dict]:
    by_idx = {s.idx: s for s in ex.sentences}
    rows = []
    for inst in ex.instances:
        idx = int(inst.iid.rsplit(":", 2)[1])
        s = by_idx[idx]
        ref = inst.bib
        rows.append(
            {
                "iid": inst.iid,
                "cite_key": inst.cite_key,
                "statement": render(s.raw, ex.commands, bib, readable=True),
                "context": " ".join(
                    render(x.raw, ex.commands, bib, readable=True)
                    for x in context_window(ex.sentences, idx, window)
                ),
                "bib_title": ref.title if ref else "",
                "year": ref.year if ref and ref.year else "",
                "doi": ref.doi if ref and ref.doi else "",
                "my_label": "",
                "problem_type": "",
                "minutes": "",
            }
        )
    return rows


def write_labels_csv(rows: list[dict], out: Path | str) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vericite.latex.extract")
    ap.add_argument("tex")
    ap.add_argument("bib")
    ap.add_argument("--labels-csv", help="write a hand-labelling sheet (no verdicts)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    args = ap.parse_args(argv)

    bib = parse_bib(args.bib)
    ex = extract_from_string(read_tex(args.tex), bib, doc_name=Path(args.tex).stem)
    st = ex.stats()
    # Counts only: never print draft text (thesis privacy).
    print(
        f"bib entries: {len(bib)} (failed blocks: {bib.failed_blocks}, "
        f"duplicate keys: {len(bib.duplicate_keys)})"
    )
    print(f"cite commands: {st['cite_commands']} {st['commands_by_type']}")
    print(f"key mentions: {st['key_mentions']}; multi-key commands: {st['multi_key_commands']}")
    print(
        f"instances (one per sentence x key): {st['instances']} in "
        f"{st['citing_sentences']} sentences; distinct keys: {st['distinct_keys']}"
    )
    print(
        f"keys missing from bib: {len(st['keys_missing_from_bib'])}; "
        f"\\nocite ignored: {st['nocite_ignored']}"
    )
    if args.labels_csv:
        out = Path(args.labels_csv)
        if out.exists() and not args.force:
            print(f"{out} exists; not overwriting (use --force)", file=sys.stderr)
            return 1
        write_labels_csv(readable_rows(ex, bib), out)
        print(f"wrote {len(ex.instances)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
