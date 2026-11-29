"""Query construction (Appendix A4).

Query = citing sentence with citation markers removed, plus the preceding sentence when the
citing sentence has fewer than 12 words (short citing sentences lack keywords).

Removed markers: the corpus markers ``<|cit|>``, ``<|multi_cit|>``, ``<|other_cit|>`` and
LaTeX ``\\cite...{...}`` commands. A bracket group left holding only numbers and punctuation
after a marker is removed (``[12, <|cit|>]`` -> ``""``), so reference numbers never become
query terms.

For the corpus the "citing sentence" is the annotated citation context (``Instance.statement``),
which can start mid-sentence; "the preceding sentence" is then the text of the paragraph from
the start of the previous full sentence up to the statement.
"""

from __future__ import annotations

import re

from vericite.fetch.segment import split_sentences

MARKER = re.compile(r"<\|(?:multi_|other_)?cit\|>")
LATEX_CITE = re.compile(
    r"\\(?:[a-zA-Z]*cite[a-zA-Z]*|cite)\*?(?:\s*\[[^\]]*\]){0,2}\s*\{[^}]*\}", re.IGNORECASE
)
_SENTINEL = "\x00"
MIN_WORDS = 12


def strip_citations(text: str) -> str:
    t = LATEX_CITE.sub(_SENTINEL, MARKER.sub(_SENTINEL, text))
    # Drop bracket groups that contain a marker and otherwise only numbers / punctuation /
    # short lower-case connectors such as "e.g." or "and"; letters are limited to keep real
    # parenthetical text.
    prev = None
    while prev != t:
        prev = t
        t = re.sub(
            r"[\[(]([^\[\]()]*)[\])]",
            lambda m: "" if _SENTINEL in m.group(1) and _only_ref_noise(m.group(1)) else m.group(0),
            t,
        )
    t = t.replace(_SENTINEL, " ")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,;])\s*(?=[,.;)\]])", "", t)  # ", ." -> "."; ", )" -> ")"
    t = re.sub(r"([(\[])\s*[,;]?\s*", r"\1", t)  # "( , x" -> "(x"
    return t.strip(" ,;")


def _only_ref_noise(inner: str) -> bool:
    rest = inner.replace(_SENTINEL, " ")
    rest = re.sub(r"e\.g\.|i\.e\.|cf\.|\b(?:see|and|also|refs?)\b", " ", rest, flags=re.IGNORECASE)
    return re.fullmatch(r"[\d\s,;:–—\-.]*", rest) is not None


def n_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def preceding_text(statement: str, context: str | None) -> str:
    """Text from the start of the previous full sentence up to ``statement`` in ``context``."""
    if not context:
        return ""
    pos = context.find(statement)
    if pos < 0:
        # Whitespace may differ (the corpus replaced newlines in the statement only).
        squashed_ctx = re.sub(r"\s+", " ", context)
        pos = squashed_ctx.find(re.sub(r"\s+", " ", statement).strip())
        context = squashed_ctx
    if pos <= 0:
        return ""
    prefix = context[:pos]
    sents = split_sentences(prefix)
    if not sents:
        return ""
    mid_sentence = not re.search(r"[.!?][\"')\]]*\s*$", prefix)
    return " ".join(sents[-2:] if mid_sentence and len(sents) > 1 else sents[-1:])


def build_query(statement: str, context: str | None = None, *, min_words: int = MIN_WORDS) -> str:
    q = strip_citations(statement)
    if n_words(q) < min_words:
        prev = strip_citations(preceding_text(statement, context))
        if prev:
            q = f"{prev} {q}".strip()
    return q
