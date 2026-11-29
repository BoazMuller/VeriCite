"""LaTeX citation extraction and BibTeX parsing on a small synthetic draft."""

import csv

import pytest

from vericite.latex.bib import (
    last_name,
    normalize_doi,
    parse_bib_string,
    parse_year,
    split_authors,
)
from vericite.latex.extract import (
    LABEL_COLUMNS,
    extract,
    extract_from_string,
    main,
    parse_cite_args,
    read_tex,
    readable_rows,
    strip_comments,
)

BIB = r"""
@article{black1973,
  author = {Black, Fischer and Scholes, Myron},
  title = {The Pricing of {Options} and Corporate Liabilities},
  journal = {Journal of Political Economy},
  year = {1973},
  doi = {https://doi.org/10.1086/260062},
}
@article{merton1973,
  author = {Robert C. Merton},
  title = {Theory of Rational Option Pricing},
  year = 1973,
}
@book{heston,
  author = {Heston, Steven L. and Nandi, Saikat and Other, A.},
  title = {A Closed-Form {GARCH} Option Valuation Model},
  date = {2000-05},
  doi = {10.1093/RFS/13.3.585},
}
@misc{bank,
  author = {{World Bank}},
  title = {Report on Things},
  year = {2020},
}
"""

TEX = r"""
\documentclass{article}
\usepackage{natbib}
\begin{document}
\section{Introduction}
Option pricing goes back to \citet{black1973}. % \citep{commented}
The model was extended by \citet[][p.~5]{merton1973} and later work \citep[see][]{heston, bank}.
A third sentence without citations.

\subsection{Second}
Stochastic volatility matters \citep*{heston}. As \citeauthor{black1973} argue in \citeyear{black1973}, prices are fair.
Some text \cite{nokey}.\footnote{See also \autocite[ch.~2]{merton1973} for details.}
Here \textcite{merton1973} again. \nocite{bank}
\bibliography{refs}
\end{document}
\citep{after_end}
"""


@pytest.fixture
def ex():
    return extract_from_string(TEX, parse_bib_string(BIB), doc_name="draft")


# --- bib -----------------------------------------------------------------------------------------


def test_parse_bib_fields():
    bib = parse_bib_string(BIB)
    assert len(bib) == 4
    b = bib.lookup("black1973")
    assert b.title == "The Pricing of Options and Corporate Liabilities"
    assert b.authors == ["Black, Fischer", "Scholes, Myron"]
    assert b.year == 1973 and b.doi == "10.1086/260062"
    assert bib.lookup("merton1973").year == 1973 and bib.lookup("merton1973").doi is None
    h = bib.lookup("HESTON")  # case-insensitive fallback
    assert h.key == "heston" and h.year == 2000 and h.doi == "10.1093/rfs/13.3.585"
    assert h.title == "A Closed-Form GARCH Option Valuation Model"
    assert bib.lookup("bank").authors == ["World Bank"]
    assert bib.lookup("missing") is None


def test_bib_helpers():
    assert split_authors("A and {B and C} and D") == ["A", "B and C", "D"]
    assert split_authors(None) == []
    assert parse_year("circa 1999a") == 1999 and parse_year("n.d.") is None
    assert normalize_doi("doi: 10.1000/ABC") == "10.1000/abc"
    assert normalize_doi("https://dx.doi.org/10.1/x\\_y") == "10.1/x_y"
    assert last_name("Black, Fischer") == "Black" and last_name("Robert C. Merton") == "Merton"
    assert last_name("World Bank", corporate=True) == "World Bank"
    assert parse_bib_string(BIB).corporate_authors == {"World Bank"}


def test_bib_duplicate_keys_reported():
    bib = parse_bib_string(BIB + "\n@article{heston, title={Dup}, year={2001}}\n")
    assert "heston" in bib.duplicate_keys
    assert bib.lookup("heston").year == 2000  # first entry wins


# --- extraction ----------------------------------------------------------------------------------


def test_cite_commands_found_and_ignored(ex):
    st = ex.stats()
    kinds = st["commands_by_type"]
    # comment, \nocite and anything after \bibliography / \end{document} are ignored
    assert kinds == {
        "citet": 2,
        "citep": 2,
        "citeauthor": 1,
        "citeyear": 1,
        "cite": 1,
        "autocite": 1,
        "textcite": 1,
    }
    assert st["nocite_ignored"] == 1
    assert st["cite_commands"] == 9 and st["key_mentions"] == 10
    assert st["multi_key_commands"] == 1
    assert "commented" not in {i.cite_key for i in ex.instances}
    assert "after_end" not in {i.cite_key for i in ex.instances}


def test_one_instance_per_sentence_and_key(ex):
    keys = [i.cite_key for i in ex.instances]
    # multi-cite split; \citeauthor + \citeyear of the same key in one sentence -> one instance
    assert keys == [
        "black1973",
        "merton1973",
        "heston",
        "bank",
        "heston",
        "black1973",
        "nokey",
        "merton1973",
        "merton1973",
    ]
    assert len({i.iid for i in ex.instances}) == len(ex.instances)
    assert ex.stats()["distinct_keys"] == 5
    assert ex.missing_keys == ["nokey"]
    nokey = next(i for i in ex.instances if i.cite_key == "nokey")
    assert nokey.bib is None
    assert ex.instances[0].bib.title.startswith("The Pricing of Options")


def test_statement_markers_and_context(ex):
    first = ex.instances[0]
    assert first.statement == "Option pricing goes back to <|cit|>."
    # context = +-1 sentence within the paragraph (no previous sentence here)
    assert first.context.startswith("Option pricing goes back to <|cit|>. The model was extended")
    assert first.context.endswith("A third sentence without citations.") is False
    heston = ex.instances[2]
    assert heston.statement == (
        "The model was extended by <|other_cit|>, p. 5 and later work "
        "(see <|cit|>; see <|other_cit|>)."
    )
    bank = ex.instances[3]
    assert "(see <|other_cit|>; see <|cit|>)" in bank.statement
    assert "<|cit|>" in bank.context and bank.context.count("<|cit|>") == 1
    # previous and next sentence both present for the middle sentence
    assert bank.context.startswith("Option pricing goes back to <|other_cit|>.")
    assert bank.context.endswith("A third sentence without citations.")


def test_context_does_not_cross_paragraphs(ex):
    starred = ex.instances[4]
    assert starred.statement == "Stochastic volatility matters (<|cit|>)."
    assert "third sentence" not in starred.context


def test_footnote_citation_becomes_own_paragraph(ex):
    # the footnote paragraph follows the paragraph it belongs to (after "Here ... again.")
    assert ex.instances[7].statement == "Here <|cit|> again."
    fn = ex.instances[8]
    assert fn.cite_key == "merton1973"
    assert fn.statement == "See also (<|cit|>, ch. 2) for details."
    assert fn.context == fn.statement  # footnote is its own paragraph
    nokey = ex.instances[6]
    assert nokey.statement == "Some text (<|cit|>)."
    assert "See also" not in nokey.context


def test_readable_rows_for_labelling(ex):
    rows = readable_rows(ex, parse_bib_string(BIB))
    assert [r["cite_key"] for r in rows] == [i.cite_key for i in ex.instances]
    assert rows[0]["statement"] == "Option pricing goes back to Black and Scholes (1973)."
    assert rows[2]["statement"] == (
        "The model was extended by Merton (1973), p. 5 and later work "
        "(see Heston et al., 2000; see World Bank, 2020)."
    )
    assert rows[5]["statement"].startswith("As Black and Scholes argue in 1973, prices are fair.")
    assert rows[6]["statement"] == "Some text (nokey, n.d.)."
    assert rows[0]["bib_title"].startswith("The Pricing") and rows[0]["year"] == 1973
    assert rows[0]["doi"] == "10.1086/260062"
    assert all(r["my_label"] == r["problem_type"] == r["minutes"] == "" for r in rows)


def test_parse_cite_args_optional_and_multi():
    assert parse_cite_args("citep", "[see][p.~2]{a, b}") == (["a", "b"], [("see", "p.~2")] * 2)
    assert parse_cite_args("citep", "[p.~2]{a}") == (["a"], [("", "p.~2")])
    assert parse_cite_args("autocites", "[x]{a}{b,c}") == (
        ["a", "b", "c"],
        [("", "x"), ("", ""), ("", "")],
    )


def test_multicite_and_single_group_commands():
    tex = r"See \autocites[ch.~1]{a}{b} here. And \citet{c}{\bf not keys} too."
    ex = extract_from_string(tex)
    assert [i.cite_key for i in ex.instances] == ["a", "b", "c"]
    assert "not keys" in ex.instances[2].statement


def test_strip_comments_keeps_escaped_percent():
    assert strip_comments("5\\% growth % note\n% whole line\nnext") == "5\\% growth \nnext"


def test_textual_citation_starting_a_sentence_splits_correctly():
    tex = r"Prices are fair. \citet{a} showed this. Earlier work agrees \citep{b}. Next one."
    ex = extract_from_string(tex)
    assert [i.statement for i in ex.instances] == [
        "<|cit|> showed this.",
        "Earlier work agrees (<|cit|>).",
    ]
    tex2 = r"Smith et al.~\citep{a} found it. Then more."
    assert extract_from_string(tex2).instances[0].statement == "Smith et al. (<|cit|>) found it."


# --- files and CLI -------------------------------------------------------------------------------


def test_read_tex_inlines_input_files(tmp_path):
    (tmp_path / "sections").mkdir()
    (tmp_path / "sections" / "intro.tex").write_text(r"Intro cites \citep{merton1973}.")
    (tmp_path / "main.tex").write_text(
        "\\begin{document}\n\\input{sections/intro}\n\nMain \\citet{black1973}.\n\\end{document}"
    )
    (tmp_path / "refs.bib").write_text(BIB)
    assert "Intro cites" in read_tex(tmp_path / "main.tex")
    ex = extract(tmp_path / "main.tex", tmp_path / "refs.bib")
    assert [i.cite_key for i in ex.instances] == ["merton1973", "black1973"]
    assert ex.instances[0].iid.startswith("main:")


def test_cli_writes_labels_csv_without_overwriting(tmp_path, capsys):
    (tmp_path / "d.tex").write_text(TEX)
    (tmp_path / "r.bib").write_text(BIB)
    out = tmp_path / "labels.csv"
    assert main([str(tmp_path / "d.tex"), str(tmp_path / "r.bib"), "--labels-csv", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert list(rows[0]) == LABEL_COLUMNS and len(rows) == 9
    printed = capsys.readouterr().out
    assert "Option pricing" not in printed  # counts only, never draft text
    assert "instances (one per sentence x key): 9" in printed
    out.write_text("my labels")
    assert main([str(tmp_path / "d.tex"), str(tmp_path / "r.bib"), "--labels-csv", str(out)]) == 1
    assert out.read_text() == "my labels"
    main([str(tmp_path / "d.tex"), str(tmp_path / "r.bib"), "--labels-csv", str(out), "--force"])
    assert out.read_text().startswith("iid,")
