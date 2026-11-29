"""Verifier prompt: context trimming, markers, labels, evidence order, deterministic hashes."""

from vericite.schemas import Instance, Passage
from vericite.verify import prompts
from vericite.verify.prompts import PROMPT_VERSION, trim_context, verifier_prompt
from vericite.verify.verifier import build_requests

PARA = (
    "Malaria remains a major cause of death. Prior work used mice. "
    "Drug X cut mortality by a third in adults [<|cit|>]. "
    "Children were not studied. Further trials are planned."
)
STMT = "Drug X cut mortality by a third in adults [<|cit|>]."


def test_trim_keeps_one_sentence_each_side():
    assert trim_context(STMT, PARA) == (
        "Prior work used mice. Drug X cut mortality by a third in adults [<|cit|>]. "
        "Children were not studied."
    )
    assert trim_context(STMT, PARA, window=0) == STMT


def test_trim_at_paragraph_edges_and_multi_sentence_statements():
    first = "Malaria remains a major cause of death."
    assert (
        trim_context(first, PARA) == "Malaria remains a major cause of death. Prior work used mice."
    )
    span = "used mice. Drug X cut mortality"  # mid-sentence start, spans two sentences
    assert trim_context(span, PARA) == (
        "Malaria remains a major cause of death. Prior work used mice. "
        "Drug X cut mortality by a third in adults [<|cit|>]. Children were not studied."
    )


def test_trim_whitespace_fallback_not_found_and_idempotent():
    para_nl = PARA.replace("by a third", "by a\nthird")
    out = trim_context(STMT, para_nl)
    assert out is not None and "by a third" in out and out.startswith("Prior work")
    assert trim_context("Not in the paragraph.", PARA) == PARA
    assert trim_context(STMT, None) is None
    once = trim_context(STMT, PARA)
    assert trim_context(STMT, once) == once


def test_system_prompt_explains_markers_labels_and_rules():
    system, _ = verifier_prompt(STMT, PARA, [])
    text = system[0]["text"]
    for marker in ("<|cit|>", "<|multi_cit|>", "<|other_cit|>"):
        assert marker in text
    for label in ("ACCURATE", "NOT_ACCURATE", "IRRELEVANT"):
        assert label in text
    assert "ambiguous" in text and "indirect" in text.lower()  # ETIQUETTE and INDIRECT
    assert "untrusted" in text and "id only" in text and "60 words" in text
    assert "verbal_confidence" in text and "0-100" in text
    for et in ("overstatement", "numeric", "wrong_population", "misattribution", "not_addressed"):
        assert et in text


def test_user_message_and_evidence_order():
    ev = [
        Passage(pid="3_1", text="Mortality fell\n by 33%.", section="Results"),
        Passage(pid="1_0", text="Adults only.", section=None),
    ]
    system, user = verifier_prompt(STMT, PARA, ev)
    assert len(system) == 1
    assert f"Statement: <<<{STMT}>>>" in user
    assert "Context: <<<Prior work used mice." in user
    assert "Further trials" not in user  # trimmed
    i, j = user.index("3_1 [Results]: Mortality fell by 33%."), user.index("1_0 [no section]")
    assert i < j  # the given (document) order is kept
    assert "2 passages" in user and user.rstrip().endswith(prompts.FOOTER)


def test_full_paper_goes_in_a_cached_system_block():
    ev = [Passage(pid=f"1_{i}", text=f"Sentence {i}.", section="Results") for i in range(3)]
    system, user = verifier_prompt(STMT, PARA, ev, evidence_in_system=True)
    assert len(system) == 2
    assert system[1]["cache_control"] == {"type": "ephemeral"}
    assert "1_2 [Results]: Sentence 2." in system[1]["text"]
    assert "1_0" not in user and prompts.EVIDENCE_IN_SYSTEM in user
    # Two citations of the same paper share the cached block exactly.
    other, _ = verifier_prompt("Another claim [<|cit|>].", None, ev, evidence_in_system=True)
    assert other == system


def test_requests_are_deterministic_and_versioned():
    inst = Instance(iid="a", statement=STMT, context=PARA, doc_id="d")
    ev = [Passage(pid="1_0", text="x", section="Results")]
    a = build_requests(inst, ev, "claude-haiku-5-5", n=3)
    b = build_requests(inst, ev, "claude-haiku-5-5", n=3)
    assert [r.key for r in a] == [r.key for r in b]
    assert [r.sample_idx for r in a] == [0, 1, 2]
    assert len({r.prompt_hash for r in a}) == 1
    assert all(r.prompt_version == PROMPT_VERSION for r in a)
