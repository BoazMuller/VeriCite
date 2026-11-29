"""A1 error types, abstention tau and paired run comparisons on synthetic saved runs (no API,
no models)."""

import json

import pytest
import yaml

from vericite.analysis import abstention, compare, error_types
from vericite.eval import run_experiment

A, N, IRR = "ACCURATE", "NOT_ACCURATE", "IRRELEVANT"
BOOT = {"n_resamples": 200, "seed": 0}


def _sample(label: str, etype: str, conf: int) -> dict:
    return {
        "label": label,
        "evidence_pids": [],
        "error_type": etype,
        "rationale": "r",
        "verbal_confidence": conf,
    }


def _row(iid: str, doc: str, fine: str, votes: list[tuple[str, str, int]]) -> dict:
    """A saved prediction row; votes = [(label, error_type, verbal_confidence), ...]."""
    from collections import Counter

    labels = [v[0] for v in votes]
    top = max(Counter(labels).values())
    winner = next(lab for lab in labels if labels.count(lab) == top)
    etypes = [v[1] for v in votes if v[0] == winner]
    etype = next(e for e in etypes if etypes.count(e) == max(map(etypes.count, etypes)))
    agree = [v[2] for v in votes if v[0] == winner]
    return {
        "iid": iid,
        "doc_id": doc,
        "gold_label": error_types.FINE_TO_COARSE[fine],
        "gold_fine_label": fine,
        "pred_label": winner,
        "error_type": etype,
        "confidence": top / len(votes),
        "verbal_confidence": sum(agree) / (100 * len(agree)),
        "sample_idx": list(range(len(votes))),
        "n_samples": len(votes),
        "verdict": {"samples": [_sample(*v) for v in votes]},
    }


def _rows() -> list[dict]:
    u = [(N, "contradiction", 90)] * 3
    return [
        _row("c1", "d1", "CONTRADICT", u),
        _row("c2", "d1", "CONTRADICT", [(A, "none", 80)] * 3),
        _row("m1", "d2", "MISQUOTE", [(N, "numeric", 70), (N, "numeric", 60), (A, "none", 50)]),
        _row("e1", "d2", "ETIQUETTE", [(IRR, "not_addressed", 60)] * 3),
        _row("a1", "d3", "ACCURATE", [(A, "none", 95)] * 3),
        _row("a2", "d3", "ACCURATE", [(A, "none", 70), (N, "overstatement", 60), (A, "none", 60)]),
        _row("i1", "d4", "INDIRECT_NOT_REVIEW", [(A, "none", 90)] * 3),
        _row("r1", "d4", "IRRELEVANT", [(IRR, "not_addressed", 85)] * 3),
    ]


def _write_run(root, run_id: str, rows: list[dict], split: str = "dev", metrics=None) -> None:
    d = root / run_id
    d.mkdir(parents=True)
    cfg = {"run": {"run_id": run_id, "split": split, "model_key": "haiku"}}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if metrics is not None:
        (d / "metrics.json").write_text(json.dumps(metrics))


# ----------------------------------------------------------------------------------- A1


def test_type_rates_catch_and_coarse_rows():
    rows = _rows()
    fine = [r["gold_fine_label"] for r in rows]
    pred = [r["pred_label"] for r in rows]
    t = error_types.type_rates(fine, pred, BOOT)
    assert t["CONTRADICT"]["n"] == 2 and t["CONTRADICT"]["rate"]["estimate"] == 0.5
    assert t["MISQUOTE"]["rate"]["estimate"] == 1.0
    # ETIQUETTE judged IRRELEVANT: not caught, but flagged.
    assert t["ETIQUETTE"]["rate"]["estimate"] == 0.0
    assert t["ETIQUETTE"]["flag_rate"]["estimate"] == 1.0
    # INDIRECT_NOT_REVIEW is counted under INDIRECT and scored as kept ACCURATE.
    assert t["INDIRECT"]["n"] == 1 and t["INDIRECT"]["rate"]["estimate"] == 1.0
    assert t["ACCURATE"]["target"] == A and t["ACCURATE"]["rate"]["estimate"] == 1.0
    assert t["IRRELEVANT"]["target"] == IRR and t["IRRELEVANT"]["rate"]["estimate"] == 1.0
    assert t["OVERSIMPLIFY"]["n"] == 0 and t["OVERSIMPLIFY"]["rate"]["k"] == 0
    assert t["CONTRADICT"]["prevalence"] == pytest.approx(2 / 8)
    lo, hi = t["CONTRADICT"]["rate"]["ci"]
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


def test_overall_rates_and_no_etiquette():
    rows = _rows()
    o = error_types.overall_rates(
        [r["gold_label"] for r in rows],
        [r["gold_fine_label"] for r in rows],
        [r["pred_label"] for r in rows],
        BOOT,
    )
    assert o["all_not_accurate"]["n"] == 4 and o["all_not_accurate"]["estimate"] == 0.5
    assert o["not_accurate_no_etiquette"]["n"] == 3
    assert o["not_accurate_no_etiquette"]["estimate"] == pytest.approx(2 / 3)
    assert o["all_not_accurate_flag"]["estimate"] == 0.75


def test_error_type_confusion_and_agreement():
    rows = _rows()
    fine = [r["gold_fine_label"] for r in rows]
    et = [r["error_type"] for r in rows]
    conf = error_types.error_type_confusion(fine, et)
    assert set(conf) == set(error_types.GROUPS)
    assert conf["CONTRADICT"]["contradiction"] == 1 and conf["CONTRADICT"]["none"] == 1
    assert conf["ETIQUETTE"]["not_addressed"] == 1
    assert conf["INDIRECT"]["none"] == 1
    agree = error_types.type_agreement(fine, [r["pred_label"] for r in rows], et)
    assert agree["CONTRADICT"] == {"caught": 1, "matching": 1, "share": 1.0}
    assert agree["MISQUOTE"]["matching"] == 1
    assert agree["ETIQUETTE"]["caught"] == 0 and agree["ETIQUETTE"]["share"] is None


def test_duplicate_runs_detected():
    rows = _rows()
    other = [dict(r, pred_label=A) for r in rows]
    dup = error_types.duplicate_of({"x": rows, "y": other, "z": [dict(r) for r in rows]})
    assert dup == {"z": "x"}


def test_run_a1_writes_outputs(tmp_path):
    rows = _rows()
    _write_run(tmp_path, "run-a", rows)
    _write_run(tmp_path, "run-b", [dict(r, pred_label=N) for r in rows])
    _write_run(tmp_path, "run-c", rows)
    rc = run_experiment.main(
        ["a1", "--runs", "run-a=A", "run-b=B", "run-c=C", "--results", str(tmp_path),
         "--n-resamples", "50"]
    )  # fmt: skip
    assert rc == 0
    m = json.loads((tmp_path / "a1-dev" / "metrics.json").read_text())
    assert m["duplicates"] == {"run-c": "run-a"}
    assert m["runs"]["run-b"]["overall"]["all_not_accurate"]["estimate"] == 1.0
    s = (tmp_path / "a1-dev" / "summary.md").read_text()
    assert "| CONTRADICT | 2 |" in s and "C = A" in s
    assert not (tmp_path / "a1-dev" / "predictions.jsonl").exists()


def test_run_a1_refuses_test_runs_without_final(tmp_path):
    _write_run(tmp_path, "run-t", _rows(), split="test")
    with pytest.raises(SystemExit, match="--final"):
        run_experiment.main(["a1", "--runs", "run-t", "--results", str(tmp_path)])


# ---------------------------------------------------------------------------------- tau


def test_confidences_from_samples():
    c = abstention.confidences(_rows())
    assert c["vote_share"][2] == pytest.approx(2 / 3)
    assert c["verbal_mean"][2] == pytest.approx(0.65)
    # Ties at vote share 1.0 are broken by the verbal confidence, order preserved.
    assert c["vote_then_verbal"][4] > c["vote_then_verbal"][0] > c["vote_then_verbal"][2]
    assert max(c["vote_then_verbal"]) == pytest.approx(1.0)


def test_operating_point_flags_low_confidence_as_review():
    gold = [N, N, A, A]
    pred = [N, A, A, N]
    conf = [1.0, 0.6, 1.0, 0.6]
    op = abstention.operating_point(gold, pred, conf, tau=0.9)
    assert op["coverage"] == 0.5 and op["accuracy_kept"] == 1.0
    assert op["needs_review"] == 0.5
    # Gold NOT_ACCURATE: one shown NOT_ACCURATE, one sent to review -> both flagged.
    assert op["catch_rate_flagged"] == 1.0 and op["catch_rate_strict"] == 0.5
    assert op["review_load"] == 0.75
    none = abstention.operating_point(gold, pred, conf, tau=None)
    assert none["coverage"] == 1.0 and none["accuracy_kept"] == 0.5


def test_run_tau(tmp_path):
    _write_run(tmp_path, "src", _rows())
    rc = run_experiment.main(
        ["tau", "--source", str(tmp_path / "src"), "--results", str(tmp_path),
         "--n-resamples", "50"]
    )  # fmt: skip
    assert rc == 0
    m = json.loads((tmp_path / "tau-dev-haiku" / "metrics.json").read_text())
    for name in abstention.SOURCES:
        assert set(m[name]["chosen"]) == {f"{t:.2f}" for t in abstention.TARGETS}
        for op in m[name]["chosen"].values():
            assert op["coverage"] >= float(min(m[name]["chosen"])) - 1e-9
    assert "Recommendation" in (tmp_path / "tau-dev-haiku" / "summary.md").read_text()


def test_run_tau_refuses_test(tmp_path):
    _write_run(tmp_path, "src", _rows(), split="test")
    with pytest.raises(SystemExit, match="dev only"):
        run_experiment.main(["tau", "--source", str(tmp_path / "src"), "--results", str(tmp_path)])


# ------------------------------------------------------------------------------ compare


def test_compare_pair_matches_on_shared_citations():
    rows = _rows()
    better = [dict(r, pred_label=r["gold_label"]) for r in rows]
    res = compare.compare_pair(better, rows[:6], BOOT)
    assert res["n"] == 6 and res["n_a"] == 8 and res["n_b"] == 6
    assert res["accuracy"]["estimate_a"] == 1.0
    assert res["accuracy"]["diff"] == pytest.approx(1.0 - 4 / 6)  # c2, e1 wrong in B
    assert res["accuracy"]["lo"] <= res["accuracy"]["diff"] <= res["accuracy"]["hi"]
    assert "cluster_ci" in res["macro_f1"]


def test_run_compare(tmp_path):
    rows = _rows()
    llm = {
        "tokens_per_call": {
            "input": {"mean": 2000},
            "output": {"mean": 300},
            "thinking": {"mean": 100, "median": 50},
        },
        "cost": {
            "actual_usd_this_run": 0.1,
            "nominal_standard_usd": 0.2,
            "nominal_batch_usd": 0.1,
            "per_50_citation_draft_standard_usd": 0.02,
            "per_50_citation_draft_batch_usd": 0.01,
        },
    }
    meta = {"model": "m", "arm": "retrieved", "n_instances": 8, "llm": llm}
    _write_run(tmp_path, "ra", rows, metrics=meta)
    _write_run(tmp_path, "rb", [dict(r, pred_label=A) for r in rows], metrics=meta)
    rc = run_experiment.main(
        ["compare", "--pairs", "ra,rb,A vs B", "--cost-runs", "ra", "--e4-runs", "--results",
         str(tmp_path), "--n-resamples", "50"]
    )  # fmt: skip
    assert rc == 0
    m = json.loads((tmp_path / "compare-dev" / "metrics.json").read_text())
    assert m["pairs"][0]["label"] == "A vs B"
    assert m["pairs"][0]["catch_rate"]["diff"] == pytest.approx(0.5)
    assert m["cost"]["ra"]["per_draft_standard_usd"] == 0.02


def test_confidence_cis_per_source():
    rows = [
        {
            "gold_label": g,
            "verbal_single": {"label": p, "conf": c, "recal": 0.5},
            "vote_n10": {"label": p, "conf": 1.0, "recal": 0.5},
        }
        for g, p, c in [(A, A, 0.9), (A, N, 0.6), (N, N, 0.8), (IRR, A, 0.3)] * 3
    ]
    out = compare.confidence_cis(rows, BOOT)
    assert set(out) == {"verbal_single", "vote_n10"}
    v = out["vote_n10"]["raw"]
    assert v["ece_10"]["estimate"] == pytest.approx(0.5)  # all at 1.0, accuracy 0.5
    assert v["brier"]["estimate"] == pytest.approx(0.5)
    lo, hi = out["verbal_single"]["raw"]["acc_at_80"]["ci"]
    assert 0.0 <= lo <= hi <= 1.0
