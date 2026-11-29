"""Streamlit UI components, round 1 (plan §9, D23): default widgets only, no custom CSS.

Layout only; the logic lives in ``vericite.app_service`` (unit-tested without Streamlit).
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import streamlit as st

from vericite.app_service import (
    COVERAGE_LABELS,
    PRIVACY_NOTE,
    AppService,
    Draft,
    citation_view,
    draft_from_files,
    draft_from_zip,
    dry_run_view,
    format_date,
    guess_main_tex,
    history_label,
    model_label,
    progress_text,
    split_rows,
    summary_view,
    zip_members,
)
from vericite.verify.budget import BudgetExceeded, SpendNotApproved

MODEL_OPTIONS = {"haiku": "Haiku (default)", "sonnet": "Sonnet"}
UPLOAD_MODES = ("A .tex and a .bib file", "A zipped Overleaf project")

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-!|$~])")


def md(text: str | None) -> str:
    """Escape Markdown (and ``$`` math) so draft and paper text shows as written."""
    return _MD_SPECIAL.sub(r"\\\1", text or "")


# --------------------------------------------------------------------------------------------
# Navigation state
# --------------------------------------------------------------------------------------------


def _discard_pending() -> None:
    pending = st.session_state.pop("pending", None)
    if pending is not None:
        pending["draft"].cleanup()


def go_new() -> None:
    _discard_pending()
    st.session_state["view"] = "new"
    st.session_state["check_id"] = None


def go_check(check_id: int) -> None:
    st.session_state["view"] = "check"
    st.session_state["check_id"] = check_id


# --------------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------------


def sidebar(svc: AppService) -> None:
    st.title("VeriCite")
    st.button("New check", key="new-check", on_click=go_new, width="stretch")
    st.subheader("History")
    checks = svc.store.list_checks()
    if not checks:
        st.caption("No checks yet.")
    for c in checks:
        st.button(
            history_label(c),
            key=f"open-{c['id']}",
            on_click=go_check,
            args=(c["id"],),
            width="stretch",
            type="primary" if st.session_state.get("check_id") == c["id"] else "secondary",
        )
    if checks:
        with st.expander("Delete all history"):
            sure = st.checkbox("Yes, delete every stored check", key="confirm-delete-all")
            if st.button("Delete all", key="delete-all", disabled=not sure):
                svc.store.delete_all()
                go_new()
                st.rerun()
    st.caption(PRIVACY_NOTE)


# --------------------------------------------------------------------------------------------
# New check
# --------------------------------------------------------------------------------------------


def _inputs() -> dict[str, Any] | None:
    """Upload widgets -> the files to check (or None while incomplete)."""
    mode = st.radio("Upload", UPLOAD_MODES, horizontal=True, key="upload-mode")
    if mode == UPLOAD_MODES[0]:
        tex = st.file_uploader("LaTeX draft (.tex)", type=["tex"], key="tex")
        bib = st.file_uploader("Bibliography (.bib)", type=["bib"], key="bib")
        if tex is None or bib is None:
            return None
        tb, bb = tex.getvalue(), bib.getvalue()
        return {
            "kind": "files",
            "name": tex.name,
            "make": lambda: draft_from_files(tex.name, tb, bib.name, bb),
            "signature": hashlib.sha256(tb + b"\0" + bb).hexdigest(),
        }
    z = st.file_uploader("Overleaf project (.zip)", type=["zip"], key="zip")
    if z is None:
        return None
    data = z.getvalue()
    try:
        tex_names, bib_names = zip_members(data)
    except Exception:  # noqa: BLE001 - any unreadable upload
        st.error("This file is not a readable .zip archive.")
        return None
    if not tex_names or not bib_names:
        st.error("The zip needs at least one .tex and one .bib file.")
        return None
    main = guess_main_tex(data, tex_names)
    main_tex = st.selectbox("Main .tex file", tex_names, index=tex_names.index(main), key="main")
    bib_name = st.selectbox("Bibliography (.bib)", bib_names, key="zip-bib")
    return {
        "kind": "zip",
        "name": main_tex.rsplit("/", 1)[-1],
        "make": lambda: draft_from_zip(data, main_tex, bib_name),
        "signature": hashlib.sha256(data + main_tex.encode() + bib_name.encode()).hexdigest(),
    }


def _status_progress(status, bar):
    def show(e) -> None:
        status.update(label=progress_text(e))
        bar.progress(min(1.0, e.done / e.total) if e.total else 0.0, text=progress_text(e))

    return show


def new_check(svc: AppService) -> None:
    st.header("New check")
    st.caption(PRIVACY_NOTE)
    inputs = _inputs()
    default_title = inputs["name"].rsplit(".", 1)[0] if inputs else ""
    title = st.text_input("Title", placeholder=default_title or "e.g. Thesis v3", key="title")
    model_key = st.selectbox(
        "Model",
        list(MODEL_OPTIONS),
        format_func=MODEL_OPTIONS.get,
        key="model",
    )
    signature = f"{inputs['signature']}:{model_key}" if inputs else None

    if st.button("Dry run (free)", key="dry-run", disabled=inputs is None):
        _discard_pending()
        draft = inputs["make"]()
        with st.status("Dry run: free steps only, no paid call", expanded=True) as status:
            bar = st.progress(0.0)
            try:
                run = svc.dry_run(draft, model_key, progress=_status_progress(status, bar))
            except Exception as e:  # noqa: BLE001 - show any parsing / network failure
                draft.cleanup()
                status.update(label="Dry run failed", state="error")
                st.exception(e)
                return
            status.update(label="Dry run done", state="complete", expanded=False)
        st.session_state["pending"] = {
            "draft": draft,
            "run": run,
            "signature": signature,
            "model_key": model_key,
        }

    pending = st.session_state.get("pending")
    if pending is None:
        return
    if pending["signature"] != signature:
        st.info("The files or the model changed since the dry run. Run the dry run again.")
        return
    _dry_run_result(svc, pending, title.strip() or default_title)


def _dry_run_result(svc: AppService, pending: dict[str, Any], title: str) -> None:
    run = pending["run"]
    view = dry_run_view(run)
    st.subheader("Dry run")
    st.write(f"run_id: `{view['run_id']}` · model {model_label(view['model'])}")
    c = st.columns(4)
    c[0].metric("Citations", view["citations"])
    c[1].metric("Cited works", view["cited_works"])
    c[2].metric("Expected cost", f"${view['expected']:.4f}")
    c[3].metric("Worst case", f"${view['worst']:.4f}")
    r, cov = view["routes"], view["coverage"]
    st.write(
        f"Resolution routes (cited works): DOI {r['doi']} · title search {r['search']} · "
        f"needs the agent {r['needs_agent']} · unresolved {r['unresolved']} · "
        f"missing from the .bib {r['missing_bib']}"
    )
    st.write(
        "Coverage (citations): "
        + " · ".join(f"{COVERAGE_LABELS[k]} {cov.get(k, 0)}" for k in COVERAGE_LABELS)
    )
    st.write(f"Re-search loop: {'on' if view['research_enabled'] else 'off'}")
    st.dataframe(view["works"], hide_index=True)
    st.dataframe(view["stages"], hide_index=True)

    approval = svc.approval(run)
    if not approval.ok:
        st.warning(
            approval.message + " Approve it in your own terminal (the app never approves "
            "spending), then press Check again:"
        )
        st.code(approval.command, language="bash")
        st.button("Check again", key="check-again")
        return
    st.success(approval.message)
    if st.button("Check citations", key="execute", type="primary"):
        _execute(svc, pending, title)


def _execute(svc: AppService, pending: dict[str, Any], title: str) -> None:
    draft: Draft = pending["draft"]
    with st.status("Checking citations", expanded=True) as status:
        bar = st.progress(0.0)
        try:
            _, check_id = svc.execute(
                draft,
                pending["model_key"],
                title=title or None,
                progress=_status_progress(status, bar),
            )
        except (SpendNotApproved, BudgetExceeded) as e:
            status.update(label="Stopped by the spend guard", state="error")
            st.error(str(e))
            return
        except Exception as e:  # noqa: BLE001 - show the failure, keep the dry run
            status.update(label="Check failed", state="error")
            st.exception(e)
            return
        status.update(label="Done", state="complete")
    _discard_pending()
    go_check(check_id)
    st.rerun()


# --------------------------------------------------------------------------------------------
# Result view
# --------------------------------------------------------------------------------------------


def result(svc: AppService, check_id: int) -> None:
    check = svc.store.get_check(check_id)
    if check is None:
        st.warning("This check no longer exists.")
        return
    rows = svc.store.get_verdicts(check_id)
    s = summary_view(check)
    st.header(check["title"])
    st.caption(
        f"{check.get('filename') or ''} · {format_date(check['created_at'])} · "
        f"{model_label(check.get('model'))} · {s['n_citations']} citations · "
        f"run_id {check.get('run_id') or '–'}"
    )
    c = st.columns(6)
    c[0].metric("Flagged (not accurate)", s["flagged"])
    tau = f"{s['tau']:.2f}" if s["tau"] is not None else "–"
    c[1].metric(
        "Needs review",
        s["needs_review"],
        help=f"Vote share below τ = {tau}, or no evidence found",
    )
    c[2].metric("Accurate", s["accurate"])
    c[3].metric("Irrelevant", s["irrelevant"])
    cov = s["coverage"]
    c[4].metric(
        "Coverage",
        f"{cov['full_text']} / {cov['abstract_only']} / {cov['unverifiable']}",
        help="Full text / abstract only / unverifiable",
    )
    c[5].metric("Cost", f"${s['cost_usd']:.4f}")
    st.caption(f"Coverage: {s['coverage_text']}.")

    flagged, rest = split_rows(rows)
    st.subheader(f"Flagged citations ({len(flagged)})")
    if not flagged:
        st.write("No citation was flagged.")
    for row in flagged:
        citation(row)
    if st.toggle(f"Show all citations ({len(rest)} more)", key=f"show-all-{check_id}"):
        for row in rest:
            citation(row)

    with st.expander("Delete this check"):
        if st.button("Delete", key=f"delete-{check_id}"):
            svc.store.delete_check(check_id)
            go_new()
            st.rerun()


def citation(row: dict[str, Any]) -> None:
    v = citation_view(row)
    short = v["statement"] if len(v["statement"]) <= 110 else v["statement"][:107] + "..."
    label = (
        f"{v['status_label']} · {v['votes']} · {v['coverage_label']} · [{v['cite_key']}] {short}"
    )
    with st.expander(md(label)):
        parts = [f"**{v['status_label']}**"]
        if v["status"] == "NEEDS_REVIEW" and v["label"]:
            parts.append(f"majority verdict {v['label_text']}")
        if v["votes"] != "–":
            parts.append(f"vote share {v['votes']} ({v['vote_share']:.2f})")
        if v["verbal_confidence"] is not None:
            parts.append(f"mean verbal confidence {v['verbal_confidence']:.0f}")
        parts.append(f"coverage {v['coverage_label']}")
        if v["error_type"]:
            parts.append(f"error type {md(v['error_type'])}")
        st.markdown(" · ".join(parts))
        st.markdown(f"> {md(v['statement'])} **\\[{md(v['cite_key'])}\\]**")
        if v["rationale"]:
            st.markdown(f"Rationale: {md(v['rationale'])}")

        evidence, reference, trace = st.tabs(["Evidence", "Reference", "Search trace"])
        with evidence:
            if v["source_url"]:
                st.markdown(f"[Source copy]({v['source_url']}) ({md(v['source_origin'])})")
            elif v["source_origin"]:
                st.caption(f"Source: {v['source_origin']}")
            if not v["evidence"]:
                st.write("No evidence passages.")
            for p in v["evidence"]:
                mark = "**Used** · " if p["used"] else ""
                st.markdown(f"{mark}`{md(p['pid'])}` · {md(p['section'])}")
                st.text(p["text"])
        with reference:
            left, right = st.columns(2)
            b, r = v["bib"], v["resolved"]
            left.markdown("**Bib entry**")
            left.write(f"Title: {b['title'] or '–'}")
            left.write(f"Authors: {b['authors'] or '–'}")
            left.write(f"Year: {b['year'] or '–'}")
            left.write(f"DOI: {b['doi'] or '–'}")
            right.markdown("**Resolved paper**")
            right.write(f"Title: {r['title'] or '–'}")
            right.write(f"Year: {r['year'] or '–'}")
            right.write(f"DOI: {r['doi'] or '–'}")
            right.write(f"Matched by: {v['route_label']}")
            if r["reason"]:
                right.caption(r["reason"])
        with trace:
            if not v["trace"]:
                st.write("No search was run.")
            for t in v["trace"]:
                st.markdown(f"Round {t['round']}: {md(t['query'])}")
                st.caption(f"{len(t['pids'])} passages: {', '.join(t['pids'])}")
            stop = v["research"].get("stop_reason")
            if stop:
                st.caption(
                    f"Evidence checks: {v['research'].get('n_checks', 0)} · extra rounds "
                    f"{v['research'].get('extra_rounds', 0)} · stopped: {stop}"
                )
