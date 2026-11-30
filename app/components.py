"""Streamlit UI components, round 2 (plan §9.1, D23): a T3 Code-like layout.

Layout only; the logic lives in ``vericite.app_service`` (unit-tested without Streamlit) and
the CSS and HTML builders in ``style``.
"""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st
import style as ui

from vericite.app_service import (
    PRIVACY_NOTE,
    AppService,
    Draft,
    citation_view,
    draft_from_files,
    draft_from_zip,
    dry_run_view,
    error_type_label,
    filter_checks,
    format_day,
    guess_main_tex,
    history_label,
    model_label,
    progress_text,
    split_rows,
    statement_parts,
    summary_view,
    time_ago,
    zip_members,
)
from vericite.verify.budget import BudgetExceeded, SpendNotApproved

MODEL_OPTIONS = {"haiku": "Haiku (default)", "sonnet": "Sonnet"}
UPLOAD_MODES = (".tex + .bib", "Overleaf .zip")
STATUS_COLOR = {
    "NOT_ACCURATE": "red",
    "NEEDS_REVIEW": "amber",
    "IRRELEVANT": "violet",
    "ACCURATE": "green",
}
COVERAGE_SEGMENTS = (
    ("full_text", "Full text", "green"),
    ("abstract_only", "Abstract only", "blue"),
    ("pending", "Pending lookup", "violet"),
    ("unverifiable", "Nothing found", "gray"),
)


def html(markup: str) -> None:
    st.html(markup)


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


def toggle_search() -> None:
    st.session_state["search_open"] = not st.session_state.get("search_open", False)
    st.session_state["search"] = ""


def set_settled(svc: AppService, check_id: int, settled: bool) -> None:
    svc.store.set_settled(check_id, settled)


# --------------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------------


def sidebar(svc: AppService) -> None:
    with st.container(horizontal=True, vertical_alignment="center", key="sb-top"):
        html('<div class="vc-brand">VeriCite</div>')
        st.space("stretch")
        st.button(
            ":material/search:",
            key="search-toggle",
            type="tertiary",
            help="Search",
            on_click=toggle_search,
        )
        st.button(
            ":material/edit_square:",
            key="new-check",
            type="tertiary",
            help="New check",
            on_click=go_new,
        )
    if st.session_state.get("search_open"):
        st.text_input(
            "Search", key="search", placeholder="Search checks", label_visibility="collapsed"
        )

    checks = filter_checks(svc.store.list_checks(), st.session_state.get("search", ""))
    active = [c for c in checks if not c["settled"]]
    settled = [c for c in checks if c["settled"]]
    current = st.session_state.get("check_id")
    if current is not None:
        html(
            f"<style>.st-key-open-{current} button {{ background: var(--vc-active) !important; }}"
            "</style>"
        )

    if not checks:
        html(
            '<div class="vc-empty">No checks yet.</div>'
            if not st.session_state.get("search")
            else '<div class="vc-empty">No matches.</div>'
        )
    for c in active:
        _row(svc, c)

    with st.container(key="sb-bottom"):
        if settled:
            with st.expander(
                f"Settled :gray[{len(settled)}]", expanded=bool(st.session_state.get("search"))
            ):
                for c in settled:
                    _row(svc, c)
        if checks:
            with st.expander("Delete all history"):
                sure = st.checkbox("Yes, delete every stored check", key="confirm-delete-all")
                if st.button("Delete all", key="delete-all", disabled=not sure):
                    svc.store.delete_all()
                    go_new()
                    st.rerun()
        with st.expander("Privacy"):
            html(f'<div class="vc-privacy">{ui.esc(PRIVACY_NOTE)}</div>')


def _row(svc: AppService, c: dict[str, Any]) -> None:
    with st.container(key=f"row-{c['id']}"):
        st.button(
            history_label(c),
            key=f"open-{c['id']}",
            on_click=go_check,
            args=(c["id"],),
            width="stretch",
        )
        html(f'<div class="vc-ago">{ui.esc(time_ago(c["created_at"]))}</div>')
        settled = c["settled"]
        st.button(
            ":material/undo: Unsettle" if settled else ":material/check: Settle",
            key=f"settle-{c['id']}",
            type="tertiary",
            on_click=set_settled,
            args=(svc, c["id"], not settled),
        )


# --------------------------------------------------------------------------------------------
# New check
# --------------------------------------------------------------------------------------------


def _inputs() -> dict[str, Any] | None:
    """Upload widgets -> the files to check (or None while incomplete)."""
    mode = st.segmented_control(
        "Upload",
        UPLOAD_MODES,
        default=UPLOAD_MODES[0],
        key="upload-mode",
        label_visibility="collapsed",
    )
    if mode != UPLOAD_MODES[1]:
        left, right = st.columns(2)
        tex = left.file_uploader("LaTeX draft (.tex)", type=["tex"], key="tex")
        bib = right.file_uploader("Bibliography (.bib)", type=["bib"], key="bib")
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
    left, right = st.columns(2)
    main_tex = left.selectbox("Main .tex file", tex_names, index=tex_names.index(main), key="main")
    bib_name = right.selectbox("Bibliography (.bib)", bib_names, key="zip-bib")
    return {
        "kind": "zip",
        "name": main_tex.rsplit("/", 1)[-1],
        "make": lambda: draft_from_zip(data, main_tex, bib_name),
        "signature": hashlib.sha256(data + main_tex.encode() + bib_name.encode()).hexdigest(),
    }


def _progress(slot):
    bar = slot.progress(0.0, text="Starting")

    def show(e) -> None:
        bar.progress(min(1.0, e.done / e.total) if e.total else 0.0, text=progress_text(e))

    return show


def new_check(svc: AppService) -> None:
    st.title("New check")
    with st.container(border=True, key="new-form"):
        inputs = _inputs()
        default_title = inputs["name"].rsplit(".", 1)[0] if inputs else ""
        title = st.text_input("Title", placeholder=default_title or "e.g. Thesis v3", key="title")
        left, right = st.columns([2, 1], vertical_alignment="bottom")
        model_key = left.selectbox(
            "Model", list(MODEL_OPTIONS), format_func=MODEL_OPTIONS.get, key="model"
        )
        research = right.toggle(
            "Re-search loop",
            value=svc.research_default,
            key="research",
            help="Let the evidence-check agent search the paper again when "
            "the first passages are not enough (plan E5).",
        )
        quote = st.button("Quote (Free)", key="dry-run", disabled=inputs is None, type="primary")
    signature = f"{inputs['signature']}:{model_key}:{research}" if inputs else None

    slot = st.empty()
    if quote:
        _discard_pending()
        draft = inputs["make"]()
        try:
            run = svc.dry_run(draft, model_key, progress=_progress(slot), research=research)
        except Exception as e:  # noqa: BLE001 - show any parsing / network failure
            draft.cleanup()
            slot.error("The quote failed.")
            st.exception(e)
            return
        slot.caption("Quote ready.")
        st.session_state["pending"] = {
            "draft": draft,
            "run": run,
            "signature": signature,
            "model_key": model_key,
            "research": research,
        }

    pending = st.session_state.get("pending")
    if pending is None:
        return
    if pending["signature"] != signature:
        st.info("The files or settings changed since the quote. Get a new quote.")
        return
    _quote(svc, pending, title.strip() or default_title)


def _quote(svc: AppService, pending: dict[str, Any], title: str) -> None:
    run = pending["run"]
    view = dry_run_view(run)
    html('<div class="vc-h">Quote</div>')
    html(
        ui.tiles(
            ui.tile("Citations", view["citations"]),
            ui.tile("Cited works", view["cited_works"]),
            ui.tile("Model", model_label(view["model"]), small=True),
            ui.tile("Re-search loop", ui.switch(view["research_enabled"]), small=True),
        )
    )

    cov = view["coverage"]
    html(
        '<div class="vc-two"><div class="vc-panel"><div class="vc-label">What the tool can read'
        "</div>"
        + ui.stacked_bar([(label, cov.get(k, 0), color) for k, label, color in COVERAGE_SEGMENTS])
        + '<div class="vc-note" style="margin-top:0.7rem">Citations checked against the full '
        "paper, only its abstract, or nothing. Pending works are looked up by the resolution "
        "agent during the check.</div></div>"
        + _cost_panel(svc, view["expected"], view["worst"])
        + "</div>"
    )
    html('<div class="vc-h" style="margin-top:1.2rem">Steps</div>' + _steps(run, view))

    approval = svc.approval(run)
    if not approval.ok:
        html(
            f'<div class="vc-approve"><b>Approve this run in your terminal.</b> '
            f"{ui.esc(approval.message)} The app never approves spending.</div>"
        )
        st.code(approval.command, language="bash")
        st.button("Check again", key="check-again")
    else:
        html(f'<div class="vc-approve ok">{ui.esc(approval.message)}</div>')
        if st.button("Check citations", key="execute", type="primary"):
            _execute(svc, pending, title)

    with st.container(key="quote-details"), st.expander("Show details"):
        st.caption(f"run_id `{view['run_id']}`")
        r = view["routes"]
        html(
            '<div class="vc-label">How the cited works were matched</div>'
            + ui.stacked_bar(
                [
                    ("DOI", r.get("doi", 0), "green"),
                    ("Title search", r.get("search", 0), "blue"),
                    ("Agent", r.get("needs_agent", 0), "violet"),
                    ("Unresolved", r.get("unresolved", 0), "amber"),
                    ("Missing from .bib", r.get("missing_bib", 0), "red"),
                ]
            )
        )
        st.dataframe(view["works"], hide_index=True)


def _cost_panel(svc: AppService, expected: float, worst: float) -> str:
    pos = 100 * expected / worst if worst > 0 else 0
    out = (
        '<div class="vc-panel"><div class="vc-label">Cost</div>'
        f'<div class="vc-range"><div class="fill" style="width:{pos:.1f}%"></div>'
        f'<div class="tick" style="left:{pos:.1f}%"></div>'
        f'<div class="mark" style="left:{min(max(pos, 12), 88):.1f}%">expected '
        f"<b>{ui.money(expected)}</b></div></div>"
        f'<div class="vc-range-ends"><span>$0</span><span>max {ui.money(worst)}</span></div>'
    )
    try:
        status = svc.guard.status()
        spent, cap = float(status["spent_this_month"]), float(status["monthly_cap"])
    except Exception:  # noqa: BLE001 - the budget line is optional
        spent, cap = None, None
    if cap:
        a, b = 100 * min(spent, cap) / cap, 100 * min(worst, max(cap - spent, 0)) / cap
        out += (
            '<div class="vc-month"><div class="vc-label">This month</div>'
            f'<div class="vc-bar"><span style="width:{a:.2f}%;background:#9a9a9a"></span>'
            f'<span style="width:{b:.2f}%;background:{ui.COLORS["blue"]}"></span></div>'
            f'<div class="vc-legend"><span>{ui.dot("gray")}spent <b>{ui.money(spent)}</b></span>'
            f"<span>{ui.dot('blue')}this run, at most <b>{ui.money(worst)}</b></span>"
            f"<span>cap <b>{ui.money(cap)}</b></span></div></div>"
        )
    return out + "</div>"


def _steps(run, view: dict[str, Any]) -> str:
    stages = (run.estimate or {}).get("stages") or {}
    worst_total = sum(s["worst"] for s in stages.values()) or 1.0
    cards = [
        '<div class="vc-step free"><div class="vc-step-n">Done, free</div>'
        '<div class="vc-step-name">Read and match</div>'
        f'<div class="vc-step-calls">{view["citations"]} citations parsed, '
        f"{view['cited_works']} works matched, papers fetched, passages retrieved</div></div>"
    ]
    for i, (name, s) in enumerate(stages.items(), 1):
        off = s["calls_worst"] == 0
        calls = (
            "not needed"
            if off
            else f"{s['calls_expected']} call{'' if s['calls_expected'] == 1 else 's'}"
            + (f", up to {s['calls_worst']}" if s["calls_worst"] != s["calls_expected"] else "")
        )
        cards.append(
            f'<div class="vc-step{" off" if off else ""}"><div class="vc-step-n">Paid step {i}'
            f'</div><div class="vc-step-name">{ui.esc(name[:1].upper() + name[1:])}</div>'
            f'<div class="vc-step-calls">{calls}</div>'
            f'<div class="vc-step-cost">{ui.money(s["expected"])}</div>'
            f"{ui.meter(s['worst'] / worst_total, 'blue')}</div>"
        )
    return '<div class="vc-steps">' + '<div class="vc-arrow">›</div>'.join(cards) + "</div>"


def _execute(svc: AppService, pending: dict[str, Any], title: str) -> None:
    draft: Draft = pending["draft"]
    slot = st.empty()
    try:
        _, check_id = svc.execute(
            draft,
            pending["model_key"],
            title=title or None,
            progress=_progress(slot),
            research=pending.get("research"),
        )
    except (SpendNotApproved, BudgetExceeded) as e:
        slot.error(f"Stopped by the spend guard: {e}")
        return
    except Exception as e:  # noqa: BLE001 - show the failure, keep the quote
        slot.error("The check failed.")
        st.exception(e)
        return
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

    head, actions = st.columns([5, 2], vertical_alignment="center")
    head.title(check["title"])
    with actions, st.container(horizontal=True, horizontal_alignment="right"):
        settled = check["settled"]
        st.button(
            ":material/undo: Unsettle" if settled else ":material/check: Settle",
            key=f"settle-main-{check_id}",
            on_click=set_settled,
            args=(svc, check_id, not settled),
        )
        with st.popover(":material/more_horiz:", help="More"):
            if st.button(
                ":material/delete: Delete this check", key=f"delete-{check_id}", type="tertiary"
            ):
                svc.store.delete_check(check_id)
                go_new()
                st.rerun()
    html(f'<div class="vc-date">{ui.esc(format_day(check["created_at"]))}</div>')

    tau = f"{s['tau']:.2f}" if s["tau"] is not None else "–"
    html(
        ui.tiles(
            ui.tile("Flagged", s["flagged"], "red", "not accurate"),
            ui.tile("Needs review", s["needs_review"], "amber", f"vote share below {tau}"),
            ui.tile("Irrelevant", s["irrelevant"], "violet", "source off-topic"),
            ui.tile("Accurate", s["accurate"], "green", f"of {s['n_citations']} citations"),
            ui.tile("Cost", ui.money(s["cost_usd"]), sub=model_label(check.get("model"))),
        )
    )

    flagged, rest = split_rows(rows)
    html(f'<div class="vc-h">Flagged citations <span class="vc-count">{len(flagged)}</span></div>')
    if not flagged:
        html('<div class="vc-note">No citation was flagged.</div>')
    for row in flagged:
        citation(row)
    if rest:
        with st.container(key="show-all"), st.expander(f"Show all :gray[{len(rest)}]"):
            for row in rest:
                citation(row)


def _statement_html(v: dict[str, Any]) -> str:
    out = []
    for kind, text in statement_parts(v["statement"]):
        if kind == "text":
            out.append(ui.esc(text))
        elif kind in ("cit", "multi_cit"):
            out.append(f'<span class="vc-cite">{ui.esc(v["cite_key"])}</span>')
        else:
            out.append('<span class="vc-other">[…]</span>')
    return "".join(out)


def citation(row: dict[str, Any]) -> None:
    v = citation_view(row)
    color = STATUS_COLOR.get(v["status"], "gray")
    head = [ui.pill(v["status_label"], color)]
    if v["status"] == "NEEDS_REVIEW" and v["label"]:
        head.append(ui.pill(f"Majority: {v['label_text']}"))
    err = error_type_label(v["error_type"])
    if err:
        head.append(ui.pill(err))
    head.append(f'<span class="vc-key">{ui.esc(v["cite_key"])}</span>')

    scores = []
    if v["votes"] != "–":
        agree, total = (int(x) for x in v["votes"].split("/"))
        scores.append(_score("Agreement", ui.esc(v["votes"]), ui.dots(agree, total, color)))
    if v["verbal_confidence"] is not None:
        conf = v["verbal_confidence"]
        scores.append(_score("Confidence", f"{conf:.0f}/100", ui.meter(conf / 100, color)))
    scores.append(_score("Source", ui.esc(v["coverage_label"])))
    scores.append(_score("Matched by", ui.esc(v["route_label"][:1].upper() + v["route_label"][1:])))

    key = f"card-{v['status']}-{hashlib.md5(row.get('iid', '').encode()).hexdigest()[:8]}"
    with st.container(border=True, key=key):
        html(
            f'<div class="vc-card-head">{"".join(head)}</div>'
            f'<div class="vc-label">Your text</div><div class="vc-claim">{_statement_html(v)}</div>'
            + (
                f'<div class="vc-label">Finding</div><div class="vc-why">{ui.esc(v["rationale"])}'
                "</div>"
                if v["rationale"]
                else ""
            )
            + f'<div class="vc-scores">{"".join(scores)}</div>'
        )
        with st.expander("Evidence, reference and search trace"):
            _details(v)


def _score(label: str, value: str, visual: str = "") -> str:
    return (
        f'<div><div class="vc-label">{label}</div><div class="vc-score-val">{value}</div>'
        f"{visual}</div>"
    )


def _details(v: dict[str, Any]) -> None:
    evidence, reference, trace = st.tabs(["Evidence", "Reference", "Search trace"])
    with evidence:
        if v["source_url"]:
            st.markdown(f"[Open the source copy]({v['source_url']}) ({v['source_origin']})")
        if not v["evidence"]:
            st.write("No evidence passages.")
        for p in v["evidence"]:
            used = ui.pill("Used", "blue") if p["used"] else ""
            html(
                f'<div class="vc-card-head" style="margin:0.6rem 0 0.2rem 0">{used}'
                f'<span class="vc-key" style="margin-left:0">{ui.esc(p["pid"])} · '
                f"{ui.esc(p['section'])}</span></div>"
                f'<div class="vc-why" style="margin-bottom:0.3rem">{ui.esc(p["text"])}</div>'
            )
    with reference:
        b, r = v["bib"], v["resolved"]
        left, right = st.columns(2)
        with left:
            html(
                '<div class="vc-label">Your .bib entry</div>'
                + _kv(
                    [
                        ("Title", b["title"]),
                        ("Authors", b["authors"]),
                        ("Year", b["year"]),
                        ("DOI", b["doi"]),
                    ]
                )
            )
        with right:
            html(
                '<div class="vc-label">Matched paper</div>'
                + _kv(
                    [
                        ("Title", r["title"]),
                        ("Year", r["year"]),
                        ("DOI", r["doi"]),
                        ("Matched by", v["route_label"]),
                    ]
                )
                + (f'<div class="vc-note">{ui.esc(r["reason"])}</div>' if r["reason"] else "")
            )
    with trace:
        if not v["trace"]:
            st.write("No search was run.")
        for t in v["trace"]:
            html(
                f'<div style="margin:0.4rem 0"><b>Round {t["round"]}</b> '
                f'<span class="vc-note">{len(t["pids"])} passages</span><br>'
                f"{ui.esc(t['query'])}</div>"
            )
        res = v["research"]
        if res.get("stop_reason"):
            html(
                ui.tiles(
                    ui.tile("Evidence checks", res.get("n_checks", 0), small=True),
                    ui.tile("Extra rounds", res.get("extra_rounds", 0), small=True),
                    ui.tile("Stopped because", ui.esc(res["stop_reason"]), small=True),
                )
            )


def _kv(items: list[tuple[str, Any]]) -> str:
    rows = "".join(
        f'<div style="display:flex;gap:0.8rem;margin:0.25rem 0;font-size:0.88rem">'
        f'<span class="vc-note" style="width:5.5rem;flex:none">{k}</span>'
        f"<span>{ui.esc(val) if val else '–'}</span></div>"
        for k, val in items
    )
    return f"<div>{rows}</div>"
