"""Streamlit UI components, round 2 (plan §9.1, D23): a T3 Code-like layout.

Layout only; the logic lives in ``vericite.app_service`` (unit-tested without Streamlit) and
the CSS and HTML builders in ``style``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import streamlit as st
import style as ui

from vericite.app_service import (
    PRIVACY_NOTE,
    AppService,
    DraftBook,
    DraftEntry,
    Upload,
    UserPdf,
    citation_view,
    dry_run_view,
    error_type_label,
    filter_checks,
    format_day,
    guess_main_tex,
    history_label,
    missing_sources,
    model_label,
    new_draft,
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
    ("user_pdf", "Your PDFs", "teal"),
    ("abstract_only", "Abstract only", "blue"),
    ("pending", "Pending lookup", "violet"),
    ("unverifiable", "Nothing found", "gray"),
)


def html(markup: str) -> None:
    st.html(markup)


# --------------------------------------------------------------------------------------------
# Navigation state
# --------------------------------------------------------------------------------------------


def go_new() -> None:
    """A fresh new-verification form (earlier drafts stay in the sidebar)."""
    st.session_state["view"] = "new"
    st.session_state["check_id"] = None
    st.session_state["draft_id"] = DraftBook.new_id()


def go_draft(draft_id: str) -> None:
    st.session_state["view"] = "new"
    st.session_state["check_id"] = None
    st.session_state["draft_id"] = draft_id


def go_check(check_id: int) -> None:
    st.session_state["view"] = "check"
    st.session_state["check_id"] = check_id


def discard_draft(book: DraftBook, draft_id: str) -> None:
    book.discard(draft_id)
    if st.session_state.get("view") == "new" and st.session_state.get("draft_id") == draft_id:
        go_new()


def toggle_search() -> None:
    st.session_state["search_open"] = not st.session_state.get("search_open", False)
    st.session_state["search"] = ""


def set_settled(svc: AppService, check_id: int, settled: bool) -> None:
    svc.store.set_settled(check_id, settled)


# --------------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------------


def sidebar(svc: AppService, book: DraftBook) -> None:
    with st.container(horizontal=True, vertical_alignment="center", key="sb-top"):
        html(ui.LOGO)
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
            help="New verification",
            on_click=go_new,
        )
    query = st.session_state.get("search", "")
    if st.session_state.get("search_open"):
        query = st.text_input(
            "Search", key="search", placeholder="Search", label_visibility="collapsed"
        )

    drafts = [
        d for d in book.list() if d.started and filter_checks([{"title": d.display_title}], query)
    ]
    checks = filter_checks(svc.store.list_checks(), query)
    active = [c for c in checks if not c["settled"]]
    settled = [c for c in checks if c["settled"]]
    if st.session_state.get("view") == "check":
        current = f"open-{st.session_state.get('check_id')}"
    else:
        current = f"opendraft-{st.session_state.get('draft_id')}"
    html(f"<style>.st-key-{current} button {{ background: var(--vc-active) !important; }}</style>")

    for d in drafts:
        _draft_row(book, d)
    if drafts and active:
        html('<div class="vc-divider"></div>')
    if not checks and not drafts:
        html(
            '<div class="vc-empty">No matches.</div>'
            if query
            else '<div class="vc-empty">No verifications yet.</div>'
        )
    for c in active:
        _row(svc, c)

    with st.container(key="sb-bottom"):
        if settled:
            with st.expander(f"Settled :gray[{len(settled)}]", expanded=bool(query)):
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


def _draft_row(book: DraftBook, d: DraftEntry) -> None:
    with st.container(key=f"row-draft-{d.id}"):
        st.button(
            f"{d.display_title}\n\n{d.status_text}",
            key=f"opendraft-{d.id}",
            icon=":material/edit_square:",
            on_click=go_draft,
            args=(d.id,),
            width="stretch",
        )
        html(f'<div class="vc-ago">{ui.esc(time_ago(d.created_at))}</div>')
        st.button(
            ":material/close: Discard",
            key=f"discard-{d.id}",
            type="tertiary",
            on_click=discard_draft,
            args=(book, d.id),
        )


# --------------------------------------------------------------------------------------------
# New verification
# --------------------------------------------------------------------------------------------


def _size(n: int) -> str:
    return f"{n / 1024:.1f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


def _slot(column, did: str, slot: str, label: str, ext: str, stored) -> tuple[str, bytes] | None:
    """One file input: the uploader, or the draft's stored file as a chip (with "Change") when
    the uploader has not been used since the draft was reopened."""
    key = f"{slot}-{did}"
    replace = f"replace-{slot}-{did}"
    if stored.get(slot) and key not in st.session_state and not st.session_state.get(replace):
        name, data = stored[slot]
        with column:
            html(
                f'<div class="vc-label" style="text-transform:none;letter-spacing:0;'
                f'font-size:0.875rem;color:inherit">{label}</div>'
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                html(
                    f'<div class="vc-files"><span class="vc-file">{ui.esc(name)} '
                    f"<i>{_size(len(data))}</i></span></div>"
                )
                st.button(
                    "Change",
                    key=f"change-{slot}-{did}",
                    type="tertiary",
                    on_click=lambda: st.session_state.update({replace: True}),
                )
        return stored[slot]
    f = column.file_uploader(label, type=[ext], key=key)
    return (f.name, f.getvalue()) if f is not None else None


def _inputs(did: str, entry: DraftEntry | None) -> tuple[Upload | None, dict]:
    """Upload widgets -> (the files to check, or None while incomplete; every file given so
    far by slot). A reopened draft shows its stored files as chips."""
    stored = entry.files if entry is not None else {}
    mode = st.segmented_control(
        "Upload",
        UPLOAD_MODES,
        default=UPLOAD_MODES[1] if "zip" in stored else UPLOAD_MODES[0],
        key=f"upload-mode-{did}",
        label_visibility="collapsed",
    )
    if mode != UPLOAD_MODES[1]:
        left, right = st.columns(2)
        tex = _slot(left, did, "tex", "LaTeX draft (.tex)", "tex", stored)
        bib = _slot(right, did, "bib", "Bibliography (.bib)", "bib", stored)
        files = {k: v for k, v in (("tex", tex), ("bib", bib)) if v is not None}
        if tex is None or bib is None:
            return None, files
        return Upload("files", tex[0], bib[0], (tex[1], bib[1])), files
    z = _slot(st, did, "zip", "Overleaf project (.zip)", "zip", stored)
    if z is None:
        return None, {}
    prev = entry.upload if entry is not None and entry.upload is not None else None
    up = _zip_choice(
        did,
        z[1],
        prev.tex_name if prev and prev.kind == "zip" else None,
        prev.bib_name if prev and prev.kind == "zip" else None,
    )
    return up, {"zip": z}


def _zip_choice(did: str, data: bytes, main: str | None = None, bib: str | None = None):
    try:
        tex_names, bib_names = zip_members(data)
    except Exception:  # noqa: BLE001 - any unreadable upload
        st.error("This file is not a readable .zip archive.")
        return None
    if not tex_names or not bib_names:
        st.error("The zip needs at least one .tex and one .bib file.")
        return None
    main = main if main in tex_names else guess_main_tex(data, tex_names)
    left, right = st.columns(2)
    main_tex = left.selectbox(
        "Main .tex file", tex_names, index=tex_names.index(main), key=f"main-{did}"
    )
    bib_name = right.selectbox(
        "Bibliography (.bib)",
        bib_names,
        index=bib_names.index(bib) if bib in bib_names else 0,
        key=f"zip-bib-{did}",
    )
    return Upload("zip", main_tex, bib_name, (data,))


def _progress(slot):
    bar = slot.progress(0.0, text="Starting")

    def show(e) -> None:
        bar.progress(min(1.0, e.done / e.total) if e.total else 0.0, text=progress_text(e))

    return show


def new_check(svc: AppService, book: DraftBook) -> None:
    did = st.session_state.setdefault("draft_id", DraftBook.new_id())
    entry = book.get(did)
    st.title("New verification")
    quoted = entry is not None and entry.quote_inputs_current
    form = (
        st.expander("Show input", expanded=False)
        if quoted
        else st.container(border=True, key="new-form")
    )
    with form:
        upload, files = _inputs(did, entry)
        default_title = Path(upload.filename).stem if upload else ""
        title = st.text_input(
            "Title",
            value=entry.title if entry else "",
            placeholder=default_title or "e.g. Thesis v3",
            key=f"title-{did}",
        )
        left, right = st.columns([2, 1], vertical_alignment="bottom")
        models = list(MODEL_OPTIONS)
        model_key = left.selectbox(
            "Model",
            models,
            index=models.index(entry.model_key) if entry and entry.model_key in models else 0,
            format_func=MODEL_OPTIONS.get,
            key=f"model-{did}",
        )
        research = right.toggle(
            "Re-search loop",
            value=entry.research if entry and entry.research is not None else svc.research_default,
            key=f"research-{did}",
            help="Let the evidence-check agent search the paper again when the first passages "
            "are not enough.",
        )
        with st.container(horizontal=True):
            quote = st.button(
                "Quote (Free)", key="dry-run", disabled=upload is None, type="primary"
            )
            if entry is not None:
                st.button(
                    ":material/close: Discard",
                    key="discard-current",
                    type="tertiary",
                    on_click=discard_draft,
                    args=(book, did),
                )

    # A draft from the first input on (a title or one file), kept until checked or discarded.
    if entry is not None or title.strip() or files:
        entry = entry or new_draft(did)
        entry.files, entry.upload, entry.title = files, upload, title
        entry.model_key, entry.research = model_key, research
        book.save(entry)

    if quote and entry is not None and upload is not None:
        entry.sources_step = "choose"  # a fresh quote asks about unreachable sources again
        _run_quote(svc, book, entry)

    if entry is None or entry.run is None:
        return
    if not entry.quote_inputs_current:
        st.info("The files or settings changed since the quote. Get a new quote.")
        return
    rows = missing_sources(entry.run, entry.pdfs)
    if rows and entry.pdfs_changed and entry.sources_step in ("choose", "done"):
        entry.sources_step = "all"  # PDFs changed outside the list: show it to update the quote
    if rows and entry.sources_step == "choose":
        _unreachable(svc, book, entry, rows)
        return  # the choice comes before the quote
    if rows and entry.sources_step in ("missing", "all"):
        _source_list(svc, book, entry, rows)
        return
    if rows:
        _unreachable_strip(book, entry, rows)
    _quote(svc, book, entry, title.strip() or default_title)


def _run_quote(svc: AppService, book: DraftBook, entry: DraftEntry) -> None:
    """The free dry run with the draft's files, settings and PDFs; then show the result."""
    slot = st.empty()
    draft = entry.upload.make()
    try:
        run = svc.dry_run(
            draft,
            entry.model_key,
            progress=_progress(slot),
            research=entry.research,
            pdfs=entry.pdf_bytes(),
        )
    except Exception as e:  # noqa: BLE001 - show any parsing / network failure
        slot.error("The quote failed.")
        st.exception(e)
        st.stop()
    finally:
        draft.cleanup()
    entry.run, entry.quote_signature = run, entry.signature()
    book.save(entry)
    st.rerun()  # fold the input away and show the quote


# --------------------------------------------------------------------------------------------
# Missing sources (bring your own PDF, plan §14)
# --------------------------------------------------------------------------------------------

SOURCE_TAG_COLOR = {"none": "gray", "abstract": "blue", "unmatched": "amber", "full text": "green"}


def _hkey(key: str) -> str:
    """A widget-key-safe id for a bib key."""
    return hashlib.md5(key.encode()).hexdigest()[:8]


def _nonce_key(did: str, h: str) -> str:
    return f"src-nonce-{did}-{h}"


def _store_pdf(book: DraftBook, entry: DraftEntry, key: str, wkey: str, bib) -> None:
    f = st.session_state.get(wkey)
    if f is not None:
        entry.pdfs[key] = UserPdf.make(f.name, f.getvalue(), bib)
        entry.missing.discard(key)
        book.save(entry)


def _remove_pdf(book: DraftBook, entry: DraftEntry, key: str) -> None:
    entry.pdfs.pop(key, None)
    nk = _nonce_key(entry.id, _hkey(key))
    st.session_state[nk] = st.session_state.get(nk, 0) + 1  # a fresh, empty uploader
    book.save(entry)


def _toggle_missing(book: DraftBook, entry: DraftEntry, key: str) -> None:
    if key in entry.missing:
        entry.missing.discard(key)
    else:
        entry.missing.add(key)
    book.save(entry)


NO_SOURCE_TAGS = ("none", "unmatched")


def _split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(works with no source at all, works with only an abstract)."""
    return (
        [r for r in rows if r["tag"] in NO_SOURCE_TAGS],
        [r for r in rows if r["tag"] == "abstract"],
    )


def _set_step(book: DraftBook, entry: DraftEntry, step: str) -> None:
    entry.sources_step = step
    book.save(entry)


def _added(entry: DraftEntry, rows: list[dict]) -> str:
    n = sum(r["key"] in entry.pdfs for r in rows)
    return f"{ui.CHECK}{n} PDF{'s' if n != 1 else ''} added" if n else ""


def _unreachable(svc: AppService, book: DraftBook, entry: DraftEntry, rows: list[dict]) -> None:
    """After the free lookup: how many cited works could not be read (nothing at all, or only
    the abstract), and three ways on: continue, add the missing ones, or add those and the
    abstract-only ones too."""
    none, abstract = _split(rows)
    with st.container(key="unreachable"):
        html(f'<div class="vc-unreach-h">{ui.ALERT}Unreachable sources</div>')
        html(
            '<div class="vc-unreach-tiles">'
            + ui.tile("No source", len(none), "amber" if none else None, _added(entry, none))
            + ui.tile("Abstract only", len(abstract), None, _added(entry, abstract))
            + "</div>"
        )
        with st.container(horizontal=True, key="unreach-actions"):
            go = st.button(
                "Update quote" if entry.pdfs_changed else "Continue",
                key="src-continue",
                type="primary",
            )
            st.button(
                ":material/upload_file: Add missing",
                key="src-add-missing",
                disabled=not none,
                on_click=_set_step,
                args=(book, entry, "missing"),
            )
            st.button(
                ":material/upload_file: Add missing + abstract only",
                key="src-add-all",
                disabled=not abstract,
                on_click=_set_step,
                args=(book, entry, "all"),
            )
    if go:
        entry.sources_step = "done"
        if entry.pdfs_changed:
            _run_quote(svc, book, entry)
        book.save(entry)
        st.rerun()


def _unreachable_strip(book: DraftBook, entry: DraftEntry, rows: list[dict]) -> None:
    """Above the quote: the unreachable counts in one line, with a way back to the choice."""
    none, abstract = _split(rows)
    used = sum(r["key"] in entry.pdfs for r in rows)
    pills = [f"{len(none)} no source", f"{len(abstract)} abstract only"]
    with st.container(horizontal=True, vertical_alignment="center", key="unreach-strip"):
        html(
            f'<div class="vc-unreach-line">{ui.ALERT}<span>Unreachable sources</span>'
            + "".join(ui.pill(t) for t in pills)
            + (ui.pill(f"{used} your PDFs", "teal") if used else "")
            + "</div>"
        )
        st.button(
            ":material/edit: Change",
            key="src-change",
            type="tertiary",
            on_click=_set_step,
            args=(book, entry, "choose"),
        )


def _source_list(svc: AppService, book: DraftBook, entry: DraftEntry, rows: list[dict]) -> None:
    """One row per unreachable work (only those with no source, or also the abstract-only ones),
    each with a PDF upload or "Missing"; back to the choice keeps everything."""
    none, abstract = _split(rows)
    shown = none if entry.sources_step == "missing" else none + abstract
    dimmed = [f".st-key-src-row-{_hkey(r['key'])}" for r in shown if r["key"] in entry.missing]
    if dimmed:
        html(f"<style>{', '.join(dimmed)} {{ opacity: 0.45; }}</style>")
    with st.container(key="add-sources"):
        with st.container(horizontal=True, vertical_alignment="center", key="sources-head"):
            st.button(
                ":material/arrow_back:",
                key="src-back",
                type="tertiary",
                help="Back",
                on_click=_set_step,
                args=(book, entry, "choose"),
            )
            label = "Add missing sources" if entry.sources_step == "missing" else "Add sources"
            html(
                f'<div class="vc-unreach-h">{ui.ALERT}{label}'
                f'<span class="vc-count">{len(shown)}</span></div>'
            )
        with st.container(key="sources-rows"):
            for r in shown:
                _source_row(book, entry, r)
        with st.container(horizontal=True, key="sources-actions"):
            go = st.button(
                "Update quote" if entry.pdfs_changed else "Continue",
                key="sources-update",
                type="primary",
            )
    if go:
        entry.sources_step = "done"
        if entry.pdfs_changed:
            _run_quote(svc, book, entry)
        book.save(entry)
        st.rerun()


def _source_row(book: DraftBook, entry: DraftEntry, r: dict) -> None:
    key, h = r["key"], _hkey(r["key"])
    with st.container(horizontal=True, vertical_alignment="center", key=f"src-row-{h}"):
        html(
            f'<div class="vc-src" title="{ui.esc(key)}">'
            f'<div class="vc-src-title">{ui.esc(r["title"])}</div>'
            f'<div class="vc-src-sub">{ui.esc(r["sub"])} '
            f"{ui.pill(r['tag'], SOURCE_TAG_COLOR.get(r['tag']))}</div></div>"
        )
        pdf = entry.pdfs.get(key)
        if pdf is not None:
            problem = pdf.match.problem
            icon = f"{ui.ALERT}{ui.esc(problem)}" if problem else ui.CHECK
            html(
                f'<div class="vc-src-pdf"><span class="vc-file">{ui.esc(pdf.name)} '
                f"<i>{_size(len(pdf.data))}</i></span>"
                f'<span class="vc-src-match">{icon}</span></div>'
            )
            st.button(
                ":material/close:",
                key=f"src-remove-{h}",
                type="tertiary",
                help="Remove",
                on_click=_remove_pdf,
                args=(book, entry, key),
            )
        elif key in entry.missing:
            st.button(
                ":material/undo:",
                key=f"src-missing-{h}",
                type="tertiary",
                help="Undo",
                on_click=_toggle_missing,
                args=(book, entry, key),
            )
        else:
            wkey = f"src-pdf-{entry.id}-{h}-{st.session_state.get(_nonce_key(entry.id, h), 0)}"
            st.file_uploader(
                "Upload PDF",
                type=["pdf"],
                key=wkey,
                label_visibility="collapsed",
                on_change=_store_pdf,
                args=(book, entry, key, wkey, r["bib"]),
            )
            st.button(
                ":material/block: Missing",
                key=f"src-missing-{h}",
                type="tertiary",
                help="I don't have it",
                on_click=_toggle_missing,
                args=(book, entry, key),
            )


def _quote(svc: AppService, book: DraftBook, entry: DraftEntry, title: str) -> None:
    run = entry.run
    view = dry_run_view(run)
    html(f'<div class="vc-h">{ui.CHECK}Quote ready</div>')
    html(
        ui.tiles(
            ui.tile("Citations", view["citations"]),
            ui.tile("Cited works", view["cited_works"]),
            ui.tile("Model", model_label(view["model"]), small=True),
            ui.tile("Re-search loop", ui.switch(view["research_enabled"]), small=True),
        )
    )

    cov = dict(view["coverage"])
    cov["user_pdf"] = view["user_pdf_citations"]
    cov["full_text"] = cov.get("full_text", 0) - cov["user_pdf"]
    html(
        '<div class="vc-two"><div class="vc-panel"><div class="vc-label">What the tool can read'
        "</div>"
        + ui.stacked_bar([(label, cov.get(k, 0), color) for k, label, color in COVERAGE_SEGMENTS])
        + '<div class="vc-note" style="margin-top:0.7rem">Citations checked against the full '
        "paper, only its abstract, or nothing (e.g. books, working papers without open access). "
        "Pending works are looked up by the resolution agent "
        "during the check.</div></div>"
        + _cost_panel(svc, view["expected"], view["worst"])
        + "</div>"
    )
    html('<div class="vc-h" style="margin-top:1.2rem">Steps</div>' + _steps(run, view))

    approval = svc.approval(run)
    if not approval.ok:
        html(f'<div class="vc-approve">{ui.ALERT}<b>Approve this run in your terminal</b></div>')
        st.code(approval.command, language="bash")
        st.button("Check again", key="check-again")
    else:
        html(f'<div class="vc-approve ok">{ui.CHECK}{ui.esc(approval.message)}</div>')
        if st.button("Check citations", key="execute", type="primary"):
            _execute(svc, book, entry, title)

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
        f'<div class="vc-step free"><div class="vc-step-n">{ui.CHECK}Done, free</div>'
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


def _execute(svc: AppService, book: DraftBook, entry: DraftEntry, title: str) -> None:
    slot = st.empty()
    draft = entry.upload.make()
    try:
        _, check_id = svc.execute(
            draft,
            entry.model_key,
            title=title or None,
            progress=_progress(slot),
            research=entry.research,
            pdfs=entry.pdf_bytes(),
        )
    except (SpendNotApproved, BudgetExceeded) as e:
        slot.error(f"Stopped by the spend guard: {e}")
        return
    except Exception as e:  # noqa: BLE001 - show the failure, keep the draft
        slot.error("The check failed.")
        st.exception(e)
        return
    finally:
        draft.cleanup()
    book.discard(entry.id)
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

    html(
        ui.tiles(
            ui.tile("Flagged", s["flagged"], "red", "not accurate"),
            ui.tile("Needs review", s["needs_review"], "amber", "model not confident"),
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
