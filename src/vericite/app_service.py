"""App-facing service for the Streamlit UI (plan §9, D19, D20): no Streamlit in here.

The app (``app/Home.py``) only lays out widgets; everything it does goes through this module,
which is unit-tested without Streamlit:

* uploads -> a :class:`Draft` in a temporary folder (``.tex`` + ``.bib``, or a zipped Overleaf
  project with a chosen main ``.tex`` and ``.bib``); the folder is deleted after the check and
  the files are never stored (D20);
* :meth:`AppService.dry_run`: the free steps of ``graph.py`` (extraction, resolution, fetching,
  retrieval) plus the cost estimate;
* :meth:`AppService.approval`: whether the run_id is approved for the worst case. The app
  shows the approve command for the user's own terminal; it never approves anything itself;
* :meth:`AppService.execute`: the paid steps through the spend guard, then saved to history;
* bring your own PDF (plan §14): :func:`missing_sources` lists the cited works without a full
  text after a quote; the user's PDFs (:class:`UserPdf`, in the draft's memory only) go into
  the next quote and the check, and change the run_id;
* view helpers that turn stored rows into what the result view shows.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import threading
import uuid
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from vericite import graph
from vericite.fetch.user_pdf import PdfMatch, check_match, hashes_signature, pdf_hash
from vericite.latex.bib import last_name
from vericite.schemas import BibRef
from vericite.store.history import HistoryStore, save_run
from vericite.verify import aggregate
from vericite.verify.budget import SpendGuard, load_config

STATUS_LABELS = {
    "NOT_ACCURATE": "Not accurate",
    aggregate.NEEDS_REVIEW: "Needs review",
    "IRRELEVANT": "Irrelevant",
    "ACCURATE": "Accurate",
}
LABEL_TEXT = {"NOT_ACCURATE": "Not accurate", "IRRELEVANT": "Irrelevant", "ACCURATE": "Accurate"}
COVERAGE_LABELS = {
    "full_text": "Full text",
    "abstract_only": "Abstract only",
    "unverifiable": "Unverifiable",
    "pending": "Pending (needs the resolution agent)",
    "user_pdf": "Full text (your PDF)",
}
ROUTE_LABELS = {
    "doi": "DOI",
    "search": "title search",
    "agent": "resolution agent",
    "needs_agent": "needs the resolution agent",
    "unresolved": "unresolved",
    "missing_bib": "missing from the .bib",
}
STAGE_LABELS = {
    "parsing": "Parsing the draft",
    "resolving": "Resolving references",
    "resolving_agent": "Resolving references (agent)",
    "fetching": "Fetching papers",
    "retrieving": "Retrieving evidence",
    "estimating": "Estimating the cost",
    "verifying": "Checking evidence and verifying",
}
FLAGGED = ("NOT_ACCURATE", aggregate.NEEDS_REVIEW)
PRIVACY_NOTE = (
    "Only the citing sentences (with one sentence of context) and evidence passages from the "
    "cited papers go to the Anthropic API, never the whole draft. References are looked up on "
    "scholarly APIs. History stays on this computer; uploaded files are deleted after the check."
)
MAX_ZIP_MEMBER_BYTES = 20 * 1024 * 1024


# --------------------------------------------------------------------------------------------
# Uploads
# --------------------------------------------------------------------------------------------


@dataclass
class Draft:
    """An uploaded draft written to a temporary folder (deleted by :meth:`cleanup`)."""

    workdir: Path
    tex: Path
    bib: Path
    filename: str  # the main .tex name as uploaded
    digest: str  # sha256 of the uploaded bytes

    def cleanup(self) -> None:
        shutil.rmtree(self.workdir, ignore_errors=True)


def _digest(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(hashlib.sha256(p).digest())
    return h.hexdigest()


def _safe_name(name: str, default: str) -> str:
    base = PurePosixPath(name.replace("\\", "/")).name
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", base) or default


def draft_from_files(
    tex_name: str, tex_bytes: bytes, bib_name: str, bib_bytes: bytes, root: Path | None = None
) -> Draft:
    workdir = Path(tempfile.mkdtemp(prefix="vericite-", dir=root))
    tex = workdir / _safe_name(tex_name, "draft.tex")
    bib = workdir / _safe_name(bib_name, "refs.bib")
    if bib == tex:
        bib = workdir / "refs.bib"
    tex.write_bytes(tex_bytes)
    bib.write_bytes(bib_bytes)
    return Draft(workdir, tex, bib, tex.name, _digest(tex_bytes, bib_bytes))


def _member_ok(info: zipfile.ZipInfo) -> bool:
    p = PurePosixPath(info.filename)
    return (
        not info.is_dir()
        and not p.is_absolute()
        and ".." not in p.parts
        and not any(part.startswith("__MACOSX") or part.startswith(".") for part in p.parts)
        and p.suffix.lower() in (".tex", ".bib")
        and info.file_size <= MAX_ZIP_MEMBER_BYTES
    )


def zip_members(data: bytes) -> tuple[list[str], list[str]]:
    """The ``.tex`` and ``.bib`` files in a zipped project (sorted; unsafe paths skipped)."""
    with zipfile.ZipFile(BytesIO(data)) as zf:
        names = [i.filename for i in zf.infolist() if _member_ok(i)]
    tex = sorted(n for n in names if n.lower().endswith(".tex"))
    bib = sorted(n for n in names if n.lower().endswith(".bib"))
    return tex, bib


def guess_main_tex(data: bytes, tex_names: list[str]) -> str | None:
    """The file with ``\\documentclass`` (``main.tex`` first, then the shallowest)."""
    with zipfile.ZipFile(BytesIO(data)) as zf:
        mains = [n for n in tex_names if b"\\documentclass" in zf.read(n)[:200_000]]
    pool = mains or tex_names
    if not pool:
        return None
    return sorted(
        pool, key=lambda n: (PurePosixPath(n).name.lower() != "main.tex", n.count("/"), n)
    )[0]


def draft_from_zip(data: bytes, main_tex: str, bib_name: str, root: Path | None = None) -> Draft:
    """Extract the project's ``.tex``/``.bib`` files (so ``\\input`` works) to a temp folder."""
    workdir = Path(tempfile.mkdtemp(prefix="vericite-", dir=root))
    with zipfile.ZipFile(BytesIO(data)) as zf:
        members = {i.filename: i for i in zf.infolist() if _member_ok(i)}
        for name in (main_tex, bib_name):
            if name not in members:
                shutil.rmtree(workdir, ignore_errors=True)
                raise ValueError(f"{name!r} is not a .tex/.bib file in the zip")
        for name, info in members.items():
            dest = workdir.joinpath(*PurePosixPath(name).parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info))
    tex = workdir.joinpath(*PurePosixPath(main_tex).parts)
    bib = workdir.joinpath(*PurePosixPath(bib_name).parts)
    return Draft(workdir, tex, bib, PurePosixPath(main_tex).name, _digest(data, main_tex.encode()))


@dataclass(frozen=True)
class Upload:
    """The uploaded bytes of one draft (kept in memory only, never written to history), so an
    unfinished verification can be reopened after leaving the page."""

    kind: Literal["files", "zip"]
    tex_name: str  # the main .tex (inside the zip for kind "zip")
    bib_name: str
    data: tuple[bytes, ...]  # (tex, bib) for "files", (zip,) for "zip"

    @property
    def filename(self) -> str:
        return PurePosixPath(self.tex_name).name

    @property
    def files_label(self) -> list[tuple[str, int]]:
        """``[(name, size in bytes)]`` for the file chips."""
        if self.kind == "files":
            return [(self.tex_name, len(self.data[0])), (self.bib_name, len(self.data[1]))]
        return [(f"{self.filename} + {PurePosixPath(self.bib_name).name} (zip)", len(self.data[0]))]

    @property
    def signature(self) -> str:
        if self.kind == "files":
            return hashlib.sha256(self.data[0] + b"\0" + self.data[1]).hexdigest()
        return hashlib.sha256(
            self.data[0] + self.tex_name.encode() + self.bib_name.encode()
        ).hexdigest()

    def make(self, root: Path | None = None) -> Draft:
        """Write the files to a fresh temporary folder (the caller cleans it up)."""
        if self.kind == "files":
            return draft_from_files(self.tex_name, self.data[0], self.bib_name, self.data[1], root)
        return draft_from_zip(self.data[0], self.tex_name, self.bib_name, root)


@dataclass(frozen=True)
class UserPdf:
    """A PDF the user uploaded for one reference (memory only, D20), with its match check."""

    name: str
    data: bytes
    match: PdfMatch
    sha256: str = ""

    @classmethod
    def make(cls, name: str, data: bytes, bib: BibRef | None) -> UserPdf:
        return cls(name, data, check_match(data, bib), pdf_hash(data))


@dataclass
class DraftEntry:
    """An unfinished verification: whatever was entered so far (a title, one file, both files),
    the settings, and the quote once it has run. Shown at the top of the sidebar from the first
    input until it is checked or discarded."""

    id: str
    created_at: str
    upload: Upload | None = None  # set once the files are complete
    title: str = ""
    files: dict[str, tuple[str, bytes]] = field(default_factory=dict)  # slot -> (name, bytes)
    model_key: str = "haiku"
    research: bool | None = None
    run: Any = None  # graph.LiveRun of the quote (dry run)
    quote_signature: str | None = None
    pdfs: dict[str, UserPdf] = field(default_factory=dict)  # bib key -> the user's PDF
    missing: set[str] = field(default_factory=set)  # bib keys marked "I don't have it"
    # The unreachable-sources step after a quote: "choose" (the summary with its three options),
    # "missing" / "all" (upload PDFs for no-source works / also for abstract-only works), "done".
    sources_step: str = "choose"

    @property
    def display_title(self) -> str:
        if self.title.strip():
            return self.title.strip()
        if self.upload is not None:
            return PurePosixPath(self.upload.filename).stem
        for slot in ("tex", "zip", "bib"):
            if slot in self.files:
                return PurePosixPath(self.files[slot][0]).stem
        return "Untitled verification"

    @property
    def started(self) -> bool:
        """Something was entered (a title or at least one file)."""
        return bool(self.title.strip() or self.files or self.upload is not None)

    def input_signature(self) -> str | None:
        """Files and settings (without the PDFs)."""
        if self.upload is None:
            return None
        return f"{self.upload.signature}:{self.model_key}:{self.research}"

    def pdf_bytes(self) -> dict[str, bytes]:
        return {k: p.data for k, p in self.pdfs.items()}

    def signature(self) -> str | None:
        base = self.input_signature()
        hashes = {k: p.sha256 or pdf_hash(p.data) for k, p in self.pdfs.items()}
        return None if base is None else f"{base}:{hashes_signature(hashes)}"

    @property
    def has_quote(self) -> bool:
        return self.run is not None and self.quote_signature == self.signature()

    @property
    def quote_inputs_current(self) -> bool:
        """The quote was made for these files and settings (the PDFs may have changed since)."""
        if self.run is None or self.quote_signature is None:
            return False
        return self.quote_signature.rsplit(":", 1)[0] == self.input_signature()

    @property
    def pdfs_changed(self) -> bool:
        """PDFs were added or removed since the quote (it needs an update)."""
        return self.quote_inputs_current and not self.has_quote

    @property
    def waiting_for_input(self) -> bool:
        """The quote ran but the unreachable-sources step still asks for a choice (or PDFs)."""
        if self.run is None or not self.quote_inputs_current:
            return False
        if self.sources_step == "done" and not self.pdfs_changed:
            return False
        return bool(missing_sources(self.run, self.pdfs))

    @property
    def status_text(self) -> str:
        if self.waiting_for_input:
            return "Waiting for input"
        if self.has_quote:
            worst = float((self.run.estimate or {}).get("worst", 0.0))
            return f"Quote ready, max ${worst:.2f}"
        return "Draft"


class DraftBook:
    """Drafts of the running app (in memory, shared across reruns and page reloads; gone when
    the app stops). Uploaded files stay in memory only, in line with D20."""

    def __init__(self) -> None:
        self._drafts: dict[str, DraftEntry] = {}
        self._lock = threading.Lock()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:10]

    def get(self, draft_id: str | None) -> DraftEntry | None:
        with self._lock:
            return self._drafts.get(draft_id) if draft_id else None

    def save(self, entry: DraftEntry) -> DraftEntry:
        with self._lock:
            self._drafts[entry.id] = entry
        return entry

    def discard(self, draft_id: str) -> bool:
        with self._lock:
            return self._drafts.pop(draft_id, None) is not None

    def list(self) -> list[DraftEntry]:
        """Newest first."""
        with self._lock:
            return sorted(self._drafts.values(), key=lambda d: d.created_at, reverse=True)


_SHARED_DRAFTS = DraftBook()


def shared_drafts() -> DraftBook:
    """The drafts of this app process (module-level, so they survive reruns and reloads)."""
    return _SHARED_DRAFTS


def new_draft(draft_id: str, **fields: Any) -> DraftEntry:
    return DraftEntry(
        id=draft_id, created_at=datetime.now().isoformat(timespec="seconds"), **fields
    )


# --------------------------------------------------------------------------------------------
# Approval
# --------------------------------------------------------------------------------------------


@dataclass
class Approval:
    state: Literal["not_needed", "approved", "missing", "expired", "too_small"]
    run_id: str
    worst_usd: float  # the dry run's worst case for the paid steps
    approved_usd: float = 0.0
    spent_usd: float = 0.0  # already spent on this run_id
    max_usd: float = 0.0  # what to approve (covers what was spent plus the worst case)

    @property
    def ok(self) -> bool:
        return self.state in ("not_needed", "approved")

    @property
    def command(self) -> str:
        return f"uv run vericite approve {self.run_id} --max-usd {self.max_usd:.2f}"

    @property
    def message(self) -> str:
        return {
            "not_needed": "Nothing to pay: every paid step is already cached.",
            "approved": (
                f"Approved: up to ${self.approved_usd:.2f} for {self.run_id} "
                f"(spent so far ${self.spent_usd:.4f})."
            ),
            "missing": f"Run {self.run_id} is not approved yet.",
            "expired": f"The approval for {self.run_id} has expired.",
            "too_small": (
                f"The approval for {self.run_id} (${self.approved_usd:.2f}, of which "
                f"${self.spent_usd:.4f} spent) does not cover the worst case "
                f"${self.worst_usd:.4f}."
            ),
        }[self.state]


def approval_status(guard: SpendGuard, run_id: str, estimate: Mapping[str, Any]) -> Approval:
    """Read-only check of ``run_id``'s approval against the dry run's worst case."""
    worst = float(estimate.get("worst", 0.0))
    spent = guard.spent_on_run(run_id)
    max_usd = graph.approve_amount(spent + worst)
    base = {"run_id": run_id, "worst_usd": worst, "spent_usd": spent, "max_usd": max_usd}
    if int(estimate.get("n_to_call_worst", 0)) == 0:
        return Approval("not_needed", **base)
    appr = guard.approvals().get(run_id)
    if appr is None:
        return Approval("missing", **base)
    approved = float(appr["max_usd"])
    if datetime.fromisoformat(appr["expires"]) < datetime.now().astimezone():
        return Approval("expired", approved_usd=approved, **base)
    if spent + worst > approved + 1e-9:
        return Approval("too_small", approved_usd=approved, **base)
    return Approval("approved", approved_usd=approved, **base)


# --------------------------------------------------------------------------------------------
# The service
# --------------------------------------------------------------------------------------------


def progress_text(e: graph.ProgressEvent) -> str:
    label = STAGE_LABELS.get(e.stage, e.stage)
    return f"{label} {e.done}/{e.total}" if e.total > 1 else label


class AppService:
    """What the app can do. ``deps_factory`` builds :class:`graph.LiveDeps` lazily (the app
    caches it; tests pass fakes), so opening history never loads models or calls anything."""

    def __init__(
        self,
        cfg: Mapping[str, Any] | None = None,
        *,
        store: HistoryStore | None = None,
        guard: SpendGuard | None = None,
        deps_factory: Callable[[], graph.LiveDeps] | None = None,
    ):
        self.cfg = dict(cfg) if cfg is not None else load_config()
        self.store = store or HistoryStore.from_config(self.cfg)
        self._guard = guard
        self._deps_factory = deps_factory or (lambda: graph.LiveDeps.from_config(self.cfg))

    @property
    def guard(self) -> SpendGuard:
        if self._guard is None:
            self._guard = SpendGuard.from_config(self.cfg)
        return self._guard

    @property
    def models(self) -> dict[str, str]:
        return dict(self.cfg.get("models", {}) or {})

    def model_name(self, model_key: str) -> str:
        return self.models.get(model_key, model_key)

    @property
    def research_default(self) -> bool:
        return bool((self.cfg.get("research", {}) or {}).get("enabled", False))

    def _cfg_for(self, research: bool | None) -> dict[str, Any]:
        if research is None or research == self.research_default:
            return self.cfg
        research_cfg = {**(self.cfg.get("research", {}) or {}), "enabled": research}
        return {**self.cfg, "research": research_cfg}

    def run_id(
        self,
        draft: Draft,
        model_key: str,
        research: bool | None = None,
        pdfs: Mapping[str, bytes] | None = None,
    ) -> str:
        """``live-<tex name>-<model>-<6 hex of the upload>[-pdf<6 hex>][-noloop]``: a changed
        draft gets a new run_id (and needs a new approval); the same draft keeps it (and its
        cache). The user's PDFs (bib key -> bytes) add ``-pdf<hash>``, so adding, removing or
        replacing one needs a new approval. Turning off the re-search loop that the config
        switches on adds ``-noloop``."""
        base = graph.default_run_id(draft.filename, self.cfg, self.model_name(model_key))
        noloop = self.research_default and research is False
        return f"{base}-{draft.digest[:6]}{graph.pdf_suffix(pdfs)}" + ("-noloop" if noloop else "")

    def _run(
        self,
        draft: Draft,
        model_key: str,
        execute: bool,
        progress,
        research: bool | None = None,
        pdfs: Mapping[str, bytes] | None = None,
    ) -> graph.LiveRun:
        return graph.run_pipeline(
            draft.tex,
            draft.bib,
            self.run_id(draft, model_key, research, pdfs),
            cfg=self._cfg_for(research),
            deps=self._deps_factory(),
            execute=execute,
            model=self.model_name(model_key),
            progress=progress or (lambda e: None),
            user_pdfs=pdfs,
        )

    def dry_run(
        self,
        draft: Draft,
        model_key: str = "haiku",
        progress: graph.Progress | None = None,
        *,
        research: bool | None = None,
        pdfs: Mapping[str, bytes] | None = None,
    ) -> graph.LiveRun:
        """Free steps only (no paid call) and the cost estimate (the app calls this a quote).
        ``research`` overrides the re-search loop setting of the config; ``pdfs`` (bib key ->
        bytes) are the user's own copies of cited works."""
        return self._run(draft, model_key, False, progress, research, pdfs)

    def approval(self, run: graph.LiveRun) -> Approval:
        return approval_status(self.guard, run.run_id, run.estimate or {})

    def execute(
        self,
        draft: Draft,
        model_key: str = "haiku",
        *,
        title: str | None = None,
        progress: graph.Progress | None = None,
        research: bool | None = None,
        pdfs: Mapping[str, bytes] | None = None,
    ) -> tuple[graph.LiveRun, int]:
        """Paid steps through the spend guard (raises ``SpendNotApproved`` /
        ``BudgetExceeded``), then save to history. Returns the run and the check id."""
        run = self._run(draft, model_key, True, progress, research, pdfs)
        check_id = save_run(
            self.store, run, title=title or Path(draft.filename).stem, filename=draft.filename
        )
        return run, check_id


# --------------------------------------------------------------------------------------------
# View helpers (pure)
# --------------------------------------------------------------------------------------------


def format_date(iso: str) -> str:
    try:
        d = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    return f"{d.day} {d:%b %Y, %H:%M}"


def format_day(iso: str) -> str:
    """``29 November 2026``: the date shown under a check's title."""
    try:
        d = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    return f"{d.day} {d:%B %Y}"


def time_ago(iso: str, now: datetime | None = None) -> str:
    """Whole units since ``iso``, like the T3 sidebar: ``now``, ``5m``, ``3h``, ``2d``."""
    try:
        then = datetime.fromisoformat(iso)
    except ValueError:
        return ""
    now = now or datetime.now(then.tzinfo)
    seconds = max(0, int((now - then).total_seconds()))
    if seconds < 60:
        return "now"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        return f"{seconds // 3600}h"
    return f"{seconds // 86400}d"


def flags_text(check: Mapping[str, Any]) -> str:
    """The line under a check's title in the sidebar."""
    flagged, review = int(check.get("n_flagged", 0)), int(check.get("n_needs_review", 0))
    if not flagged and not review:
        return "No flags"
    parts = [f"{flagged} flagged"] if flagged else []
    if review:
        parts.append(f"{review} to review")
    return ", ".join(parts)


def history_label(check: Mapping[str, Any]) -> str:
    """Sidebar button label: title on the first line, flags on the second."""
    return f"{check['title']}\n\n{flags_text(check)}"


def filter_checks(checks: list[Mapping[str, Any]], query: str) -> list[Mapping[str, Any]]:
    """Checks whose title or file name contains every word of ``query`` (case-insensitive)."""
    words = query.lower().split()
    if not words:
        return list(checks)
    return [
        c
        for c in checks
        if all(w in f"{c.get('title', '')} {c.get('filename') or ''}".lower() for w in words)
    ]


def error_type_label(error_type: str | None) -> str | None:
    if not error_type or error_type == "none":
        return None
    return error_type.replace("_", " ").capitalize()


_MARKER = re.compile(r"<\|(cit|multi_cit|other_cit)\|>")


def statement_parts(statement: str) -> list[tuple[str, str]]:
    """Split a statement at its citation markers: ``[("text", ...), ("cit", ""), ...]``, where
    the kind is ``text``, ``cit`` (the checked citation), ``multi_cit`` or ``other_cit``."""
    parts: list[tuple[str, str]] = []
    pos = 0
    for m in _MARKER.finditer(statement or ""):
        if m.start() > pos:
            parts.append(("text", statement[pos : m.start()]))
        parts.append((m.group(1), ""))
        pos = m.end()
    if pos < len(statement or ""):
        parts.append(("text", statement[pos:]))
    return parts


def model_label(model: str | None) -> str:
    if not model:
        return "?"
    for name in ("haiku", "sonnet"):
        if name in model:
            return name.capitalize()
    return model


def summary_view(check: Mapping[str, Any]) -> dict[str, Any]:
    s = check.get("summary", {}) or {}
    st = s.get("statuses", {}) or {}
    cov = s.get("coverage", {}) or {}
    return {
        "flagged": st.get("NOT_ACCURATE", 0),
        "needs_review": st.get(aggregate.NEEDS_REVIEW, 0),
        "accurate": st.get("ACCURATE", 0),
        "irrelevant": st.get("IRRELEVANT", 0),
        "coverage": {c: cov.get(c, 0) for c in ("full_text", "abstract_only", "unverifiable")},
        "coverage_text": (
            f"{cov.get('full_text', 0)} full text · {cov.get('abstract_only', 0)} abstract only · "
            f"{cov.get('unverifiable', 0)} unverifiable"
        ),
        "cost_usd": float(check.get("cost_usd", 0.0)),
        "n_citations": check.get("n_citations", 0),
        "tau": (check.get("settings", {}) or {}).get("tau"),
    }


def split_rows(
    rows: list[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """(flagged: Not accurate then Needs review; the rest: Irrelevant then Accurate), each in
    draft order."""
    order = {s: i for i, s in enumerate(aggregate.STATUSES)}

    def rank(r: Mapping[str, Any]) -> int:
        return order.get(r.get("status") or aggregate.NEEDS_REVIEW, len(order))

    ranked = sorted(rows, key=rank)  # stable: draft order within a status
    flagged = [r for r in ranked if (r.get("status") or aggregate.NEEDS_REVIEW) in FLAGGED]
    rest = [r for r in ranked if (r.get("status") or aggregate.NEEDS_REVIEW) not in FLAGGED]
    return flagged, rest


def _no_evidence_reason(row: Mapping[str, Any]) -> str:
    route = row.get("route") or "missing_bib"
    if route == "missing_bib":
        return "The cite key is not in the .bib file, so the paper could not be checked."
    if route in ("unresolved", "needs_agent"):
        return "The reference could not be matched to a paper, so it could not be checked."
    return "No open-access copy or abstract was found, so the citation could not be checked."


def citation_view(row: Mapping[str, Any]) -> dict[str, Any]:
    """Everything one citation's expander shows."""
    v = row.get("verdict") or {}
    status = row.get("status") or aggregate.NEEDS_REVIEW
    label = v.get("label")
    samples = v.get("samples") or []
    agreeing = [s for s in samples if s.get("label") == label]
    used = {pid for s in agreeing for pid in s.get("evidence_pids", [])}
    rationale = " ".join((agreeing[0].get("rationale") or "").split()) if agreeing else ""
    error_types = [
        s.get("error_type") for s in agreeing if s.get("error_type") not in (None, "none")
    ]
    conf = float(v.get("confidence") or 0.0)
    coverage = row.get("coverage") or v.get("coverage") or "unverifiable"
    doc = row.get("document") or {}
    res = row.get("resolution") or {}
    bib = row.get("bib") or {}
    trace = v.get("trace") or {}
    return {
        "status": status,
        "status_label": STATUS_LABELS.get(status, status),
        "label": label,
        "label_text": LABEL_TEXT.get(label, "no verdict") if label else "no verdict",
        "votes": f"{len(agreeing)}/{len(samples)}" if samples else "–",
        "vote_share": conf,
        "verbal_confidence": (  # stored as a 0-1 mean; shown on the prompt's 0-100 scale
            100 * float(v.get("verbal_confidence") or 0.0) if samples else None
        ),
        "coverage": coverage,
        "coverage_label": COVERAGE_LABELS.get(
            "user_pdf" if doc.get("origin") == "user_pdf" else coverage, coverage
        ),
        "statement": row.get("statement", ""),
        "cite_key": row.get("cite_key") or "?",
        "rationale": rationale or (_no_evidence_reason(row) if not samples else ""),
        "error_type": max(set(error_types), key=error_types.count) if error_types else None,
        "evidence": [
            {
                "pid": p.get("pid"),
                "section": p.get("section") or "main text",
                "text": p.get("text", ""),
                "used": p.get("pid") in used,
            }
            for p in v.get("evidence") or []
        ],
        "source_url": doc.get("oa_url"),
        "source_origin": doc.get("origin"),
        "source_title": doc.get("title"),
        "bib": {
            "title": bib.get("title"),
            "authors": ", ".join(bib.get("authors") or []),
            "year": bib.get("year"),
            "doi": bib.get("doi"),
        },
        "resolved": {
            "title": res.get("title") or doc.get("title"),
            "year": res.get("year"),
            "doi": res.get("doi"),
            "status": res.get("status"),
            "reason": res.get("reason"),
        },
        "route": row.get("route") or "missing_bib",
        "route_label": ROUTE_LABELS.get(row.get("route") or "missing_bib", row.get("route")),
        "trace": [
            {"round": i, "query": q, "pids": list(pids)}
            for i, (q, pids) in enumerate(trace.get("rounds") or [], 1)
        ],
        "research": row.get("research") or {},
    }


def dry_run_view(run: graph.LiveRun) -> dict[str, Any]:
    """Counts, per-work rows and the estimate table of a dry run."""
    s = run.summary()
    works = []
    per_key: dict[str, int] = {}
    for inst in run.instances:
        key = run.key_of(inst) or inst.cite_key or "?"
        per_key[key] = per_key.get(key, 0) + 1
    for key, n in per_key.items():
        res = run.resolutions.get(key)
        doc = run.documents.get(run.doc_for_key.get(key, ""))
        route = run.routes.get(key, "missing_bib")
        cov = doc.coverage if doc else ("pending" if route == "needs_agent" else "unverifiable")
        if doc is not None and doc.origin == "user_pdf":
            cov = "user_pdf"
        works.append(
            {
                "cite key": key,
                "citations": n,
                "resolution": ROUTE_LABELS.get(route, route),
                "coverage": COVERAGE_LABELS.get(cov, cov),
                "source": doc.origin if doc else "–",
                "resolved title": (res.title if res and res.title else "–"),
            }
        )
    est = run.estimate or {}
    stages = [
        {
            "paid step": name,
            "calls (expected / worst)": f"{st['calls_expected']} / {st['calls_worst']}",
            "expected": f"${st['expected']:.4f}",
            "worst case": f"${st['worst']:.4f}",
        }
        for name, st in (est.get("stages") or {}).items()
    ]
    user_pdf_citations = sum(
        1
        for inst in run.instances
        if (doc := run.documents.get(run.doc_for_key.get(run.key_of(inst) or "", "")))
        and doc.origin == "user_pdf"
    )
    return {
        "run_id": run.run_id,
        "model": run.model,
        "citations": s["instances"],
        "user_pdf_citations": user_pdf_citations,  # part of coverage["full_text"]
        "user_pdfs": s.get("user_pdfs", {}),
        "citing_sentences": s["citing_sentences"],
        "cited_works": s["cited_works"],
        "routes": s["routes"],
        "coverage": s["coverage"],
        "research_enabled": s["research_enabled"],
        "works": works,
        "stages": stages,
        "expected": float(est.get("expected", 0.0)),
        "worst": float(est.get("worst", 0.0)),
    }


# --------------------------------------------------------------------------------------------
# Bring your own PDF (plan §14)
# --------------------------------------------------------------------------------------------

SOURCE_TAGS = ("none", "abstract", "unmatched")


def short_ref(bib: BibRef | None, key: str) -> tuple[str, str]:
    """(title, "<first author surname> <year>") for a compact reference row."""
    if bib is None:
        return key, ""
    first = last_name(bib.authors[0]) if bib.authors else ""
    sub = " ".join(x for x in (first, str(bib.year) if bib.year else "") if x)
    return bib.title or key, sub or key


def missing_sources(run: graph.LiveRun, pdf_keys: Any = ()) -> list[dict[str, Any]]:
    """Cited works (in draft order) that the quote could not read in full: no source found
    ("none"), only the abstract ("abstract") or not matched to a paper ("unmatched"). Keys in
    ``pdf_keys`` or with a PDF in the run stay listed, so the user can see and remove them.
    Keys missing from the .bib are left out (there is no reference to upload for)."""
    entries = run.bibliography.entries if run.bibliography is not None else {}
    pdf_keys = set(pdf_keys)
    counts: dict[str, int] = {}
    for inst in run.instances:
        key = run.key_of(inst)
        if key and key in entries:
            counts[key] = counts.get(key, 0) + 1
    rows = []
    for key, n in counts.items():
        route = run.routes.get(key, "missing_bib")
        if route in ("needs_agent", "unresolved"):
            tag = "unmatched"
        else:
            tag = {"abstract_only": "abstract", "unverifiable": "none"}.get(
                run.fetched_coverage.get(key, "unverifiable")
            )
        if tag is None and key not in pdf_keys and key not in run.user_pdf_status:
            continue  # full text found
        title, sub = short_ref(entries[key], key)
        rows.append(
            {
                "key": key,
                "title": title,
                "sub": sub,
                "tag": tag or "full text",
                "citations": n,
                "pdf_status": run.user_pdf_status.get(key),  # "used" / "no_text" / None
                "bib": entries[key],
            }
        )
    return rows
