"""VeriCite Streamlit app, round 2 (plan §9, D19, D20, D23).

    uv run streamlit run app/Home.py

Sidebar (T3 Code-like): the logo, search and new-verification icons, drafts (unfinished
verifications and unconfirmed quotes, kept in memory while the app runs), the open checks
(settle one to move it to the collapsed "Settled" list), delete-all and the privacy note.
Main area: a new verification (upload, a free quote with the cost estimate, then the paid
check once the run_id is approved in the user's own terminal) or a stored check's results
(opened from SQLite with no API call).
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `components`

import components  # noqa: E402
import style  # noqa: E402

from vericite import graph  # noqa: E402
from vericite.app_service import AppService, DraftBook, shared_drafts  # noqa: E402
from vericite.verify.budget import load_config  # noqa: E402


@st.cache_resource(show_spinner="Loading the retrieval models...")
def live_deps() -> graph.LiveDeps:
    """Models, HTTP client and LLM client, built once and only when a check runs."""
    return graph.LiveDeps.from_config(load_config())


st.set_page_config(page_title="VeriCite", page_icon=":material/fact_check:", layout="wide")
st.html(style.CSS)
st.session_state.setdefault("view", "new")
st.session_state.setdefault("check_id", None)
st.session_state.setdefault("draft_id", DraftBook.new_id())
svc = AppService(load_config(), deps_factory=live_deps)
book = shared_drafts()  # unfinished verifications of this app process

# Main area first, so a draft created or renamed in this run already shows in the sidebar.
if st.session_state["view"] == "check" and st.session_state["check_id"] is not None:
    components.result(svc, st.session_state["check_id"])
else:
    components.new_check(svc, book)

with st.sidebar:
    components.sidebar(svc, book)
