"""ShabGard (AI-IPS) Streamlit Security Dashboard (Day 11) - entry point.

Run from the project root:

    .venv\\Scripts\\python.exe -m streamlit run dashboard\\app.py

LOCAL ACADEMIC SIMULATION. Nothing is blocked for real: "BLOCK" only changes
an in-memory, per-session blocklist. Model scores are uncalibrated, attack
types the model never saw are not reliably detected, and the CIC-IDS2017 data
used here contains no source IPs.

Design (see dashboard/services.py for the logic):
* The saved model is loaded once per server process (st.cache_resource). It is
  read-only and is never retrained.
* Each browser session gets its own SimulatedIPS + SimulatedBlocklist in
  st.session_state; the mutable blocklist is never put in a shared cache.
* SQLite is never cached: every database operation opens and closes its own
  short-lived SQLiteEventStore.
"""

import sys
from pathlib import Path

# -- import bootstrap ---------------------------------------------------------
# `streamlit run dashboard/app.py` puts the dashboard/ folder first on the
# import path; add the project root so `from src...` and `from dashboard...` work.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from dashboard import services, ui  # noqa: E402
from dashboard.pages import event_logs, ip_blocklist, overview, threat_assessment, traffic_analysis  # noqa: E402
from src.database.event_store import DEFAULT_DB_PATH  # noqa: E402
from src.ml.prediction_engine import ModelIntegrityError  # noqa: E402

# The same disclaimer as a designed notice (title, body) for the sidebar.
SIDEBAR_NOTICE = (
    "Academic simulation.",
    "No real traffic is blocked and no firewall is changed. Scores are uncalibrated model scores, not "
    "real-world probabilities. Attack types the model was never trained on are not reliably detected. "
    "The dataset contains no source IPs; any documentation address (e.g. 192.0.2.10) shown here is synthetic.",
)


@st.cache_resource(show_spinner="Loading the saved model (checksum-verified)...")
def get_engine():
    """One read-only PredictionEngine per server process."""
    return services.load_engine()


def init_session_state(engine):
    """Per-browser-session state. Created once; kept across reruns."""
    state = st.session_state
    if "ips" not in state:
        state.ips = services.create_session_ips(engine)      # own blocklist per session
    if "log_tracker" not in state:
        state.log_tracker = services.LoggingTracker()        # prevents duplicate logging
    if "last_batch" not in state:
        state.last_batch = None                               # most recent ProcessedBatch
    if "processed_batches" not in state:
        state.processed_batches = []                          # every ProcessedBatch this session
    if "db_path" not in state:
        state.db_path = str(DEFAULT_DB_PATH)


# -- pages (each implemented in dashboard/pages/) -------------------------------

def overview_page():
    overview.render()


def traffic_page():
    traffic_analysis.render()


def threat_page():
    threat_assessment.render()


def blocklist_page():
    ip_blocklist.render()


def event_logs_page():
    event_logs.render()


# (page function, title, icon, url path) - the first page is the default
PAGE_SPECS = (
    (overview_page, "Overview", ":material/dashboard:", "overview"),
    (traffic_page, "Traffic Analysis", ":material/upload_file:", "traffic"),
    (threat_page, "Threat Assessment", ":material/policy:", "threats"),
    (blocklist_page, "IP Blocklist", ":material/block:", "blocklist"),
    (event_logs_page, "Security Event Logs", ":material/receipt_long:", "events"),
)


def build_pages():
    """st.Page objects are created while the app runs (not at import time)."""
    return [st.Page(function, title=title, icon=icon, url_path=url, default=(i == 0))
            for i, (function, title, icon, url) in enumerate(PAGE_SPECS)]


def main():
    # Local brand mark (favicon + sidebar logo): no icon is fetched from an external font server.
    st.set_page_config(page_title=f"{ui.BRAND_NAME} Security Dashboard", page_icon=str(ui.BRAND_MARK),
                       layout="wide")
    st.logo(str(ui.BRAND_LOCKUP), size="large", icon_image=str(ui.BRAND_SHIELD))
    navigation = st.navigation(build_pages())
    ui.inject_styles()                # shared design system (presentation only)

    with st.sidebar:
        ui.render(f'<p class="aiips-descriptor">{ui.esc(ui.BRAND_DESCRIPTOR)}</p>'
                  + ui.notice("simulation", *SIDEBAR_NOTICE, tone="dark"))

    # Expected model-loading failures get a short, safe message; the full
    # exception goes to the terminal only. Other exceptions (code bugs) are not
    # caught here - with client.showErrorDetails = "none" Streamlit shows only a
    # generic message in the browser and prints the traceback to the terminal.
    try:
        engine = get_engine()
    except ModelIntegrityError:
        services.logger.exception("Model integrity check failed; the dashboard cannot process traffic")
        st.error(services.MODEL_INTEGRITY_MESSAGE)
        st.stop()
    except services.MODEL_LOAD_ERRORS:
        services.logger.exception("The saved model could not be loaded")
        st.error(services.MODEL_UNAVAILABLE_MESSAGE)
        st.stop()

    init_session_state(engine)
    with st.sidebar:
        st.caption(f"Session blocklist: {len(st.session_state.ips.blocklist)} simulated block(s) "
                   "(in memory, lost when the session ends)")
        st.caption(f"Event database: {services.database_location(st.session_state.db_path)}")
        ui.motion_preference()        # reports prefers-reduced-motion for canvas charts

    navigation.run()


# `streamlit run` (and Streamlit's AppTest) execute this file as __main__.
# Importing the module (e.g. in tests) does not start the app.
if __name__ == "__main__":
    main()
