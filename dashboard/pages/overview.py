"""Overview page - the dashboard's landing page (Day 11).

Shows system status, the current session's counts, recent logged events and
two small charts. It only READS existing session objects (it never creates a
second IPS or blocklist) and opens the event database through short-lived
service calls - and only if the database file already exists, so merely
viewing this page never creates a database.
"""

import pandas as pd
import streamlit as st

from dashboard import services
from src.database.event_store import DEFAULT_DB_PATH, EventStoreError

RECENT_EVENT_COLUMNS = {
    "logged_at": "Logged at (UTC)",
    "source_ip": "Source IP",
    "predicted_class": "Predicted class",
    "policy_action": "Policy action",
    "final_action": "Final action",
    "enforcement": "Enforcement",
}
ACTION_COLORS = {"ALLOW": "#2e7d32", "BLOCK": "#c62828", "REVIEW": "#f9a825"}


def _system_status(state):
    st.subheader("System status")
    engine_loaded = state.get("ips") is not None
    try:
        meta = services.metadata_summary()
    except (OSError, KeyError, ValueError, TypeError):
        meta = None
        services.logger.exception("The model metadata could not be read")
        st.error(services.METADATA_UNAVAILABLE_MESSAGE)

    model_col, version_col, classes_col = st.columns(3)
    model_col.metric("Model", "Loaded" if engine_loaded else "Unavailable")
    version_col.metric("Model version", meta["version"] if meta else "-")
    classes_col.metric("Supported classes", len(meta["classes"]) if meta else "-")
    if meta:
        st.caption(f"{meta['model_name']} - {meta['feature_count']} flow features - "
                   f"SHA-256 `{meta['sha256'][:16]}...` (verified when the model was loaded)")
    st.warning("**Academic simulation, not a production firewall.** No real traffic is blocked. "
               "All scores are **uncalibrated** model scores, not real-world probabilities.")


def _session_summary(state):
    st.subheader("Current session")
    ips = state.get("ips")
    summary = services.session_summary(state.get("processed_batches", []),
                                       ips.blocklist if ips is not None else None,
                                       state.get("log_tracker"))
    records, allow, block, review, blocked, logged = st.columns(6)
    records.metric("Records processed", summary["records_processed"])
    allow.metric("ALLOW", summary["final_actions"]["ALLOW"])
    block.metric("BLOCK", summary["final_actions"]["BLOCK"])
    review.metric("REVIEW", summary["final_actions"]["REVIEW"])
    blocked.metric("Blocked IPs", summary["blocked_ips"])
    logged.metric("Events logged", summary["events_logged"])
    if not summary["has_data"]:
        st.info("No records have been processed in this session yet. Upload flow records on the "
                "**Traffic Analysis** page to see results here.")
    elif summary["synthetic_ip_batches"]:
        st.caption(f"{summary['synthetic_ip_batches']} processed batch(es) used SYNTHETIC "
                   "documentation IP addresses (not real CIC-IDS2017 sources).")
    st.caption("Blocked IPs are simulated and kept in memory for this browser session only.")
    return summary


def _event_log(state):
    st.subheader("Security event log")
    db_path = state.get("db_path", str(DEFAULT_DB_PATH))
    if not services.database_exists(db_path):
        st.info(f"No event database exists yet ({services.database_location(db_path)}). It is created "
                "when the first processed batch is logged.")
        return None
    try:
        stats = services.get_statistics(db_path)
    except EventStoreError:
        services.logger.exception("Overview: event statistics could not be read")
        st.error(services.database_error_message("The event database could not be read"))
        return None

    total, distinct, without_ip = st.columns(3)
    total.metric("Logged events (all sessions)", stats["total_events"])
    distinct.metric("Distinct source IPs", stats["distinct_source_ips"])
    without_ip.metric("Events without a valid IP", stats["events_without_valid_source_ip"])
    if not stats["total_events"]:
        st.info("The event database is empty.")
        return stats

    try:
        rows = services.recent_events(db_path, limit=10)
    except EventStoreError:
        services.logger.exception("Overview: recent events could not be read")
        st.error(services.database_error_message("Recent events could not be read"))
        return stats
    table = pd.DataFrame(rows)[list(RECENT_EVENT_COLUMNS)]
    table["source_ip"] = table["source_ip"].map(services.label_ip)
    table["predicted_class"] = table["predicted_class"].fillna("(invalid input)")
    st.markdown("**Recent activity** (10 most recent events)")
    st.dataframe(services.safe_table(table.rename(columns=RECENT_EVENT_COLUMNS)), hide_index=True,
                 width="stretch")
    st.caption("Times are when events were **logged** (UTC), not when the traffic was captured: "
               "the dataset has no capture times. Documentation addresses are synthetic.")
    return stats


def _charts(state, stats, summary):
    activity_col, actions_col = st.columns(2)
    with activity_col:
        st.markdown("**Logged events over time**")
        if stats and stats["total_events"]:
            try:
                frame = services.activity_over_time(state.get("db_path", str(DEFAULT_DB_PATH)))
            except EventStoreError:
                services.logger.exception("Overview: activity could not be read")
                st.error(services.database_error_message("Activity could not be read"))
            else:
                chart = frame.rename(columns={"final_ALLOW": "ALLOW", "final_BLOCK": "BLOCK",
                                              "final_REVIEW": "REVIEW"})
                st.bar_chart(chart, x="bucket_start", y=["ALLOW", "BLOCK", "REVIEW"],
                             color=[ACTION_COLORS[a] for a in ("ALLOW", "BLOCK", "REVIEW")],
                             x_label="Logging time (UTC)", y_label="Events")
        else:
            st.caption("No logged events yet.")
    with actions_col:
        st.markdown("**Final actions in this session**")
        if summary["has_data"]:
            actions = pd.DataFrame({"Final action": list(summary["final_actions"]),
                                    "Records": list(summary["final_actions"].values())})
            st.bar_chart(actions, x="Final action", y="Records", color="#f9a825",
                         x_label="Final action", y_label="Records")
        else:
            st.caption("No records processed in this session yet.")


def _guidance():
    with st.expander("What do ALLOW, BLOCK and REVIEW mean?"):
        st.markdown(
            "- **ALLOW** - the model predicted BENIGN with a low malicious score. It means *no known "
            "attack pattern matched*, not that the traffic is safe.\n"
            "- **BLOCK** - a confident attack prediction (or an IP that is already blocked). The "
            "source IP is added to the **simulated**, in-memory blocklist; nothing is really blocked.\n"
            "- **REVIEW** - uncertain, weak-evidence, invalid or IP-less records that need a human "
            "decision. A REVIEW is never blocked automatically.")
    st.warning("**Unseen attack types:** the model only knows 12 classes from CIC-IDS2017 "
               "(Monday-Thursday). Attacks it was never trained on (e.g. PortScan, DDoS, Bot) may "
               "be classified as a known class or as BENIGN, and may therefore be allowed.")


def render():
    st.title("Overview")
    st.caption("AI-powered Intrusion Prevention System - local academic simulation")
    state = st.session_state
    _system_status(state)
    st.divider()
    summary = _session_summary(state)
    st.divider()
    stats = _event_log(state)
    _charts(state, stats, summary)
    st.divider()
    _guidance()
