"""Traffic Analysis page (Day 11): upload -> validate -> process -> inspect.

* Validation uses services.validate_csv(); processing uses the session's
  existing SimulatedIPS through services.process_batch(). No second IPS or
  blocklist is created, and the session blocklist is never reset here.
* Processing happens ONLY when the Process button is clicked (a button is
  True for exactly one rerun), so reruns never re-process an upload.
* Every successfully processed batch is appended to
  st.session_state.processed_batches (used by the Overview page). A failed
  batch is never added.
* Nothing is written to the SQLite event log automatically. Only the explicit
  "Log this batch to the event database" button writes the batch shown on
  the page, via services.log_processed_batch() (duplicate runs are refused).
"""

import hashlib

import pandas as pd
import streamlit as st

from dashboard import services
from src.database.event_store import EventStoreError
from src.event_logging.events import EventValidationError

RESULT_COLUMNS = {
    "record_id": "Record ID",
    "source_ip": "Source IP",
    "source_ip_origin": "Source IP origin",
    "true_label": "Label (supplied)",
    "predicted_class": "Predicted class",
    "malicious_score": "Malicious score",
    "predicted_class_score": "Predicted-class score",
    "imputed_feature_count": "Imputed features",
    "policy_action": "Policy action",
    "final_action": "Final action",
    "enforcement": "Enforcement",
}
PREVIEW_ROWS = 20
IP_MODE_OPTIONS = {
    None: "No synthetic IPs",
    services.SYNTHETIC_SINGLE: "Single synthetic host (192.0.2.10)",
    services.SYNTHETIC_UNIQUE: "Unique synthetic sources",
}
IP_MODE_HELP = {
    None: "Records keep no source IP. The simulated IPS cannot identify a source to block, so "
          "these records are sent to **REVIEW**.",
    services.SYNTHETIC_SINGLE: "Every record shares the documentation address **192.0.2.10**. This "
          "demonstrates repeat-offender blocking: once that host is blocked, its later records are "
          "blocked by the existing rule.",
    services.SYNTHETIC_UNIQUE: "Each record gets its own documentation address (192.0.2.1, 192.0.2.2, ... "
          "then 2001:db8::/32), assigned by row position. Addresses are unique **within this batch "
          "only** - a later batch reuses them and may hit existing blocks.",
}


def _expected_input():
    with st.expander("Expected CSV input", expanded=False):
        st.markdown(
            "- The **77 model feature columns** (any order; spaces around names are ignored).\n"
            "- Optional **`Label`** - ground truth, shown for comparison only (never a model input).\n"
            "- Optional **`source_ip`** - passed to the simulated IPS, never to the model.\n"
            "- Optional **`record_id`** - kept with each result.\n"
            "- Raw CIC-IDS2017 files are supported, including their duplicated "
            "**`Fwd Header Length`** column - but only if both copies are identical in every row.\n"
            f"- Limits: **{services.MAX_UPLOAD_BYTES // (1024 * 1024)} MB** and "
            f"**{services.MAX_RECORDS:,} records**.\n"
            "- Every row must have as many fields as the header; truncated rows and repeated header "
            "rows are rejected, never repaired.\n"
            "- Feature values must be numbers. An **empty cell** or **NaN** is a missing value and "
            "**Infinity** is accepted (both are imputed, as in training); other text such as "
            "`NA`, `null` or `None` is rejected. A file with any invalid row is **not processed** "
            "at all - the CSV line numbers are listed.")


def _limitations():
    with st.expander("Limitations of this simulation"):
        st.markdown(
            "- Academic simulation, **not a production firewall**: no real firewall or "
            "operating-system blocking happens; the blocklist exists only in this session's memory.\n"
            "- Malicious and class scores are **uncalibrated** model scores, not probabilities.\n"
            "- The model knows only its **12 classes**. Unseen attacks such as PortScan, DDoS and Bot "
            "may be classified as a known class or as BENIGN.\n"
            "- CIC-IDS2017 (as used here) has **no source IPs**. Synthetic IPs are documentation "
            "addresses, not real CIC-IDS2017 sources.\n"
            "- Unique synthetic IPs are unique within one batch, not across batches; reusing them in a "
            "later batch can trigger existing blocklist rules.")


def _choose_ip_mode(columns):
    """Show the synthetic-IP choice only when the CSV has no source_ip column."""
    if services.SOURCE_IP_COLUMN in columns:
        st.info("This CSV has its own **source_ip** column. Those values are used and take priority; "
                "no synthetic addresses are assigned.")
        return None
    mode = st.radio("Source IP handling (the CSV has no source_ip column)",
                    options=list(IP_MODE_OPTIONS), format_func=IP_MODE_OPTIONS.get,
                    key="traffic_ip_mode", horizontal=True)
    st.caption(IP_MODE_HELP[mode] + (" Generated addresses are **synthetic documentation "
                                     "addresses**." if mode else ""))
    return mode


def _show_validation(prepared):
    removed = ", ".join(prepared.removed_columns) or "none"
    st.success(f"Valid: **{prepared.record_count:,} records** with the 77 model features. "
               f"Non-feature columns removed from the model input: {removed}.")
    for note in prepared.notes:
        (st.warning if "SYNTHETIC" in note or "REVIEW" in note else st.info)(note)


def _process(prepared, fingerprint):
    """Run the existing IPS once. Only a successful batch is stored."""
    state = st.session_state
    try:
        processed = services.process_batch(state.ips, prepared)
    except services.CSVValidationError as error:     # rejected before any processing (safe message)
        st.error(f"The batch was not processed: {error}")
        return
    except Exception:
        # Not an input problem, so it is a defect or environment failure. It is
        # NOT hidden: the full traceback goes to the terminal (developer); the
        # browser gets a safe message without internal details or values.
        services.logger.exception("Unexpected error while processing a batch")
        st.error("Processing failed; no result was stored and the session blocklist was not changed. "
                 "An unexpected internal error occurred - technical details are in the terminal "
                 "running Streamlit.")
        return
    state.processed_batches.append(processed)
    state.last_batch = processed
    state.traffic_fingerprints[fingerprint] = state.traffic_fingerprints.get(fingerprint, 0) + 1
    st.success(f"Processed {len(processed.outcomes):,} records (run `{processed.run_id}`). "
               "Events have **not** been logged - use the logging button below if you want to keep them.")


def _log_batch(run_id):
    """Button callback: log exactly the batch that was displayed (identified by run_id)."""
    state = st.session_state
    processed = state.get("last_batch")
    if processed is None or processed.run_id != run_id:
        state.traffic_log_message = ("error", "The displayed batch changed before logging; nothing was logged.")
        return
    try:
        batch_id = services.log_processed_batch(processed, state.log_tracker, state.db_path)
    except services.DuplicateLoggingError as error:
        state.traffic_log_message = ("warning", f"Not logged again: {error}")
    except EventStoreError:                          # raw message can contain file paths
        services.logger.exception("Event logging failed (database error)")
        state.traffic_log_message = (
            "error", "Logging failed; the batch was NOT logged and can be retried. The event database "
                     "could not be written - it may be missing, locked by another program, read-only "
                     "or incompatible. Technical details are in the terminal running Streamlit.")
    except EventValidationError:                     # raw message can contain record values
        services.logger.exception("Event logging failed (event validation)")
        state.traffic_log_message = (
            "error", "Logging failed; the batch was NOT logged and can be retried. The results did "
                     "not pass the event log's consistency checks. Technical details are in the "
                     "terminal running Streamlit.")
    else:
        state.traffic_log_message = (
            "success", f"{len(processed.outcomes):,} events were logged to the event database (batch ID "
                       f"`{batch_id}`). They are now available on the **Security Event Logs** page.")


def _logging_control(processed):
    """Explicit, user-initiated logging of the displayed batch."""
    state = st.session_state
    st.markdown("**Event logging**")
    message = state.pop("traffic_log_message", None)
    if message:
        getattr(st, message[0])(message[1])
    logged_batch_id = state.log_tracker.batch_id_for(processed.run_id)
    if logged_batch_id is not None:
        st.info(f"This batch is logged (batch ID `{logged_batch_id}`). It cannot be logged twice.")
    st.button("Log this batch to the event database", key="traffic_log_batch",
              disabled=logged_batch_id is not None, on_click=_log_batch, args=(processed.run_id,))
    st.caption(f"Writes the {len(processed.outcomes):,} results of run `{processed.run_id[:8]}` to "
               f"{services.database_location(state.db_path)} in one transaction. Nothing is logged "
               "automatically.")


def _summary_metrics(processed):
    summary = services.batch_summary(processed)
    st.markdown("**Policy decision (Day 8)** - what the model and policy concluded per record")
    total, p_allow, p_block, p_review = st.columns(4)
    total.metric("Records processed", summary["records"])
    p_allow.metric("Policy ALLOW", summary["policy_actions"]["ALLOW"])
    p_block.metric("Policy BLOCK", summary["policy_actions"]["BLOCK"])
    p_review.metric("Policy REVIEW", summary["policy_actions"]["REVIEW"])
    st.markdown("**Final action (Day 9)** - what the simulated IPS did after IP enforcement")
    f_allow, f_block, f_review, spacer = st.columns(4)
    f_allow.metric("Final ALLOW", summary["final_actions"]["ALLOW"])
    f_block.metric("Final BLOCK", summary["final_actions"]["BLOCK"])
    f_review.metric("Final REVIEW", summary["final_actions"]["REVIEW"])
    st.markdown("**Simulated IP enforcement**")
    new, existing, no_ip, differs = st.columns(4)
    new.metric("Newly blocked source IPs", summary["newly_blocked_ips"])
    existing.metric("Blocked by existing rules", summary["blocked_by_existing_rule"])
    no_ip.metric("Without a valid source IP", summary["without_valid_source_ip"])
    differs.metric("Final differs from policy", summary["policy_differs_from_final"])
    st.caption("A policy BLOCK can become a final REVIEW (invalid or protected source IP). A record from "
               "an already-blocked IP gets final BLOCK even if its own policy decision is ALLOW or REVIEW.")


def _results_table(processed):
    table = services.outcomes_table(processed)
    columns = [c for c in RESULT_COLUMNS if c in table.columns]
    shown = table[columns].rename(columns=RESULT_COLUMNS)
    st.markdown(f"**Results** (first {min(PREVIEW_ROWS, len(shown))} of {len(shown):,} records)")
    st.dataframe(services.safe_table(shown.head(PREVIEW_ROWS)), hide_index=True, width="stretch")
    st.caption("Scores are **uncalibrated** model scores (0-1), not probabilities.")
    with st.expander(f"Show all {len(shown):,} records and every policy field"):
        st.dataframe(services.safe_table(table), hide_index=True, width="stretch")
        st.download_button("Download results as CSV", data=services.export_csv(table),
                           file_name=f"traffic_results_{processed.run_id[:8]}.csv", mime="text/csv",
                           key=f"download_{processed.run_id}")


def _charts(processed, known_classes):
    class_col, action_col = st.columns(2)
    with class_col:
        st.markdown("**Predicted classes**")
        counts = services.predicted_class_counts(processed)
        st.bar_chart(pd.DataFrame({"Predicted class": list(counts), "Records": list(counts.values())}),
                     x="Predicted class", y="Records", color="#f9a825", horizontal=True)
    with action_col:
        st.markdown("**Policy action vs. final action**")
        st.bar_chart(services.action_comparison_frame(processed), x="action", y="records",
                     color="stage", stack=False, x_label="Action", y_label="Records")

    comparison = services.label_comparison(processed, known_classes)
    if comparison is not None:
        st.markdown("**Supplied label vs. predicted class**")
        st.caption("Only meaningful if the supplied labels are trustworthy and belong to the model's 12 "
                   f"classes. {comparison['matching_records']:,} of {comparison['comparable_records']:,} "
                   "comparable records match.")
        if comparison["labels_outside_model_classes"]:
            st.warning("Labels outside the model's classes (the model can never predict these): "
                       + ", ".join(comparison["labels_outside_model_classes"]))
        st.dataframe(services.safe_table(comparison["crosstab"]), width="stretch")   # labels = row index


def _history():
    st.subheader("Session history")
    history = services.session_history_table(st.session_state.processed_batches)
    if history.empty:
        st.caption("No batches processed in this session yet.")
        return
    st.dataframe(services.safe_table(history), hide_index=True, width="stretch")
    st.caption("Kept in memory for this browser session only. Logging to the SQLite event log is a "
               "separate step.")


def render():
    st.title("Traffic Analysis")
    st.caption("Upload flow records -> validate -> process with the simulated IPS -> inspect the results")
    state = st.session_state
    if state.get("ips") is None:
        st.error("The prediction engine is not available, so traffic cannot be processed.")
        return
    state.setdefault("processed_batches", [])
    state.setdefault("traffic_fingerprints", {})
    st.warning("**Academic simulation** - nothing is blocked for real. Scores are uncalibrated.")
    _expected_input()

    st.subheader("1. Upload")
    upload = st.file_uploader("CSV file with flow records", type=["csv"], key="traffic_upload")
    if upload is None:
        st.info("Upload a CSV file to begin. Previously processed batches stay in this session.")
    else:
        data = upload.getvalue()
        st.subheader("2. Validate")
        try:
            columns = services.csv_header_columns(data)
        except services.CSVValidationError as error:
            st.error(f"The file cannot be used: {error}")
            columns = None
        if columns is not None:
            mode = _choose_ip_mode(columns)
            try:
                prepared = services.validate_csv(data, state.ips.engine.feature_columns,
                                                 synthetic_ip_mode=mode, engine=state.ips.engine)
            except services.CSVValidationError as error:
                st.error(f"The file cannot be used: {error}")
                prepared = None
            if prepared is not None:
                _show_validation(prepared)
                st.subheader("3. Process")
                fingerprint = hashlib.sha256(data + str(mode).encode()).hexdigest()
                if st.button("Process batch", type="primary", key="traffic_process"):
                    _process(prepared, fingerprint)
                # Shown after the button, so the count is already updated on the click's own run
                times = state.traffic_fingerprints.get(fingerprint, 0)
                if times:
                    st.info(f"This file (with this IP option) has been processed {times} time(s) in "
                            "this session. Processing it again creates a new, separate run that uses the "
                            "current blocklist.")

    processed = state.get("last_batch")
    if processed is not None:
        st.divider()
        st.subheader("4. Inspect the latest batch")
        st.caption(f"Run `{processed.run_id}` - processed at "
                   f"{processed.processed_at:%Y-%m-%d %H:%M:%S} UTC - source IPs: "
                   f"{processed.prepared.ip_origin}")
        _summary_metrics(processed)
        _logging_control(processed)
        _results_table(processed)
        _charts(processed, state.ips.engine.classes)

    st.divider()
    _history()
    _limitations()
