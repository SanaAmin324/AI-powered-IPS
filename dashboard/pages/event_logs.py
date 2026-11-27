"""Security Event Logs page (Day 11): the persistent SQLite event history.

* Reads the Day 10 event store through short-lived service calls; no
  connection is cached and the database is never created by viewing the page
  (services.database_exists() is checked first).
* Filtering, counting and pagination use count_events()/query_events() with
  limit/offset - the full table is never loaded. Charts use statistics() and
  COUNT queries only.
* Read-only: nothing is logged automatically, historical events are never
  changed and the session blocklist is not touched.
"""

from datetime import timedelta

import pandas as pd
import streamlit as st

from dashboard import services
from src.database.event_store import DEFAULT_DB_PATH, EventStoreError

ALL = "All"
FILTER_DEFAULTS = {
    "ev_final_action": ALL, "ev_policy_action": ALL, "ev_class": ALL, "ev_enforcement": ALL,
    "ev_ip": "", "ev_use_dates": False, "ev_page": 1,
}
TABLE_COLUMNS = {
    "event_id": "Event ID",
    "logged_at": "Logged at (UTC)",
    "record_id": "Record ID",
    "source_ip": "Source IP",
    "predicted_class": "Predicted class",
    "malicious_score": "Malicious score",
    "policy_action": "Policy action",
    "final_action": "Final action",
    "enforcement": "Enforcement",
}
ACTION_COLORS = {"ALLOW": "#2e7d32", "BLOCK": "#c62828", "REVIEW": "#f9a825"}


def _ip_label(ip):
    return "missing (no valid source IP)" if ip is None else services.label_ip(ip)


def _clear_filters():
    for key, value in FILTER_DEFAULTS.items():
        st.session_state[key] = value


# -- database overview ----------------------------------------------------------

def _database_overview(db_path):
    st.subheader("Event database")
    if not services.database_exists(db_path):
        st.info(f"No event database exists yet ({services.database_location(db_path)}). It is created "
                "when the first processed batch is logged. Viewing this page does not create it.")
        return None
    try:
        stats = services.get_statistics(db_path)
    except EventStoreError:
        services.logger.exception("Event logs: statistics could not be read")
        st.error(services.database_error_message("The event database could not be read"))
        return None
    st.caption(f"Database: {services.database_location(db_path)} - available")
    total, distinct, no_ip = st.columns(3)
    total.metric("Logged events (all time)", stats["total_events"])
    distinct.metric("Distinct source IPs", stats["distinct_source_ips"])
    no_ip.metric("Events without a valid IP", stats["events_without_valid_source_ip"])
    st.markdown("**Final action (all events)**")
    columns = st.columns(3)
    for column, action in zip(columns, services.ACTION_NAMES):
        column.metric(f"Final {action}", stats["by_final_action"][action])
    st.markdown("**Policy action (all events)**")
    columns = st.columns(3)
    for column, action in zip(columns, services.ACTION_NAMES):
        column.metric(f"Policy {action}", stats["by_policy_action"][action])
    if stats["total_events"]:
        st.caption(f"Earliest logged: {stats['first_logged_at']} - latest logged: {stats['last_logged_at']}. "
                   "These are **logging** times (UTC), not the original traffic capture times.")
    else:
        st.info("The event database exists but contains no events yet.")
    return stats


def _global_charts(db_path, stats):
    if not stats or not stats["total_events"]:
        return
    over_time_col, classes_col = st.columns(2)
    with over_time_col:
        st.markdown("**Events over time (all events, by logging time)**")
        try:
            frame = services.activity_over_time(db_path)
        except EventStoreError:
            services.logger.exception("Event logs: activity could not be read")
            st.error(services.database_error_message("Activity could not be read"))
        else:
            frame = frame.rename(columns={f"final_{a}": a for a in services.ACTION_NAMES})
            st.bar_chart(frame, x="bucket_start", y=list(services.ACTION_NAMES),
                         color=[ACTION_COLORS[a] for a in services.ACTION_NAMES],
                         x_label="Logging time (UTC)", y_label="Events")
    with classes_col:
        st.markdown("**Most frequent predicted classes (all events)**")
        classes = {k: v for k, v in stats["by_predicted_class"].items() if v}
        top = dict(sorted(classes.items(), key=lambda i: (-i[1], i[0]))[:8])
        st.bar_chart(pd.DataFrame({"Predicted class": list(top), "Events": list(top.values())}),
                     x="Predicted class", y="Events", color="#f9a825", horizontal=True)


# -- search -----------------------------------------------------------------------

def _filters(classes):
    st.subheader("Search events")
    for key, value in FILTER_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    final_col, policy_col, class_col, enforcement_col = st.columns(4)
    final = final_col.selectbox("Final action", [ALL, *services.ACTION_NAMES], key="ev_final_action")
    policy = policy_col.selectbox("Policy action", [ALL, *services.ACTION_NAMES], key="ev_policy_action")
    predicted = class_col.selectbox("Predicted class", [ALL, *classes], key="ev_class")
    enforcement = enforcement_col.selectbox("Enforcement", [ALL, *services.ENFORCEMENT_CODES],
                                            key="ev_enforcement")
    ip_col, dates_col, clear_col = st.columns([2, 2, 1])
    ip_text = ip_col.text_input("Source IP (exact address)", key="ev_ip", placeholder="e.g. 192.0.2.10")
    use_dates = dates_col.checkbox("Filter by logging date (UTC)", key="ev_use_dates")
    clear_col.button("Clear filters", on_click=_clear_filters, key="ev_clear")

    start = end = None
    if use_dates:
        today = pd.Timestamp.now(tz="UTC").date()
        from_col, to_col = st.columns(2)
        start_date = from_col.date_input("From (inclusive)", value=today - timedelta(days=7), key="ev_from")
        end_date = to_col.date_input("To (inclusive)", value=today, key="ev_to")
        try:
            start, end = services.date_range_to_utc(start_date, end_date)
        except ValueError as error:
            st.error(f"Invalid date range: {error}")
            return None
    filters = {
        "start": start, "end": end,
        "final_action": None if final == ALL else final,
        "policy_action": None if policy == ALL else policy,
        "predicted_class": None if predicted == ALL else predicted,
        "enforcement": None if enforcement == ALL else enforcement,
        "source_ip": ip_text.strip() or None,
    }
    st.caption("Filters are applied by the event store's own query interface. Record IDs cannot be "
               "searched: the Day 10 store has no record ID filter.")
    return filters


def _invalid_filter_message(filters):
    """Safe text for a filter the event store rejected (its message can quote the typed value)."""
    if filters.get("source_ip"):
        return ("Invalid filter: the source IP must be one valid IPv4 or IPv6 address, for example "
                "192.0.2.10 or 2001:db8::1.")
    return "Invalid filter: check the selected filter values and try again."


def _results(db_path, filters):
    size_col, order_col = st.columns(2)
    page_size = size_col.selectbox("Events per page", list(services.EVENT_PAGE_SIZES), key="ev_page_size")
    order_label = order_col.selectbox("Order", ["Newest first", "Oldest first"], key="ev_order")
    order = "desc" if order_label == "Newest first" else "asc"
    try:
        total = services.count_events(db_path, **filters)
    except ValueError:
        st.error(_invalid_filter_message(filters))
        return
    except EventStoreError:
        services.logger.exception("Event logs: the search (count) failed")
        st.error(services.database_error_message("The search failed"))
        return
    pages = max(1, -(-total // page_size))
    if st.session_state.get("ev_page", 1) > pages:             # clamp before the widget exists
        st.session_state.ev_page = pages
    page = st.number_input(f"Page (of {pages})", min_value=1, max_value=pages, step=1, key="ev_page")
    try:
        result = services.event_page(db_path, filters, page=page, page_size=page_size, order=order)
    except ValueError:
        st.error(_invalid_filter_message(filters))
        return
    except EventStoreError:
        services.logger.exception("Event logs: the search failed")
        st.error(services.database_error_message("The search failed"))
        return

    st.markdown(f"**{result['total']:,} matching event(s)** - page {result['page']} of {result['pages']}")
    if not result["rows"]:
        st.info("No logged events match the current filters.")
        return
    table = pd.DataFrame(result["rows"])[list(TABLE_COLUMNS)]
    table["source_ip"] = [_ip_label(ip) for ip in table["source_ip"]]
    table["predicted_class"] = table["predicted_class"].fillna("(invalid input)")
    # "(none)" rather than "-": a lone "-" would be neutralised to "'-" by safe_table().
    # pd.isna(): pandas stores a missing record ID in this column as NaN, not None.
    table["record_id"] = [("(none)" if not isinstance(r, (str, int, tuple)) and pd.isna(r) else str(r))
                          for r in table["record_id"]]
    st.dataframe(services.safe_table(table.rename(columns=TABLE_COLUMNS)), hide_index=True, width="stretch")
    st.caption("**Policy action** = the Day 8 decision for the record; **final action** = what the simulated "
               "IPS did (an existing IP block can turn ALLOW into BLOCK). Malicious scores are uncalibrated.")
    _event_details(result["rows"])
    _filtered_charts(db_path, filters)


def _event_details(rows):
    with st.expander("Inspect a logged event", expanded=False):
        by_id = {row["event_id"]: row for row in rows}
        event_id = st.selectbox("Event on this page", list(by_id), key="ev_detail",
                                format_func=lambda i: f"Event {i} - {by_id[i]['final_action']} - "
                                                      f"{_ip_label(by_id[i]['source_ip'])}")
        event = by_id[event_id]
        left, middle, right = st.columns(3)
        score = lambda v: "-" if v is None else f"{v:.3f}"          # noqa: E731
        with left:
            st.markdown("**Event**")
            st.markdown(f"- Event ID: **{event['event_id']}**\n- Batch ID: `{event['batch_id']}`\n"
                        f"- Position in batch: {event['position']}\n- Logged at: {event['logged_at']} (UTC)\n"
                        f"- Record ID: {'-' if event['record_id'] is None else event['record_id']}\n"
                        f"- Simulated: {'yes' if event['simulated'] else 'no'}")
        with middle:
            st.markdown("**Model and policy**")
            flags = ", ".join(event["policy_warning_flags"]) or "none"
            st.markdown(f"- Predicted class: **{event['predicted_class'] or '(invalid input)'}**\n"
                        f"- Binary label: {event['binary_label'] or '-'}\n"
                        f"- Malicious score: {score(event['malicious_score'])}\n"
                        f"- Predicted-class score: {score(event['predicted_class_score'])}\n"
                        f"- Imputed features: {'-' if event['imputed_feature_count'] is None else event['imputed_feature_count']}\n"
                        f"- Policy action: **{event['policy_action']}**"
                        + (f" (priority **{event['policy_priority']}**)" if event["policy_priority"] else "")
                        + f"\n- Policy reason: `{event['policy_primary_reason']}`\n"
                        f"- Warning flags: {flags}\n- Policy version: {event['policy_version']}")
            st.info(services.safe_explanation(event["policy_primary_reason"], event["policy_explanation"]))
            if event["policy_error"]:
                st.error(f"Input error: {services.safe_input_error(event['policy_error'])}")
        with right:
            st.markdown("**Simulated enforcement**")
            lines = [f"- Final action: **{event['final_action']}**",
                     f"- Enforcement: `{event['enforcement']}`",
                     f"- Source IP: **{_ip_label(event['source_ip'])}**"]
            if event["source_ip"] is not None:
                lines.append(f"- IP version: IPv{event['source_ip_version']}")
            if event["source_ip_error"]:
                lines.append(f"- IP error: {services.safe_ip_error(event['source_ip_error'])}")
            lines.append(f"- Policy wanted a block: {'yes' if event['policy_wanted_block'] else 'no'}")
            if event["block_trigger_count"] is not None:
                lines += [f"- Block triggers (at logging): {event['block_trigger_count']}",
                          f"- Records dropped (at logging): {event['block_dropped_count']}",
                          f"- Blocked at: {event['block_blocked_at']}",
                          f"- Block expires: {event['block_expires_at'] or 'never (until unblocked)'}"]
            st.markdown("\n".join(lines))
        if event["source_ip"] is not None and services.is_documentation_ip(event["source_ip"]):
            st.caption("This is a documentation-range address, typically a synthetic demo address. The Day 10 "
                       "schema does not record whether an IP came from the CSV or a synthetic mode.")


def _filtered_charts(db_path, filters):
    st.markdown("**Statistics for the current search** (not the whole database)")
    try:
        breakdown = services.filtered_breakdown(db_path, filters, services.metadata_summary()["classes"])
    except ValueError:
        st.error(_invalid_filter_message(filters))
        return
    except EventStoreError:
        services.logger.exception("Event logs: filtered statistics failed")
        st.error(services.database_error_message("Statistics could not be calculated"))
        return
    actions_col, enforcement_col = st.columns(2)
    with actions_col:
        rows = [{"stage": stage, "action": action, "events": breakdown[key][action]}
                for stage, key in (("Policy action", "policy_actions"), ("Final action", "final_actions"))
                for action in services.ACTION_NAMES if action in breakdown[key]]
        st.bar_chart(pd.DataFrame(rows), x="action", y="events", color="stage", stack=False,
                     x_label="Action", y_label="Events")
    with enforcement_col:
        used = {k: v for k, v in breakdown["enforcement"].items() if v}
        st.bar_chart(pd.DataFrame({"Enforcement": list(used), "Events": list(used.values())}),
                     x="Enforcement", y="Events", color="#f9a825", horizontal=True)


# -- logging workflow and education -------------------------------------------------

def _logging_status():
    st.subheader("Event logging in this session")
    st.info("Events are **not** logged automatically. The dashboard does not yet provide a control for "
            "writing a processed batch to this database; until one is added, this page only reads the "
            "existing event history. (Duplicate protection already exists in the logging service: a "
            "processed run can be written at most once.)")
    status = services.session_logging_status(st.session_state.get("processed_batches"),
                                             st.session_state.get("log_tracker"))
    if status.empty:
        st.caption("No batches have been processed in this session.")
    else:
        st.dataframe(services.safe_table(status), hide_index=True, width="stretch")


def _education():
    with st.expander("About security events"):
        st.markdown(
            "- A **security event** is the stored outcome of one processed flow record: the model's "
            "prediction, the Day 8 policy decision and the Day 9 simulated enforcement result.\n"
            "- **Policy action vs. final action:** the policy decides per record; the final action is what "
            "the simulated IPS did after checking the source IP.\n"
            "- **ALLOW** means no known attack pattern triggered a block or review - it does not prove the "
            "traffic is safe.\n"
            "- **BLOCK** may be caused by an existing simulated block on the source IP, not by this "
            "record's own prediction.\n"
            "- **REVIEW** records need further inspection (weak evidence, data problems, suspicious scores, "
            "invalid or missing IPs).\n"
            "- **Logged times** are when an event was written to the database, not when the traffic was "
            "captured (the dataset has no capture times).\n"
            "- **Documentation IPs** (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24, 2001:db8::/32) are "
            "not real network sources.\n"
            "- The **SQLite event history is persistent** across sessions; the **session blocklist is "
            "not** - it lives only in memory for one browser session.")


def render():
    st.title("Security Event Logs")
    st.caption("Persistent SQLite history of logged IPS outcomes - read-only")
    st.warning("**Academic simulation** - not a production SIEM or firewall. Scores are uncalibrated.")
    db_path = st.session_state.get("db_path", str(DEFAULT_DB_PATH))
    stats = _database_overview(db_path)
    _global_charts(db_path, stats)
    if stats is not None and stats["total_events"]:
        st.divider()
        filters = _filters(services.metadata_summary()["classes"])
        if filters is not None:
            _results(db_path, filters)
    st.divider()
    _logging_status()
    _education()
