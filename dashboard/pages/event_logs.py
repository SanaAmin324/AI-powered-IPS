"""Security Event Logs page (Day 11): the persistent SQLite event history.

* Reads the Day 10 event store through short-lived service calls; no
  connection is cached and the database is never created by viewing the page
  (services.database_exists() is checked first).
* Filtering, counting and pagination use count_events()/query_events() with
  limit/offset - the full table is never loaded. Charts use statistics() and
  COUNT queries only.
* Read-only: nothing is logged automatically, historical events are never
  changed and the session blocklist is not touched.
* Design: shared ShabGard components from dashboard/ui.py. Stored text
  (e.g. uploaded record IDs) is HTML-escaped with ui.esc(), never shown as Markdown.
"""

from datetime import timedelta

import pandas as pd
import streamlit as st

from dashboard import services, ui
from dashboard.pages.overview import activity_source, activity_spec    # same activity chart as Overview
from dashboard.pages.traffic_analysis import action_spec               # same policy-vs-final chart
from dashboard.ui import esc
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
TOP_CLASSES = 8
NO_CLASS = "(invalid input)"
SIMULATION_NOTICE = ("Academic simulation,", "not a production SIEM or firewall. No real traffic is blocked. "
                     "Scores are uncalibrated model scores.")

# Page-specific layout. Must not contain "<" (st.html's sanitiser drops such <style> elements).
PAGE_CSS = """
.st-key-ev_hero { padding: 1.5rem 2rem 3.9rem; }
.st-key-ev_hero h1 { font-size: clamp(2.2rem, 3.8vw, 3.1rem); line-height: 1.04; letter-spacing: -.035em; }
.st-key-ev_hero .aiips-lede { margin: 0; max-width: 54ch; font-size: .98rem; }
.st-key-ev_hero .aiips-notice { margin: .4rem 0; }
.st-key-ev_panel_summary { position: relative; z-index: 3; width: calc(100% - 3.2rem) !important; margin: -3.4rem 1.6rem 0; }

.st-key-ev_panel_session .aiips-notice { margin-top: .9rem; }

.ev-bar { margin: .6rem 0 0; grid-template-columns: minmax(0,1fr) minmax(0,2.7fr) minmax(0,1fr) minmax(0,1fr); box-shadow: none;
  border: 1px solid var(--aiips-rule); }
.ev-more { margin: 1.1rem 0 .2rem; }
.ev-more h4 { margin: 0; padding: 0; font: 600 .98rem/1.3 var(--aiips-display); color: var(--aiips-ink); }
.ev-more p { margin: .1rem 0 .7rem; font-size: .82rem; color: var(--aiips-muted); }
.ev-figures { display: flex; flex-wrap: wrap; gap: .8rem 1.8rem; }
.ev-figure { display: flex; flex-direction: column; align-items: flex-start; gap: .4rem; color: var(--aiips-ink); }

.ev-code { font: 500 .78rem/1.45 ui-monospace, "Cascadia Mono", Consolas, monospace; color: var(--aiips-ink); background: var(--aiips-cool);
  border-radius: .35rem; padding: .12rem .38rem; overflow-wrap: anywhere; }
.ev-steps { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 1.6rem; margin-top: .3rem; }
.ev-step { min-width: 0; }
.ev-step-top { display: flex; align-items: center; gap: .6rem; margin-bottom: .8rem; }
.ev-step-top h4 { margin: 0; padding: 0; font: 600 .95rem/1.2 var(--aiips-display); color: var(--aiips-ink); }
.ev-dot { flex: none; display: grid; place-items: center; width: 1.9rem; height: 1.9rem; border-radius: 50%;
  background: #FBEBCB; color: var(--aiips-cobalt-deep); font: 600 .88rem/1 var(--aiips-display); }
.ev-step-top::after { content: ""; flex: 1 1 auto; height: 2px; margin-right: -1rem; border-radius: 2px;
  background: linear-gradient(90deg, var(--aiips-cobalt), var(--aiips-turquoise)); }
.ev-step:last-child .ev-step-top::after { display: none; }
.ev-lead { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; min-height: 1.9rem; margin: 0 0 .5rem;
  font: 600 1.15rem/1.3 var(--aiips-display); color: var(--aiips-ink); overflow-wrap: anywhere; }
.ev-lead i { flex: none; width: 11px; height: 11px; border-radius: 3px; background: var(--c); }
.ev-steps .ev-fields { margin: 0; padding: 0; }
.ev-fields > div { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .15rem 1rem; padding: .42rem 0;
  border-top: 1px solid var(--aiips-rule); }
.ev-fields dt { font-size: .82rem; font-weight: 400; color: var(--aiips-muted); }
.ev-fields dd { margin: 0; min-width: 0; font-size: .88rem; font-weight: 600; color: var(--aiips-ink); overflow-wrap: anywhere; }
.ev-fields dd small { font-size: .78rem; font-weight: 500; color: var(--aiips-muted); }
.ev-why { margin: .6rem 0 0; padding: .7rem .85rem; border-radius: .7rem; background: #F8F2E4; font-size: .86rem; line-height: 1.5;
  color: var(--aiips-ink); overflow-wrap: anywhere; }

.ev-bars { display: grid; gap: .85rem; margin: .5rem 0 .3rem; padding: 0; }
.ev-row-top { display: flex; justify-content: space-between; align-items: baseline; gap: .8rem; margin-bottom: .3rem; }
.ev-row-top span { font-size: .86rem; color: var(--aiips-ink); overflow-wrap: anywhere; }
.ev-row-top b { font: 600 1rem/1 var(--aiips-display); color: var(--aiips-ink); font-variant-numeric: tabular-nums; }
.ev-track { height: 10px; border-radius: 5px; background: #ECE5D6; overflow: hidden; }
.ev-track i { display: block; height: 100%; min-width: 4px; border-radius: 5px; background: var(--c); width: var(--w);
  transform-origin: left; }

@media (max-width: 1100px) {
  .ev-bar { grid-template-columns: repeat(3, minmax(0,1fr)); }
  .ev-bar .aiips-stat-mixcell { grid-column: span 3; }
  .st-key-ev_filters [data-testid="stColumn"] { min-width: calc(50% - 1rem); }
}
@media (max-width: 900px) {
  .ev-steps { grid-template-columns: minmax(0,1fr); }
  .ev-step-top::after { margin-right: 0; }
}
@media (max-width: 640px) {
  .st-key-ev_hero { padding: 1.3rem 1.2rem 3.6rem; }
  .st-key-ev_panel_summary { width: calc(100% - 1rem) !important; margin: -3.1rem .5rem 0; }
  .ev-bar { grid-template-columns: minmax(0,1fr); }
  .ev-bar .aiips-stat-mixcell { grid-column: auto; }
  .st-key-ev_filters [data-testid="stColumn"] { min-width: 100%; }
}
"""


def _ip_label(ip):
    return "missing (no valid source IP)" if ip is None else services.label_ip(ip)


def _clear_filters():
    for key, value in FILTER_DEFAULTS.items():
        st.session_state[key] = value


def _score(value):
    return "-" if value is None else f"{value:.3f}"


# -- builders (pure; every dynamic value escaped) ---------------------------------------

def summary_bar(stats):
    """The figures to read first. Same values as services.get_statistics()."""
    return ui.stat_bar([
        ui.stat_cell("Logged events (all time)", stats["total_events"], "all sessions", tone="cobalt", delay_ms=150),
        ui.mix_cell("Final action (all events)", stats["by_final_action"], stats["total_events"], stat_prefix="Final "),
        ui.stat_cell("Distinct source IPs", stats["distinct_source_ips"], "valid addresses", delay_ms=450),
        ui.stat_cell("Events without a valid IP", stats["events_without_valid_source_ip"], "missing or invalid",
                     delay_ms=550),
    ], "ev-bar")


def policy_figures(stats):
    figures = "".join(
        f'<div class="ev-figure">{ui.chip(a)}{ui.numeral(stats["by_policy_action"][a], f"Policy {a}", size="md")}</div>'
        for a in services.ACTION_NAMES)
    return ('<div class="ev-more"><h4>Policy action (all events)</h4><p>What the policy decided per record, before '
            f'simulated IP enforcement.</p><div class="ev-figures">{figures}</div></div>')


def count_bars(counts, label):
    """Horizontal bars with the full name and the exact count above each bar."""
    largest = max(counts.values(), default=0) or 1
    rows = "".join(
        f'<div role="listitem" data-bar="{esc(name)}" data-count="{count}"><div class="ev-row-top"><span>{esc(name)}</span>'
        f'<b>{count:,}</b></div><div class="ev-track" aria-hidden="true"><i class="aiips-grow" style="--c:{ui.COBALT};'
        f'--w:{100 * count / largest:.1f}%;--rise:{i * 90}ms"></i></div></div>'
        for i, (name, count) in enumerate(counts.items()))
    return f'<div class="ev-bars" role="list" aria-label="{esc(label)}">{rows}</div>'


def event_steps(event):
    """Every stored field of one event as three steps. Record IDs are uploaded text."""
    def code(text):
        return f'<code class="ev-code">{esc(text)}</code>'

    def step(number, title, lead, rows, after=""):
        fields = "".join(f'<div data-field="{esc(name)}"><dt>{esc(name)}</dt><dd>{value}</dd></div>' for name, value in rows)
        return (f'<div class="ev-step" role="listitem"><div class="ev-step-top"><span class="ev-dot" aria-hidden="true">{number}'
                f'</span><h4>{title}</h4></div><div class="ev-lead">{lead}</div><dl class="ev-fields">{fields}</dl>{after}</div>')

    first = step(1, "Event", f'<span>Event {esc(event["event_id"])}</span>', [
        ("Event ID", esc(event["event_id"])),
        ("Batch ID", code(event["batch_id"])),
        ("Position in batch", esc(event["position"])),
        ("Logged at", f'{esc(event["logged_at"])} (UTC)'),
        ("Record ID", "-" if event["record_id"] is None else esc(event["record_id"])),
        ("Simulated", "yes" if event["simulated"] else "no")])

    predicted = event["predicted_class"] or NO_CLASS
    family = ui.class_family(event["predicted_class"] or services.INVALID_CLASS_LABEL)
    imputed = event["imputed_feature_count"]
    priority = f' <small>(priority {esc(event["policy_priority"])})</small>' if event["policy_priority"] else ""
    second = step(2, "Model and policy", f'<i style="--c:{ui.FAMILY_COLORS[family]}" aria-hidden="true"></i>'
                                         f'<span>{esc(predicted)}</span>', [
        ("Predicted class", esc(predicted)),
        ("Binary label", esc(event["binary_label"] or "-")),
        ("Malicious score", esc(_score(event["malicious_score"]))),
        ("Predicted-class score", esc(_score(event["predicted_class_score"]))),
        ("Imputed features", esc("-" if imputed is None else imputed)),
        ("Policy action", ui.chip(event["policy_action"]) + priority),
        ("Policy reason", code(event["policy_primary_reason"])),
        ("Warning flags", " ".join(code(flag) for flag in event["policy_warning_flags"]) or "none"),
        ("Policy version", esc(event["policy_version"]))],
        f'<p class="ev-why">{esc(services.safe_explanation(event["policy_primary_reason"], event["policy_explanation"]))}</p>')

    rows = [("Final action", ui.chip(event["final_action"])), ("Enforcement", code(event["enforcement"])),
            ("Source IP", esc(_ip_label(event["source_ip"])))]
    if event["source_ip"] is not None:
        rows.append(("IP version", f'IPv{esc(event["source_ip_version"])}'))
    if event["source_ip_error"]:
        rows.append(("IP error", esc(services.safe_ip_error(event["source_ip_error"]))))
    rows.append(("Policy wanted a block", "yes" if event["policy_wanted_block"] else "no"))
    if event["block_trigger_count"] is not None:
        rows += [("Block triggers (at logging)", esc(event["block_trigger_count"])),
                 ("Records dropped (at logging)", esc(event["block_dropped_count"])),
                 ("Blocked at", esc(event["block_blocked_at"])),
                 ("Block expires", esc(event["block_expires_at"] or "never (until unblocked)"))]
    third = step(3, "Simulated enforcement", ui.chip(event["final_action"]), rows)
    return f'<div class="ev-steps" role="list" aria-label="Stored fields of this event">{first}{second}{third}</div>'


# -- database overview ----------------------------------------------------------

def _hero():
    with st.container(key="ev_hero"):
        title, note = st.columns([1.35, 1], gap="small", vertical_alignment="center")
        with title:
            ui.render(ui.eyebrow("Persistent event history"))
            st.title("Security Event Logs")
            ui.render('<p class="aiips-lede"><strong>Read-only</strong> SQLite history of logged IPS outcomes, kept across '
                      'sessions.</p>')
        with note:
            ui.render(ui.notice("simulation", *SIMULATION_NOTICE, tone="dark"))


def _database_overview(db_path):
    with st.container(key="ev_panel_summary"):
        ui.render(ui.panel_heading("Event database", "All sessions · read-only"))
        if not services.database_exists(db_path):
            location = services.database_location(db_path).replace("`", "")
            ui.render(ui.empty_state(f"No event database exists yet ({location}).",
                                     "It is created when the first processed batch is logged. Viewing this page "
                                     "does not create it."))
            return None
        try:
            stats = services.get_statistics(db_path)
        except EventStoreError:
            services.logger.exception("Event logs: statistics could not be read")
            st.error(services.database_error_message("The event database could not be read"))
            return None
        ui.render(summary_bar(stats) + policy_figures(stats))
        if stats["total_events"]:
            st.caption(f"Earliest logged: {stats['first_logged_at']} - latest logged: {stats['last_logged_at']}. "
                       "These are **logging** times (UTC), not the original traffic capture times.")
        else:
            ui.render(ui.empty_state("The event database exists but contains no events yet.",
                                     "Log a processed batch on the Traffic Analysis page."))
        st.caption(f"Database: {services.database_location(db_path)} - available")
        return stats


def _chart_key(name, reduced):
    return f"event_logs_{name}_{'still' if reduced else 'motion'}"


def _global_charts(db_path, stats, reduced):
    if not stats or not stats["total_events"]:
        return
    panels = st.grid(2, min_column_width=400, gap="small")
    with panels.container(key="ev_panel_activity", height="stretch"):
        ui.render(ui.panel_heading("Events over time", "All events"))
        try:
            frame = services.activity_over_time(db_path)
        except EventStoreError:
            services.logger.exception("Event logs: activity could not be read")
            st.error(services.database_error_message("Activity could not be read"))
        else:
            spec = activity_spec(activity_source(frame), reduced=reduced)
            for series in spec["series"]:                 # no click action on this page
                series.pop("selectedMode")
                series.pop("select")
            st.echarts_chart(spec, key=_chart_key("activity", reduced), height=300,
                             alt="Stacked bar chart of logged events per logging-time bucket, split by final action.")
            st.caption("Final actions by logging time (UTC).")
    with panels.container(key="ev_panel_classes", height="stretch"):
        ui.render(ui.panel_heading("Most frequent predicted classes", "All events"))
        classes = {k: v for k, v in stats["by_predicted_class"].items() if v}
        top = dict(sorted(classes.items(), key=lambda i: (-i[1], i[0]))[:TOP_CLASSES])
        ui.render(count_bars(top, "Events per predicted class, all events"))


# -- search -----------------------------------------------------------------------

def _filters(classes):
    for key, value in FILTER_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    with st.container(key="ev_filters"):
        final_col, policy_col, class_col, enforcement_col = st.columns(4)
    final = final_col.selectbox("Final action", [ALL, *services.ACTION_NAMES], key="ev_final_action")
    policy = policy_col.selectbox("Policy action", [ALL, *services.ACTION_NAMES], key="ev_policy_action")
    predicted = class_col.selectbox("Predicted class", [ALL, *classes], key="ev_class")
    enforcement = enforcement_col.selectbox("Enforcement", [ALL, *services.ENFORCEMENT_CODES],
                                            key="ev_enforcement")
    ip_col, dates_col, clear_col = st.columns([2, 2, 1], vertical_alignment="bottom")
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
               "searched: the event store has no record ID filter.")
    return filters


def _invalid_filter_message(filters):
    """Safe text for a filter the event store rejected (its message can quote the typed value)."""
    if filters.get("source_ip"):
        return ("Invalid filter: the source IP must be one valid IPv4 or IPv6 address, for example "
                "192.0.2.10 or 2001:db8::1.")
    return "Invalid filter: check the selected filter values and try again."


def _results(db_path, filters):
    """Page controls and table. Returns the rows of the page, or None (message already shown)."""
    size_col, order_col, page_col = st.columns(3)
    page_size = size_col.selectbox("Events per page", list(services.EVENT_PAGE_SIZES), key="ev_page_size")
    order_label = order_col.selectbox("Order", ["Newest first", "Oldest first"], key="ev_order")
    order = "desc" if order_label == "Newest first" else "asc"
    try:
        total = services.count_events(db_path, **filters)
    except ValueError:
        st.error(_invalid_filter_message(filters))
        return None
    except EventStoreError:
        services.logger.exception("Event logs: the search (count) failed")
        st.error(services.database_error_message("The search failed"))
        return None
    pages = max(1, -(-total // page_size))
    if st.session_state.get("ev_page", 1) > pages:             # clamp before the widget exists
        st.session_state.ev_page = pages
    page = page_col.number_input(f"Page (of {pages})", min_value=1, max_value=pages, step=1, key="ev_page")
    try:
        result = services.event_page(db_path, filters, page=page, page_size=page_size, order=order)
    except ValueError:
        st.error(_invalid_filter_message(filters))
        return None
    except EventStoreError:
        services.logger.exception("Event logs: the search failed")
        st.error(services.database_error_message("The search failed"))
        return None

    st.markdown(f"**{result['total']:,} matching event(s)** - page {result['page']} of {result['pages']}")
    if not result["rows"]:
        ui.render(ui.empty_state("No logged events match the current filters.", "Change the filters or clear them."))
        return None
    table = pd.DataFrame(result["rows"])[list(TABLE_COLUMNS)]
    # From the rows, not the column: pandas turns a missing IP next to valid ones into NaN.
    table["source_ip"] = [_ip_label(row["source_ip"]) for row in result["rows"]]
    table["predicted_class"] = table["predicted_class"].fillna(NO_CLASS)
    # "(none)" rather than "-": a lone "-" would be neutralised to "'-" by safe_table().
    # pd.isna(): pandas stores a missing record ID in this column as NaN, not None.
    table["record_id"] = [("(none)" if not isinstance(r, (str, int, tuple)) and pd.isna(r) else str(r))
                          for r in table["record_id"]]
    st.dataframe(services.safe_table(table.rename(columns=TABLE_COLUMNS)), hide_index=True, width="stretch",
                 alt="Logged events of this page that match the current filters")
    st.caption("**Policy action** = the policy's decision for the record; **final action** = what the simulated "
               "IPS did (an existing IP block can turn ALLOW into BLOCK). Malicious scores are uncalibrated.")
    return result["rows"]


def _event_details(rows):
    with st.container(key="ev_panel_inspector"):
        ui.render(ui.panel_heading("Inspect a logged event", "Events on the current page"))
        by_id = {row["event_id"]: row for row in rows}
        event_id = st.selectbox("Event on this page", list(by_id), key="ev_detail",
                                format_func=lambda i: f"Event {i} - {by_id[i]['final_action']} - "
                                                      f"{_ip_label(by_id[i]['source_ip'])}")
        event = by_id[event_id]
        ui.render(event_steps(event))
        if event["policy_error"]:
            st.error(f"Input error: {services.safe_input_error(event['policy_error'])}")
        if event["source_ip"] is not None and services.is_documentation_ip(event["source_ip"]):
            st.caption("This is a documentation-range address, typically a synthetic demo address. The event "
                       "database does not record whether an IP came from the CSV or a synthetic mode.")


def _filtered_charts(db_path, filters, reduced):
    """Statistics for the current search (not the whole database)."""
    try:
        breakdown = services.filtered_breakdown(db_path, filters, services.metadata_summary()["classes"])
    except ValueError:
        st.error(_invalid_filter_message(filters))
        return
    except EventStoreError:
        services.logger.exception("Event logs: filtered statistics failed")
        st.error(services.database_error_message("Statistics could not be calculated"))
        return
    panels = st.grid(2, min_column_width=400, gap="small")
    with panels.container(key="ev_panel_actions", height="stretch"):
        ui.render(ui.panel_heading("Policy action vs. final action", "Current search only"))
        # An action that the search itself excludes is absent from the breakdown: it has 0 events.
        frame = pd.DataFrame([{"stage": stage, "action": action, "records": breakdown[key].get(action, 0)}
                              for stage, key in (("Policy action", "policy_actions"), ("Final action", "final_actions"))
                              for action in services.ACTION_NAMES])
        st.echarts_chart(action_spec(frame, reduced), key=_chart_key("actions", reduced), height=300,
                         alt="Grouped bars comparing events per action: " + "; ".join(
                             f"{r.stage} {r.action} {r.records}" for r in frame.itertuples()))
        st.caption("Blue bars: the policy's own decision. Coloured bars: the final action after simulated "
                   "IP enforcement.")
    with panels.container(key="ev_panel_enforcement", height="stretch"):
        ui.render(ui.panel_heading("Enforcement results", "Current search only"))
        used = {k: v for k, v in breakdown["enforcement"].items() if v}
        ui.render(count_bars(used, "Events per enforcement result, current search"))


# -- logging workflow and education -------------------------------------------------

def _logging_status():
    with st.container(key="ev_panel_session"):
        ui.render(ui.panel_heading("Event logging in this session", "Never automatic")
                  + ui.notice("info", "Events are not logged automatically.",
                              "Processed batches can be explicitly logged from the Traffic Analysis page using its "
                              "Event logging control. This page provides read-only access to previously logged "
                              "security events. Each processed run can be logged only once."))
        status = services.session_logging_status(st.session_state.get("processed_batches"),
                                                 st.session_state.get("log_tracker"))
        if status.empty:
            st.caption("No batches have been processed in this session.")
        else:
            st.dataframe(services.safe_table(status), hide_index=True, width="stretch",
                         alt="Batches processed in this session and whether they were logged")


def _education():
    with st.expander("About security events"):
        st.markdown(
            "- A **security event** is the stored outcome of one processed flow record: the model's "
            "prediction, the policy decision and the simulated enforcement result.\n"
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
    ui.render(f"<style>{PAGE_CSS}</style>")
    _hero()
    db_path = st.session_state.get("db_path", str(DEFAULT_DB_PATH))
    reduced = ui.reduced_motion()
    stats = _database_overview(db_path)
    _global_charts(db_path, stats, reduced)
    if stats is not None and stats["total_events"]:
        rows = None
        with st.container(key="ev_panel_search"):
            ui.render(ui.panel_heading("Search events", "Applies to the table, the inspector and the two charts below it"))
            filters = _filters(services.metadata_summary()["classes"])
            if filters is not None:
                rows = _results(db_path, filters)
        if rows:
            _event_details(rows)
            _filtered_charts(db_path, filters, reduced)
    _logging_status()
    _education()
