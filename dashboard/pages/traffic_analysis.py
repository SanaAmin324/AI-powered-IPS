"""Traffic Analysis page (Day 11; ShabGard design): upload -> validate -> process -> inspect.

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

import streamlit as st

from dashboard import services, ui
from dashboard.ui import ACTIONS, DECISIONS, esc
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

STAGES = ("Upload", "Validate", "Process", "Inspect")
STAGE_WORDS = {"done": "done", "current": "current step", "failed": "failed", "todo": "not started"}

# No "<" may appear in injected CSS (see dashboard/ui.py).
PAGE_CSS = """
.st-key-ta_hero { padding: 1.5rem 2rem 3.9rem; }
.st-key-ta_hero h1 { font-size: clamp(2.2rem, 3.8vw, 3.1rem); line-height: 1; letter-spacing: -.035em; }
.st-key-ta_hero .aiips-lede { margin: 0; max-width: 54ch; font-size: .98rem; }

.ta-stages { position: relative; z-index: 3; margin: -3.4rem 1.6rem .4rem; padding: .95rem 1.5rem;
  display: flex; background: var(--aiips-surface); border-radius: 18px;
  box-shadow: 0 26px 50px -30px rgba(7,13,27,.5), 0 0 0 1px rgba(11,23,48,.06); }
.ta-stage { position: relative; display: flex; align-items: center; gap: .65rem; min-width: 0; margin: 0; padding: 0; }
.ta-stage + .ta-stage { flex: 1 1 0; }
.ta-stage + .ta-stage::before { content: ""; flex: 1 1 1rem; min-width: .6rem; height: 2px; margin: 0 .35rem 0 1rem; border-radius: 2px;
  background: #E4DCCB; }
.ta-stage.ta-done + .ta-stage::before { background: linear-gradient(90deg, var(--aiips-cobalt), var(--aiips-turquoise)); }
.ta-dot { flex: none; display: grid; place-items: center; width: 2rem; height: 2rem; border-radius: 50%;
  font: 600 .9rem/1 var(--aiips-display); background: var(--aiips-cool); color: var(--aiips-muted); }
.ta-name { font: 600 .95rem/1.2 var(--aiips-display); color: var(--aiips-muted); }
.ta-done .ta-dot { background: #FBEBCB; color: var(--aiips-cobalt-deep); }
.ta-done .ta-name, .ta-current .ta-name { color: var(--aiips-ink); }
.ta-current .ta-dot { background: var(--aiips-cobalt); color: #FFFFFF; box-shadow: 0 0 0 4px rgba(245,181,74,.5); }
.ta-failed .ta-dot { background: #FDE9E6; color: #B8372B; }
.ta-failed .ta-name { color: #B8372B; }

.st-key-ta_hero .aiips-notice { margin: .4rem 0; }

.ta-rules { margin: .8rem 0 .2rem; display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: .9rem 1rem; }
.ta-rules div { border-top: 2px solid #F5B54A; padding-top: .55rem; }
.ta-rules b { display: block; font: 600 1.25rem/1.1 var(--aiips-display); color: var(--aiips-ink); }
.ta-rules span { font-size: .8rem; line-height: 1.4; color: var(--aiips-muted); }

.ta-bar { margin: .9rem 0 0; grid-template-columns: minmax(0,1fr) minmax(0,2.7fr) minmax(0,1fr) minmax(0,1fr); box-shadow: none;
  border: 1px solid var(--aiips-rule); }
.ta-detail { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 1rem 2rem; margin: 1.1rem 0 .2rem; }
.ta-detail h4 { margin: 0; padding: 0; font: 600 .98rem/1.3 var(--aiips-display); color: var(--aiips-ink); }
.ta-detail p { margin: .1rem 0 .7rem; font-size: .82rem; color: var(--aiips-muted); }
.ta-figures { display: flex; flex-wrap: wrap; gap: .8rem 1.8rem; }
.ta-figure { display: flex; flex-direction: column; align-items: flex-start; gap: .4rem; color: var(--aiips-ink); }

@media (max-width: 1100px) {
  .ta-bar { grid-template-columns: repeat(3, minmax(0,1fr)); }
  .ta-bar .aiips-stat-mixcell { grid-column: span 3; }
}
@media (max-width: 640px) {
  .st-key-ta_hero { padding: 1.3rem 1.2rem 3.6rem; }
  .ta-stages { margin: -3.1rem .5rem .4rem; padding: .85rem .6rem; }
  .ta-stage { flex: 1 1 0; flex-direction: column; gap: .35rem; }
  .ta-stage + .ta-stage::before { position: absolute; top: calc(1rem - 1px); right: calc(50% + 1.3rem); width: calc(100% - 2.6rem);
    min-width: 0; margin: 0; }
  .ta-name { font-size: .8rem; }
  .ta-bar, .ta-detail { grid-template-columns: minmax(0,1fr); }
  .ta-bar .aiips-stat-mixcell { grid-column: auto; }
}
"""


# -- builders (pure; every dynamic value escaped) ---------------------------------------

def stage_states(uploaded, valid, processed):
    """State of the four stages for the file that is uploaded right now."""
    if not uploaded:
        return ("current", "todo", "todo", "todo")
    if not valid:
        return ("done", "failed", "todo", "todo")
    return ("done", "done", "done", "current") if processed else ("done", "done", "current", "todo")


def stage_tracker(states):
    items = []
    for number, (name, state) in enumerate(zip(STAGES, states), start=1):
        mark = {"done": ui.icon("check", 15), "failed": ui.icon("BLOCK", 14)}.get(state, str(number))
        current = ' aria-current="step"' if state in ("current", "failed") else ""
        items.append(f'<div role="listitem" class="ta-stage ta-{state}" data-stage="{name}" data-state="{state}"{current}>'
                     f'<span class="ta-dot" aria-hidden="true">{mark}</span><span class="ta-name">{name}'
                     f'<span class="aiips-sr"> ({STAGE_WORDS[state]})</span></span></div>')
    return ('<div class="ta-stages" role="list" aria-label="Progress of the uploaded file">'
            + "".join(items) + "</div>")


def file_limits(feature_count):
    facts = ((f"{services.MAX_UPLOAD_BYTES // (1024 * 1024)} MB", "largest CSV file"),
             (f"{services.MAX_RECORDS:,}", "records at most"),
             (f"{feature_count}", "feature columns required"),
             ("All or nothing", "one invalid row rejects the file"))
    return ('<div class="ta-rules">'
            + "".join(f"<div><b>{esc(value)}</b><span>{esc(note)}</span></div>" for value, note in facts) + "</div>")


def results_bar(summary):
    """What finally happened to the batch: the figures to read first."""
    return ui.stat_bar([
        ui.stat_cell("Records processed", summary["records"], "in this batch", tone="cobalt", delay_ms=150),
        ui.mix_cell("Final action", summary["final_actions"], summary["records"], stat_prefix="Final "),
        ui.stat_cell("Newly blocked source IPs", summary["newly_blocked_ips"], "simulated, in memory only",
                     tone="coral", delay_ms=450),
        ui.stat_cell("Final differs from policy", summary["policy_differs_from_final"],
                     "records changed by IP enforcement", delay_ms=550),
    ], "ta-bar")


def results_detail(summary):
    """The policy decision and IP enforcement behind the final actions."""
    def figure(head, value, label):
        return f'<div class="ta-figure">{head}{ui.numeral(value, label, size="md")}</div>'

    def text(label):
        return f'<span class="aiips-sub">{esc(label)}</span>'
    policy = "".join(figure(ui.chip(a), summary["policy_actions"][a], f"Policy {a}") for a in ACTIONS)
    enforcement = "".join(figure(text(label), summary[key], label) for label, key in (
        ("Blocked by existing rules", "blocked_by_existing_rule"),
        ("Without a valid source IP", "without_valid_source_ip")))
    return (f'<div class="ta-detail"><div><h4>Policy decision</h4><p>What the model and policy concluded per record, '
            f'before IP enforcement.</p><div class="ta-figures">{policy}</div></div>'
            f'<div><h4>Simulated IP enforcement</h4><p>What the simulated IPS did with the source IPs.</p>'
            f'<div class="ta-figures">{enforcement}</div></div></div>')


def action_spec(frame, reduced=True):
    """services.action_comparison_frame() -> grouped bars. Blue = policy, decision colour =
    final action; every bar also carries its stage and count as text."""
    stages = list(dict.fromkeys(frame["stage"]))
    series = []
    for stage, name in zip(stages, ("Policy", "Final")):
        counts = frame[frame["stage"] == stage].set_index("action")["records"]
        data = [{"value": int(counts[a]), "itemStyle": {"color": ui.COBALT if name == "Policy"
                                                        else DECISIONS[a]["color"]}} for a in ACTIONS]
        series.append({"type": "bar", "name": name, "data": data, "barMaxWidth": 46, "barGap": "40%", "barCategoryGap": "18%",
                       "itemStyle": {"borderRadius": [5, 5, 0, 0]},
                       "label": {"show": True, "position": "top", "formatter": "{a}\n{c}", "color": ui.INK,
                                 "fontSize": 12, "lineHeight": 15, "align": "center"}})
    return {
        "grid": {"left": 6, "right": 8, "top": 40, "bottom": 6, "containLabel": True},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d records",
                    "confine": True},
        "xAxis": {"type": "category", "data": list(ACTIONS), "axisTick": {"show": False},
                  "axisLabel": {"color": ui.INK, "fontWeight": 600}, "axisLine": {"lineStyle": {"color": "#D3C8B0"}}},
        "yAxis": {"type": "value", "minInterval": 1,
                  "splitLine": {"lineStyle": {"type": "dashed", "color": "#E4DCCB"}}},
        "series": series,
        **ui.chart_motion(reduced),
    }


# -- page sections -----------------------------------------------------------------------

def _expected_input():
    with st.expander("All input rules", expanded=False):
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
        ui.render(ui.notice("info", "This CSV has its own source_ip column.",
                            "Those values are used and take priority; no synthetic addresses are assigned."))
        return None
    mode = st.radio("Source IP handling (the CSV has no source_ip column)",
                    options=list(IP_MODE_OPTIONS), format_func=IP_MODE_OPTIONS.get,
                    key="traffic_ip_mode")
    st.caption(IP_MODE_HELP[mode] + (" Generated addresses are **synthetic documentation "
                                     "addresses**." if mode else ""))
    return mode


def _show_validation(prepared):
    removed = ", ".join(prepared.removed_columns) or "none"
    ui.render(ui.notice("success", f"Valid: {prepared.record_count:,} records with the "
                                   f"{len(prepared.features.columns)} model features.",
                        f"Non-feature columns removed from the model input: {removed}."))
    for note in prepared.notes:
        caution = "SYNTHETIC" in note or "REVIEW" in note
        ui.render(ui.notice("caution" if caution else "info", "Please note:" if caution else "Note:", note))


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
    state.traffic_last_fingerprint = fingerprint       # lets the stage tracker match file and results
    state.traffic_fingerprints[fingerprint] = state.traffic_fingerprints.get(fingerprint, 0) + 1
    st.success(f"Processed {len(processed.outcomes):,} records (run `{processed.run_id}`). "
               "Events have **not** been logged - use the event logging panel below if you want to keep them.")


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
    with st.container(key="ta_panel_logging"):
        ui.render(ui.panel_heading("Event logging", "Optional · nothing is logged automatically"))
        message = state.pop("traffic_log_message", None)
        if message:
            getattr(st, message[0])(message[1])
        logged_batch_id = state.log_tracker.batch_id_for(processed.run_id)
        if logged_batch_id is not None:
            ui.render(ui.notice("success", f"This batch is logged (batch ID {logged_batch_id}).",
                                "It cannot be logged twice."))
        st.button("Log this batch to the event database", key="traffic_log_batch", icon=":material/save:",
                  disabled=logged_batch_id is not None, on_click=_log_batch, args=(processed.run_id,))
        st.caption(f"Writes the {len(processed.outcomes):,} results of run `{processed.run_id[:8]}` to "
                   f"{services.database_location(state.db_path)} in one transaction.")


def _summary(processed):
    summary = services.batch_summary(processed)
    with st.container(key="ta_panel_summary"):
        ui.render(ui.panel_heading("Latest batch", "Final actions after policy and simulated IP enforcement"))
        st.caption(f"Run `{processed.run_id}` · processed at {processed.processed_at:%Y-%m-%d %H:%M:%S} UTC · "
                   f"source IPs: {processed.prepared.ip_origin}")
        ui.render(results_bar(summary) + results_detail(summary))
        st.caption("A policy BLOCK can become a final REVIEW (invalid or protected source IP). A record from "
                   "an already-blocked IP gets final BLOCK even if its own policy decision is ALLOW or REVIEW.")


def _results_table(processed):
    table = services.outcomes_table(processed)
    columns = [c for c in RESULT_COLUMNS if c in table.columns]
    shown = table[columns].rename(columns=RESULT_COLUMNS)
    with st.container(key="ta_panel_results"):
        ui.render(ui.panel_heading("Results", f"First {min(PREVIEW_ROWS, len(shown))} of {len(shown):,} records"))
        st.dataframe(services.safe_table(shown.head(PREVIEW_ROWS)), hide_index=True, width="stretch",
                     alt="First records of the batch with their prediction, scores, policy and final action")
        st.caption("Scores are **uncalibrated** model scores (0-1), not probabilities.")
        st.download_button("Download results as CSV", data=services.export_csv(table),
                           file_name=f"traffic_results_{processed.run_id[:8]}.csv", mime="text/csv",
                           key=f"download_{processed.run_id}", icon=":material/download:")
        with st.expander(f"Show all {len(shown):,} records and every policy field"):
            st.dataframe(services.safe_table(table), hide_index=True, width="stretch",
                         alt="All records of the batch with every policy field")


def _charts(processed, reduced):
    def key(name):      # a new batch, or a changed motion preference, redraws the chart
        return f"traffic_{name}_{processed.run_id}_{'still' if reduced else 'motion'}"
    rows = ui.flow_counts(processed.outcomes)
    charts = st.grid(2, min_column_width=400, gap="small")          # stacks when the charts would be squeezed
    with charts.cell(), st.container(key="ta_panel_flow", height="stretch"):
        ui.render(ui.panel_heading("From prediction to decision",
                                   "Predicted class to final action. Band width = number of records."))
        # Only as much room as the longest action label needs, so the class labels fit on a phone
        longest = max(len(f"{o.final_action.value}   {len(processed.outcomes)}") for o in processed.outcomes)
        spec, _, _ = ui.flow_spec(rows, reduced, selectable=False, label_space=10 + 9 * longest)
        spec["tooltip"]["confine"] = True               # keep the tooltip on screen on a phone
        st.echarts_chart(spec, key=key("flow"), height=ui.flow_height(rows),
                         alt=f"Sankey diagram of this batch's {len(processed.outcomes)} records: predicted classes "
                             "on the left flow into the final actions ALLOW, BLOCK and REVIEW on the right.")
        ui.render(ui.family_legend(rows))
    with charts.cell(), st.container(key="ta_panel_actions", height="stretch"):
        ui.render(ui.panel_heading("Policy action vs. final action", "Records per action"))
        frame = services.action_comparison_frame(processed)
        st.echarts_chart(action_spec(frame, reduced), key=key("actions"), height=ui.flow_height(rows) + 30,
                         alt="Grouped bars comparing records per action: " + "; ".join(
                             f"{r.stage} {r.action} {r.records}" for r in frame.itertuples()))
        st.caption("Blue bars: the policy's own decision. Coloured bars: the final action after simulated "
                   "IP enforcement.")


def _label_comparison(processed, known_classes):
    comparison = services.label_comparison(processed, known_classes)
    if comparison is None:
        return
    with st.container(key="ta_panel_labels"):
        ui.render(ui.panel_heading("Supplied label vs. predicted class",
                                   f"{comparison['matching_records']:,} of {comparison['comparable_records']:,} "
                                   "comparable records match"))
        st.caption("Only meaningful if the supplied labels are trustworthy and belong to the model's 12 "
                   "classes. Rows are supplied labels, columns are predicted classes.")
        if comparison["labels_outside_model_classes"]:
            st.warning("Labels outside the model's classes (the model can never predict these): "
                       + ", ".join(comparison["labels_outside_model_classes"]))
        st.dataframe(services.safe_table(comparison["crosstab"]), width="stretch",      # labels = row index
                     alt="Cross table of supplied labels and predicted classes")


def _history():
    with st.container(key="ta_panel_history"):
        ui.render(ui.panel_heading("Session history", "In memory, this browser session only"))
        history = services.session_history_table(st.session_state.processed_batches)
        if history.empty:
            ui.render(ui.empty_state("No batches processed in this session yet.",
                                     "Each processed batch is listed here."))
            return
        st.dataframe(services.safe_table(history), hide_index=True, width="stretch",
                     alt="Batches processed in this session")
        st.caption("Logging to the SQLite event log is a separate step.")


def _hero():
    with st.container(key="ta_hero"):
        title, note = st.columns([1.35, 1], gap="small", vertical_alignment="center")
        with title:
            ui.render(ui.eyebrow("Batch analysis"))
            st.title("Traffic Analysis")
            ui.render('<p class="aiips-lede">Upload flow records, check them, run them through the simulated IPS '
                      'and inspect every decision.</p>')
        with note:
            ui.render(ui.notice("simulation", *ui.SIMULATION_NOTICE, tone="dark"))


def _upload_panel(state):
    """Upload, validate and process. Returns the stage states for the tracker."""
    ui.render(ui.panel_heading("Upload and process", "Processing starts only when you click the button"))
    upload = st.file_uploader("CSV file with flow records", type=["csv"], key="traffic_upload")
    if upload is None:
        ui.render(ui.empty_state("Upload a CSV file to begin.",
                                 "Previously processed batches stay in this session."))
        return stage_states(False, False, False)
    data = upload.getvalue()
    try:
        columns = services.csv_header_columns(data)
    except services.CSVValidationError as error:
        st.error(f"The file cannot be used: {error}")
        return stage_states(True, False, False)
    mode = _choose_ip_mode(columns)
    try:
        prepared = services.validate_csv(data, state.ips.engine.feature_columns,
                                         synthetic_ip_mode=mode, engine=state.ips.engine)
    except services.CSVValidationError as error:
        st.error(f"The file cannot be used: {error}")
        return stage_states(True, False, False)
    _show_validation(prepared)
    fingerprint = hashlib.sha256(data + str(mode).encode()).hexdigest()
    if st.button("Process batch", type="primary", key="traffic_process"):
        _process(prepared, fingerprint)
    # Shown after the button, so the count is already updated on the click's own run
    times = state.traffic_fingerprints.get(fingerprint, 0)
    if times:
        ui.render(ui.notice("info", f"This file (with this IP option) has been processed {times} time(s) in this "
                                    "session.", "Processing it again creates a new, separate run that uses the "
                                                "current blocklist."))
    return stage_states(True, True, state.get("traffic_last_fingerprint") == fingerprint)


def render():
    ui.render(f"<style>{PAGE_CSS}</style>")
    _hero()
    state = st.session_state
    if state.get("ips") is None:
        st.error("The prediction engine is not available, so traffic cannot be processed.")
        return
    state.setdefault("processed_batches", [])
    state.setdefault("traffic_fingerprints", {})

    tracker = st.container(key="ta_tracker")       # filled once the state of the upload is known
    upload_col, rules_col = st.columns([1.6, 1], gap="medium")
    with rules_col, st.container(key="ta_panel_rules"):
        ui.render(ui.panel_heading("File rules") + file_limits(len(state.ips.engine.feature_columns)))
        _expected_input()
    with upload_col, st.container(key="ta_panel_upload"):
        states = _upload_panel(state)
    with tracker:
        ui.render(stage_tracker(states))

    processed = state.get("last_batch")
    if processed is not None:
        _summary(processed)
        _charts(processed, ui.reduced_motion())
        _results_table(processed)
        _label_comparison(processed, state.ips.engine.classes)
        _logging_control(processed)

    _history()
    _limitations()
