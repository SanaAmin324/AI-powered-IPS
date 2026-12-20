"""Threat Assessment page (Day 11): explains decisions that were ALREADY made.

Read-only. Everything shown comes from the ProcessedBatch objects stored in
st.session_state.processed_batches by the Traffic Analysis page. This page
never calls the prediction engine or the IPS again, never touches the
blocklist and never writes the event log - choosing another batch or record
only changes what is displayed.

Design: shared ShabGard components from dashboard/ui.py. Uploaded text
(labels, record IDs, IPs) is HTML-escaped with ui.esc(), never shown as Markdown.
"""

import pandas as pd
import streamlit as st

from dashboard import services, ui
from dashboard.pages.traffic_analysis import action_spec       # same policy-vs-final chart on both pages
from dashboard.ui import esc

ACTIONS = services.ACTION_NAMES
TABLE_COLUMNS = {
    "position": "#",
    "record_id": "Record ID",
    "source_ip": "Source IP",
    "predicted_class": "Predicted class",
    "malicious_score": "Malicious score",
    "policy_action": "Policy action",
    "review_priority": "Review priority",
    "primary_reason": "Policy reason",
    "warning_flags": "Warning flags",
    "final_action": "Final action",
    "enforcement": "Enforcement",
}
RECORD_FILTERS = {
    "All records": lambda t: t,
    "Final ALLOW": lambda t: t[t["final_action"] == "ALLOW"],
    "Final BLOCK": lambda t: t[t["final_action"] == "BLOCK"],
    "Final REVIEW": lambda t: t[t["final_action"] == "REVIEW"],
    "Policy differs from final": lambda t: t[t["policy_differs_from_final"]],
    "With warning flags": lambda t: t[t["warning_flags"] != ""],
}

EXAMPLE_TITLES = {"ALLOW": "An ALLOW case", "BLOCK": "A BLOCK case", "REVIEW": "A REVIEW case",
                  "DIFFERS": "Policy and final action differ"}
FLAG_COLOR = "#B5862A"
NO_CLASS = "(none - invalid input)"

# Page-specific layout. Must not contain "<" (st.html's sanitiser drops such <style> elements).
PAGE_CSS = """
.st-key-th_hero { padding: 1.5rem 2rem 3.9rem; }
.st-key-th_hero h1 { font-size: clamp(2.2rem, 3.8vw, 3.1rem); line-height: 1; letter-spacing: -.035em; }
.st-key-th_hero .aiips-lede { margin: 0; max-width: 54ch; font-size: .98rem; }
.st-key-th_hero .aiips-notice { margin: .4rem 0; }
.st-key-th_panel_batch { position: relative; z-index: 3; width: calc(100% - 3.2rem) !important; margin: -3.4rem 1.6rem 0; }

.th-bar { margin: .9rem 0 0; grid-template-columns: minmax(0,1fr) minmax(0,2.7fr) minmax(0,1fr) minmax(0,1fr); box-shadow: none;
  border: 1px solid var(--aiips-rule); }
.th-detail { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 1rem 2rem; margin: 1.1rem 0 .2rem; }
.th-detail h4 { margin: 0; padding: 0; font: 600 .98rem/1.3 var(--aiips-display); color: var(--aiips-ink); }
.th-detail p { margin: .1rem 0 .7rem; font-size: .82rem; color: var(--aiips-muted); }
.th-figures { display: flex; flex-wrap: wrap; gap: .8rem 1.8rem; }
.th-figure { display: flex; flex-direction: column; align-items: flex-start; gap: .4rem; color: var(--aiips-ink); }

.th-code { font: 500 .78rem/1.45 ui-monospace, "Cascadia Mono", Consolas, monospace; color: var(--aiips-ink); background: var(--aiips-cool);
  border-radius: .35rem; padding: .12rem .38rem; overflow-wrap: anywhere; }
.th-record { margin: .3rem 0 .9rem; font: 600 1.1rem/1.35 var(--aiips-display); color: var(--aiips-ink); overflow-wrap: anywhere; }
.th-record span { font: 400 .86rem/1.4 Inter, system-ui, sans-serif; color: var(--aiips-muted); margin-left: .6rem; }
.th-steps { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 1.6rem; }
.th-step { position: relative; min-width: 0; }
.th-step-top { display: flex; align-items: center; gap: .6rem; margin-bottom: .8rem; }
.th-step-top h4 { margin: 0; padding: 0; font: 600 .95rem/1.2 var(--aiips-display); color: var(--aiips-ink); }
.th-dot { flex: none; display: grid; place-items: center; width: 1.9rem; height: 1.9rem; border-radius: 50%;
  background: #FBEBCB; color: var(--aiips-cobalt-deep); font: 600 .88rem/1 var(--aiips-display); }
.th-step-top::after { content: ""; flex: 1 1 auto; height: 2px; margin-right: -1rem; border-radius: 2px;
  background: linear-gradient(90deg, var(--aiips-cobalt), var(--aiips-turquoise)); }
.th-step:last-child .th-step-top::after { display: none; }
.th-lead { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; min-height: 1.9rem; margin: 0 0 .5rem;
  font: 600 1.15rem/1.3 var(--aiips-display); color: var(--aiips-ink); overflow-wrap: anywhere; }
.th-lead i { flex: none; width: 11px; height: 11px; border-radius: 3px; background: var(--c); }
.th-lead small { font: 500 .82rem/1.3 Inter, system-ui, sans-serif; color: var(--aiips-muted); }
.th-steps .th-fields { margin: 0; padding: 0; }
.th-fields > div { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .15rem 1rem; padding: .42rem 0;
  border-top: 1px solid var(--aiips-rule); }
.th-fields dt { font-size: .82rem; font-weight: 400; color: var(--aiips-muted); }
.th-fields dd { margin: 0; font-size: .88rem; font-weight: 600; color: var(--aiips-ink); overflow-wrap: anywhere; }
.th-why { margin: .6rem 0 0; padding: .7rem .85rem; border-radius: .7rem; background: #F8F2E4; font-size: .86rem; line-height: 1.5;
  color: var(--aiips-ink); }
.th-small { margin: .5rem 0 0; font-size: .8rem; line-height: 1.45; color: var(--aiips-muted); }

.th-bars { display: grid; gap: .85rem; margin: .5rem 0 .3rem; padding: 0; }
.th-row-top { display: flex; justify-content: space-between; align-items: baseline; gap: .8rem; margin-bottom: .3rem; }
.th-row-top .th-code { background: none; padding: 0; }
.th-row-top b { font: 600 1rem/1 var(--aiips-display); color: var(--aiips-ink); font-variant-numeric: tabular-nums; }
.th-track { height: 10px; border-radius: 5px; background: #ECE5D6; overflow: hidden; }
.th-track i { display: block; height: 100%; min-width: 4px; border-radius: 5px; background: var(--c); width: var(--w);
  transform-origin: left; }

.th-sub { margin: 1.1rem 0 .2rem; padding: 0; font: 600 .98rem/1.3 var(--aiips-display); color: var(--aiips-ink); }
.th-sub-first { margin-top: 0; }

.th-cards { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 1rem; margin-top: 1rem; }
.th-card { min-width: 0; border-top: 2px solid var(--c); padding: .7rem 0 0; }
.th-card h4 { margin: 0 0 .5rem; padding: 0; font: 600 .95rem/1.3 var(--aiips-display); color: var(--aiips-ink); }
.th-card p { margin: 0 0 .5rem; font-size: .88rem; line-height: 1.45; color: var(--aiips-ink); overflow-wrap: anywhere; }
.th-card p.th-small { color: var(--aiips-muted); font-size: .8rem; }
.th-path { display: grid; grid-template-columns: auto minmax(0,1fr); gap: .4rem .6rem; align-items: center; justify-items: start;
  margin: 0 0 .6rem; font-size: .8rem; color: var(--aiips-muted); }
.th-path .th-code { grid-column: 1 / -1; margin-bottom: .25rem; }

@media (max-width: 1100px) {
  .th-bar { grid-template-columns: repeat(3, minmax(0,1fr)); }
  .th-bar .aiips-stat-mixcell { grid-column: span 3; }
  .th-cards { grid-template-columns: repeat(2, minmax(0,1fr)); gap: 1.2rem 1.4rem; }
}
@media (max-width: 900px) {
  .th-steps { grid-template-columns: minmax(0,1fr); }
  .th-step-top::after { margin-right: 0; }
}
@media (max-width: 640px) {
  .st-key-th_hero { padding: 1.3rem 1.2rem 3.6rem; }
  .st-key-th_panel_batch { width: calc(100% - 1rem) !important; margin: -3.1rem .5rem 0; }
  .th-bar, .th-detail, .th-cards { grid-template-columns: minmax(0,1fr); }
  .th-bar .aiips-stat-mixcell { grid-column: auto; }
  .th-record span { display: block; margin-left: 0; }
}
"""


# -- builders (pure; every dynamic value escaped) ---------------------------------------

def _fmt_score(value):
    return "-" if value is None else f"{value:.3f}"


def _code(text):
    return f'<code class="th-code">{esc(text)}</code>'


def summary_bar(summary):
    """The figures to read first: what finally happened and what needs a human."""
    return ui.stat_bar([
        ui.stat_cell("Records", summary["records"], "in this batch", tone="cobalt", delay_ms=150),
        ui.mix_cell("Final action", summary["final_actions"], summary["records"], stat_prefix="Final "),
        ui.stat_cell("REVIEW - HIGH priority", summary["review_priorities"]["HIGH"], "need a human decision first",
                     tone="coral", delay_ms=450),
        ui.stat_cell("Final differs from policy", summary["policy_differs_from_final"],
                     "records changed by IP enforcement", delay_ms=550),
    ], "th-bar")


def summary_detail(summary):
    """The policy decision behind the final actions, and the review/warning counts."""
    def figure(head, value, label):
        return f'<div class="th-figure">{head}{ui.numeral(value, label, size="md")}</div>'

    policy = "".join(figure(ui.chip(a), summary["policy_actions"][a], f"Policy {a}") for a in ACTIONS)
    review = "".join(figure(f'<span class="aiips-sub">{esc(label)}</span>', value, label) for label, value in (
        ("REVIEW - LOW priority", summary["review_priorities"]["LOW"]),
        ("Records with warnings", summary["records_with_warnings"]),
        ("Warning flags raised", sum(summary["warning_flags"].values()))))
    return (f'<div class="th-detail"><div><h4>Policy decision</h4><p>What the model and policy concluded per record, '
            f'before IP enforcement.</p><div class="th-figures">{policy}</div></div>'
            f'<div><h4>Review queue and warnings</h4><p>Policy REVIEW decisions and data or evidence warnings.</p>'
            f'<div class="th-figures">{review}</div></div></div>')


def count_bars(counts, color, label):
    """Horizontal bars with the full code name and the exact count above each bar."""
    largest = max(counts.values())
    rows = "".join(
        f'<div role="listitem" data-bar="{esc(name)}" data-count="{count}"><div class="th-row-top">{_code(name)}<b>{count:,}</b></div>'
        f'<div class="th-track" aria-hidden="true"><i class="aiips-grow" style="--c:{color};--w:{100 * count / largest:.1f}%;'
        f'--rise:{i * 90}ms"></i></div></div>' for i, (name, count) in enumerate(counts.items()))
    return f'<div class="th-bars" role="list" aria-label="{esc(label)}">{rows}</div>'


def record_heading(details):
    """"Record #n" with the uploaded record ID and label as plain, escaped text."""
    extra = []
    if details["record_id"] is not None:
        extra.append(f"ID {details['record_id']}")
    if details["true_label"] is not None:
        extra.append(f"supplied label: {details['true_label']}")
    notes = "".join(f"<span>{esc(text)}</span>" for text in extra)
    return f'<div class="th-record">Record #{esc(details["position"])}{notes}</div>'


def record_steps(details):
    """The stored decision as three steps: model prediction, policy decision, enforcement."""
    model, policy, enforcement = details["model"], details["policy"], details["enforcement"]

    def fields(rows):
        return '<dl class="th-fields">' + "".join(
            f'<div data-field="{esc(name)}"><dt>{esc(name)}</dt><dd>{value}</dd></div>' for name, value in rows) + "</dl>"

    def step(number, title, lead, rows, after=""):
        return (f'<div class="th-step" role="listitem"><div class="th-step-top"><span class="th-dot" aria-hidden="true">{number}'
                f'</span><h4>{title}</h4></div><div class="th-lead">{lead}</div>{fields(rows)}{after}</div>')

    predicted = model["predicted_class"]
    family = ui.class_family(predicted or services.INVALID_CLASS_LABEL)
    imputed = model["imputed_feature_count"]
    first = step(1, "Model prediction",
                 f'<i style="--c:{ui.FAMILY_COLORS[family]}" aria-hidden="true"></i>'
                 f'<span data-value="Predicted class">{esc(predicted or NO_CLASS)}</span>',
                 [("Malicious score", esc(_fmt_score(model["malicious_score"]))),
                  ("Predicted-class score", esc(_fmt_score(model["predicted_class_score"]))),
                  ("Imputed features", esc("-" if imputed is None else imputed))])
    priority = f'<small>{esc(policy["priority"])} priority</small>' if policy["priority"] else ""
    flags = " ".join(_code(flag) for flag in policy["warning_flags"]) or "none"
    explanation = services.safe_explanation(policy["primary_reason"], policy["explanation"])
    second = step(2, "Policy decision",
                  f'<span data-value="Policy action">{ui.chip(policy["action"])}</span>{priority}',
                  [("Reason", _code(policy["primary_reason"])), ("Warning flags", flags)],
                  f'<p class="th-why">{esc(explanation)}</p>')
    notes = [enforcement["description"]]
    if enforcement["block_trigger_count"] is not None:
        notes.append(f"Block entry after this record: {enforcement['block_trigger_count']} trigger(s), "
                     f"{enforcement['block_dropped_count']} dropped record(s).")
    if enforcement["source_ip_error"]:
        notes.append(f"IP error: {services.safe_ip_error(enforcement['source_ip_error'])}")
    third = step(3, "Simulated enforcement",
                 f'<span data-value="Final action">{ui.chip(enforcement["final_action"])}</span>',
                 [("Enforcement", _code(enforcement["enforcement"])),
                  ("Source IP", esc(services.label_ip(enforcement["source_ip"]))),
                  ("IP origin", esc(enforcement["source_ip_origin"])),
                  ("IP status", esc(enforcement["ip_status"]))],
                 "".join(f'<p class="th-small">{esc(note)}</p>' for note in notes))
    return f'<div class="th-steps" role="list" aria-label="How this record was decided">{first}{second}{third}</div>'


def example_card(category, details, why):
    """One example scenario; details is None if the batch has no such record."""
    color = ui.DECISIONS[category]["color"] if category in ui.DECISIONS else ui.COBALT
    head = f'<div class="th-card" data-example="{category}" style="--c:{color}"><h4>{EXAMPLE_TITLES[category]}</h4>'
    if details is None:
        return head + '<p class="th-small">No record of this kind in this batch.</p></div>'
    policy, enforcement = details["policy"], details["enforcement"]
    return (head + f'<p><strong>Record #{details["position"]}</strong> · '
            f'{esc(details["model"]["predicted_class"] or services.INVALID_CLASS_LABEL)}</p>'
            f'<div class="th-path"><span>Policy</span>{ui.chip(policy["action"])}{_code(policy["primary_reason"])}'
            f'<span>Final</span>{ui.chip(enforcement["final_action"])}{_code(enforcement["enforcement"])}</div>'
            f'<p class="th-small">Why selected: {esc(why)}.</p></div>')


# -- page sections -----------------------------------------------------------------------

def _hero():
    with st.container(key="th_hero"):
        title, note = st.columns([1.35, 1], gap="small", vertical_alignment="center")
        with title:
            ui.render(ui.eyebrow("Decision explanations"))
            st.title("Threat Assessment")
            ui.render('<p class="aiips-lede">Why each decision was made: the model prediction, the policy decision '
                      'and the simulated enforcement.</p>')
        with note:
            ui.render(ui.notice("simulation", *ui.SIMULATION_NOTICE, tone="dark"))


def _select_batch(batches):
    """Pick a batch by run ID (newest first). Selecting never reprocesses anything."""
    by_id = {batch.run_id: batch for batch in batches}
    run_ids = [batch.run_id for batch in reversed(batches)]

    def label(run_id):
        batch = by_id[run_id]
        newest = " (most recent)" if run_id == batches[-1].run_id else ""
        return (f"Run {run_id[:8]} - {batch.processed_at:%H:%M:%S} UTC - {len(batch.outcomes):,} records - "
                f"{batch.prepared.ip_origin}{newest}")

    run_id = st.selectbox("Processed batch (this session)", run_ids, format_func=label, key="threat_batch")
    batch = by_id[run_id]
    st.caption(f"Run ID `{batch.run_id}` · processed {batch.processed_at:%Y-%m-%d %H:%M:%S} UTC · "
               f"source IPs: {batch.prepared.ip_origin}. Showing the stored results; nothing is re-run.")
    return batch


def _summary(summary):
    with st.container(key="th_panel_summary"):
        ui.render(ui.panel_heading("Threat summary", "Final actions after policy and simulated IP enforcement"))
        ui.render(summary_bar(summary) + summary_detail(summary))
        st.caption("Priorities belong to policy REVIEW decisions. A final BLOCK is not a model prediction: it "
                   "may come from an existing simulated block on the source IP.")


def _record_details(processed, position):
    details = services.record_explanation(processed, position)
    ui.render(record_heading(details) + record_steps(details))
    if details["policy"]["error"]:
        st.error(f"Input error: {services.safe_input_error(details['policy']['error'])}")
    st.caption(details["model"]["score_note"].capitalize() + ".")


def _inspector(processed, table):
    with st.container(key="th_panel_inspector"):
        ui.render(ui.panel_heading("Inspect a record", "Choose a record to see how it was decided"))
        filter_name = st.selectbox("Show", list(RECORD_FILTERS), key="threat_record_filter")
        filtered = RECORD_FILTERS[filter_name](table)
        if filtered.empty:
            ui.render(ui.empty_state(f"No records match '{filter_name}' in this batch.", "Choose another filter."))
            return
        st.dataframe(services.safe_table(filtered[list(TABLE_COLUMNS)].rename(columns=TABLE_COLUMNS)),
                     hide_index=True, width="stretch", height=260,
                     alt="Records of the batch with prediction, policy decision and final action")
        rows = {int(row.position): row for row in filtered.itertuples()}

        def label(position):
            row = rows[position]
            record = f" ({row.record_id})" if row.record_id is not None else ""
            return f"#{position}{record} - {row.predicted_class} - policy {row.policy_action} -> final {row.final_action}"

        position = st.selectbox(f"Record to explain ({len(rows):,} shown)", list(rows), format_func=label,
                                key="threat_record")
        _record_details(processed, position)


def _reasons(summary):
    panels = st.grid(2, min_column_width=300, gap="small")
    with panels.container(key="th_panel_reasons", height="stretch"):
        ui.render(ui.panel_heading("Policy decision reasons", "Records per reason"))
        ui.render(count_bars(summary["reasons"], ui.COBALT, "Records per policy reason"))
    with panels.container(key="th_panel_flags", height="stretch"):
        ui.render(ui.panel_heading("Warning flags", "Records per flag"))
        if summary["warning_flags"]:
            ui.render(count_bars(summary["warning_flags"], FLAG_COLOR, "Records per warning flag"))
        else:
            ui.render(ui.empty_state("No warning flags were raised in this batch.",
                                     "Flags mark weak evidence or data-quality problems."))
        st.caption("A warning flag is a reason to look more closely, not proof that an attack occurred.")


def _policy_vs_final(processed, summary, table, reduced):
    panels = st.grid(2, min_column_width=400, gap="small")
    with panels.container(key="th_panel_actions", height="stretch"):
        ui.render(ui.panel_heading("Policy action vs. final action", "Records per action"))
        frame = services.action_comparison_frame(processed)
        st.echarts_chart(action_spec(frame, reduced), height=320,
                         key=f"threat_actions_{processed.run_id}_{'still' if reduced else 'motion'}",
                         alt="Grouped bars comparing records per action: " + "; ".join(
                             f"{r.stage.split(' (')[0]} {r.action} {r.records}" for r in frame.itertuples()))
        st.caption("Blue bars: the policy's own decision. Coloured bars: the final action after simulated "
                   "IP enforcement.")
    with panels.container(key="th_panel_changes", height="stretch"):
        ui.render('<h3 class="th-sub th-sub-first">Decisions changed by enforcement</h3>')
        changed = table[table["policy_differs_from_final"]]
        if changed.empty:
            ui.render(ui.empty_state("For every record the final action equals the policy action.",
                                     "IP enforcement changed nothing in this batch."))
        else:
            pairs = (changed.groupby(["policy_action", "final_action", "enforcement"]).size()
                     .reset_index(name="Records"))
            st.dataframe(services.safe_table(pairs.rename(columns={
                "policy_action": "Policy", "final_action": "Final", "enforcement": "Enforcement"})),
                hide_index=True, width="stretch", alt="Policy action, final action and enforcement with record counts")
        ui.render('<h3 class="th-sub">Classes most often sent to policy REVIEW</h3>')
        if summary["review_classes"]:
            st.dataframe(services.safe_table(pd.DataFrame({
                "Predicted class": list(summary["review_classes"]),
                "REVIEW records": list(summary["review_classes"].values())})),
                hide_index=True, width="stretch", alt="Predicted classes with their number of policy REVIEW records")
        else:
            ui.render(ui.empty_state("No record was sent to policy REVIEW in this batch.",
                                     "Nothing is waiting for a human decision."))


def _examples(processed):
    examples = services.example_records(processed)
    cards = []
    for category in services.EXAMPLE_CATEGORIES:
        position, why = examples[category]
        details = None if position is None else services.record_explanation(processed, position)
        cards.append(example_card(category, details, why))
    with st.container(key="th_panel_examples"):
        ui.render(ui.panel_heading("Example scenarios from this batch", "Real records, one of each kind")
                  + f'<div class="th-cards">{"".join(cards)}</div>')


def _education():
    with st.expander("How the simulated policy decides"):
        st.markdown(
            "- **ALLOW** - no known attack pattern triggered the configured block or review conditions. "
            "This does **not** prove the traffic is safe.\n"
            "- **BLOCK** - the policy saw a confident attack prediction, *or* an existing simulated block "
            "on the source IP caused the final block.\n"
            "- **REVIEW** - the record needs a human: weak evidence, data-quality problems, suspicious "
            "scores, invalid or missing IPs, or other policy conditions.\n\n"
            "Details of the existing policy (unchanged here):\n"
            "- **Heartbleed, Infiltration and Web Attack - SQL Injection** have very few training examples "
            "(weak-class evidence) and are always routed to REVIEW.\n"
            "- **Web Attack - Brute Force and XSS** are often confused, so their subtype is flagged as "
            "uncertain.\n"
            "- A **warning flag** is an indicator for review, not proof of malicious activity.\n"
            "- The model only knows its **12 trained classes**; unseen attacks may be assigned a known "
            "class or BENIGN.\n"
            "- Scores are **uncalibrated** model scores, not calibrated probabilities.")


def render():
    ui.render(f"<style>{PAGE_CSS}</style>")
    _hero()
    batches = st.session_state.get("processed_batches") or []
    if not batches:
        with st.container(key="th_panel_batch"):
            ui.render(ui.empty_state("No batches have been processed in this session yet.",
                                     "Process a CSV on the Traffic Analysis page first; its decisions will be "
                                     "explained here."))
        _education()
        return

    with st.container(key="th_panel_batch"):
        processed = _select_batch(batches)
    summary = services.threat_summary(processed)
    table = services.decision_table(processed)
    _summary(summary)
    _inspector(processed, table)
    _reasons(summary)
    _policy_vs_final(processed, summary, table, ui.reduced_motion())
    _examples(processed)
    _education()
