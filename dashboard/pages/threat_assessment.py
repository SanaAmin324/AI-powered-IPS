"""Threat Assessment page (Day 11): explains decisions that were ALREADY made.

Read-only. Everything shown comes from the ProcessedBatch objects stored in
st.session_state.processed_batches by the Traffic Analysis page. This page
never calls the prediction engine or the IPS again, never touches the
blocklist and never writes the event log - choosing another batch or record
only changes what is displayed.
"""

import pandas as pd
import streamlit as st

from dashboard import services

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


def _fmt_score(value):
    return "-" if value is None else f"{value:.3f}"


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
    st.caption(f"Run ID `{batch.run_id}` - processed {batch.processed_at:%Y-%m-%d %H:%M:%S} UTC - "
               f"source IPs: {batch.prepared.ip_origin}. Showing the stored results; nothing is re-run.")
    return batch


def _summary(summary):
    st.subheader("Threat summary")
    st.markdown("**Policy decision (Day 8)**")
    total, p_allow, p_block, p_review = st.columns(4)
    total.metric("Records", summary["records"])
    for column, action in zip((p_allow, p_block, p_review), ACTIONS):
        column.metric(f"Policy {action}", summary["policy_actions"][action])
    st.markdown("**Final action after simulated IP enforcement (Day 9)**")
    f_allow, f_block, f_review, differs = st.columns(4)
    for column, action in zip((f_allow, f_block, f_review), ACTIONS):
        column.metric(f"Final {action}", summary["final_actions"][action])
    differs.metric("Final differs from policy", summary["policy_differs_from_final"])
    st.markdown("**Review queue and warnings**")
    high, low, warned, flags = st.columns(4)
    high.metric("REVIEW - HIGH priority", summary["review_priorities"]["HIGH"])
    low.metric("REVIEW - LOW priority", summary["review_priorities"]["LOW"])
    warned.metric("Records with warnings", summary["records_with_warnings"])
    flags.metric("Warning flags raised", sum(summary["warning_flags"].values()))
    st.caption("Priorities belong to policy REVIEW decisions. A final BLOCK is not a model prediction: it "
               "may come from an existing simulated block on the source IP.")


def _bar(counts, label, color="#f9a825"):
    frame = pd.DataFrame({label: list(counts), "Records": list(counts.values())})
    st.bar_chart(frame, x=label, y="Records", color=color, horizontal=True)


def _analysis(processed, summary):
    st.subheader("Warnings and reasons")
    reasons_col, warnings_col = st.columns(2)
    with reasons_col:
        st.markdown("**Policy decision reasons**")
        _bar(summary["reasons"], "Reason")
    with warnings_col:
        st.markdown("**Warning flags**")
        if summary["warning_flags"]:
            _bar(summary["warning_flags"], "Warning flag")
        else:
            st.info("No warning flags were raised in this batch.")
    st.caption("A warning flag is a reason to look more closely, not proof that an attack occurred.")

    st.markdown("**Policy vs. final action**")
    st.bar_chart(services.action_comparison_frame(processed), x="action", y="records", color="stage",
                 stack=False, x_label="Action", y_label="Records")

    review_col, differs_col = st.columns(2)
    with review_col:
        st.markdown("**Classes most often sent to policy REVIEW**")
        if summary["review_classes"]:
            st.dataframe(services.safe_table(pd.DataFrame({
                "Predicted class": list(summary["review_classes"]),
                "REVIEW records": list(summary["review_classes"].values())})),
                hide_index=True, width="stretch")
        else:
            st.info("No record was sent to policy REVIEW in this batch.")
    with differs_col:
        st.markdown("**Policy action vs. final action (counts)**")
        table = services.decision_table(processed)
        changed = table[table["policy_differs_from_final"]]
        if changed.empty:
            st.info("For every record the final action equals the policy action.")
        else:
            pairs = (changed.groupby(["policy_action", "final_action", "enforcement"]).size()
                     .reset_index(name="Records"))
            st.dataframe(services.safe_table(pairs.rename(columns={
                "policy_action": "Policy", "final_action": "Final", "enforcement": "Enforcement"})),
                hide_index=True, width="stretch")


def _record_details(processed, position):
    details = services.record_explanation(processed, position)
    model, policy, enforcement = details["model"], details["policy"], details["enforcement"]
    heading = f"Record #{details['position']}"
    if details["record_id"] is not None:
        heading += f" - ID `{details['record_id']}`"
    if details["true_label"] is not None:
        heading += f" - supplied label: {details['true_label']}"
    st.markdown(f"**{heading}**")

    model_col, policy_col, enforce_col = st.columns(3)
    with model_col:
        st.markdown("**1. Model prediction (Day 7)**")
        st.markdown(f"- Predicted class: **{model['predicted_class'] or '(none - invalid input)'}**\n"
                    f"- Malicious score: **{_fmt_score(model['malicious_score'])}**\n"
                    f"- Predicted-class score: **{_fmt_score(model['predicted_class_score'])}**\n"
                    f"- Imputed features: **{model['imputed_feature_count'] if model['imputed_feature_count'] is not None else '-'}**")
    with policy_col:
        st.markdown("**2. Policy decision (Day 8)**")
        flags = ", ".join(policy["warning_flags"]) or "none"
        st.markdown(f"- Action: **{policy['action']}**"
                    + (f" (priority **{policy['priority']}**)" if policy["priority"] else "") + "\n"
                    f"- Reason: `{policy['primary_reason']}`\n"
                    f"- Warning flags: {flags}")
        st.info(services.safe_explanation(policy["primary_reason"], policy["explanation"]))
        if policy["error"]:
            st.error(f"Input error: {services.safe_input_error(policy['error'])}")
    with enforce_col:
        st.markdown("**3. Simulated enforcement (Day 9)**")
        st.markdown(f"- Final action: **{enforcement['final_action']}**\n"
                    f"- Enforcement: `{enforcement['enforcement']}`\n"
                    f"- Source IP: **{services.label_ip(enforcement['source_ip'])}**\n"
                    f"- IP origin: {enforcement['source_ip_origin']}\n"
                    f"- IP status: **{enforcement['ip_status']}**")
        if enforcement["block_trigger_count"] is not None:
            st.caption(f"Block entry after this record: {enforcement['block_trigger_count']} trigger(s), "
                       f"{enforcement['block_dropped_count']} dropped record(s).")
        st.caption(enforcement["description"])
        if enforcement["source_ip_error"]:
            st.caption(f"IP error: {services.safe_ip_error(enforcement['source_ip_error'])}")
    st.caption(model["score_note"].capitalize() + ".")


def _inspector(processed):
    st.subheader("Inspect a record")
    table = services.decision_table(processed)
    filter_name = st.selectbox("Show", list(RECORD_FILTERS), key="threat_record_filter")
    filtered = RECORD_FILTERS[filter_name](table)
    if filtered.empty:
        st.info(f"No records match '{filter_name}' in this batch.")
        return
    st.dataframe(services.safe_table(filtered[list(TABLE_COLUMNS)].rename(columns=TABLE_COLUMNS)),
                 hide_index=True, width="stretch", height=260)
    rows = {int(row.position): row for row in filtered.itertuples()}

    def label(position):
        row = rows[position]
        record = f" ({row.record_id})" if row.record_id is not None else ""
        return f"#{position}{record} - {row.predicted_class} - policy {row.policy_action} -> final {row.final_action}"

    position = st.selectbox(f"Record to explain ({len(rows):,} shown)", list(rows), format_func=label,
                            key="threat_record")
    _record_details(processed, position)


def _examples(processed):
    st.subheader("Example scenarios from this batch")
    examples = services.example_records(processed)
    titles = {"ALLOW": "An ALLOW case", "BLOCK": "A BLOCK case", "REVIEW": "A REVIEW case",
              "DIFFERS": "Policy and final action differ"}
    columns = st.columns(4)
    for column, category in zip(columns, services.EXAMPLE_CATEGORIES):
        position, why = examples[category]
        with column:
            st.markdown(f"**{titles[category]}**")
            if position is None:
                st.caption("No record of this kind in this batch.")
                continue
            details = services.record_explanation(processed, position)
            policy, enforcement = details["policy"], details["enforcement"]
            st.markdown(f"Record **#{position}** - {details['model']['predicted_class'] or '(invalid input)'}\n\n"
                        f"Policy **{policy['action']}** (`{policy['primary_reason']}`) -> final "
                        f"**{enforcement['final_action']}** (`{enforcement['enforcement']}`)")
            st.caption(f"Why selected: {why}.")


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
    st.title("Threat Assessment")
    st.caption("Why each decision was made - model prediction, policy decision and simulated enforcement")
    batches = st.session_state.get("processed_batches") or []
    if not batches:
        st.info("No batches have been processed in this session yet. Process a CSV on the "
                "**Traffic Analysis** page first; its decisions will be explained here.")
        _education()
        return

    processed = _select_batch(batches)
    summary = services.threat_summary(processed)
    _summary(summary)
    st.divider()
    _analysis(processed, summary)
    st.divider()
    _inspector(processed)
    st.divider()
    _examples(processed)
    st.divider()
    _education()
