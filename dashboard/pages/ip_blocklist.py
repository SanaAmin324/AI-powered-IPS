"""IP Blocklist page (Day 11): the SESSION-ONLY simulated blocklist.

* Shows st.session_state.ips.blocklist - the same SimulatedBlocklist object the
  Traffic Analysis page uses. No other IPS or blocklist is ever created.
* Filters only change what is displayed.
* Manual unblock calls the existing SimulatedBlocklist.unblock() after an
  explicit confirmation; success is reported only if unblock() returned True.
* Nothing here touches a real firewall, the operating system, the network or
  the SQLite event log, and no traffic is processed.
"""

import pandas as pd
import streamlit as st

from dashboard import services

TIME_FORMAT = "%Y-%m-%d %H:%M:%S UTC"
ALL = "All"
TABLE_COLUMNS = {
    "ip": "IP address",
    "ip_version": "Version",
    "blocked_at": "First blocked",
    "expires_at": "Expires",
    "lifetime": "Lifetime",
    "block_reason": "Block reason (first trigger)",
    "trigger_count": "Triggers",
    "dropped_count": "Records dropped",
    "active": "Active",
}


def _time(value):
    return "-" if value is None else value.strftime(TIME_FORMAT)


def _header():
    st.title("IP Blocklist")
    st.caption("Session-only **simulated** IP blocklist - inspection and manual unblock")
    st.warning("**Simulation only.** No real network traffic is blocked and no operating-system firewall "
               "is changed. This blocklist lives in memory and belongs to this browser session only.")


def _metrics(rows):
    metrics = services.blocklist_metrics(rows)
    active, ipv4, ipv6, triggers = st.columns(4)
    active.metric("Active blocked IPs", metrics["active"])
    ipv4.metric("IPv4 entries", metrics["ipv4"])
    ipv6.metric("IPv6 entries", metrics["ipv6"])
    triggers.metric("Block triggers (total)", metrics["total_triggers"])
    dropped, temporary, permanent, spacer = st.columns(4)
    dropped.metric("Records dropped by rules", metrics["total_dropped"])
    temporary.metric("Expiring entries", metrics["temporary"])
    permanent.metric("Permanent entries", metrics["permanent"])


def _filters(rows):
    search_col, version_col, lifetime_col, reason_col = st.columns(4)
    search = search_col.text_input("Search IP address", key="bl_search", placeholder="e.g. 192.0.2")
    version = version_col.selectbox("IP version", [ALL, "IPv4", "IPv6"], key="bl_version")
    lifetime = lifetime_col.selectbox("Lifetime", [ALL, "permanent", "temporary"], key="bl_lifetime")
    reasons = sorted({r["block_reason"] for r in rows if r["block_reason"]})
    reason = reason_col.selectbox("Block reason", [ALL] + reasons, key="bl_reason")
    return services.filter_blocklist_rows(
        rows, search=search, ip_version=None if version == ALL else version,
        lifetime=None if lifetime == ALL else lifetime, block_reason=None if reason == ALL else reason)


def _table(filtered, total):
    st.markdown(f"**Entries** ({len(filtered)} of {total} shown)")
    if not filtered:
        st.info("No blocklist entries match the current filters.")
        return
    frame = pd.DataFrame(filtered)[list(TABLE_COLUMNS)]
    frame["ip"] = [services.label_ip(ip) for ip in frame["ip"]]
    for column in ("blocked_at", "expires_at"):
        frame[column] = [_time(v) for v in frame[column]]
    frame["expires_at"] = frame["expires_at"].replace("-", "never (until unblocked)")
    st.dataframe(frame.rename(columns=TABLE_COLUMNS), hide_index=True, width="stretch")


def _details(filtered):
    st.subheader("Entry details")
    if not filtered:
        st.caption("No entry to inspect.")
        return
    by_ip = {row["ip"]: row for row in filtered}
    ip = st.selectbox("Blocklist entry", list(by_ip), format_func=services.label_ip, key="bl_detail_ip")
    row = by_ip[ip]
    left, right = st.columns(2)
    with left:
        st.markdown(f"- IP address (normalised): **{row['ip']}**\n"
                    f"- Version: **{row['ip_version']}**\n"
                    f"- First blocked: **{_time(row['blocked_at'])}**\n"
                    f"- Expires: **{_time(row['expires_at']) if row['expires_at'] else 'never (until unblocked)'}**\n"
                    f"- Lifetime: **{row['lifetime']}**\n"
                    f"- Active: **{'yes' if row['active'] else 'no'}**")
    with right:
        score = row["first_trigger_score"]
        st.markdown(f"- Block reason (first trigger): `{row['block_reason']}`\n"
                    f"- First trigger class: **{row['first_trigger_class']}**\n"
                    f"- First trigger malicious score: **{'-' if score is None else f'{score:.3f}'}** (uncalibrated)\n"
                    f"- First trigger record: #{row['first_trigger_position']}"
                    + (f" (ID `{row['first_trigger_record_id']}`)" if row["first_trigger_record_id"] is not None else "")
                    + f"\n- Triggers: **{row['trigger_count']}** (last {_time(row['last_triggered_at'])})\n"
                    f"- Records dropped by this rule: **{row['dropped_count']}** (last {_time(row['last_dropped_at'])})\n"
                    f"- Policy version: {row['policy_version']}")
    notes = ["A trigger count counts simulated policy BLOCK decisions, not necessarily distinct attacks.",
             "A blocklist entry is not proof that the address belongs to an attacker."]
    if row["documentation_address"]:
        notes.append("This is a documentation address used for synthetic demos - not a real source address.")
    st.caption(" ".join(notes))


def _do_unblock(ip):
    """Button callback: runs before the next rerun, so the checkbox can be reset."""
    state = st.session_state
    confirm_key = f"bl_confirm_{ip}"
    if not state.get(confirm_key):
        state.bl_message = ("error", "Not unblocked: tick the confirmation box first.")
        return
    status, message = services.unblock_ip(state.ips.blocklist, ip)
    state.bl_message = ("success" if status == services.UNBLOCKED else "warning", message)
    state[confirm_key] = False


def _unblock(rows):
    st.subheader("Manual unblock")
    message = st.session_state.pop("bl_message", None)
    if message:
        getattr(st, message[0])(message[1])
    if not rows:
        st.caption("There is nothing to unblock.")
        return
    ip = st.selectbox("IP address to unblock", [r["ip"] for r in rows], format_func=services.label_ip,
                      key="bl_unblock_ip")
    confirmed = st.checkbox(f"I confirm that I want to remove **{ip}** from the simulated blocklist.",
                            key=f"bl_confirm_{ip}")
    st.button(f"Unblock {ip}", type="primary", disabled=not confirmed, key="bl_unblock_button",
              on_click=_do_unblock, args=(ip,))
    st.caption("Unblocking only removes the entry from this session's in-memory blocklist. Later batches "
               "from this IP are judged by the policy again. Logged SQLite events are not changed.")


def _education(config):
    duration = config["block_duration_seconds"]
    lifetime = ("Blocks in this session are **permanent** until manually unblocked."
                if duration is None else f"Blocks in this session expire after **{duration:g} seconds**.")
    with st.expander("How the simulated blocklist works"):
        st.markdown(
            "- **How an IP is added:** when the Day 8 policy decides BLOCK for a record with a valid, "
            "non-protected source IP, the simulated IPS adds that IP (`NEW_BLOCK`).\n"
            "- **New block vs. existing-rule block:** `NEW_BLOCK` means this record's own decision created "
            "the entry; `BLOCKED_BY_EXISTING_RULE` means the IP was already listed, so the record was "
            "dropped whatever its own decision was.\n"
            f"- **Lifetime:** {lifetime} Expired entries are removed automatically and no longer count as "
            "blocked; no expiry history is kept.\n"
            "- **Manual unblock** removes one entry from this session's blocklist; later records from that "
            "IP are assessed by the policy again.\n"
            "- **Not a real firewall:** this is a Python dictionary in memory. No traffic is blocked, no "
            "firewall rule is created and nothing is sent over the network.")
        if config["protected_networks"]:
            st.caption("Protected networks (never auto-blocked): " + ", ".join(config["protected_networks"]))


def render():
    _header()
    ips = st.session_state.get("ips")
    if ips is None:
        st.error("The simulated IPS is not available in this session.")
        return
    blocklist = ips.blocklist                    # the shared session blocklist
    rows = services.blocklist_rows(blocklist)
    config = services.blocklist_config_summary(blocklist)

    _metrics(rows)
    if not rows:
        st.info("No IPs are currently blocked in this session. Entries appear here after the Traffic "
                "Analysis page processes a batch whose policy decisions include BLOCK.")
    else:
        st.divider()
        filtered = _filters(rows)
        _table(filtered, len(rows))
        st.divider()
        _details(filtered)
    st.divider()
    _unblock(rows)
    st.divider()
    _education(config)
