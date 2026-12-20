"""IP Blocklist page (Day 11): the SESSION-ONLY simulated blocklist.

* Shows st.session_state.ips.blocklist - the same SimulatedBlocklist object the
  Traffic Analysis page uses. No other IPS or blocklist is ever created.
* Filters only change what is displayed.
* Manual unblock calls the existing SimulatedBlocklist.unblock() after an
  explicit confirmation; success is reported only if unblock() returned True.
* Nothing here touches a real firewall, the operating system, the network or
  the SQLite event log, and no traffic is processed.
* Design: shared ShabGard components from dashboard/ui.py. Uploaded text
  (record IDs) is HTML-escaped with ui.esc(), never shown as Markdown.
"""

import pandas as pd
import streamlit as st

from dashboard import services, ui
from dashboard.ui import esc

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


SIMULATION_NOTICE = ("Simulation only.",
                     "No real network traffic is blocked and no operating-system firewall is changed. This "
                     "blocklist lives in memory and belongs to this browser session only.")

# Page-specific layout. Must not contain "<" (st.html's sanitiser drops such <style> elements).
PAGE_CSS = """
.st-key-bl_hero { padding: 1.5rem 2rem 3.9rem; }
.st-key-bl_hero h1 { font-size: clamp(2.2rem, 3.8vw, 3.1rem); line-height: 1; letter-spacing: -.035em; }
.st-key-bl_hero .aiips-lede { margin: 0; max-width: 54ch; font-size: .98rem; }
.st-key-bl_hero .aiips-notice { margin: .4rem 0; }
.st-key-bl_panel_summary { position: relative; z-index: 3; width: calc(100% - 3.2rem) !important; margin: -3.4rem 1.6rem 0; }

.bl-bar { margin: .6rem 0 0; grid-template-columns: repeat(4, minmax(0,1fr)); box-shadow: none; border: 1px solid var(--aiips-rule); }
.bl-more { display: flex; flex-wrap: wrap; gap: .8rem 2.4rem; margin: 1rem 0 .3rem; color: var(--aiips-ink); }
.bl-more > div { display: flex; align-items: baseline; gap: .6rem; }

.bl-ip { margin: .2rem 0 .9rem; font: 600 1.35rem/1.3 var(--aiips-display); color: var(--aiips-ink); overflow-wrap: anywhere; }
.bl-ip span { font: 400 .84rem/1.4 Inter, system-ui, sans-serif; color: var(--aiips-muted); margin-left: .5rem; }
.bl-facts { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 1.2rem 2rem; }
.bl-facts h4 { margin: 0 0 .5rem; padding: 0; font: 600 .95rem/1.3 var(--aiips-display); color: var(--aiips-ink); }
.bl-facts dl { margin: 0; padding: 0; }
.bl-facts dl > div { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .15rem 1rem; padding: .42rem 0;
  border-top: 1px solid var(--aiips-rule); }
.bl-facts dt { font-size: .82rem; font-weight: 400; color: var(--aiips-muted); }
.bl-facts dd { margin: 0; font-size: .88rem; font-weight: 600; color: var(--aiips-ink); overflow-wrap: anywhere; }
.bl-facts dd small { font-size: .78rem; font-weight: 400; color: var(--aiips-muted); }
.bl-code { font: 500 .78rem/1.45 ui-monospace, "Cascadia Mono", Consolas, monospace; background: var(--aiips-cool); border-radius: .35rem;
  padding: .12rem .38rem; overflow-wrap: anywhere; }

@media (max-width: 1100px) {
  .st-key-bl_filters [data-testid="stColumn"] { min-width: calc(50% - 1rem); }
  .st-key-bl_split > * > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  .st-key-bl_split > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width: 100%; }
}
@media (max-width: 640px) {
  .st-key-bl_hero { padding: 1.3rem 1.2rem 3.6rem; }
  .st-key-bl_panel_summary { width: calc(100% - 1rem) !important; margin: -3.1rem .5rem 0; }
  .st-key-bl_filters [data-testid="stColumn"] { min-width: 100%; }
  .bl-bar { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .bl-bar .aiips-stat { padding: .9rem 1rem; }
  .bl-facts { grid-template-columns: minmax(0,1fr); }
  .bl-ip span { display: block; margin-left: 0; }
}
"""


def _time(value):
    return "-" if value is None else value.strftime(TIME_FORMAT)


# -- builders (pure; every dynamic value escaped) ---------------------------------------

def summary_bar(metrics):
    """The figures to read first. Same counts as services.blocklist_metrics()."""
    return ui.stat_bar([
        ui.stat_cell("Active blocked IPs", metrics["active"], "simulated, this session", tone="cobalt", delay_ms=150),
        ui.stat_cell("Records dropped by rules", metrics["total_dropped"], "from already-blocked IPs", tone="coral",
                     delay_ms=250),
        ui.stat_cell("Block triggers (total)", metrics["total_triggers"], "policy BLOCK decisions", delay_ms=350),
        ui.stat_cell("Permanent entries", metrics["permanent"], "until unblocked", delay_ms=450),
    ], "bl-bar")


def summary_more(metrics):
    return '<div class="bl-more">' + "".join(
        f'<div><span class="aiips-sub">{esc(label)}</span>{ui.numeral(metrics[key], label, size="sm")}</div>'
        for label, key in (("IPv4 entries", "ipv4"), ("IPv6 entries", "ipv6"), ("Expiring entries", "temporary"))) + "</div>"


def entry_facts(row):
    """Everything the blocklist recorded about one entry. The record ID is uploaded text."""
    def block(title, facts):
        return f"<div><h4>{title}</h4><dl>" + "".join(
            f'<div data-field="{esc(name)}"><dt>{esc(name)}</dt><dd>{value}</dd></div>' for name, value in facts) + "</dl></div>"

    def counted(count, last):
        return f"{esc(count)} <small>(last {esc(_time(last))})</small>"

    score = row["first_trigger_score"]
    record = f'#{row["first_trigger_position"]}'
    if row["first_trigger_record_id"] is not None:
        record += f' (ID {row["first_trigger_record_id"]})'
    synthetic = "<span>documentation / synthetic</span>" if row["documentation_address"] else ""
    return (f'<div class="bl-ip">{esc(row["ip"])}{synthetic}</div><div class="bl-facts">'
            + block("Status", (
                ("IP address (normalised)", esc(row["ip"])),
                ("Version", esc(row["ip_version"])),
                ("First blocked", esc(_time(row["blocked_at"]))),
                ("Expires", esc(_time(row["expires_at"]) if row["expires_at"] else "never (until unblocked)")),
                ("Lifetime", esc(row["lifetime"])),
                ("Active", "yes" if row["active"] else "no"),
                ("Triggers", counted(row["trigger_count"], row["last_triggered_at"])),
                ("Records dropped by this rule", counted(row["dropped_count"], row["last_dropped_at"]))))
            + block("First trigger", (
                ("Block reason (first trigger)", f'<code class="bl-code">{esc(row["block_reason"])}</code>'),
                ("First trigger class", esc(row["first_trigger_class"])),
                ("First trigger malicious score",
                 f'{"-" if score is None else f"{score:.3f}"} <small>(uncalibrated)</small>'),
                ("First trigger record", esc(record)),
                ("Policy version", esc(row["policy_version"])))) + "</div>")


# -- page sections -----------------------------------------------------------------------

def _header():
    with st.container(key="bl_hero"):
        title, note = st.columns([1.35, 1], gap="small", vertical_alignment="center")
        with title:
            ui.render(ui.eyebrow("Simulated enforcement"))
            st.title("IP Blocklist")
            ui.render('<p class="aiips-lede">Session-only <strong>simulated</strong> IP blocklist: inspection and '
                      'manual unblock.</p>')
        with note:
            ui.render(ui.notice("simulation", *SIMULATION_NOTICE, tone="dark"))


def _metrics(rows):
    metrics = services.blocklist_metrics(rows)
    with st.container(key="bl_panel_summary"):
        ui.render(ui.panel_heading("Blocklist summary", "Active entries only") + summary_bar(metrics) + summary_more(metrics))


def _filters(rows):
    with st.container(key="bl_filters"):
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
        ui.render(ui.empty_state("No blocklist entries match the current filters.", "Change or clear a filter."))
        return
    frame = pd.DataFrame(filtered)[list(TABLE_COLUMNS)]
    frame["ip"] = [services.label_ip(ip) for ip in frame["ip"]]
    for column in ("blocked_at", "expires_at"):
        frame[column] = [_time(v) for v in frame[column]]
    frame["expires_at"] = frame["expires_at"].replace("-", "never (until unblocked)")
    st.dataframe(frame.rename(columns=TABLE_COLUMNS), hide_index=True, width="stretch",
                 alt="Active simulated blocklist entries, oldest first")


def _details(filtered):
    with st.container(key="bl_panel_details"):
        ui.render(ui.panel_heading("Entry details", "From the filtered entries"))
        if not filtered:
            st.caption("No entry to inspect.")
            return
        by_ip = {row["ip"]: row for row in filtered}
        ip = st.selectbox("Blocklist entry", list(by_ip), format_func=services.label_ip, key="bl_detail_ip")
        row = by_ip[ip]
        ui.render(entry_facts(row))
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
    """Explicit, confirmed removal of one entry. Lists every entry, whatever the filters show."""
    with st.container(key="bl_panel_unblock"):
        ui.render(ui.panel_heading("Manual unblock", "Needs your confirmation"))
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
                   "from this IP are judged by the policy again. Logged SQLite events and real firewalls are "
                   "not changed.")


def _education(config):
    duration = config["block_duration_seconds"]
    lifetime = ("Blocks in this session are **permanent** until manually unblocked."
                if duration is None else f"Blocks in this session expire after **{duration:g} seconds**.")
    with st.expander("How the simulated blocklist works"):
        st.markdown(
            "- **How an IP is added:** when the policy decides BLOCK for a record with a valid, "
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
    ui.render(f"<style>{PAGE_CSS}</style>")
    _header()
    ips = st.session_state.get("ips")
    if ips is None:
        st.error("The simulated IPS is not available in this session.")
        return
    blocklist = ips.blocklist                    # the shared session blocklist
    rows = services.blocklist_rows(blocklist)
    config = services.blocklist_config_summary(blocklist)

    _metrics(rows)
    with st.container(key="bl_panel_entries"):
        ui.render(ui.panel_heading("Blocked addresses", "Filters only change what is shown"))
        if rows:
            filtered = _filters(rows)
            _table(filtered, len(rows))
        else:
            ui.render(ui.empty_state("No IPs are currently blocked in this session.",
                                     "Entries appear here after the Traffic Analysis page processes a batch whose "
                                     "policy decisions include BLOCK."))
    if rows:
        with st.container(key="bl_split"):
            details, unblock = st.columns([1.75, 1], gap="small")
            with details:
                _details(filtered)
            with unblock:
                _unblock(rows)
    else:
        _unblock(rows)
    _education(config)
