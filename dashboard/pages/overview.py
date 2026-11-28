"""Overview page - the dashboard's landing page (Day 11; "Cobalt Signal" redesign).

Shows system status, the current session's results, recent logged events and
charts. It only READS existing session objects (it never creates a second IPS or
blocklist) and opens the event database through short-lived service calls -
and only if the database file already exists, so merely viewing this page never
creates a database.

Every figure and chart is a real value: the saved model metadata (fingerprint,
version, classes), this browser session's processed outcomes (predicted class,
malicious score, final action) and the event database. The stage rail shows the
processing order; it is labelled as such and never suggests live traffic.
"""

from collections import Counter

import pandas as pd
import streamlit as st

from dashboard import services, ui
from dashboard.ui import DECISIONS, esc
from src.database.event_store import DEFAULT_DB_PATH, EventStoreError

RECENT_EVENT_COLUMNS = {
    "logged_at": "Logged at (UTC)",
    "source_ip": "Source IP",
    "predicted_class": "Predicted class",
    "policy_action": "Policy action",
    "final_action": "Final action",
    "enforcement": "Enforcement",
}
ACTIONS = services.ACTION_NAMES                       # ("ALLOW", "BLOCK", "REVIEW")
ACTION_COLORS = {action: DECISIONS[action]["color"] for action in ACTIONS}
TIME_COLUMN = "Logged (UTC)"
FILTER_KEY = "overview_action_filter"
FILTER_ALL = "All"
FILTER_OPTIONS = (FILTER_ALL,) + ACTIONS
RECENT_LIMIT = 10

# Predicted-class families for the flow diagram (validated palette; every node is
# also labelled with its class name and count, so colour is never the only cue).
FAMILY_COLORS = {"benign": ui.TURQUOISE, "dos": ui.COBALT, "web": "#B5862A", "brute": "#A8489A",
                 "other": "#7A819C", "invalid": "#B8BCCB"}
FAMILY_LABELS = {"benign": "Benign", "dos": "DoS", "web": "Web attack", "brute": "Brute force",
                 "other": "Other attack", "invalid": "Invalid input"}

# No "<" may appear in injected CSS: st.html's sanitiser drops a <style> element
# whose text contains one.
PAGE_CSS = """
.st-key-ov_hero { border-radius: 24px; padding: 2.1rem 2.3rem 5.6rem;
  background: radial-gradient(circle at 1px 1px, rgba(255,255,255,.13) 1px, transparent 1.5px) 0 0 / 18px 18px,
              linear-gradient(118deg, #1C36D9 0%, #2546F0 52%, #4A3DE6 100%);
  box-shadow: 0 30px 60px -42px rgba(28,54,217,.75); }
.st-key-ov_hero h1 { color: #FFFFFF; font-size: clamp(3rem, 5.6vw, 4.6rem); line-height: .95; letter-spacing: -.045em;
  font-weight: 650; padding: .1rem 0 .55rem; }
.st-key-ov_hero .aiips-eyebrow { color: #BFD0FF; }
.ov-lede { color: #DCE4FF; font-size: 1.04rem; line-height: 1.6; max-width: 46ch; margin: 0 0 1.1rem; }
.ov-lede strong { color: #FFFFFF; font-weight: 600; }

.ov-fp { background: rgba(8,16,92,.28); border: 1px solid rgba(255,255,255,.22); border-radius: 18px;
  padding: 1rem 1.1rem 1.05rem; color: #FFFFFF; }
.ov-fp-top { display:flex; justify-content:space-between; align-items:center; gap:.6rem; margin-bottom:.8rem;
  font: 600 .68rem/1 var(--aiips-display); letter-spacing:.14em; text-transform:uppercase; color:#C9D5FF; }
.ov-fp-ok { display:inline-flex; gap:.3rem; align-items:center; background: var(--aiips-mint); color:#0B1A5E;
  padding:.34rem .55rem; border-radius:999px; letter-spacing:.08em; }
.ov-fp-bad { background:#FFD9D4; color:#8A1F14; }
.ov-fp-grid { display:grid; grid-template-columns: repeat(16, minmax(0,1fr)); gap: 3px; }
.ov-fp-grid i { display:block; aspect-ratio: 1; border-radius: 3px; background: var(--aiips-mint); opacity: var(--o);
  transition: transform .15s ease; }
.ov-fp-grid i:hover { transform: scale(1.4); }
.aiips-cell { animation: ov-cell .5s ease-out both; animation-delay: calc(var(--k) * 10ms + 250ms); }
@keyframes ov-cell { from { opacity: 0; transform: scale(.3); } }
.ov-fp-cap { margin:.55rem 0 0; font-size:.72rem; color:#B3C2FF; }
.ov-fp-meta { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:.6rem; margin-top:.85rem;
  padding-top:.8rem; border-top: 1px solid rgba(255,255,255,.18); }
.ov-fp-meta .ov-fp-k { display:block; font: 600 .62rem/1.2 var(--aiips-display); letter-spacing:.12em; text-transform:uppercase;
  color:#C9D5FF; margin-bottom:.4rem; }
.ov-fp-hash { margin:.75rem 0 0; font: 500 .7rem/1.55 Consolas, "Cascadia Mono", ui-monospace, monospace;
  color:#C2CEFF; word-spacing:.25em; }

.ov-vitals { position: relative; z-index: 3; margin: -4.6rem 1.6rem .5rem; display:grid;
  grid-template-columns: minmax(0,1fr) minmax(0,2.4fr) minmax(0,1fr) minmax(0,1fr); background:#FFFFFF;
  border-radius: 20px; overflow: hidden; box-shadow: 0 26px 50px -30px rgba(23,35,140,.5), 0 0 0 1px rgba(20,26,58,.05); }
.ov-v { padding: 1.1rem 1.3rem 1.05rem; min-width:0; display:flex; flex-direction:column; gap:.45rem; }
.ov-v + .ov-v { border-left: 1px solid var(--aiips-rule); }
.ov-v-cobalt { background: var(--aiips-cobalt); color:#FFFFFF; }
.ov-v-cobalt .ov-lbl, .ov-v-cobalt .ov-sub { color: rgba(255,255,255,.86); }
.ov-v-coral { background: #FDEDEA; color: #9E2E24; }
.ov-v-coral .ov-lbl, .ov-v-coral .ov-sub { color: #8F3A30; }
.ov-lbl { font: 600 .68rem/1.2 var(--aiips-display); letter-spacing:.13em; text-transform:uppercase; color: var(--aiips-muted); }
.ov-sub { font-size:.76rem; line-height:1.4; color: var(--aiips-muted); }
.ov-mix { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.8rem; }
.ov-mix-item { display:flex; gap:.65rem; align-items:center; min-width:0; }
.ov-mix-item > div { display:flex; flex-direction:column; gap:.35rem; min-width:0; }
.ov-mix-item .aiips-ring { transition: transform .2s ease; }
.ov-mix-item:hover .aiips-ring { transform: scale(1.08); }
.ov-pct { font-size:.76rem; color: var(--aiips-muted); margin-left:.3rem; font-variant-numeric: tabular-nums; }

[class*="st-key-ov_panel_"] { background:#FFFFFF; border:1px solid #E9E6DF; border-radius: 20px;
  padding: 1.2rem 1.4rem 1rem; box-shadow: 0 1px 0 rgba(20,26,58,.03); }

.ov-rail { display:flex; flex-wrap:wrap; align-items:center; row-gap:.55rem; margin:.8rem 0 .2rem; }
.ov-stage { display:inline-flex; gap:.4rem; align-items:center; padding:.42rem .62rem; border-radius:.6rem;
  background:#F2F4FE; font-size:.8rem; color: var(--aiips-ink); white-space:nowrap; }
.ov-stage b { font: 700 .84rem/1 var(--aiips-display); color: var(--aiips-cobalt); }
.ov-wire { flex: 1 1 1.6rem; min-width:1.6rem; height:2px; margin:0 .45rem; border-radius:2px; position:relative;
  background: linear-gradient(90deg, var(--aiips-cobalt), var(--aiips-turquoise)); transform-origin: left center; }
.ov-wire::after { content:""; position:absolute; right:-1px; top:-3.5px; width:7px; height:7px;
  border-top:2px solid var(--aiips-turquoise); border-right:2px solid var(--aiips-turquoise); transform: rotate(45deg); }
.ov-legend { display:flex; flex-wrap:wrap; gap:.35rem 1.1rem; font-size:.78rem; color: var(--aiips-muted); margin:.55rem 0 0; }
.ov-legend i { display:inline-block; width:10px; height:10px; border-radius:3px; background: var(--c);
  margin-right:.4rem; vertical-align:-1px; }
.ov-legend b { font-weight:600; color: var(--aiips-ink); }
.ov-insight { margin:.35rem 0 0; font-size:.84rem; color: var(--aiips-muted); }
.ov-insight strong { color: #5B3FD9; }

.ov-ledger { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.8rem; margin:.9rem 0 .3rem;
  padding-bottom:.8rem; border-bottom: 1px dashed var(--aiips-rule); }
.ov-led { display:flex; flex-direction:column; gap:.4rem; min-width:0; color: var(--aiips-ink); }

.ov-key { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 1.2rem; margin: .7rem 0 .9rem; }
.ov-key > div { display:flex; flex-direction:column; gap:.45rem; padding-top:.8rem; border-top: 3px solid var(--c); }
.ov-key p { margin:0; font-size:.86rem; line-height:1.5; color: var(--aiips-muted); }
.ov-key-title { font: 600 1.15rem/1.25 var(--aiips-display); margin:.6rem 0 0; color: var(--aiips-ink); }

@media (max-width: 1100px) {
  .ov-vitals { grid-template-columns: repeat(2, minmax(0,1fr)); margin: -4.4rem .8rem .5rem; }
  .ov-v-mixcell { grid-column: span 2; order: 3; border-left: 0 !important; border-top: 1px solid var(--aiips-rule); }
  .ov-fp-meta { grid-template-columns: repeat(2, minmax(0,1fr)); }
}
@media (max-width: 640px) {
  .st-key-ov_hero { padding: 1.5rem 1.2rem 5.2rem; border-radius: 18px; }
  .ov-vitals { grid-template-columns: 1fr; margin: -4.2rem .4rem .5rem; }
  .ov-v + .ov-v { border-left: 0; border-top: 1px solid var(--aiips-rule); }
  .ov-v-mixcell { grid-column: auto; order: 0; }
  .ov-mix, .ov-ledger, .ov-key { grid-template-columns: 1fr; }
  .ov-wire { display: none; }
  .ov-rail { gap: .4rem; }
}
"""


# -- data (pure; read-only access to the session's processed outcomes) ---------------

def session_outcomes(processed_batches):
    return [outcome for batch in (processed_batches or ()) for outcome in batch.outcomes]


def class_name(outcome):
    return outcome.policy_decision.predicted_class or services.INVALID_CLASS_LABEL


def class_family(name):
    if name == "BENIGN":
        return "benign"
    if name == services.INVALID_CLASS_LABEL:
        return "invalid"
    if name.startswith(("DoS", "DDoS")):
        return "dos"
    if name.startswith("Web Attack"):
        return "web"
    if name.endswith("Patator"):
        return "brute"
    return "other"


def flow_counts(outcomes):
    """[(predicted class, final action, records)] ordered so that the diagram has few
    crossings: grouped by final action, then by size."""
    counts = Counter((class_name(o), o.final_action.value) for o in outcomes)
    return sorted(((c, a, n) for (c, a), n in counts.items()),
                  key=lambda row: (ACTIONS.index(row[1]), -row[2], row[0]))


def flow_spec(rows, reduced=True):
    """Sankey: predicted classes (left) -> final actions (right). Returns
    (spec, node names, links) so a selection can be mapped back to an action."""
    classes = list(dict.fromkeys(row[0] for row in rows))
    class_totals = Counter()
    action_totals = Counter()
    for name, action, n in rows:
        class_totals[name] += n
        action_totals[action] += n
    actions = [a for a in ACTIONS if action_totals[a]]
    nodes = ([{"name": c, "depth": 0, "itemStyle": {"color": FAMILY_COLORS[class_family(c)]},
               "label": {"formatter": f"{c}   {class_totals[c]}"}} for c in classes]
             + [{"name": a, "depth": 1, "itemStyle": {"color": DECISIONS[a]["color"]},
                 "label": {"formatter": f"{a}   {action_totals[a]}", "position": "right", "fontSize": 15,
                           "fontWeight": 700, "fontFamily": "Space Grotesk", "color": DECISIONS[a]["ink"]}}
                for a in actions])
    links = [{"source": c, "target": a, "value": int(n)} for c, a, n in rows]
    spec = {
        "tooltip": {"trigger": "item", "valueFormatter": "%,d records"},
        "series": [{
            "type": "sankey", "left": 4, "right": 130, "top": 6, "bottom": 6,
            "nodeWidth": 14, "nodeGap": 9, "layoutIterations": 0, "draggable": False,
            "selectedMode": "single", "emphasis": {"focus": "adjacency", "lineStyle": {"opacity": 0.62}},
            "lineStyle": {"color": "gradient", "opacity": 0.34, "curveness": 0.55},
            "label": {"color": ui.INK, "fontSize": 12, "fontWeight": 500},
            "select": {"itemStyle": {"borderColor": ui.INK, "borderWidth": 1.5}},
            "data": nodes, "links": links,
        }],
        **ui.chart_motion(reduced, duration=1100),
    }
    return spec, [n["name"] for n in nodes], links


def flow_height(rows):
    return max(340, 34 * len({row[0] for row in rows}) + 24)


def flow_selected_action(selection, nodes, links, current=FILTER_ALL):
    """Sankey selection -> final-action filter. A decision node or a band selects
    that action; a class node leaves the filter unchanged; an empty selection
    (clicking the selected item again) clears it."""
    groups = (selection or {}).get("selected", [])
    if not any(group.get("data_indices") for group in groups):
        return FILTER_ALL
    found = []
    for group in groups:
        for index in group.get("data_indices", []):
            if group.get("data_type") == "edge" and 0 <= index < len(links):
                found.append(links[index]["target"])
            elif group.get("data_type") == "node" and 0 <= index < len(nodes) and nodes[index] in ACTIONS:
                found.append(nodes[index])
    if not found:
        return current
    fresh = [a for a in found if a != current]
    return fresh[0] if fresh else found[0]


def jitter(index):
    """Deterministic vertical offset in [-0.7, 0.7]; it only separates overlapping dots."""
    return round((((index * 37) % 11) / 10 - 0.5) * 1.4, 3)


def score_points(outcomes):
    """{action: [[malicious score, jitter, predicted class], ...]} and the number of
    records without a score (invalid input)."""
    points, missing = {a: [] for a in ACTIONS}, 0
    for i, outcome in enumerate(outcomes):
        score = outcome.policy_decision.malicious_score
        if score is None or score != score:                  # None or NaN
            missing += 1
            continue
        points[outcome.final_action.value].append([round(float(score), 4), jitter(i), class_name(outcome)])
    return points, missing


def score_spec(points, policy, reduced=True):
    """Strip plot of every scored record against the policy's real thresholds."""
    allow, block = policy.allow_max_malicious_score, policy.block_min_malicious_score
    guide = {"type": "scatter", "name": "Policy thresholds", "data": [], "silent": True,
             "markArea": {"silent": True, "data": [
                 [{"xAxis": 0, "itemStyle": {"color": "rgba(14,159,126,.08)"}}, {"xAxis": allow}],
                 [{"xAxis": block, "itemStyle": {"color": "rgba(240,88,74,.08)"}}, {"xAxis": 1}]]},
             "markLine": {"silent": True, "symbol": "none",
                          "lineStyle": {"color": ui.INK, "type": "dashed", "width": 1},
                          "label": {"formatter": "{b}", "color": ui.INK, "fontWeight": 600},
                          "data": [{"xAxis": allow, "name": f"ALLOW below {allow:.2f}"},
                                   {"xAxis": block, "name": f"BLOCK from {block:.2f}"}]}}
    series = [guide] + [{
        "type": "scatter", "name": a, "data": points[a], "symbolSize": 11,
        "itemStyle": {"color": DECISIONS[a]["color"], "borderColor": "#FFFFFF", "borderWidth": 1.5},
        "emphasis": {"scale": 1.6}, "tooltip": {"formatter": "{a} · {@[2]} · score {@[0]}"},
    } for a in ACTIONS]
    return {
        "grid": {"left": 12, "right": 18, "top": 30, "bottom": 58},
        "legend": {"data": list(ACTIONS), "bottom": 0, "left": 0, "icon": "circle", "itemWidth": 10,
                   "textStyle": {"color": ui.INK}},
        "tooltip": {"trigger": "item"},
        "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Malicious score (uncalibrated)",
                  "nameLocation": "middle", "nameGap": 28, "splitLine": {"show": False},
                  "axisLine": {"lineStyle": {"color": "#D8D6CF"}}},
        "yAxis": {"type": "value", "min": -1, "max": 1, "show": False},
        "series": series,
        **ui.chart_motion(reduced, duration=800),
    }


def _time_labels(starts):
    """Readable, unique category labels for the activity buckets (UTC)."""
    starts = list(starts)
    span = (starts[-1] - starts[0]) if len(starts) > 1 else pd.Timedelta(0)
    step = (starts[1] - starts[0]) if len(starts) > 1 else pd.Timedelta(minutes=1)
    if step < pd.Timedelta(minutes=1):
        fmt = "%H:%M:%S"
    elif span < pd.Timedelta(days=1) and starts[0].date() == starts[-1].date():
        fmt = "%H:%M"
    else:
        fmt = "%d %b %H:%M"
    labels = [s.strftime(fmt) for s in starts]
    if len(set(labels)) != len(labels):
        labels = [s.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] for s in starts]
    if len(set(labels)) != len(labels):
        labels = [f"{label} #{i + 1}" for i, label in enumerate(labels)]
    return labels


def activity_source(frame):
    """services.activity_over_time() frame -> the chart's dataset (same counts)."""
    source = pd.DataFrame({TIME_COLUMN: _time_labels(frame["bucket_start"])})
    for action in ACTIONS:
        source[action] = frame[f"final_{action}"].astype(int).to_numpy()
    return source


def activity_spec(source, active_filter=FILTER_ALL, reduced=True):
    """Stacked bars per final action. Clicking a segment selects its series."""
    series = []
    for action in ACTIONS:
        dimmed = active_filter not in (FILTER_ALL, action)
        series.append({
            "type": "bar", "id": action, "name": action, "stack": "events",
            "encode": {"x": TIME_COLUMN, "y": action, "tooltip": [action]},
            "barMaxWidth": 26, "selectedMode": "single",
            "itemStyle": {"color": DECISIONS[action]["color"], "borderColor": "#FFFFFF", "borderWidth": 1,
                          "opacity": 0.22 if dimmed else 1},
            "emphasis": {"focus": "series"},
            "select": {"itemStyle": {"color": DECISIONS[action]["color"], "borderColor": ui.INK,
                                     "borderWidth": 1.5}},
        })
    return {
        "dataset": {"source": source},
        "legend": {"top": 0, "right": 0, "icon": "roundRect", "itemWidth": 10, "itemHeight": 10, "itemGap": 14},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%,d events"},
        "grid": {"left": 6, "right": 8, "top": 32, "bottom": 6, "containLabel": True},
        "xAxis": {"type": "category", "axisTick": {"show": False}, "axisLine": {"lineStyle": {"color": "#D8D6CF"}}},
        "yAxis": {"type": "value", "minInterval": 1,
                  "splitLine": {"lineStyle": {"type": "dashed", "color": "#ECEAE4"}}},
        "series": series,
        **ui.chart_motion(reduced),
    }


def selected_action(selection, current=FILTER_ALL):
    """Activity-chart selection -> final-action filter. An empty selection clears the
    filter; with several selected series the newly clicked one wins."""
    ids = [group.get("series_id") for group in (selection or {}).get("selected", [])
           if group.get("data_indices") and group.get("series_id") in ACTIONS]
    if not ids:
        return FILTER_ALL
    fresh = [i for i in ids if i != current]
    return fresh[0] if fresh else ids[0]


# -- markup builders (pure; every dynamic value escaped) -------------------------------

def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def fingerprint(engine_loaded, meta):
    """The model's real SHA-256 as a 64-cell mosaic: cell k shows hex digit k (its
    brightness is the digit's value, 0-15), plus version / classes / features."""
    verified = engine_loaded and meta is not None
    sha = meta["sha256"].lower() if meta and _is_sha256(meta.get("sha256")) else None
    cells = "".join(f'<i class="aiips-cell" data-nibble="{h}" title="Digit {k + 1}: {h}" '
                    f'style="--o:{0.16 + int(h, 16) / 15 * 0.84:.3f};--k:{k}"></i>'
                    for k, h in enumerate(sha)) if sha else ""
    status = ('<span class="ov-fp-ok">' + ui.icon("check", 12) + 'VERIFIED</span>' if verified else
              '<span class="ov-fp-ok ov-fp-bad">NOT VERIFIED</span>')
    grouped = " ".join(sha[i:i + 8] for i in range(0, 64, 8)) if sha else "unavailable"
    version = meta["version"] if meta else "-"
    classes = len(meta["classes"]) if meta else "-"
    features = meta["feature_count"] if meta else "-"
    grid = (f'<div class="ov-fp-grid" aria-hidden="true">{cells}</div>'
            '<p class="ov-fp-cap">Each cell is one hex digit of the model file\'s SHA-256, checked when the model '
            'was loaded. Brighter cells are higher digits.</p>') if sha else ""
    return f"""
<figure class="ov-fp aiips-rise" style="--rise:120ms;margin:0" aria-label="Model integrity fingerprint">
  <div class="ov-fp-top"><span>Integrity fingerprint</span>{status}</div>
  {grid}
  <div class="ov-fp-meta">
    <div><span class="ov-fp-k">Model</span>{ui.numeral("Loaded" if engine_loaded else "Unavailable", "Model", size="sm")}</div>
    <div><span class="ov-fp-k">Version</span>{ui.numeral(version, "Model version", size="sm")}</div>
    <div><span class="ov-fp-k">Classes</span>{ui.numeral(classes, "Supported classes", size="sm", delay_ms=300)}</div>
    <div><span class="ov-fp-k">Features</span>{ui.numeral(features, "Flow features", size="sm", delay_ms=400)}</div>
  </div>
  <p class="ov-fp-hash"><span class="aiips-sr">SHA-256: </span>{esc(grouped)}</p>
</figure>"""


def vitals(summary):
    """The overlapping session bar: records, decision mix (ring gauges), blocked IPs, logged."""
    final, total = summary["final_actions"], summary["records_processed"]
    mix = "".join(
        f'<div class="ov-mix-item">{ui.ring(ui.percent(final[a], total), DECISIONS[a]["color"], 380 + i * 120)}'
        f'<div>{ui.chip(a)}<div>{ui.numeral(final[a], a, size="md", delay_ms=380 + i * 120)}'
        f'<span class="ov-pct">{ui.percent(final[a], total) if total else "–"}{"%" if total else ""}</span>'
        f'</div></div></div>' for i, a in enumerate(ACTIONS))
    return f"""
<div class="ov-vitals aiips-rise" style="--rise:220ms">
  <div class="ov-v ov-v-cobalt"><span class="ov-lbl">Records processed</span>
    {ui.numeral(total, "Records processed", size="xl", delay_ms=250)}<span class="ov-sub">in this browser session</span></div>
  <div class="ov-v ov-v-mixcell"><span class="ov-lbl">Decision mix</span><div class="ov-mix">{mix}</div></div>
  <div class="ov-v ov-v-coral"><span class="ov-lbl">Blocked IPs</span>
    {ui.numeral(summary["blocked_ips"], "Blocked IPs", size="xl", delay_ms=600)}<span class="ov-sub">simulated, in memory only</span></div>
  <div class="ov-v"><span class="ov-lbl">Events logged</span>
    {ui.numeral(summary["events_logged"], "Events logged", size="xl", delay_ms=700)}<span class="ov-sub">only when a batch is logged</span></div>
</div>"""


def stage_rail(summary, class_count, policy=None):
    """The processing order as labelled stages with real counts (not live traffic)."""
    stages = [f"<b>{summary['records_processed']:,}</b> records",
              f"<b>{class_count}</b> {'class' if class_count == 1 else 'classes'} predicted"]
    if policy is not None:
        stages.append(f"Policy <b>{esc(policy.version)}</b> · BLOCK ≥ {policy.block_min_malicious_score:.2f} "
                      f"· ALLOW &lt; {policy.allow_max_malicious_score:.2f}")
    stages += [f"<b>{summary['blocked_ips']:,}</b> IPs blocked (simulated)",
               f"<b>{summary['events_logged']:,}</b> logged"]
    parts = []
    for i, stage in enumerate(stages):
        if i:
            parts.append(f'<span class="ov-wire aiips-grow" aria-hidden="true" style="--rise:{450 + i * 140}ms"></span>')
        parts.append(f'<span class="ov-stage">{stage}</span>')
    return f'<div class="ov-rail" aria-label="Processing stages in order">{"".join(parts)}</div>'


def family_legend(rows):
    present = list(dict.fromkeys(class_family(r[0]) for r in rows))
    items = "".join(f'<span><i style="--c:{FAMILY_COLORS[f]}"></i>{FAMILY_LABELS[f]}</span>' for f in present)
    return (f'<div class="ov-legend"><b>Predicted class</b>{items}<b>Final action</b>'
            + "".join(f'<span><i style="--c:{DECISIONS[a]["color"]}"></i>{a}</span>' for a in ACTIONS) + "</div>")


def ledger(stats):
    return ('<div class="ov-ledger aiips-rise" style="--rise:150ms">'
            + "".join(f'<div class="ov-led"><span class="ov-lbl">{esc(label)}</span>'
                      f'{ui.numeral(stats[key], label, size="lg", delay_ms=i * 120)}</div>'
                      for i, (label, key) in enumerate((("Logged events (all sessions)", "total_events"),
                                                        ("Distinct source IPs", "distinct_source_ips"),
                                                        ("Events without a valid IP", "events_without_valid_source_ip"))))
            + "</div>")


def decision_key():
    items = "".join(f'<div style="--c:{DECISIONS[a]["color"]}">{ui.chip(a)}<p>{esc(DECISIONS[a]["meaning"])}</p></div>'
                    for a in ACTIONS)
    return f'<p class="ov-key-title">How to read a decision</p><div class="ov-key">{items}</div>'


SIMULATION_NOTICE = ("Academic simulation, not a production firewall.",
                     "No real traffic is blocked. All scores are uncalibrated model scores, not real-world "
                     "probabilities.")
UNSEEN_NOTICE = ("Unseen attack types:",
                 "the model only knows 12 classes from CIC-IDS2017 (Monday-Thursday). Attacks it was never "
                 "trained on (e.g. PortScan, DDoS, Bot) may be classified as a known class or as BENIGN, and "
                 "may therefore be allowed.")


# -- page sections ---------------------------------------------------------------------

def _read_metadata():
    try:
        return services.metadata_summary()
    except (OSError, KeyError, ValueError, TypeError):
        services.logger.exception("The model metadata could not be read")
        st.error(services.METADATA_UNAVAILABLE_MESSAGE)
        return None


def _hero(engine_loaded, meta):
    with st.container(key="ov_hero"):
        story, seal = st.columns([1.3, 1], gap="large", vertical_alignment="center")
        with story:
            ui.render(ui.eyebrow("AI-powered intrusion prevention · local academic simulation"))
            st.title("Overview")
            ui.render('<p class="ov-lede aiips-rise" style="--rise:80ms">Each uploaded flow record is validated, '
                      'scored by the saved random-forest model and resolved into an <strong>ALLOW</strong>, '
                      '<strong>BLOCK</strong> or <strong>REVIEW</strong> decision. Blocking is simulated and '
                      'event logging happens only when you ask for it.</p>'
                      + ui.notice("simulation", *SIMULATION_NOTICE, tone="dark"))
        with seal:
            ui.render(fingerprint(engine_loaded, meta))


def _chart_key(name, reduced):
    # The key changes once, when the browser reports its motion preference, so each
    # chart redraws with (or without) its entrance animation.
    return f"overview_{name}_{'still' if reduced else 'motion'}"


def _set_filter(action):
    st.session_state[FILTER_KEY] = action


def _flow_panel(outcomes, summary, policy, reduced):
    rows = flow_counts(outcomes)
    with st.container(key="ov_panel_flow"):
        ui.render(ui.panel_heading("From prediction to decision",
                                   "Hover a band to trace a class to its action; click one to filter Recent "
                                   "activity. Band width = number of records."))
        ui.render(stage_rail(summary, len({r[0] for r in rows if r[0] != services.INVALID_CLASS_LABEL}), policy))
        if rows:
            spec, nodes, links = flow_spec(rows, reduced)
            key = _chart_key("flow", reduced)

            def on_select():
                event = st.session_state.get(key) or {}
                _set_filter(flow_selected_action(event.get("selection"), nodes, links,
                                                 st.session_state.get(FILTER_KEY, FILTER_ALL)))
            st.echarts_chart(spec, key=key, on_select=on_select, height=flow_height(rows),
                             alt=f"Sankey diagram of this session's {summary['records_processed']} records: "
                                 "predicted classes on the left flow into the final actions ALLOW, BLOCK and "
                                 "REVIEW on the right.")
            ui.render(family_legend(rows))
        else:
            ui.render(ui.empty_state("No records have been processed in this session yet.",
                                     "Upload flow records on the Traffic Analysis page to see results here."))
        st.caption("Counts are real values from this browser session. The stage rail shows the order in which "
                   "each record is processed; it is not live traffic.")
        if summary["synthetic_ip_batches"]:
            st.caption(f"{summary['synthetic_ip_batches']} processed batch(es) used SYNTHETIC "
                       "documentation IP addresses (not real CIC-IDS2017 sources).")
        st.caption("Blocked IPs are simulated and kept in memory for this browser session only.")


def _score_panel(outcomes, policy, reduced):
    with st.container(key="ov_panel_scores"):
        ui.render(ui.panel_heading("Score vs policy thresholds",
                                   "One dot per record. Vertical spread only separates overlapping dots."))
        points, missing = score_points(outcomes)
        if not any(points.values()) or policy is None:
            ui.render(ui.empty_state("No scored records yet",
                                     "Process a CSV on Traffic Analysis to see each record's score here."))
            return
        held = sum(1 for p in points["REVIEW"] if p[0] >= policy.block_min_malicious_score)
        if held:
            ui.render(f'<p class="ov-insight"><strong>{held} REVIEW {"record scores" if held == 1 else "records score"} '
                      f'at or above {policy.block_min_malicious_score:.2f}</strong>: weak or rare classes are held '
                      f'for a human decision instead of being blocked.</p>')
        st.echarts_chart(score_spec(points, policy, reduced), key=_chart_key("scores", reduced), height=300,
                         alt="Strip plot of each record's uncalibrated malicious score, coloured by final action, "
                             "with the policy's ALLOW and BLOCK thresholds marked.")
        if missing:
            st.caption(f"{missing} record(s) without a score (invalid input) are not shown.")


def _on_activity_select(chart_key):
    def callback():
        event = st.session_state.get(chart_key) or {}
        _set_filter(selected_action(event.get("selection"), st.session_state.get(FILTER_KEY, FILTER_ALL)))
    return callback


def _event_panel(db_path, reduced):
    with st.container(key="ov_panel_events"):
        ui.render(ui.panel_heading("Event log", "All sessions · read-only"))
        if not services.database_exists(db_path):
            ui.render(ui.empty_state("No event database exists yet.",
                                     f"({services.database_location(db_path)}) It is created when the first "
                                     "processed batch is logged."))
            return None
        try:
            stats = services.get_statistics(db_path)
        except EventStoreError:
            services.logger.exception("Overview: event statistics could not be read")
            st.error(services.database_error_message("The event database could not be read"))
            return None
        ui.render(ledger(stats))
        if not stats["total_events"]:
            ui.render(ui.empty_state("The event database is empty.", "Log a processed batch on Traffic Analysis."))
            return stats
        try:
            frame = services.activity_over_time(db_path)
        except EventStoreError:
            services.logger.exception("Overview: activity could not be read")
            st.error(services.database_error_message("Activity could not be read"))
            return stats
        key = _chart_key("activity", reduced)
        active = st.session_state.get(FILTER_KEY) or FILTER_ALL
        st.echarts_chart(activity_spec(activity_source(frame), active, reduced), key=key,
                         on_select=_on_activity_select(key), height=230,
                         alt="Stacked bar chart of logged events per logging-time bucket, split by final action.")
        st.caption("Logging time (UTC). Click a bar segment to filter Recent activity.")
        return stats


def _recent_activity(db_path, stats):
    if not (stats and stats["total_events"]):
        return
    with st.container(key="ov_panel_recent"):
        if FILTER_KEY not in st.session_state:
            st.session_state[FILTER_KEY] = FILTER_ALL
        choice = st.segmented_control("Show recent events", FILTER_OPTIONS, key=FILTER_KEY,
                                      help="Also set by clicking the flow diagram or the activity chart.")
        action = choice if choice in ACTIONS else None
        try:
            rows = services.query_events(db_path, limit=RECENT_LIMIT, order="desc",
                                         **({"final_action": action} if action else {}))
        except EventStoreError:
            services.logger.exception("Overview: recent events could not be read")
            st.error(services.database_error_message("Recent events could not be read"))
            return
        scope = f"{action} events" if action else "events"
        st.markdown(f"**Recent activity** ({RECENT_LIMIT} most recent {scope})")
        if not rows:
            ui.render(ui.empty_state(f"No logged {action} events", "Choose another final action or All."))
            return
        table = pd.DataFrame(rows)[list(RECENT_EVENT_COLUMNS)]
        table["source_ip"] = table["source_ip"].map(services.label_ip)
        table["predicted_class"] = table["predicted_class"].fillna("(invalid input)")
        st.dataframe(services.safe_table(table.rename(columns=RECENT_EVENT_COLUMNS)), hide_index=True,
                     width="stretch")
        st.caption("Times are when events were **logged** (UTC), not when the traffic was captured: "
                   "the dataset has no capture times. Documentation addresses are synthetic.")


def _guidance():
    ui.render(decision_key() + ui.notice("caution", *UNSEEN_NOTICE))


def render():
    ui.render(f"<style>{PAGE_CSS}</style>")
    state = st.session_state
    db_path = state.get("db_path", str(DEFAULT_DB_PATH))
    ips = state.get("ips")
    policy = getattr(ips, "policy_config", None)
    reduced = ui.reduced_motion()
    meta = _read_metadata()
    outcomes = session_outcomes(state.get("processed_batches", []))
    summary = services.session_summary(state.get("processed_batches", []),
                                       ips.blocklist if ips is not None else None, state.get("log_tracker"))
    _hero(ips is not None, meta)
    ui.render(vitals(summary))
    _flow_panel(outcomes, summary, policy, reduced)
    scores_col, events_col = st.columns([1.45, 1], gap="medium")
    with scores_col:
        _score_panel(outcomes, policy, reduced)
    with events_col:
        stats = _event_panel(db_path, reduced)
    _recent_activity(db_path, stats)
    _guidance()
