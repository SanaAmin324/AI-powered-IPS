"""Shared visual design system for the ShabGard dashboard ("Night and parchment").

Presentation only: nothing here reads the model, the blocklist or the event
database, and nothing changes application behaviour. Pages pass in values they
already computed; this module turns them into markup.

* Colours, fonts, radii and the sidebar are set in .streamlit/config.toml. The CSS
  below only covers what theming cannot express: count-up numerals, ring gauges,
  notices, the checksum fingerprint and entrance motion.
* Every dynamic value is HTML-escaped with esc() before it is placed in markup,
  so uploaded record IDs, labels or IP text can never inject HTML or script.
  st.html also sanitises its input, and no JavaScript is used in st.html.
* st.html's sanitiser removes inline <svg> and drops any <style> whose text
  contains "<", so icons are CSS masks and no injected CSS contains "<".
* Motion plays once when an element first appears, never loops, and is switched
  off by the browser's prefers-reduced-motion setting (CSS media query for HTML
  elements; motion_preference() for the canvas-drawn ECharts charts).
* Every numeral carries data-stat-label / data-stat-value attributes with the
  exact value it shows. Tests read them; the animation always ends on that value.
"""

import html
import numbers
import urllib.parse
from collections import Counter
from pathlib import Path

import streamlit as st

from dashboard.services import ACTION_NAMES as ACTIONS, INVALID_CLASS_LABEL

ASSETS = Path(__file__).resolve().parent / "assets"
BRAND_NAME = "ShabGard"
BRAND_DESCRIPTOR = "AI-powered intrusion prevention system"
BRAND_MARK = ASSETS / "shabgard-icon.svg"          # moon + eye: browser tab
BRAND_SHIELD = ASSETS / "shabgard-shield.svg"      # collapsed sidebar
BRAND_LOCKUP = ASSETS / "shabgard-lockup.svg"      # shield + name, for the night sidebar
BRAND_MOON = ASSETS / "shabgard-moon.svg"          # moon + eye without a tile, for night headers

# -- design tokens (mirror config.toml) --------------------------------------------
INK = "#0B1730"                # night navy: text, and the page headers
INK_MUTED = "#4F5972"          # about 6:1 on parchment
PAGE = "#F6F1E7"               # parchment
SURFACE = "#FFFDF8"
SURFACE_COOL = "#F0EADC"
RULE = "#E4DCCB"
NIGHT_DEEP = "#070D1B"
GOLD = "#F5B54A"               # moon gold: main action, key figure, brand. Never a decision colour,
                               # never text on parchment (contrast too low)
COBALT = "#1F4E9E"             # sapphire: chart and link blue
COBALT_DEEP = "#12305F"
TURQUOISE = "#0EA5A4"
MINT = "#6FD3EE"               # star cyan: fingerprint cells on night navy
VIOLET = "#7C5CFF"
CORAL = "#F0584A"
SKY = "#2E9BE0"

# Decision colours. `color` fills marks; `ink` is the AA-contrast text tone.
DECISIONS = {
    "ALLOW": {"color": "#0E9F7E", "ink": "#0A7A61", "tint": "#E3F5EF",
              "meaning": "No known attack pattern matched (BENIGN, low malicious score). "
                         "It does not prove the traffic is safe."},
    "BLOCK": {"color": "#F0584A", "ink": "#B8372B", "tint": "#FDE9E6",
              "meaning": "Confident attack prediction, or an IP that is already blocked. "
                         "The source IP goes on the simulated, in-memory blocklist only."},
    "REVIEW": {"color": "#7C5CFF", "ink": "#5B3FD9", "tint": "#EEEAFF",
               "meaning": "Uncertain, weak-evidence, invalid or IP-less record that needs a human "
                          "decision. A REVIEW is never blocked automatically."},
}

# Small line icons as CSS masks over URL-encoded SVG data URIs (painted in
# currentColor). Decorative: always next to a text label, so aria-hidden.
_ICON_PATHS = {
    "ALLOW": "M5 12.5l4.2 4.2L19 7",
    "BLOCK": "M6 6l12 12M18 6L6 18",
    "REVIEW": "M12 6.5v7.5M12 17.6v.4",
    "check": "M5 12.5l4.2 4.2L19 7",
    "pulse": "M3 13h4l3-7 4 12 3-7h4",
    "shield": "M12 3l7 3v5c0 4.6-3 8.4-7 10-4-1.6-7-5.4-7-10V6z",
    "info": "M12 11v6.5M12 6.5v.4",
    "alert": "M12 4l9 16H3zM12 10v4.5M12 17.3v.2",
}


def _icon_url(path):
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='{path}' fill='none' "
           f"stroke='black' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'/></svg>")
    return "url(\"data:image/svg+xml," + urllib.parse.quote(svg, safe="/:=' ") + "\")"


def _icon_css():
    rules = [".aiips-icon { display:inline-block; flex:none; background: currentColor; "
             "-webkit-mask: var(--m) center / contain no-repeat; mask: var(--m) center / contain no-repeat; }"]
    rules += [f".aiips-icon-{name.lower()} {{ --m: {_icon_url(path)}; }}" for name, path in _ICON_PATHS.items()]
    return "\n".join(rules)


def file_url(path):
    """A local SVG as a CSS data URI (no "<" reaches the stylesheet, no external request)."""
    return "url(\"data:image/svg+xml," + urllib.parse.quote(path.read_text(encoding="utf-8"), safe="/:=' ") + "\")"


def esc(value):
    """HTML-escape any value (quotes included) for text or attribute use."""
    return html.escape("" if value is None else str(value), quote=True)


def icon(name, size=16):
    if name not in _ICON_PATHS:
        raise ValueError(f"unknown icon {name!r}")
    return (f'<span class="aiips-icon aiips-icon-{name.lower()}" aria-hidden="true" '
            f'style="width:{int(size)}px;height:{int(size)}px"></span>')


def chip(action):
    """ALLOW / BLOCK / REVIEW label: icon + text in the decision's ink."""
    d = DECISIONS[action]
    return (f'<span class="aiips-chip" style="color:{d["ink"]};background:{d["tint"]}">'
            f'{icon(action, 12)}{action}</span>')


# -- numerals ---------------------------------------------------------------------

def _is_count(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value >= 0


def numeral(value, label, size="lg", delay_ms=0):
    """A figure that rolls up to `value` (odometer style, CSS only).

    Non-negative integers animate digit by digit; anything else ("v1", "-") is
    plain text. The resting state of every digit IS the final value (the
    animation only defines its starting frame), so the figure is exact even if
    the animation never runs. Screen readers get one plain text copy; the
    rolling digit strips are aria-hidden.
    """
    shown = f"{value:,}" if _is_count(value) else str(value)
    attrs = f'data-stat-label="{esc(label)}" data-stat-value="{esc(value)}"'
    if not _is_count(value):
        return f'<span class="aiips-num aiips-num-{size} aiips-num-text" {attrs}>{esc(shown)}</span>'
    parts, digit_index = [], 0
    for character in shown:
        if character.isdigit():
            cells = "".join(f"<span>{n}</span>" for n in range(10))
            parts.append(f'<span class="aiips-d"><span class="aiips-strip" style="--d:{character};'
                         f'--i:{digit_index}">{cells}</span></span>')
            digit_index += 1
        else:
            parts.append(f'<span class="aiips-sep">{esc(character)}</span>')
    return (f'<span class="aiips-num aiips-num-{size}" {attrs} style="--delay:{int(delay_ms)}ms">'
            f'<span class="aiips-sr">{esc(shown)}</span><span class="aiips-odo" aria-hidden="true">'
            f'{"".join(parts)}</span></span>')


def percent(part, whole):
    """Whole-number percentage, or None when there is nothing to divide."""
    return round(100 * part / whole) if whole else None


def ring(percentage, color, delay_ms=0, size=48):
    """Ring gauge that sweeps to `percentage` (CSS conic gradient; decorative,
    the same percentage is always printed next to it)."""
    value = 0 if percentage is None else max(0, min(100, int(percentage)))
    return (f'<span class="aiips-ring aiips-sweep" aria-hidden="true" data-ring="{value}" '
            f'style="--p:{value};--c:{color};--rise:{int(delay_ms)}ms;width:{size}px;height:{size}px"></span>')


def notice(kind, title, body, tone="light"):
    """Designed notice (replaces default alert boxes). kind: 'simulation', 'caution', 'info' or
    'success'. Real errors stay st.error()."""
    glyph = {"simulation": "shield", "caution": "alert", "info": "info", "success": "check"}[kind]
    return (f'<div class="aiips-notice aiips-notice-{tone}" role="note" data-notice="{esc(kind)}">'
            f'<span class="aiips-notice-mark">{icon(glyph, 16)}</span><div><strong>{esc(title)}</strong> '
            f'<span>{esc(body)}</span></div></div>')


def eyebrow(text):
    return f'<p class="aiips-eyebrow">{esc(text)}</p>'


def empty_state(title, body):
    """A quiet, honest empty state (no fake data)."""
    return (f'<div class="aiips-empty" role="status" data-message="{esc(title)}">'
            f'<span class="aiips-empty-mark">{icon("pulse", 20)}</span>'
            f'<div><strong>{esc(title)}</strong><span>{esc(body)}</span></div></div>')


def panel_heading(title, note=None):
    note_html = f'<span>{esc(note)}</span>' if note else ""
    return f'<div class="aiips-ph"><h3>{esc(title)}</h3>{note_html}</div>'


SIMULATION_NOTICE = ("Academic simulation, not a production firewall.",
                     "No real traffic is blocked. All scores are uncalibrated model scores, not real-world "
                     "probabilities.")


def render(markup):
    """Insert trusted, already-escaped markup (no JavaScript)."""
    st.html(markup)


# -- reduced motion for canvas charts ----------------------------------------------
# CSS animations obey the prefers-reduced-motion media query on their own. ECharts
# draws on a canvas from JavaScript, so Python must know the preference to switch
# its animation off. This tiny CCv2 component reads matchMedia and reports it.
# It only reports a value when it differs from what Python already knows, so it
# cannot cause a rerun loop.
_MOTION_JS = """
export default function ({ data, setStateValue }) {
  const query = window.matchMedia("(prefers-reduced-motion: reduce)");
  if (data?.known !== query.matches) setStateValue("reduced", query.matches);
  const onChange = () => setStateValue("reduced", query.matches);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}
"""
_MOTION_COMPONENT = st.components.v2.component("aiips_motion_preference", html="<span></span>",
                                               js=_MOTION_JS)
MOTION_STATE_KEY = "aiips_reduced_motion"


def motion_preference():
    """Mount the reporter (once per run, from app.py). Stores True / False, or None
    until the browser has reported; callers treat None as reduced motion."""
    known = st.session_state.get(MOTION_STATE_KEY)
    result = _MOTION_COMPONENT(key="aiips_motion", data={"known": known}, default={"reduced": known},
                               on_reduced_change=lambda: None, height=0)
    reported = getattr(result, "reduced", None)
    st.session_state[MOTION_STATE_KEY] = reported if isinstance(reported, bool) else known
    return st.session_state[MOTION_STATE_KEY]


def reduced_motion():
    """True unless the browser reported that it allows motion."""
    return st.session_state.get(MOTION_STATE_KEY) is not False


def chart_motion(reduced, duration=900):
    """ECharts animation settings: one short draw-in, smooth data updates, or none."""
    if reduced:
        return {"animation": False}
    return {"animation": True, "animationDuration": duration, "animationEasing": "cubicOut",
            "animationDurationUpdate": 450, "animationEasingUpdate": "cubicInOut"}


# -- prediction -> decision flow diagram ---------------------------------------------
# Predicted-class families for the flow diagram (validated palette; every node is
# also labelled with its class name and count, so colour is never the only cue).
FAMILY_COLORS = {"benign": TURQUOISE, "dos": COBALT, "web": "#B5862A", "brute": "#A8489A",
                 "other": "#7A819C", "invalid": "#B8BCCB"}
FAMILY_LABELS = {"benign": "Benign", "dos": "DoS", "web": "Web attack", "brute": "Brute force",
                 "other": "Other attack", "invalid": "Invalid input"}


def class_name(outcome):
    return outcome.policy_decision.predicted_class or INVALID_CLASS_LABEL


def class_family(name):
    if name == "BENIGN":
        return "benign"
    if name == INVALID_CLASS_LABEL:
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


def flow_spec(rows, reduced=True, selectable=True, label_space=130):
    """Sankey: predicted classes (left) -> final actions (right). Returns
    (spec, node names, links) so a selection can be mapped back to an action.
    selectable=False for pages where clicking has no effect. label_space: pixels kept
    free on the right for the action labels."""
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
            "type": "sankey", "left": 4, "right": label_space, "top": 6, "bottom": 6,
            "nodeWidth": 14, "nodeGap": 9, "layoutIterations": 0, "draggable": False,
            "selectedMode": "single" if selectable else False, "emphasis": {"focus": "adjacency", "lineStyle": {"opacity": 0.62}},
            "lineStyle": {"color": "gradient", "opacity": 0.34, "curveness": 0.55},
            "label": {"color": INK, "fontSize": 12, "fontWeight": 500},
            "select": {"itemStyle": {"borderColor": INK, "borderWidth": 1.5}},
            "data": nodes, "links": links,
        }],
        **chart_motion(reduced, duration=1100),
    }
    return spec, [n["name"] for n in nodes], links


def flow_height(rows):
    return max(340, 34 * len({row[0] for row in rows}) + 24)


def family_legend(rows):
    present = list(dict.fromkeys(class_family(r[0]) for r in rows))
    items = "".join(f'<span><i style="--c:{FAMILY_COLORS[f]}"></i>{FAMILY_LABELS[f]}</span>' for f in present)
    return (f'<div class="aiips-legend"><b>Predicted class</b>{items}<b>Final action</b>'
            + "".join(f'<span><i style="--c:{DECISIONS[a]["color"]}"></i>{a}</span>' for a in ACTIONS) + "</div>")


# -- stat bar and decision mix ------------------------------------------------------

def stat_cell(label, value, sub="", tone=None, delay_ms=0):
    """One large figure of a stat bar. tone: None, 'cobalt' or 'coral'."""
    style = f" aiips-stat-{tone}" if tone else ""
    return (f'<div class="aiips-stat{style}"><span class="aiips-lbl">{esc(label)}</span>'
            f'{numeral(value, label, size="xl", delay_ms=delay_ms)}<span class="aiips-sub">{esc(sub)}</span></div>')


def decision_mix(counts, total, stat_prefix=""):
    """ALLOW / BLOCK / REVIEW counts with ring gauges and their share of `total`."""
    items = "".join(
        f'<div class="aiips-mix-item">{ring(percent(counts[a], total), DECISIONS[a]["color"], 380 + i * 120)}'
        f'<div>{chip(a)}<div>{numeral(counts[a], stat_prefix + a, size="md", delay_ms=380 + i * 120)}'
        f'<span class="aiips-pct">{percent(counts[a], total) if total else "–"}{"%" if total else ""}</span>'
        f'</div></div></div>' for i, a in enumerate(ACTIONS))
    return f'<div class="aiips-mix">{items}</div>'


def mix_cell(label, counts, total, stat_prefix=""):
    return (f'<div class="aiips-stat aiips-stat-mixcell"><span class="aiips-lbl">{esc(label)}</span>'
            f'{decision_mix(counts, total, stat_prefix)}</div>')


def stat_bar(cells, css_class=""):
    """White summary bar. The page's own CSS sets its columns and margins via css_class."""
    return f'<div class="aiips-bar {css_class} aiips-rise" style="--rise:220ms">{"".join(cells)}</div>'


# -- global stylesheet --------------------------------------------------------------
# Only stable hooks are styled: our own aiips-* classes, .st-key-<key> containers
# (a documented Streamlit hook) and standard elements/pseudo-classes. No private
# Streamlit class names are targeted. No "<" may appear in this CSS (see above):
# @property syntax strings use the CSS escapes \3C and \3E.
ANIMATED_CLASSES = ("aiips-strip", "aiips-rise", "aiips-grow", "aiips-pop", "aiips-sweep", "aiips-cell")

BASE_CSS = f"""
<style>
{_icon_css()}
@property --p {{ syntax: '\\3C number\\3E'; inherits: false; initial-value: 0; }}
:root {{
  --aiips-ink: {INK}; --aiips-muted: {INK_MUTED}; --aiips-page: {PAGE}; --aiips-surface: {SURFACE};
  --aiips-cool: {SURFACE_COOL}; --aiips-rule: {RULE}; --aiips-cobalt: {COBALT}; --aiips-cobalt-deep: {COBALT_DEEP};
  --aiips-turquoise: {TURQUOISE}; --aiips-mint: {MINT}; --aiips-violet: {VIOLET}; --aiips-coral: {CORAL};
  --aiips-ease: cubic-bezier(.16,.84,.24,1);
  --aiips-display: "Space Grotesk", "Segoe UI Variable Display", "Segoe UI", system-ui, sans-serif;
}}
/* main action: moon gold with night ink (Streamlit's own disabled style is kept) */
[data-testid="stBaseButton-primary"]:not(:disabled), [data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled) {{
  background: {GOLD}; border-color: {GOLD}; color: {INK}; }}
[data-testid="stBaseButton-primary"]:not(:disabled):hover {{ background: #FFC869; border-color: #FFC869; color: {INK}; }}
/* current page in the night sidebar */
[data-testid="stSidebarNavLink"][aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] * {{ color: {GOLD}; }}
[data-testid="stSidebar"] :focus-visible, [class*="_hero"] :focus-visible {{ outline-color: {GOLD}; }}
:focus-visible {{ outline: 2px solid {COBALT}; outline-offset: 2px; border-radius: 4px; }}
.aiips-sr {{ position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden;
  clip:rect(0,0,0,0); white-space:nowrap; border:0; }}
.aiips-eyebrow {{ font: 600 .72rem/1.2 var(--aiips-display); letter-spacing: .18em; text-transform: uppercase;
  color: var(--aiips-cobalt); margin: 0 0 .4rem; }}

/* numerals: odometer roll-up, final value is the resting state */
.aiips-num {{ font-family: var(--aiips-display); font-weight: 600; color: inherit;
  font-variant-numeric: tabular-nums lining-nums; letter-spacing: -.03em; line-height: 1; display:inline-flex; }}
.aiips-num-xl {{ font-size: clamp(2.5rem, 3.6vw, 3.2rem); }}
.aiips-num-lg {{ font-size: clamp(1.9rem, 2.6vw, 2.35rem); }}
.aiips-num-md {{ font-size: 1.55rem; }}
.aiips-num-sm {{ font-size: 1.15rem; letter-spacing: -.01em; }}
.aiips-odo {{ display:inline-flex; }}
.aiips-d {{ display:inline-block; height: 1.06em; overflow:hidden; }}
.aiips-strip {{ display:block; transform: translateY(calc(var(--d) * -10%));
  animation: aiips-roll 1.3s var(--aiips-ease) both; animation-delay: calc(var(--delay, 0ms) + var(--i) * 70ms); }}
.aiips-strip > span {{ display:block; height: 1.06em; line-height: 1.06em; }}
.aiips-sep {{ display:inline-block; line-height: 1.06em; }}
@keyframes aiips-roll {{ from {{ transform: translateY(0); }} }}

/* ring gauge: conic sweep to the real percentage */
.aiips-ring {{ display:inline-block; flex:none; border-radius:50%; position:relative;
  background: conic-gradient(var(--c) calc(var(--p) * 1%), #ECE5D6 0); }}
.aiips-ring::after {{ content:""; position:absolute; inset: 6px; border-radius:50%; background: {SURFACE}; }}
.aiips-sweep {{ animation: aiips-sweep 1.2s var(--aiips-ease) both; animation-delay: var(--rise, 0ms); }}
@keyframes aiips-sweep {{ from {{ --p: 0; }} }}

/* entrance: fade + rise, once */
.aiips-rise {{ animation: aiips-rise .8s var(--aiips-ease) both; animation-delay: var(--rise, 0ms); }}
@keyframes aiips-rise {{ from {{ opacity: 0; transform: translateY(14px); }} }}
.aiips-grow {{ animation: aiips-grow .7s var(--aiips-ease) both; animation-delay: var(--rise, 0ms); }}
@keyframes aiips-grow {{ from {{ transform: scaleX(0); }} }}
.aiips-pop {{ animation: aiips-pop .4s ease-out both; animation-delay: var(--rise, 0ms); }}
@keyframes aiips-pop {{ from {{ opacity: 0; }} }}

/* chips */
.aiips-chip {{ display:inline-flex; align-items:center; gap:.3rem; font: 600 .7rem/1 var(--aiips-display);
  letter-spacing:.07em; padding:.3rem .5rem .3rem .42rem; border-radius: 999px; white-space: nowrap; }}

/* notices */
.aiips-notice {{ display:flex; gap:.7rem; align-items:flex-start; padding:.75rem .95rem; border-radius:.8rem;
  font-size:.86rem; line-height:1.5; }}
.aiips-notice strong {{ font-weight:600; }}
.aiips-notice-mark {{ flex:none; display:grid; place-items:center; width:1.7rem; height:1.7rem; border-radius:.5rem; }}
.aiips-notice-light {{ background: {SURFACE}; border: 1px solid var(--aiips-rule); color: var(--aiips-muted); }}
.aiips-notice-light strong {{ color: var(--aiips-ink); }}
.aiips-notice-light .aiips-notice-mark {{ background: #FBEBCB; color: #8A5A0C; }}
.aiips-notice-light[data-notice="info"] .aiips-notice-mark {{ background: #E8EEF8; color: {COBALT}; }}
.aiips-notice-light[data-notice="success"] .aiips-notice-mark {{ background: #E3F5EF; color: #0A7A61; }}
.aiips-notice-dark {{ background: rgba(255,255,255,.06); border: 1px solid rgba(245,181,74,.34); color: #D5DCEB; }}
.aiips-notice-dark strong {{ color: #FFFFFF; }}
.aiips-notice-dark .aiips-notice-mark {{ background: {GOLD}; color: {INK}; }}

/* empty state */
.aiips-empty {{ display:flex; gap:.85rem; align-items:center; padding: 1.1rem 1.2rem; border: 1px dashed #D3C8B0;
  border-radius: .8rem; background: #FBF7EE; color: var(--aiips-muted); font-size:.9rem; line-height:1.45; }}
.aiips-empty-mark {{ display:grid; place-items:center; flex:none; width:2.3rem; height:2.3rem;
  border-radius:.6rem; background:#E8EEF8; color: {COBALT}; }}
.aiips-empty strong {{ display:block; color: var(--aiips-ink); font: 600 .95rem/1.3 var(--aiips-display); }}

/* panel heading */
.aiips-ph {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:.3rem 1rem; }}
.aiips-ph h3 {{ margin:0; padding:0; font: 600 1.15rem/1.25 var(--aiips-display); letter-spacing:-.01em;
  color: var(--aiips-ink); }}
.aiips-ph span {{ font-size:.82rem; color: var(--aiips-muted); }}

/* page header: night sky with a few still stars (at the edges, never behind text) and a soft moon glow */
.st-key-ov_hero, .st-key-ta_hero, .st-key-th_hero, .st-key-bl_hero, .st-key-ev_hero {{ border-radius: 24px;
  background: radial-gradient(circle at 1.5% 38%, rgba(248,242,228,.75) 1px, transparent 1.6px),
              radial-gradient(circle at 46% 4%, rgba(248,242,228,.5) 1px, transparent 1.6px),
              radial-gradient(circle at 98% 70%, rgba(111,211,238,.6) 1px, transparent 1.7px),
              radial-gradient(circle at 71% 5%, rgba(245,181,74,.8) 1.3px, transparent 2px),
              radial-gradient(circle at 98.5% 30%, rgba(248,242,228,.65) 1px, transparent 1.6px),
              radial-gradient(circle at 90% 4%, rgba(248,242,228,.45) 1px, transparent 1.6px),
              radial-gradient(60% 120% at 22% 0%, rgba(245,181,74,.13), transparent 70%),
              linear-gradient(118deg, {NIGHT_DEEP} 0%, {INK} 52%, #16305C 100%);
  box-shadow: 0 30px 60px -42px rgba(7,13,27,.8); }}
.st-key-ov_hero h1, .st-key-ta_hero h1, .st-key-th_hero h1, .st-key-bl_hero h1,
.st-key-ev_hero h1 {{ color: #FFFFFF; font-weight: 650; padding: .1rem 0 .55rem; }}
.st-key-ov_hero .aiips-eyebrow, .st-key-ta_hero .aiips-eyebrow, .st-key-th_hero .aiips-eyebrow,
.st-key-bl_hero .aiips-eyebrow, .st-key-ev_hero .aiips-eyebrow {{ color: {GOLD}; }}
.aiips-descriptor {{ margin: 0 0 .9rem; font: 600 .95rem/1.35 var(--aiips-display); color: #F8F2E4; }}
[data-testid="stSidebarLogo"] {{ height: auto; width: 13rem; max-width: 100%; }}
.aiips-lede {{ color: #D5DCEB; font-size: 1.04rem; line-height: 1.6; max-width: 46ch; margin: 0 0 1.1rem; }}
.aiips-lede strong {{ color: #FFFFFF; font-weight: 600; }}
/* stat bar, decision mix, panels, flow legend */
.aiips-bar {{ position: relative; z-index: 3; display:grid; background:{SURFACE};
  border-radius: 20px; overflow: hidden; box-shadow: 0 26px 50px -30px rgba(7,13,27,.5), 0 0 0 1px rgba(11,23,48,.06); }}
.aiips-stat {{ padding: 1.1rem 1.3rem 1.05rem; min-width:0; display:flex; flex-direction:column; gap:.45rem; }}
.aiips-stat + .aiips-stat {{ border-left: 1px solid var(--aiips-rule); }}
/* the key figure of a bar: moon gold with night ink (about 10:1) */
.aiips-stat-cobalt {{ background: {GOLD}; color: {INK}; }}
.aiips-stat-cobalt .aiips-lbl, .aiips-stat-cobalt .aiips-sub {{ color: {INK}; }}
.aiips-stat-coral {{ background: #FDEDEA; color: #9E2E24; }}
.aiips-stat-coral .aiips-lbl, .aiips-stat-coral .aiips-sub {{ color: #8F3A30; }}
.aiips-lbl {{ font: 600 .68rem/1.2 var(--aiips-display); letter-spacing:.13em; text-transform:uppercase; color: var(--aiips-muted); }}
.aiips-sub {{ font-size:.76rem; line-height:1.4; color: var(--aiips-muted); }}
.aiips-mix {{ display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.8rem; }}
.aiips-mix-item {{ display:flex; gap:.65rem; align-items:center; min-width:0; }}
.aiips-mix-item > div {{ display:flex; flex-direction:column; gap:.35rem; min-width:0; }}
.aiips-mix-item .aiips-ring {{ transition: transform .2s ease; }}
.aiips-mix-item:hover .aiips-ring {{ transform: scale(1.08); }}
/* Below this width ring + label no longer fit a third of the row: tighten instead of touching. */
.aiips-stat-mixcell {{ container-type: inline-size; }}
@container (max-width: 470px) {{
  .aiips-mix {{ gap: .5rem; }}
  .aiips-mix-item {{ gap: .45rem; }}
  .aiips-mix-item .aiips-ring {{ width: 34px !important; height: 34px !important; }}
}}
@container (max-width: 330px) {{ .aiips-mix {{ grid-template-columns: 1fr; gap: .9rem; }} }}
.aiips-pct {{ font-size:.76rem; color: var(--aiips-muted); margin-left:.3rem; font-variant-numeric: tabular-nums; }}

[class*="st-key-ov_panel_"], [class*="st-key-ta_panel_"], [class*="st-key-th_panel_"],
[class*="st-key-bl_panel_"], [class*="st-key-ev_panel_"] {{ background:{SURFACE}; border:1px solid {RULE}; border-radius: 20px;
  padding: 1.2rem 1.4rem 1rem; box-shadow: 0 1px 0 rgba(20,26,58,.03); }}

.aiips-legend {{ display:flex; flex-wrap:wrap; gap:.35rem 1.1rem; font-size:.78rem; color: var(--aiips-muted); margin:.55rem 0 0; }}
.aiips-legend i {{ display:inline-block; width:10px; height:10px; border-radius:3px; background: var(--c);
  margin-right:.4rem; vertical-align:-1px; }}
.aiips-legend b {{ font-weight:600; color: var(--aiips-ink); }}

@media (max-width: 1100px) {{
  .aiips-stat-mixcell {{ grid-column: span 2; order: 3; border-left: 0 !important; border-top: 1px solid var(--aiips-rule); }}
}}
@media (max-width: 640px) {{
  .st-key-ov_hero, .st-key-ta_hero, .st-key-th_hero, .st-key-bl_hero, .st-key-ev_hero {{ border-radius: 18px; }}
  .aiips-stat + .aiips-stat {{ border-left: 0; border-top: 1px solid var(--aiips-rule); }}
  .aiips-stat-mixcell {{ grid-column: auto; order: 0; }}
}}

@media (prefers-reduced-motion: reduce) {{
  .aiips-strip, .aiips-rise, .aiips-grow, .aiips-pop, .aiips-sweep, .aiips-cell {{ animation: none !important; }}
}}
</style>
"""


def inject_styles():
    """Add the shared stylesheet for this run."""
    st.html(BASE_CSS)
