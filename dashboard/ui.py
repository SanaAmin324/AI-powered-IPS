"""Shared visual design system for the AI-IPS dashboard ("Cobalt Signal").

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
from pathlib import Path

import streamlit as st

BRAND_MARK = Path(__file__).resolve().parent / "assets" / "aiips-mark.svg"

# -- design tokens (mirror config.toml) --------------------------------------------
INK = "#141A3A"
INK_MUTED = "#4D5578"          # 7.4:1 on the ivory page
PAGE = "#FAF8F4"
SURFACE = "#FFFFFF"
SURFACE_COOL = "#F1F2F7"
RULE = "#E6E3DC"
COBALT = "#2546F0"
COBALT_DEEP = "#1C36D9"
TURQUOISE = "#0EA5A4"
MINT = "#7CF0D9"               # fingerprint cells on cobalt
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
    """Designed notice (replaces default alert boxes). kind: 'simulation' or 'caution'."""
    glyph = {"simulation": "shield", "caution": "alert"}[kind]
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
  background: conic-gradient(var(--c) calc(var(--p) * 1%), #ECEEF5 0); }}
.aiips-ring::after {{ content:""; position:absolute; inset: 6px; border-radius:50%; background: #FFFFFF; }}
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
.aiips-notice-light {{ background: #FFFFFF; border: 1px solid var(--aiips-rule); color: var(--aiips-muted); }}
.aiips-notice-light strong {{ color: var(--aiips-ink); }}
.aiips-notice-light .aiips-notice-mark {{ background: #FFF1E4; color: #B5641A; }}
.aiips-notice-dark {{ background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.24); color: #DCE4FF; }}
.aiips-notice-dark strong {{ color: #FFFFFF; }}
.aiips-notice-dark .aiips-notice-mark {{ background: #FFFFFF; color: {COBALT}; }}

/* empty state */
.aiips-empty {{ display:flex; gap:.85rem; align-items:center; padding: 1.1rem 1.2rem; border: 1px dashed #CDD3EE;
  border-radius: .8rem; background: #FBFBFE; color: var(--aiips-muted); font-size:.9rem; line-height:1.45; }}
.aiips-empty-mark {{ display:grid; place-items:center; flex:none; width:2.3rem; height:2.3rem;
  border-radius:.6rem; background:#EEF1FE; color: {COBALT}; }}
.aiips-empty strong {{ display:block; color: var(--aiips-ink); font: 600 .95rem/1.3 var(--aiips-display); }}

/* panel heading */
.aiips-ph {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline; gap:.3rem 1rem; }}
.aiips-ph h3 {{ margin:0; padding:0; font: 600 1.15rem/1.25 var(--aiips-display); letter-spacing:-.01em;
  color: var(--aiips-ink); }}
.aiips-ph span {{ font-size:.82rem; color: var(--aiips-muted); }}

@media (prefers-reduced-motion: reduce) {{
  .aiips-strip, .aiips-rise, .aiips-grow, .aiips-pop, .aiips-sweep, .aiips-cell {{ animation: none !important; }}
}}
</style>
"""


def inject_styles():
    """Add the shared stylesheet for this run."""
    st.html(BASE_CSS)
