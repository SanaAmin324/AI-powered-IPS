"""Tests for the dashboard design system (dashboard/ui.py, theme config) and the
ShabGard Overview page.

Presentation only - but the figures, the checksum fingerprint, the flow diagram,
the score strip, escaping, offline assets and reduced-motion handling are all
checked against the application's own values, so the visual layer can never
show something the model, the session or the database did not produce.
"""

import html
import re
import tempfile
import tomllib
import unittest
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard import services as sv
from dashboard import ui
from dashboard.pages import event_logs as ev
from dashboard.pages import ip_blocklist as bl
from dashboard.pages import overview as ov
from dashboard.pages import threat_assessment as th
from dashboard.pages import traffic_analysis as ta
from src.ml.prediction_engine import PredictionEngine
from src.security.threat_assessment import PolicyConfig

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "dashboard" / "app.py")
DEMO = ROOT / "demo_assets" / "dashboard_demo.csv"
STAT = re.compile(r'data-stat-label="([^"]*)" data-stat-value="([^"]*)"')


def odometer_digits(markup):
    """The digits each rolling strip comes to rest on, in order."""
    return "".join(re.findall(r'class="aiips-strip" style="--d:(\d);', markup))


def numerals_in(markup):
    """(data-stat-value, markup of that numeral) for every numeral in `markup`."""
    starts = [m.start() for m in re.finditer(r'<span class="aiips-num', markup)] + [len(markup)]
    for begin, end in zip(starts, starts[1:]):
        chunk = markup[begin:end]
        yield html.unescape(STAT.search(chunk).group(2)), chunk


def stats_in(markup):
    return {html.unescape(k): html.unescape(v) for k, v in STAT.findall(markup)}


def text_of(markup):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup))).strip()


class Engine:
    """One PredictionEngine for the whole module; fresh processed demo batches on demand."""
    _engine = None

    @classmethod
    def get(cls):
        if cls._engine is None:
            cls._engine = PredictionEngine()
        return cls._engine

    @classmethod
    def batch(cls, path=DEMO, mode="unique"):
        engine = cls.get()
        ips = sv.create_session_ips(engine)
        prepared = sv.validate_csv(path.read_bytes(), engine.feature_columns, synthetic_ip_mode=mode)
        return ips, sv.process_batch(ips, prepared)


# -- theme and assets ------------------------------------------------------------------

def contrast(first, second):
    """WCAG contrast ratio of two #RRGGBB colours."""
    def luminance(colour):
        parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class TestThemeConfiguration(unittest.TestCase):

    def setUp(self):
        with open(ROOT / ".streamlit" / "config.toml", "rb") as handle:
            self.config = tomllib.load(handle)
        self.theme = self.config["theme"]

    def test_parchment_pages_and_night_sidebar(self):
        self.assertEqual(self.theme["base"], "light")
        self.assertEqual(self.theme["backgroundColor"], ui.PAGE)
        self.assertEqual(self.theme["textColor"], ui.INK)
        self.assertEqual(self.theme["primaryColor"], ui.COBALT)
        sidebar = self.theme["sidebar"]
        self.assertEqual(sidebar["backgroundColor"], ui.NIGHT_DEEP)
        self.assertEqual(sidebar["primaryColor"], ui.GOLD)
        self.assertGreaterEqual(contrast(sidebar["textColor"], sidebar["backgroundColor"]), 7)
        self.assertEqual(len(self.theme["chartSequentialColors"]), 10)

    def test_brand_colours_are_readable_and_never_mean_a_decision(self):
        for text, background in ((ui.INK, ui.PAGE), (ui.INK_MUTED, ui.PAGE), (ui.INK, ui.GOLD), (ui.COBALT, ui.SURFACE),
                                 (ui.GOLD, ui.INK), (ui.INK_MUTED, ui.SURFACE)):
            self.assertGreaterEqual(contrast(text, background), 4.5, (text, background))
        self.assertNotIn(ui.GOLD, {tone for d in ui.DECISIONS.values() for tone in (d["color"], d["ink"], d["tint"])})

    def test_pages_keep_no_colour_or_wording_of_the_old_theme(self):
        old = ("#E6EBFE", "#F4F6FE", "#ECEEF5", "#F1F2F7", "#DDE3FD", "#DFE2EC", "#2546F0", "rgba(37,70,240", "Cobalt bars",
               "Cobalt Signal")
        for path in [ROOT / "dashboard" / "ui.py", *(ROOT / "dashboard" / "pages").glob("*.py")]:
            source = path.read_text(encoding="utf-8")
            self.assertEqual([value for value in old if value in source], [], path.name)

    def test_decision_colours_match_the_design_tokens(self):
        self.assertEqual(self.theme["greenColor"], ui.DECISIONS["ALLOW"]["color"])
        self.assertEqual(self.theme["violetColor"], ui.DECISIONS["REVIEW"]["color"])
        self.assertEqual(ui.DECISIONS["BLOCK"]["color"], ui.CORAL)
        self.assertEqual(len({d["color"] for d in ui.DECISIONS.values()}), 3)

    def test_fonts_are_self_hosted_and_licensed(self):
        """Works offline: no Google Fonts or CDN URL, files exist, OFL licence shipped."""
        self.assertIs(self.config["server"]["enableStaticServing"], True)
        faces = self.theme["fontFaces"]
        self.assertEqual({f["family"] for f in faces}, {"Inter", "Space Grotesk"})
        self.assertEqual((self.theme["font"], self.theme["headingFont"]), ("Inter", "Space Grotesk"))
        for face in faces:
            self.assertTrue(face["url"].startswith("app/static/fonts/"), face["url"])
            path = ROOT / "dashboard" / "static" / face["url"].removeprefix("app/static/")
            self.assertEqual(path.read_bytes()[:4], b"wOF2")
        for licence in ("Inter-OFL.txt", "SpaceGrotesk-OFL.txt"):
            text = (ROOT / "dashboard" / "static" / "fonts" / licence).read_text(encoding="utf-8")
            self.assertIn("SIL Open Font License, Version 1.1", text)
        raw = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertNotIn("fonts.googleapis", raw)
        self.assertNotIn("http", "".join(str(v) for v in self.theme.values()))

    def test_static_folder_contains_only_fonts(self):
        files = [p for p in (ROOT / "dashboard" / "static").rglob("*") if p.is_file()]
        self.assertTrue(files)
        self.assertTrue(all(p.suffix in (".woff2", ".txt") for p in files), files)

    def test_brand_mark_is_local_and_static(self):
        """Favicon, sidebar logo and header art are local SVGs (no external request)."""
        for path in (ui.BRAND_MARK, ui.BRAND_SHIELD, ui.BRAND_LOCKUP, ui.BRAND_MOON):
            svg = path.read_text(encoding="utf-8")
            self.assertTrue(svg.lstrip().startswith("<svg"), path.name)
            for forbidden in ("<script", "href=", "https://", "onload", "foreignObject"):
                self.assertNotIn(forbidden, svg)
            self.assertNotIn("http://", svg.replace("http://www.w3.org/2000/svg", ""))
            self.assertNotIn("<", ui.file_url(path))                         # safe inside injected CSS
        source = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        self.assertNotIn(":material/shield:", source)
        self.assertIn("page_icon=str(ui.BRAND_MARK)", source)

    def test_streamlit_accepts_the_theme(self):
        from streamlit import config as st_config
        st_config.get_config_options(force_reparse=True)
        try:
            self.assertEqual(st_config.get_option("theme.base"), "light")
            self.assertEqual(st_config.get_option("theme.primaryColor"), ui.COBALT)
            self.assertIs(st_config.get_option("server.enableStaticServing"), True)
        finally:
            st_config.get_config_options(force_reparse=True)


# -- numerals, rings, notices and escaping ---------------------------------------------

class TestComponents(unittest.TestCase):

    def test_odometer_comes_to_rest_on_the_exact_value(self):
        for value in (0, 7, 12, 50, 999, 1000, 10_000, 1_234_567):
            with self.subTest(value=value):
                markup = ui.numeral(value, "Records")
                self.assertEqual(odometer_digits(markup), str(value))
                self.assertEqual(stats_in(markup), {"Records": str(value)})
                self.assertIn(f'<span class="aiips-sr">{value:,}</span>', markup)   # screen-reader copy
                self.assertIn('aria-hidden="true"', markup)                       # strips are hidden

    def test_non_count_values_are_plain_text(self):
        for value in ("Loaded", "v1", "-", -3, 2.5, True):
            with self.subTest(value=value):
                markup = ui.numeral(value, "Label")
                self.assertNotIn("aiips-strip", markup)
                self.assertEqual(stats_in(markup), {"Label": str(value)})

    def test_ring_and_percent(self):
        self.assertEqual((ui.percent(35, 50), ui.percent(1, 3), ui.percent(0, 0)), (70, 33, None))
        self.assertIn('data-ring="70"', ui.ring(70, "#000"))
        self.assertIn('data-ring="0"', ui.ring(None, "#000"))
        self.assertIn('data-ring="100"', ui.ring(140, "#000"))

    def test_every_dynamic_value_is_escaped(self):
        hostile = '"><script>alert(1)</script><img src=x onerror=alert(2)>'
        for markup in (ui.numeral(hostile, hostile), ui.notice("caution", hostile, hostile),
                       ui.empty_state(hostile, hostile), ui.eyebrow(hostile), ui.panel_heading(hostile, hostile)):
            with self.subTest(markup=markup[:40]):
                self.assertNotIn("<script", markup)
                self.assertNotIn("<img", markup)
                self.assertIn("&lt;script&gt;", markup)
        self.assertEqual(stats_in(ui.numeral(hostile, hostile)), {hostile: hostile})

    def test_notice_keeps_the_full_warning_text(self):
        markup = ui.notice("simulation", *ov.SIMULATION_NOTICE, tone="dark")
        self.assertIn('data-notice="simulation"', markup)
        self.assertIn('role="note"', markup)
        self.assertIn("not a production firewall", text_of(markup))
        self.assertIn("uncalibrated", text_of(markup))


# -- motion and the sanitiser ------------------------------------------------------------

class TestMotionAndSanitiser(unittest.TestCase):

    def test_every_animated_rule_is_disabled_under_reduced_motion(self):
        block = ui.BASE_CSS[ui.BASE_CSS.index("@media (prefers-reduced-motion: reduce)"):]
        for name in ui.ANIMATED_CLASSES:
            self.assertIn(f".{name}", block)
        self.assertIn("animation: none !important", block)
        for css in (ui.BASE_CSS, ov.PAGE_CSS, ta.PAGE_CSS, th.PAGE_CSS, bl.PAGE_CSS, ev.PAGE_CSS):
            for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
                if re.search(r"(^|;)\s*animation\s*:", body) and "none" not in body:
                    self.assertTrue(any(f".{n}" in selector for n in ui.ANIMATED_CLASSES),
                                    f"animated rule not covered by reduced motion: {selector.strip()}")

    def test_no_continuous_motion(self):
        for css in (ui.BASE_CSS, ov.PAGE_CSS, ta.PAGE_CSS, th.PAGE_CSS, bl.PAGE_CSS, ev.PAGE_CSS):
            self.assertNotIn("infinite", css)
            self.assertNotIn("animation-iteration-count", css)

    def test_injected_css_survives_the_html_sanitiser(self):
        """st.html drops a <style> element whose text contains "<"; inline <svg> is removed too."""
        for css in (ui.BASE_CSS.replace("<style>", "").replace("</style>", ""), ov.PAGE_CSS, ta.PAGE_CSS,
                    th.PAGE_CSS, bl.PAGE_CSS, ev.PAGE_CSS):
            self.assertNotIn("<", css)
            self.assertNotIn("\x03", css)                    # a mangled \3C escape
        self.assertIn("'\\3C number\\3E'", ui.BASE_CSS)

    def test_chart_motion_settings(self):
        self.assertEqual(ui.chart_motion(True), {"animation": False})
        moving = ui.chart_motion(False)
        self.assertTrue(moving["animation"])
        self.assertLessEqual(moving["animationDuration"], 1200)

    def test_unknown_preference_means_reduced_motion(self):
        app = AppTest.from_file(APP, default_timeout=60)
        app.session_state["db_path"] = str(ROOT / "tests" / "no-such-dir" / "x.db")
        app.run()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        self.assertIsNone(app.session_state[ui.MOTION_STATE_KEY])
        self.assertEqual(len([e for e in app.sidebar if getattr(e, "type", "") == "bidi_component"]), 1)


# -- Overview builders (pure functions) ------------------------------------------------

class TestFingerprint(unittest.TestCase):

    def test_cells_encode_the_real_sha256_in_order(self):
        meta = sv.metadata_summary()
        markup = ov.fingerprint(True, meta)
        nibbles = re.findall(r'data-nibble="([0-9a-f])"', markup)
        self.assertEqual("".join(nibbles), meta["sha256"].lower())          # all 64 digits, in order
        opacities = [float(o) for o in re.findall(r"--o:([0-9.]+);", markup)]
        self.assertEqual(len(opacities), 64)
        for digit, opacity in zip(nibbles, opacities):
            self.assertAlmostEqual(opacity, 0.16 + int(digit, 16) / 15 * 0.84, places=3)
        self.assertIn(" ".join(meta["sha256"][i:i + 8] for i in range(0, 64, 8)), markup)
        self.assertIn("VERIFIED", markup)
        self.assertEqual(stats_in(markup), {"Model": "Loaded", "Model version": meta["version"],
                                            "Supported classes": "12", "Flow features": str(meta["feature_count"])})

    def test_invalid_or_missing_metadata(self):
        self.assertIn("NOT VERIFIED", ov.fingerprint(False, None))
        self.assertNotIn("data-nibble", ov.fingerprint(False, None))
        bad = {**sv.metadata_summary(), "sha256": "<script>" + "z" * 56}
        markup = ov.fingerprint(True, bad)
        self.assertNotIn("data-nibble", markup)                              # not a hash: no mosaic
        self.assertNotIn("<script", markup)


class TestFlowDiagram(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ips, cls.batch = Engine.batch()
        cls.outcomes = cls.batch.outcomes
        cls.rows = ov.flow_counts(cls.outcomes)

    def test_counts_equal_the_session_outcomes(self):
        expected = Counter((o.policy_decision.predicted_class or sv.INVALID_CLASS_LABEL, o.final_action.value)
                           for o in self.outcomes)
        self.assertEqual({(c, a): n for c, a, n in self.rows}, dict(expected))
        self.assertEqual(sum(n for *_, n in self.rows), len(self.outcomes))
        order = [ov.ACTIONS.index(a) for _, a, _ in self.rows]          # grouped ALLOW, BLOCK, REVIEW
        self.assertEqual(order, sorted(order))
        self.assertEqual(len({c for c, _, _ in self.rows}), 12)          # the demo covers all 12 classes

    def test_spec_nodes_links_and_colours(self):
        spec, nodes, links = ov.flow_spec(self.rows, reduced=True)
        series = spec["series"][0]
        self.assertEqual(series["type"], "sankey")
        self.assertEqual(series["selectedMode"], "single")                  # needed for click-to-filter
        classes = list(dict.fromkeys(r[0] for r in self.rows))
        self.assertEqual(nodes, classes + [a for a in ov.ACTIONS if any(r[1] == a for r in self.rows)])
        self.assertEqual(links, [{"source": c, "target": a, "value": n} for c, a, n in self.rows])
        by_name = {n["name"]: n for n in series["data"]}
        for action in ov.ACTIONS:
            total = sum(n for _, a, n in self.rows if a == action)
            self.assertEqual(by_name[action]["itemStyle"]["color"], ui.DECISIONS[action]["color"])
            self.assertEqual(by_name[action]["label"]["formatter"], f"{action}   {total}")
            self.assertEqual(by_name[action]["depth"], 1)
        for name in classes:
            total = sum(n for c, _, n in self.rows if c == name)
            self.assertEqual(by_name[name]["label"]["formatter"], f"{name}   {total}")
            self.assertEqual(by_name[name]["itemStyle"]["color"], ov.FAMILY_COLORS[ov.class_family(name)])
            self.assertEqual(by_name[name]["depth"], 0)
        self.assertFalse(spec["animation"])
        self.assertTrue(ov.flow_spec(self.rows, reduced=False)[0]["animation"])

    def test_classes_and_decisions_are_distinguishable(self):
        """Class colours never reuse a decision colour, and every node carries its own label."""
        self.assertFalse(set(ov.FAMILY_COLORS.values()) & {d["color"] for d in ui.DECISIONS.values()})
        self.assertEqual(ov.class_family("BENIGN"), "benign")
        self.assertEqual(ov.class_family("DoS Hulk"), "dos")
        self.assertEqual(ov.class_family("Web Attack - XSS"), "web")
        self.assertEqual(ov.class_family("SSH-Patator"), "brute")
        self.assertEqual(ov.class_family("Heartbleed"), "other")
        self.assertEqual(ov.class_family(sv.INVALID_CLASS_LABEL), "invalid")

    def test_selection_maps_to_a_final_action(self):
        _, nodes, links = ov.flow_spec(self.rows)
        block_node = nodes.index("BLOCK")
        first_review_link = next(i for i, link in enumerate(links) if link["target"] == "REVIEW")

        def select(kind, index):
            return {"selected": [{"data_type": kind, "data_indices": [index]}]}
        self.assertEqual(ov.flow_selected_action(select("node", block_node), nodes, links), "BLOCK")
        self.assertEqual(ov.flow_selected_action(select("edge", first_review_link), nodes, links), "REVIEW")
        self.assertEqual(ov.flow_selected_action(select("node", 0), nodes, links, "ALLOW"), "ALLOW")  # class node
        self.assertEqual(ov.flow_selected_action({"selected": []}, nodes, links, "BLOCK"), "All")
        self.assertEqual(ov.flow_selected_action(select("node", 999), nodes, links, "BLOCK"), "BLOCK")

    def test_height_grows_with_the_number_of_classes(self):
        self.assertGreaterEqual(ov.flow_height(self.rows), 34 * len({r[0] for r in self.rows}))


class TestScoreStrip(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ips, cls.batch = Engine.batch()

    def test_every_point_is_a_real_record_score(self):
        points, missing = ov.score_points(self.batch.outcomes)
        expected = Counter((o.final_action.value, round(float(o.policy_decision.malicious_score), 4),
                            o.policy_decision.predicted_class) for o in self.batch.outcomes)
        got = Counter((a, p[0], p[2]) for a in ov.ACTIONS for p in points[a])
        self.assertEqual(got, expected)
        self.assertEqual(missing, 0)
        self.assertTrue(all(-0.7 <= p[1] <= 0.7 for a in ov.ACTIONS for p in points[a]))

    def test_records_without_a_score_are_counted_not_drawn(self):
        class Decision:
            def __init__(self, score):
                self.malicious_score, self.predicted_class = score, None

        class Action:
            def __init__(self, value):
                self.value = value

        class Outcome:
            def __init__(self, score, action):
                self.policy_decision, self.final_action = Decision(score), Action(action)
        points, missing = ov.score_points([Outcome(None, "REVIEW"), Outcome(float("nan"), "REVIEW"),
                                           Outcome(0.5, "REVIEW")])
        self.assertEqual((missing, len(points["REVIEW"])), (2, 1))
        self.assertEqual(points["REVIEW"][0][2], sv.INVALID_CLASS_LABEL)

    def test_thresholds_come_from_the_policy(self):
        points, _ = ov.score_points(self.batch.outcomes)
        policy = PolicyConfig(block_min_malicious_score=0.9, allow_max_malicious_score=0.1)
        spec = ov.score_spec(points, policy)
        guide = spec["series"][0]
        self.assertEqual([d["xAxis"] for d in guide["markLine"]["data"]], [0.1, 0.9])
        self.assertEqual([d["name"] for d in guide["markLine"]["data"]], ["ALLOW below 0.10", "BLOCK from 0.90"])
        self.assertEqual(guide["markArea"]["data"][1][0]["xAxis"], 0.9)
        self.assertEqual([s["name"] for s in spec["series"][1:]], list(ov.ACTIONS))
        for s in spec["series"][1:]:
            self.assertIs(s["data"], points[s["name"]])
            self.assertEqual(s["itemStyle"]["color"], ui.DECISIONS[s["name"]]["color"])
        self.assertEqual(spec["legend"]["data"], list(ov.ACTIONS))


class TestOtherBuilders(unittest.TestCase):

    START = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)

    def frame(self, step, counts):
        return pd.DataFrame([{"bucket_start": self.START + step * i, "total_events": sum(c),
                              "final_ALLOW": c[0], "final_BLOCK": c[1], "final_REVIEW": c[2]}
                             for i, c in enumerate(counts)])

    def test_vitals_show_the_session_summary(self):
        summary = {"records_processed": 50, "final_actions": {"ALLOW": 8, "BLOCK": 35, "REVIEW": 7},
                   "blocked_ips": 35, "events_logged": 0}
        markup = ov.vitals(summary)
        self.assertEqual(stats_in(markup), {"Records processed": "50", "ALLOW": "8", "BLOCK": "35", "REVIEW": "7",
                                            "Blocked IPs": "35", "Events logged": "0"})
        self.assertEqual(re.findall(r'data-ring="(\d+)"', markup), ["16", "70", "14"])
        self.assertEqual(re.findall(r'class="aiips-pct">(\d+)%', markup), ["16", "70", "14"])
        empty = ov.vitals({**summary, "records_processed": 0, "final_actions": dict.fromkeys(ov.ACTIONS, 0)})
        self.assertEqual(re.findall(r'data-ring="(\d+)"', empty), ["0", "0", "0"])
        self.assertNotIn("%", text_of(empty))

    def test_stage_rail_uses_real_counts_and_policy(self):
        summary = {"records_processed": 1234, "blocked_ips": 35, "events_logged": 50}
        markup = ov.stage_rail(summary, 12, PolicyConfig())
        text = text_of(markup)
        for part in ("1,234 records", "12 classes predicted", "BLOCK ≥ 0.80", "ALLOW < 0.20",
                     "35 IPs blocked (simulated)", "50 logged"):
            self.assertIn(part, text)
        self.assertEqual(markup.count('class="ov-wire'), 4)
        self.assertIn("1 class predicted", text_of(ov.stage_rail(summary, 1, None)))

    def test_activity_source_and_spec(self):
        counts = [(1, 2, 3), (0, 0, 0), (4, 0, 1)]
        source = ov.activity_source(self.frame(timedelta(minutes=5), counts))
        self.assertEqual([tuple(r) for r in source[list(ov.ACTIONS)].itertuples(index=False)], counts)
        self.assertEqual(list(source[ov.TIME_COLUMN]), ["09:00", "09:05", "09:10"])
        spec = ov.activity_spec(source, "BLOCK", reduced=False)
        self.assertEqual({s["id"]: s["itemStyle"]["opacity"] for s in spec["series"]},
                         {"ALLOW": 0.22, "BLOCK": 1, "REVIEW": 0.22})
        for s in spec["series"]:
            self.assertEqual(s["itemStyle"]["color"], ui.DECISIONS[s["id"]]["color"])
            self.assertEqual(s["selectedMode"], "single")

    def test_time_labels_are_unique_for_any_bucket_width(self):
        for step in (timedelta(milliseconds=250), timedelta(seconds=2.5), timedelta(hours=3), timedelta(days=2)):
            with self.subTest(step=step):
                labels = list(ov.activity_source(self.frame(step, [(1, 0, 0)] * 24))[ov.TIME_COLUMN])
                self.assertEqual(len(set(labels)), 24)

    def test_selected_action(self):
        def group(action, indices=(0,)):
            return {"series_id": action, "data_indices": list(indices)}
        self.assertEqual(ov.selected_action(None), "All")
        self.assertEqual(ov.selected_action({"selected": [group("BLOCK")]}), "BLOCK")
        self.assertEqual(ov.selected_action({"selected": [group("ALLOW"), group("REVIEW")]}, "ALLOW"), "REVIEW")
        self.assertEqual(ov.selected_action({"selected": [group("<x>")]}), "All")

    def test_markup_contains_no_script_or_external_resources(self):
        summary = {"records_processed": 5, "final_actions": {"ALLOW": 1, "BLOCK": 3, "REVIEW": 1},
                   "blocked_ips": 1, "events_logged": 5}
        for markup in (ui.BASE_CSS, ov.PAGE_CSS, ta.PAGE_CSS, ta.stage_tracker(ta.stage_states(True, True, False)),
                       ta.file_limits(77), th.PAGE_CSS, th.count_bars({"DATA_QUALITY": 2}, ui.COBALT, "Reasons"),
                       bl.PAGE_CSS, ev.PAGE_CSS, ev.count_bars({"NEW_BLOCK": 2}, "Events"),
                       ov.vitals(summary), ov.stage_rail(summary, 3, PolicyConfig()),
                       ov.fingerprint(True, sv.metadata_summary()), ov.decision_key(),
                       ov.family_legend([("BENIGN", "ALLOW", 1)]),
                       ov.ledger({"total_events": 1, "distinct_source_ips": 1, "events_without_valid_source_ip": 0})):
            self.assertNotIn("<script", markup.lower())
            self.assertIsNone(re.search(r"\son[a-z]+\s*=", markup))
            self.assertNotIn("javascript:", markup.lower())
            self.assertNotIn("http", markup.replace("http://www.w3.org", ""))
            self.assertNotIn("<svg", markup)


# -- Overview page (AppTest) ---------------------------------------------------------

class TestOverviewRedesign(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "events.db"
        self.ips, self.batch = Engine.batch()
        tracker = sv.LoggingTracker()
        sv.log_processed_batch(self.batch, tracker, self.db)
        self.state = {"ips": self.ips, "log_tracker": tracker, "processed_batches": [self.batch]}

    def tearDown(self):
        self.tmp.cleanup()

    def run_app(self, **extra):
        app = AppTest.from_file(APP, default_timeout=60)
        app.session_state["db_path"] = str(self.db)
        for key, value in {**self.state, **extra}.items():
            app.session_state[key] = value
        app.run()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        return app

    def final_actions(self):
        return Counter(o.final_action.value for o in self.batch.outcomes)

    def test_figures_match_the_application_values(self):
        app = self.run_app()
        values, checked = {}, 0
        for element in app.html:
            values.update(stats_in(element.value))
            for value, chunk in numerals_in(element.value):
                if value.isdigit():
                    checked += 1
                    self.assertEqual(odometer_digits(chunk), value)          # rests on the exact value
        stats = sv.get_statistics(self.db)
        meta = sv.metadata_summary()
        expected = {"Model": "Loaded", "Model version": meta["version"], "Supported classes": "12",
                    "Flow features": str(meta["feature_count"]), "Records processed": "50",
                    "Blocked IPs": str(len(self.ips.blocklist)), "Events logged": "50",
                    "Logged events (all sessions)": str(stats["total_events"]),
                    "Distinct source IPs": str(stats["distinct_source_ips"]),
                    "Events without a valid IP": str(stats["events_without_valid_source_ip"]),
                    **{a: str(self.final_actions()[a]) for a in ov.ACTIONS}}
        self.assertEqual(values, expected)
        self.assertEqual(checked, 11)                                     # every count was checked

    def test_page_shows_the_fingerprint_rail_and_three_keyed_charts(self):
        app = self.run_app()
        markup = " ".join(e.value for e in app.html)
        self.assertEqual("".join(re.findall(r'data-nibble="([0-9a-f])"', markup)), sv.metadata_summary()["sha256"])
        self.assertIn("12 classes predicted", text_of(markup))
        charts = [e.key for e in app.main if getattr(e, "type", None) == "echarts_chart"]
        self.assertEqual(charts, ["overview_flow_still", "overview_scores_still", "overview_activity_still"])
        held = sum(o.final_action.value == "REVIEW" and o.policy_decision.malicious_score >= 0.8
                   for o in self.batch.outcomes)
        self.assertGreater(held, 1)
        self.assertIn(f"{held} REVIEW records score at or above 0.80", text_of(markup))

    def test_filter_shows_only_that_final_action(self):
        app = self.run_app()
        self.assertEqual(app.session_state[ov.FILTER_KEY], "All")
        self.assertEqual(len(app.dataframe[0].value), 10)
        for action, count in self.final_actions().items():
            with self.subTest(action=action):
                filtered = self.run_app(**{ov.FILTER_KEY: action})
                table = filtered.dataframe[0].value
                self.assertEqual(len(table), min(10, count))
                self.assertTrue((table["Final action"] == action).all())
                self.assertIn(f"10 most recent {action} events", " ".join(m.value for m in filtered.markdown))

    def test_empty_session_shows_honest_empty_states(self):
        app = self.run_app(processed_batches=[])
        markup = " ".join(e.value for e in app.html)
        self.assertIn("No records have been processed in this session yet.", text_of(markup))
        self.assertIn("No scored records yet", text_of(markup))
        charts = [e.key for e in app.main if getattr(e, "type", None) == "echarts_chart"]
        self.assertEqual(charts, ["overview_activity_still"])           # only the database chart

    def test_brand_is_shown_with_the_simulation_notice(self):
        self.assertIn("SHABGARD", ov.brand())
        app = AppTest.from_file(APP, default_timeout=60)
        app.session_state["db_path"] = str(self.db)
        app.run()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        hero = next(e.value for e in app.main.html if 'class="ov-brand"' in e.value)
        self.assertIn(ov.TAGLINE, hero)
        self.assertIn(f'lang="ur" dir="rtl">{ov.URDU_NAME}<', hero)
        page = " ".join(e.value for e in app.main.html)
        self.assertIn(ui.SIMULATION_NOTICE[0], page)                         # the tagline never stands alone
        self.assertIn(ui.BRAND_DESCRIPTOR, " ".join(e.value for e in app.sidebar.html))

    def test_overview_markup_is_safe(self):
        app = self.run_app()
        for element in app.html:
            self.assertNotIn("<script", element.value.lower())
            self.assertIsNone(re.search(r"\son[a-z]+\s*=", element.value))


if __name__ == "__main__":
    unittest.main()
