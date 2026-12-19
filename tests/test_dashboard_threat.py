"""Streamlit AppTest tests for the Threat Assessment page (Day 11, stage 3).

Batches are produced once with the real pipeline; while the page runs,
PredictionEngine.predict, SimulatedIPS.process, model fitting and event
logging are all patched to fail - so these tests prove the page only reads
results that already exist.
"""

import dataclasses
import html
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from dashboard import services as sv
from dashboard import ui
from dashboard.pages import threat_assessment as th
from src.ml.prediction_engine import DEFAULT_MODEL_PATH, PredictionEngine, sha256_of_file
from src.security.ips_simulator import Enforcement, SimulatedIPS

ROOT = Path(__file__).resolve().parents[1]
_FRAME = pd.read_csv(ROOT / "tests" / "fixtures" / "sample_flows.csv")
FEATURES = _FRAME.drop(columns=[c for c in _FRAME.columns if c.startswith("_")])


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def threat_page():
    """Script run by AppTest: the app's session setup, then the Threat Assessment page."""
    from dashboard.app import get_engine, init_session_state
    from dashboard.pages import threat_assessment
    init_session_state(get_engine())
    threat_assessment.render()


class ThreatPageTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        engine = PredictionEngine()
        cls.ips = sv.create_session_ips(engine)
        columns = engine.feature_columns
        # 1: single synthetic host -> new block + existing-rule blocks, policy != final
        cls.single = sv.process_batch(cls.ips, sv.validate_csv(
            csv_bytes(FEATURES.assign(Label=_FRAME["_true_label"])), columns, synthetic_ip_mode="single"))
        # 2: CSV IPs with a missing and an invalid value
        ips = [None, "not-an-ip"] + [f"198.51.100.{i}" for i in range(1, 49)]
        cls.csv_ips = sv.process_batch(cls.ips, sv.validate_csv(
            csv_bytes(FEATURES.assign(source_ip=ips, record_id=[f"flow-{i}" for i in range(50)])), columns))
        # 3: only clearly benign records -> no warnings, no REVIEW
        benign = (_FRAME["_expected_class"] == "BENIGN") & (_FRAME["_expected_malicious_probability"] < 0.2)
        cls.clean = sv.process_batch(cls.ips, sv.validate_csv(
            csv_bytes(FEATURES[benign]), columns, synthetic_ip_mode="unique"))
        cls.batches = [cls.single, cls.csv_ips, cls.clean]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "must-not-be-created.db"
        self.refuse = mock.Mock(side_effect=AssertionError("must not be called by the Threat Assessment page"))
        self.patches = [
            mock.patch.object(SimulatedIPS, "process", self.refuse),
            mock.patch.object(PredictionEngine, "predict", self.refuse),
            mock.patch.object(Pipeline, "fit", self.refuse),
            mock.patch.object(SimpleImputer, "fit", self.refuse),
            mock.patch.object(RandomForestClassifier, "fit", self.refuse),
            mock.patch("src.database.event_store.SQLiteEventStore.log_outcomes", self.refuse),
            mock.patch("src.database.event_store.SQLiteEventStore.insert_events", self.refuse),
        ]
        for patch in self.patches:
            patch.start()
        self.blocklist_before = self.ips.blocklist.entries()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.refuse.assert_not_called()
        self.assertFalse(self.db.exists())
        self.assertEqual(self.ips.blocklist.entries(), self.blocklist_before)   # blocklist untouched
        self.tmp.cleanup()

    def run_page(self, batches=None):
        app = AppTest.from_function(threat_page, default_timeout=60)
        app.session_state["db_path"] = str(self.db)
        app.session_state["ips"] = self.ips
        batches = list(self.batches if batches is None else batches)
        app.session_state["processed_batches"] = batches
        app.session_state["last_batch"] = batches[-1] if batches else None
        app.run()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        return app

    @staticmethod
    def markup(app):
        return " ".join(element.value for element in app.html)

    def metrics(self, app):
        """Every figure of the page: {label: exact value} (dashboard/ui.py numerals)."""
        return {html.unescape(label): html.unescape(value) for label, value in
                re.findall(r'data-stat-label="([^"]*)" data-stat-value="([^"]*)"', self.markup(app))}

    @staticmethod
    def plain(markup):
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup))).strip()

    def page_text(self, app):
        """Visible text of the designed components."""
        return self.plain(re.sub(r"<style>.*?</style>", "", self.markup(app), flags=re.S))

    def empty_states(self, app):
        return " ".join(html.unescape(m) for m in re.findall(r'data-message="([^"]*)"', self.markup(app)))

    def fields(self, app):
        """{field name: text} of the explained record's three steps."""
        markup = self.markup(app)
        found = re.findall(r'data-field="([^"]*)"><dt>.*?</dt><dd>(.*?)</dd>', markup, flags=re.S)
        found += re.findall(r'data-value="([^"]*)">(.*?)</span>(?:</div>|<small>)', markup, flags=re.S)
        return {name: self.plain(value) for name, value in found}

    def bars(self, app):
        return {name: int(count) for name, count in
                re.findall(r'data-bar="([^"]*)" data-count="(\d+)"', self.markup(app))}

    @staticmethod
    def charts(app):
        return [e.key for e in app.main if getattr(e, "type", None) == "echarts_chart"]

    def select(self, app, batch=None, record_filter=None, record=None):
        for key, value in (("threat_batch", batch and batch.run_id), ("threat_record_filter", record_filter),
                           ("threat_record", record)):
            if value is not None:
                app.selectbox(key=key).set_value(value).run()
                self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        return app

    @staticmethod
    def text(app, kind):
        return " ".join(element.value for element in getattr(app, kind))


class TestThreatPage(ThreatPageTestCase):

    def test_empty_state_without_batches(self):
        app = self.run_page(batches=[])
        self.assertEqual(app.title[0].value, "Threat Assessment")
        self.assertIn("No batches have been processed", self.empty_states(app))
        self.assertIn("Academic simulation", self.page_text(app))
        self.assertEqual(self.metrics(app), {})                 # no misleading metrics
        self.assertEqual(len(app.selectbox), 0)
        self.assertEqual(self.charts(app), [])
        self.assertIn("How the simulated policy decides", [e.label for e in app.expander])

    def test_most_recent_batch_is_selected_by_default(self):
        app = self.run_page()
        selector = app.selectbox(key="threat_batch")
        self.assertEqual(selector.value, self.clean.run_id)
        self.assertEqual(selector.options[0].split(" - ")[0], f"Run {self.clean.run_id[:8]}")
        self.assertIn("(most recent)", selector.options[0])
        self.assertEqual(self.metrics(app)["Records"], str(len(self.clean.outcomes)))

    def test_selecting_another_batch_shows_its_stored_results(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        self.assertEqual(len(app.exception), 0)
        values = self.metrics(app)
        summary = sv.threat_summary(self.single)
        self.assertEqual(values["Records"], "50")
        for action in sv.ACTION_NAMES:
            self.assertEqual(values[f"Policy {action}"], str(summary["policy_actions"][action]))
            self.assertEqual(values[f"Final {action}"], str(summary["final_actions"][action]))
        self.assertEqual(values["Final differs from policy"], str(summary["policy_differs_from_final"]))
        self.assertEqual(values["REVIEW - HIGH priority"], str(summary["review_priorities"]["HIGH"]))
        self.assertEqual(values["REVIEW - LOW priority"], str(summary["review_priorities"]["LOW"]))
        self.assertEqual(values["Records with warnings"], str(summary["records_with_warnings"]))
        self.assertEqual(values["Warning flags raised"], str(sum(summary["warning_flags"].values())))
        self.assertEqual(len(values), 12)                       # all 12 figures of the old page
        self.assertIn(self.single.run_id, self.text(app, "caption"))

    def test_reason_and_review_tables(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        summary = sv.threat_summary(self.single)
        review_table = next(d.value for d in app.dataframe if "REVIEW records" in d.value.columns)
        self.assertEqual(dict(zip(review_table["Predicted class"], review_table["REVIEW records"])),
                         summary["review_classes"])
        pairs = next(d.value for d in app.dataframe if "Enforcement" in d.value.columns and "Policy" in d.value.columns)
        self.assertEqual(int(pairs["Records"].sum()), summary["policy_differs_from_final"])
        self.assertEqual(self.bars(app), {**summary["reasons"], **summary["warning_flags"]})
        self.assertTrue(summary["warning_flags"])
        self.assertEqual(self.charts(app), [f"threat_actions_{self.single.run_id}_still"])

    def test_empty_warning_and_review_states(self):
        app = self.run_page()                                   # default: the clean batch
        summary = sv.threat_summary(self.clean)
        self.assertEqual(summary["warning_flags"], {})
        self.assertEqual(sum(summary["review_priorities"].values()), 0)
        empty = self.empty_states(app)
        self.assertIn("No warning flags were raised", empty)
        self.assertIn("No record was sent to policy REVIEW", empty)
        self.assertIn("final action equals the policy action", empty)
        self.assertIn("No record of this kind", self.page_text(app))
        self.assertEqual(self.bars(app), summary["reasons"])

    def test_record_details_show_actual_fields(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        for position in (0, 25):
            app.selectbox(key="threat_record").set_value(position).run()
            outcome = self.single.outcomes[position]
            decision = outcome.policy_decision
            fields, shown = self.fields(app), self.page_text(app)
            self.assertIn(self.plain(html.escape(decision.explanation)), shown)
            self.assertEqual(fields, {
                "Predicted class": decision.predicted_class,
                "Malicious score": f"{decision.malicious_score:.3f}",
                "Predicted-class score": f"{decision.predicted_class_score:.3f}",
                "Imputed features": str(decision.imputed_feature_count),
                "Policy action": decision.action.value,
                "Reason": decision.primary_reason,
                "Warning flags": " ".join(decision.warning_flags) or "none",
                "Final action": outcome.final_action.value,
                "Enforcement": outcome.enforcement,
                "Source IP": sv.label_ip(outcome.source_ip),
                "IP origin": sv.record_ip_origin(self.single, outcome),
                "IP status": sv.record_ip_status(self.single, outcome)})
            self.assertIn(f"Record #{position} supplied label: {self.single.prepared.labels[position]}", shown)
            self.assertIn(sv.ENFORCEMENT_DESCRIPTIONS[outcome.enforcement], shown)
            if outcome.block_entry:
                self.assertIn(f"{outcome.block_entry.trigger_count} trigger(s), "
                              f"{outcome.block_entry.dropped_count} dropped record(s)", shown)
            self.assertIn("uncalibrated", self.text(app, "caption"))

    def test_new_block_and_existing_rule_are_distinguished(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        new = next(o.position for o in self.single.outcomes if o.enforcement == Enforcement.NEW_BLOCK)
        existing = next(o.position for o in self.single.outcomes
                        if o.enforcement == Enforcement.BLOCKED_BY_EXISTING_RULE)
        app.selectbox(key="threat_record").set_value(new).run()
        self.assertEqual(self.fields(app)["IP status"], "newly blocked by this record")
        app.selectbox(key="threat_record").set_value(existing).run()
        self.assertEqual(self.fields(app)["IP status"], "already blocked (existing rule)")

    def test_missing_and_invalid_source_ips(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.csv_ips.run_id).run()
        app.selectbox(key="threat_record").set_value(0).run()
        self.assertEqual(self.fields(app)["Source IP"], "missing")
        self.assertEqual(self.fields(app)["IP status"], "unavailable (no source IP supplied)")
        self.assertIn("Record #0 ID flow-0", self.page_text(app))
        app.selectbox(key="threat_record").set_value(1).run()
        self.assertEqual(self.fields(app)["IP status"], "invalid source IP")
        self.assertIn("IP error:", self.page_text(app))

    def test_record_filter(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        app.selectbox(key="threat_record_filter").set_value("Policy differs from final").run()
        expected = [o.position for o in self.single.outcomes if o.policy_decision.action != o.final_action]
        self.assertEqual(app.selectbox(key="threat_record").options[0].split(" ")[0], f"#{expected[0]}")
        self.assertEqual(len(app.selectbox(key="threat_record").options), len(expected))
        app.selectbox(key="threat_record_filter").set_value("Final REVIEW").run()
        self.assertIn("No records match 'Final REVIEW'", self.empty_states(app))
        self.assertEqual(self.fields(app), {})

    def test_every_filter_shows_the_matching_records(self):
        app = self.select(self.run_page(), batch=self.csv_ips)
        expected = {
            "All records": lambda o: True,
            "Final ALLOW": lambda o: o.final_action.value == "ALLOW",
            "Final BLOCK": lambda o: o.final_action.value == "BLOCK",
            "Final REVIEW": lambda o: o.final_action.value == "REVIEW",
            "Policy differs from final": lambda o: o.policy_decision.action != o.final_action,
            "With warning flags": lambda o: bool(o.policy_decision.warning_flags),
        }
        self.assertEqual(app.selectbox(key="threat_record_filter").options, list(expected))
        for name, matches in expected.items():
            with self.subTest(filter=name):
                self.select(app, record_filter=name)
                positions = [o.position for o in self.csv_ips.outcomes if matches(o)]
                self.assertTrue(positions)                              # the batch has every kind
                table = next(d.value for d in app.dataframe if "Policy reason" in d.value.columns)
                self.assertEqual(list(table.columns), list(th.TABLE_COLUMNS.values()))
                self.assertEqual(list(table["#"]), positions)
                options = app.selectbox(key="threat_record").options
                self.assertEqual([int(o.split(" ")[0][1:]) for o in options], positions)

    def test_the_explained_record_always_belongs_to_the_shown_records(self):
        app = self.select(self.run_page(), batch=self.single, record=25)
        self.select(app, record_filter="Final ALLOW")                   # record 25 is a final BLOCK
        allowed = [o.position for o in self.single.outcomes if o.final_action.value == "ALLOW"]
        self.assertNotIn(25, allowed)
        self.assertEqual(app.selectbox(key="threat_record").value, allowed[0])
        self.assertIn(f"Record #{allowed[0]}", self.page_text(app))
        self.select(app, record_filter="All records", record=40)
        self.select(app, batch=self.clean)                              # a batch without a record 40
        self.assertLess(len(self.clean.outcomes), 40)
        self.assertEqual(app.selectbox(key="threat_record").value, 0)
        self.assertIn("Record #0", self.page_text(app))

    def test_example_scenarios_use_actual_records(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        examples = sv.example_records(self.single)
        cards = {category: self.plain(card) for category, card in
                 re.findall(r'data-example="(\w+)"[^>]*>(.*?)(?=<div class="th-card"|$)', self.markup(app), flags=re.S)}
        self.assertEqual(list(cards), list(sv.EXAMPLE_CATEGORIES))
        for category in ("ALLOW", "BLOCK", "DIFFERS"):
            position, why = examples[category]
            outcome = self.single.outcomes[position]
            decision = outcome.policy_decision
            self.assertIn(f"Record #{position} · {decision.predicted_class} Policy {decision.action.value} "
                          f"{decision.primary_reason} Final {outcome.final_action.value} {outcome.enforcement} "
                          f"Why selected: {why}.", cards[category])
        self.assertIsNone(examples["REVIEW"][0])
        self.assertIn("No record of this kind", cards["REVIEW"])

    def test_education_text(self):
        app = self.run_page()
        text = self.text(app, "markdown")
        for phrase in ("does **not** prove the traffic is safe", "Heartbleed, Infiltration and Web Attack - SQL "
                       "Injection", "Brute Force and XSS", "not proof of malicious activity",
                       "12 trained classes", "uncalibrated"):
            self.assertIn(phrase, text)

    def test_cautions_stay_beside_the_results(self):
        captions = self.text(self.run_page(), "caption")
        for phrase in ("nothing is re-run", "A final BLOCK is not a model prediction",
                       "not proof that an attack occurred", "uncalibrated"):
            self.assertIn(phrase, captions)

    def test_comparison_chart_shows_the_summary_counts(self):
        for batch in (self.single, self.csv_ips):
            summary = sv.threat_summary(batch)
            spec = th.action_spec(sv.action_comparison_frame(batch))
            self.assertEqual([[d["value"] for d in series["data"]] for series in spec["series"]],
                             [[summary[key][a] for a in sv.ACTION_NAMES] for key in ("policy_actions", "final_actions")])
            self.assertEqual({d["itemStyle"]["color"] for d in spec["series"][0]["data"]}, {ui.COBALT})

    def test_chart_follows_the_motion_preference(self):
        app = self.run_page()
        self.assertEqual(self.charts(app), [f"threat_actions_{self.clean.run_id}_still"])   # unknown = reduced
        app.session_state[ui.MOTION_STATE_KEY] = False
        app.run()
        self.assertEqual(self.charts(app), [f"threat_actions_{self.clean.run_id}_motion"])

    def test_model_checksum_unchanged(self):
        before = sha256_of_file(DEFAULT_MODEL_PATH)
        self.run_page()
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), before)
        self.assertEqual(before, "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143")


class TestUploadedTextIsInert(ThreatPageTestCase):
    """Labels and record IDs come from the uploaded file: never HTML, links or images."""

    LABEL = "![px](http://example.invalid/a.png) [link](http://example.invalid) <img src=x onerror=alert(1)>"
    RECORD_ID = "<b>id</b> [x](http://example.invalid)"

    def test_label_and_record_id_are_shown_as_plain_text(self):
        prepared = sv.validate_csv(csv_bytes(FEATURES.iloc[:3].assign(Label=self.LABEL, record_id=self.RECORD_ID)),
                                   self.ips.engine.feature_columns)
        batch = sv.ProcessedBatch(run_id="markup-run", processed_at=self.clean.processed_at, prepared=prepared,
                                  outcomes=tuple(dataclasses.replace(o, record_id=self.RECORD_ID)
                                                 for o in self.clean.outcomes[:3]))
        app = self.run_page(batches=[batch])
        markup = self.markup(app)
        self.assertIn(html.escape(self.LABEL), markup)                  # shown, escaped
        self.assertIn(html.escape(self.RECORD_ID), markup)
        self.assertNotIn("<img", markup)
        self.assertNotIn("<b>id</b>", markup)
        for kind in ("markdown", "caption", "info", "error"):           # never interpreted as Markdown
            self.assertNotIn("example.invalid", self.text(app, kind))


class TestSafeRecordDetails(ThreatPageTestCase):
    """Stage 13.3: an INVALID_INPUT record's details never repeat the submitted values."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from datetime import datetime, timezone
        engine = cls.ips.engine
        prepared = sv.validate_csv(csv_bytes(FEATURES.iloc[:3]), engine.feature_columns)
        bad = prepared.features.astype(object)
        bad.loc[0, "Flow Duration"] = "SECRET-VALUE"              # library input (uploads reject this)
        outcomes = SimulatedIPS(engine).process(bad, ["SECRET-IP", "192.0.2.7", "192.0.2.8"])
        cls.invalid = sv.ProcessedBatch(run_id="invalid-run", processed_at=datetime.now(timezone.utc),
                                        prepared=prepared, outcomes=tuple(outcomes))

    def test_invalid_input_record_is_explained_safely(self):
        decision = self.invalid.outcomes[0].policy_decision
        self.assertIn("SECRET-VALUE", decision.explanation)                     # the raw data has it
        app = self.run_page(batches=[self.invalid])
        app.selectbox(key="threat_record").set_value(0).run()
        self.assertIn(self.plain(html.escape(sv.INVALID_INPUT_EXPLANATION)), self.page_text(app))
        self.assertEqual(self.fields(app)["Predicted class"], "(none - invalid input)")
        self.assertEqual(self.fields(app)["Malicious score"], "-")
        self.assertIn("Input error: Column 'Flow Duration' contains non-numeric values (the values are not shown)",
                      self.text(app, "error"))
        self.assertIn("IP error: not a valid IPv4 or IPv6 address", self.page_text(app))
        shown = " ".join(self.text(app, kind) for kind in ("error", "info", "markdown", "caption", "warning", "html"))
        self.assertNotIn("SECRET", shown)


if __name__ == "__main__":
    unittest.main()
