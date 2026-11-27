"""Streamlit AppTest tests for the Threat Assessment page (Day 11, stage 3).

Batches are produced once with the real pipeline; while the page runs,
PredictionEngine.predict, SimulatedIPS.process, model fitting and event
logging are all patched to fail - so these tests prove the page only reads
results that already exist.
"""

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
    def metrics(app):
        return {m.label: m.value for m in app.metric}

    @staticmethod
    def text(app, kind):
        return " ".join(element.value for element in getattr(app, kind))


class TestThreatPage(ThreatPageTestCase):

    def test_empty_state_without_batches(self):
        app = self.run_page(batches=[])
        self.assertEqual(app.title[0].value, "Threat Assessment")
        self.assertIn("No batches have been processed", self.text(app, "info"))
        self.assertEqual(len(app.metric), 0)                    # no misleading metrics
        self.assertEqual(len(app.selectbox), 0)
        self.assertFalse([e for e in app.main if getattr(e, "type", None) == "vega_lite_chart"])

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
        charts = [e for e in app.main if getattr(e, "type", None) == "vega_lite_chart"]
        self.assertEqual(len(charts), 2 + bool(summary["warning_flags"]))

    def test_empty_warning_and_review_states(self):
        app = self.run_page()                                   # default: the clean batch
        summary = sv.threat_summary(self.clean)
        self.assertEqual(summary["warning_flags"], {})
        self.assertEqual(sum(summary["review_priorities"].values()), 0)
        info = self.text(app, "info")
        self.assertIn("No warning flags were raised", info)
        self.assertIn("No record was sent to policy REVIEW", info)
        self.assertIn("final action equals the policy action", info)
        self.assertIn("No record of this kind", self.text(app, "caption"))

    def test_record_details_show_actual_fields(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        for position in (0, 25):
            app.selectbox(key="threat_record").set_value(position).run()
            outcome = self.single.outcomes[position]
            decision = outcome.policy_decision
            self.assertIn(decision.explanation, self.text(app, "info"))
            markdown = self.text(app, "markdown")
            self.assertIn(f"Reason: `{decision.primary_reason}`", markdown)
            self.assertIn(f"Warning flags: {', '.join(decision.warning_flags) or 'none'}", markdown)
            self.assertIn(f"Enforcement: `{outcome.enforcement}`", markdown)
            self.assertIn(sv.ENFORCEMENT_DESCRIPTIONS[outcome.enforcement], self.text(app, "caption"))
            self.assertIn("uncalibrated", self.text(app, "caption"))

    def test_new_block_and_existing_rule_are_distinguished(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        new = next(o.position for o in self.single.outcomes if o.enforcement == Enforcement.NEW_BLOCK)
        existing = next(o.position for o in self.single.outcomes
                        if o.enforcement == Enforcement.BLOCKED_BY_EXISTING_RULE)
        app.selectbox(key="threat_record").set_value(new).run()
        self.assertIn("IP status: **newly blocked by this record**", self.text(app, "markdown"))
        app.selectbox(key="threat_record").set_value(existing).run()
        self.assertIn("IP status: **already blocked (existing rule)**", self.text(app, "markdown"))

    def test_missing_and_invalid_source_ips(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.csv_ips.run_id).run()
        app.selectbox(key="threat_record").set_value(0).run()
        markdown = self.text(app, "markdown")
        self.assertIn("Source IP: **missing**", markdown)
        self.assertIn("IP status: **unavailable (no source IP supplied)**", markdown)
        self.assertIn("ID `flow-0`", markdown)
        app.selectbox(key="threat_record").set_value(1).run()
        self.assertIn("IP status: **invalid source IP**", self.text(app, "markdown"))
        self.assertIn("IP error:", self.text(app, "caption"))

    def test_record_filter(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        app.selectbox(key="threat_record_filter").set_value("Policy differs from final").run()
        expected = [o.position for o in self.single.outcomes if o.policy_decision.action != o.final_action]
        self.assertEqual(app.selectbox(key="threat_record").options[0].split(" ")[0], f"#{expected[0]}")
        self.assertEqual(len(app.selectbox(key="threat_record").options), len(expected))
        app.selectbox(key="threat_record_filter").set_value("Final REVIEW").run()
        self.assertIn("No records match 'Final REVIEW'", self.text(app, "info"))

    def test_example_scenarios_use_actual_records(self):
        app = self.run_page()
        app.selectbox(key="threat_batch").set_value(self.single.run_id).run()
        examples = sv.example_records(self.single)
        markdown = self.text(app, "markdown")
        for category in ("ALLOW", "BLOCK", "DIFFERS"):
            position, why = examples[category]
            outcome = self.single.outcomes[position]
            self.assertIn(f"Record **#{position}**", markdown)
            self.assertIn(f"(`{outcome.enforcement}`)", markdown)
            self.assertIn(f"Why selected: {why}.", self.text(app, "caption"))
        self.assertIsNone(examples["REVIEW"][0])
        self.assertIn("No record of this kind", self.text(app, "caption"))

    def test_education_text(self):
        app = self.run_page()
        text = self.text(app, "markdown")
        for phrase in ("does **not** prove the traffic is safe", "Heartbleed, Infiltration and Web Attack - SQL "
                       "Injection", "Brute Force and XSS", "not proof of malicious activity",
                       "12 trained classes", "uncalibrated"):
            self.assertIn(phrase, text)

    def test_model_checksum_unchanged(self):
        before = sha256_of_file(DEFAULT_MODEL_PATH)
        self.run_page()
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), before)
        self.assertEqual(before, "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143")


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
        self.assertIn(sv.INVALID_INPUT_EXPLANATION, self.text(app, "info"))
        self.assertIn("Input error: Column 'Flow Duration' contains non-numeric values (the values are not shown)",
                      self.text(app, "error"))
        self.assertIn("IP error: not a valid IPv4 or IPv6 address", self.text(app, "caption"))
        shown = " ".join(self.text(app, kind) for kind in ("error", "info", "markdown", "caption", "warning"))
        self.assertNotIn("SECRET", shown)


if __name__ == "__main__":
    unittest.main()
