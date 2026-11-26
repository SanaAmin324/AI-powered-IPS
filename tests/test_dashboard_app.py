"""Streamlit AppTest smoke tests for dashboard/app.py (Day 11 foundation).

AppTest runs the real app script in-process (no browser, no server, no
network). The placeholder pages do not open the database, so no file is
written to logs/.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from dashboard import services as sv
from src.ml.prediction_engine import DEFAULT_MODEL_PATH, ModelIntegrityError, PredictionEngine, sha256_of_file

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "dashboard" / "app.py")
FIXTURE = ROOT / "tests" / "fixtures" / "sample_flows.csv"
PAGE_TITLES = ["Overview", "Traffic Analysis", "Threat Assessment", "IP Blocklist",
               "Security Event Logs"]
_TMP = tempfile.TemporaryDirectory()          # removed when the test process exits
MISSING_DB = str(Path(_TMP.name) / "not-created.db")


def run_app(db_path=MISSING_DB, **state):
    """Run the app; by default against a database path that does not exist."""
    app = AppTest.from_file(APP, default_timeout=60)
    if db_path is not None:
        app.session_state["db_path"] = db_path
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    return app


def metric_values(app):
    return {m.label: m.value for m in app.metric}


class TestDashboardApp(unittest.TestCase):

    def test_app_starts_on_the_overview_page(self):
        app = run_app()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        self.assertEqual(app.title[0].value, "Overview")
        sidebar_text = " ".join(w.value for w in app.sidebar.warning)
        self.assertIn("Academic simulation", sidebar_text)
        self.assertIn("uncalibrated", sidebar_text)
        self.assertIn("192.0.2.10", sidebar_text)

    def test_session_state_is_initialised(self):
        app = run_app(db_path=None)                     # default path (the file need not exist)
        for key in ("ips", "log_tracker", "last_batch", "processed_batches", "db_path"):
            self.assertIn(key, app.session_state)
        self.assertTrue(app.session_state["db_path"].endswith(str(Path("logs") / "ips_events.db")))
        self.assertEqual(len(app.session_state["ips"].blocklist), 0)

    def test_session_objects_survive_reruns(self):
        app = run_app()
        ips, tracker = app.session_state["ips"], app.session_state["log_tracker"]
        app.run()
        self.assertIs(app.session_state["ips"], ips)
        self.assertIs(app.session_state["log_tracker"], tracker)

    def test_separate_sessions_get_separate_blocklists(self):
        first, second = run_app(), run_app()
        self.assertIsNot(first.session_state["ips"], second.session_state["ips"])
        self.assertIsNot(first.session_state["ips"].blocklist, second.session_state["ips"].blocklist)
        # ...but share the one read-only, cached model
        self.assertIs(first.session_state["ips"].engine, second.session_state["ips"].engine)

    def test_all_five_pages_are_registered(self):
        from dashboard import app as dashboard_app      # importing must not start the app
        self.assertEqual([spec[1] for spec in dashboard_app.PAGE_SPECS], PAGE_TITLES)
        self.assertEqual(len({spec[3] for spec in dashboard_app.PAGE_SPECS}), 5)   # unique URLs
        self.assertTrue(all(callable(spec[0]) for spec in dashboard_app.PAGE_SPECS))

    def test_each_page_renders_without_errors(self):
        def render(page_function):
            from dashboard import app as dashboard_app
            getattr(dashboard_app, page_function)()

        for function, title in zip(("overview_page", "traffic_page", "threat_page",
                                    "blocklist_page", "event_logs_page"), PAGE_TITLES):
            page = AppTest.from_function(render, args=(function,), default_timeout=60)
            page.run()
            self.assertEqual(len(page.exception), 0, f"{title}: {[e.value for e in page.exception]}")
            self.assertEqual(page.title[0].value, title)

    def test_model_integrity_failure_is_reported(self):
        st.cache_resource.clear()
        try:
            with mock.patch("dashboard.services.load_engine",
                            side_effect=ModelIntegrityError("checksum mismatch")):
                app = run_app()
            self.assertEqual(len(app.exception), 0)
            self.assertIn("failed its integrity check", app.error[0].value)
            self.assertNotIn("ips", app.session_state)          # stopped before session setup
        finally:
            st.cache_resource.clear()


class TestOverviewPage(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        frame = pd.read_csv(FIXTURE)
        cls.csv = frame.drop(columns=[c for c in frame.columns if c.startswith("_")]).to_csv(
            index=False, lineterminator="\n").encode()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "events.db"

    def tearDown(self):
        self.tmp.cleanup()

    def populated_session(self, log=True):
        ips = sv.create_session_ips(self.engine)
        tracker = sv.LoggingTracker()
        batch = sv.process_batch(ips, sv.validate_csv(self.csv, self.engine.feature_columns,
                                                      synthetic_ip_mode="single"))
        if log:
            sv.log_processed_batch(batch, tracker, self.db)
        return {"ips": ips, "log_tracker": tracker, "processed_batches": [batch]}, batch

    def test_empty_session_and_missing_database(self):
        app = run_app(str(self.db))
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        values = metric_values(app)
        self.assertEqual(values["Model"], "Loaded")
        self.assertEqual(values["Model version"], "v1")
        self.assertEqual(values["Supported classes"], "12")
        for label in ("Records processed", "ALLOW", "BLOCK", "REVIEW", "Blocked IPs", "Events logged"):
            self.assertEqual(values[label], "0", label)
        info = " ".join(i.value for i in app.info)
        self.assertIn("No records have been processed", info)
        self.assertIn("No event database exists yet", info)
        self.assertFalse(self.db.exists())                   # viewing never creates the database
        self.assertEqual(len(app.dataframe), 0)
        warnings = " ".join(w.value for w in app.warning)
        self.assertIn("not a production firewall", warnings)
        self.assertIn("uncalibrated", warnings)
        self.assertIn("Unseen attack types", warnings)

    def test_existing_but_empty_database(self):
        from src.database.event_store import SQLiteEventStore
        SQLiteEventStore(self.db).close()
        app = run_app(str(self.db))
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(metric_values(app)["Logged events (all sessions)"], "0")
        self.assertIn("The event database is empty.", " ".join(i.value for i in app.info))

    def test_session_decisions_and_logged_events(self):
        state, batch = self.populated_session()
        app = run_app(str(self.db), **state)
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        values = metric_values(app)
        expected = {a: sum(o.final_action.value == a for o in batch.outcomes) for a in ("ALLOW", "BLOCK", "REVIEW")}
        self.assertEqual(values["Records processed"], "50")
        for action, count in expected.items():
            self.assertEqual(values[action], str(count))
        self.assertEqual(values["Blocked IPs"], "1")
        self.assertEqual(values["Events logged"], "50")
        self.assertEqual(values["Logged events (all sessions)"], "50")
        table = app.dataframe[0].value
        self.assertEqual(len(table), 10)
        self.assertEqual(list(table.columns), ["Logged at (UTC)", "Source IP", "Predicted class",
                                               "Policy action", "Final action", "Enforcement"])
        self.assertTrue(table["Source IP"].str.contains("documentation / synthetic").all())
        charts = [e for e in app.main if getattr(e, "type", None) == "vega_lite_chart"]
        self.assertEqual(len(charts), 2)                     # activity over time + action distribution
        captions = " ".join(c.value for c in app.caption)
        self.assertIn("logged", captions)
        self.assertIn("SYNTHETIC", captions)

    def test_processed_but_not_logged(self):
        state, _ = self.populated_session(log=False)
        app = run_app(str(self.db), **state)
        values = metric_values(app)
        self.assertEqual((values["Records processed"], values["Events logged"]), ("50", "0"))
        self.assertFalse(self.db.exists())

    def test_corrupt_database_is_reported(self):
        self.db.write_bytes(b"not a database" * 50)
        app = run_app(str(self.db))
        self.assertEqual(len(app.exception), 0)
        self.assertIn("could not be read", app.error[0].value)

    def test_overview_never_fits_and_keeps_the_model_unchanged(self):
        state, _ = self.populated_session()
        before = sha256_of_file(DEFAULT_MODEL_PATH)
        refuse = mock.Mock(side_effect=AssertionError("fit() must not be called"))
        with mock.patch.object(Pipeline, "fit", refuse), mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse):
            app = run_app(str(self.db), **state)
        self.assertEqual(len(app.exception), 0)
        refuse.assert_not_called()
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), before)
        self.assertIs(app.session_state["ips"], state["ips"])     # no second IPS was created


if __name__ == "__main__":
    unittest.main()
