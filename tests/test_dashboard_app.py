"""Streamlit AppTest smoke tests for dashboard/app.py (Day 11 foundation).

AppTest runs the real app script in-process (no browser, no server, no
network). The placeholder pages do not open the database, so no file is
written to logs/.
"""

import hashlib
import html
import json
import re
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
from src.ml.prediction_engine import (DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, ModelIntegrityError,
                                      PredictionEngine, sha256_of_file)

ROOT = Path(__file__).resolve().parents[1]


def logs_database_files():
    """Name -> SHA-256 of every database file in the project's REAL logs/ folder. A legitimate
    event database may exist there (it is created when a batch is logged); tests must never
    create, change or remove such files."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "logs").glob("*.db*"))}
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


STAT_PATTERN = re.compile(r'data-stat-label="([^"]*)" data-stat-value="([^"]*)"')


def stat_values(app):
    """Label -> value of every figure the Overview shows. The redesigned page draws its
    figures as count-up numerals (st.html) instead of st.metric; each numeral carries
    its exact value in data-stat-* attributes (see dashboard/ui.py numeral())."""
    values = {}
    for element in app.html:
        for label, value in STAT_PATTERN.findall(element.value):
            values[html.unescape(label)] = html.unescape(value)
    return values


def notice_texts(elements):
    """Visible text of the designed notices (dashboard/ui.py notice()), which replace the
    default st.warning boxes on the Overview page and in the sidebar."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", e.value)) for e in elements if "data-notice=" in e.value)


def overview_messages(app):
    """Text of native info boxes plus the designed empty states (data-message)."""
    designed = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", e.value)) for e in app.html if "data-message=" in e.value)
    return " ".join(i.value for i in app.info) + " " + designed


class TestDashboardApp(unittest.TestCase):

    def test_app_starts_on_the_overview_page(self):
        app = run_app()
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        self.assertEqual(app.title[0].value, "Overview")
        sidebar_text = notice_texts(app.sidebar.html)          # designed notice, same disclaimer text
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
        values = stat_values(app)
        self.assertEqual(values["Model"], "Loaded")
        self.assertEqual(values["Model version"], "v1")
        self.assertEqual(values["Supported classes"], "12")
        for label in ("Records processed", "ALLOW", "BLOCK", "REVIEW", "Blocked IPs", "Events logged"):
            self.assertEqual(values[label], "0", label)
        info = overview_messages(app)
        self.assertIn("No records have been processed", info)
        self.assertIn("No event database exists yet", info)
        self.assertFalse(self.db.exists())                   # viewing never creates the database
        self.assertEqual(len(app.dataframe), 0)
        warnings = notice_texts(app.main.html)
        self.assertIn("not a production firewall", warnings)
        self.assertIn("uncalibrated", warnings)
        self.assertIn("Unseen attack types", warnings)

    def test_existing_but_empty_database(self):
        from src.database.event_store import SQLiteEventStore
        SQLiteEventStore(self.db).close()
        app = run_app(str(self.db))
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(stat_values(app)["Logged events (all sessions)"], "0")
        self.assertIn("The event database is empty.", overview_messages(app))

    def test_session_decisions_and_logged_events(self):
        state, batch = self.populated_session()
        app = run_app(str(self.db), **state)
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        values = stat_values(app)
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
        charts = [e for e in app.main if getattr(e, "type", None) == "echarts_chart"]
        self.assertEqual([c.key for c in charts], ["overview_flow_still", "overview_scores_still",
                                                   "overview_activity_still"])   # flow, scores, activity
        captions = " ".join(c.value for c in app.caption)
        self.assertIn("logged", captions)
        self.assertIn("SYNTHETIC", captions)

    def test_processed_but_not_logged(self):
        state, _ = self.populated_session(log=False)
        app = run_app(str(self.db), **state)
        values = stat_values(app)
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


# --------------------------------------------------------------------------
# Stage 13.3 - Streamlit configuration and graceful model-loading failures
# --------------------------------------------------------------------------

def displayed_text(app):
    """Everything the browser would show: messages, text and exception elements."""
    parts = []
    for kind in ("error", "warning", "info", "success", "markdown", "caption", "exception", "html"):
        parts += [str(getattr(element, "value", "")) for element in getattr(app, kind)]
    return "\n".join(parts)


class TestStreamlitConfiguration(unittest.TestCase):

    def setUp(self):
        import tomllib
        with open(ROOT / ".streamlit" / "config.toml", "rb") as handle:
            self.config = tomllib.load(handle)

    def test_server_is_local_only_and_upload_limit_matches_the_app(self):
        self.assertEqual(self.config["server"]["address"], "localhost")
        self.assertEqual(self.config["server"]["maxUploadSize"], 5)
        self.assertEqual(self.config["server"]["maxUploadSize"] * 1024 * 1024, sv.MAX_UPLOAD_BYTES)

    def test_existing_and_error_detail_settings(self):
        self.assertIs(self.config["browser"]["gatherUsageStats"], False)        # preserved
        self.assertEqual(self.config["client"]["showErrorDetails"], "none")      # tracebacks: terminal only

    def test_streamlit_reads_the_settings(self):
        from streamlit import config as st_config
        st_config.get_config_options(force_reparse=True)
        try:
            self.assertEqual(st_config.get_option("server.address"), "localhost")
            self.assertEqual(st_config.get_option("server.maxUploadSize"), 5)
            self.assertEqual(st_config.get_option("client.showErrorDetails"), "none")
        finally:
            st_config.get_config_options(force_reparse=True)


SECRET = r"C:\Users\someone\secret-models\multiclass.joblib SECRET-DETAIL"


class TestModelLoadingFailures(unittest.TestCase):
    """Expected failures -> one safe message; code bugs -> not swallowed."""

    def setUp(self):
        st.cache_resource.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        st.cache_resource.clear()
        self.tmp.cleanup()

    def run_with(self, side_effect=None, engine_factory=None):
        target = ({"side_effect": side_effect} if side_effect is not None
                  else {"new": engine_factory})
        name = "dashboard.services.load_engine" if side_effect is not None else "dashboard.services.PredictionEngine"
        with mock.patch(name, **target), self.assertLogs("aiips.dashboard", "ERROR") as logged:
            app = run_app()
        return app, "\n".join(logged.output)

    def assertSafeFailure(self, app, logged, message, secrets=(SECRET,)):
        self.assertEqual(len(app.exception), 0, [e.value for e in app.exception])
        self.assertEqual([e.value for e in app.error], [message])
        self.assertNotIn("ips", app.session_state)                        # stopped before session setup
        shown = displayed_text(app)
        for secret in secrets:
            self.assertNotIn(secret, shown)
        self.assertNotIn("Traceback", shown)
        self.assertIn("Traceback", logged)                                 # full details for developers

    def test_every_expected_failure_type_gets_the_safe_message(self):
        import pickle
        for error in (KeyError(SECRET), TypeError(SECRET), EOFError(SECRET), pickle.UnpicklingError(SECRET),
                      FileNotFoundError(2, "No such file", SECRET), PermissionError(SECRET),
                      ValueError(SECRET), ImportError(SECRET), ModuleNotFoundError(SECRET)):
            with self.subTest(error=type(error).__name__):
                st.cache_resource.clear()
                app, logged = self.run_with(side_effect=error)
                self.assertSafeFailure(app, logged, sv.MODEL_UNAVAILABLE_MESSAGE)
                self.assertIn("SECRET-DETAIL", logged)

    def test_integrity_failure_gets_its_own_safe_message(self):
        app, logged = self.run_with(side_effect=ModelIntegrityError(f"Checksum mismatch for {SECRET}"))
        self.assertSafeFailure(app, logged, sv.MODEL_INTEGRITY_MESSAGE)

    def test_programming_errors_are_not_swallowed(self):
        """AttributeError / NameError are bugs, not 'model unavailable': they stay visible."""
        for error in (AttributeError("bug"), NameError("bug"), ZeroDivisionError("bug")):
            with self.subTest(error=type(error).__name__):
                st.cache_resource.clear()
                with mock.patch("dashboard.services.load_engine", side_effect=error):
                    app = run_app()
                self.assertEqual(len(app.exception), 1)
                self.assertNotIn(sv.MODEL_UNAVAILABLE_MESSAGE, [e.value for e in app.error])
        self.assertFalse(issubclass(AttributeError, sv.MODEL_LOAD_ERRORS))
        # The same AttributeError / IndexError raised by the loading code itself (not
        # while unpickling) is a bug: load_engine() lets it through unchanged.
        for error in (AttributeError("bug"), IndexError("bug")):
            with self.subTest(inside_load_engine=type(error).__name__):
                with mock.patch("dashboard.services.PredictionEngine", side_effect=error):
                    with self.assertRaises(type(error)):
                        sv.load_engine()

    # -- real damaged files in a temporary folder (the project's models/ is never touched) --
    def metadata(self, **changes):
        meta = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
        meta.update(changes)
        return meta

    def engine_from(self, model_path, metadata):
        meta_path = self.dir / "metadata.json"
        if isinstance(metadata, (bytes, str)):
            meta_path.write_bytes(metadata if isinstance(metadata, bytes) else metadata.encode())
        else:
            meta_path.write_text(json.dumps(metadata), encoding="utf-8")
        return lambda: PredictionEngine(model_path=model_path, metadata_path=meta_path)

    def damaged_model(self, content):
        path = self.dir / "model.joblib"
        path.write_bytes(content)
        return path, self.metadata(artifact={**self.metadata()["artifact"],
                                             "sha256": hashlib.sha256(content).hexdigest()})

    def test_real_damaged_files(self):
        model_bytes_head = DEFAULT_MODEL_PATH.read_bytes()[:4096]
        cases = {
            "missing model file": lambda: self.engine_from(self.dir / "absent.joblib", self.metadata()),
            "invalid metadata JSON": lambda: self.engine_from(DEFAULT_MODEL_PATH, "{not json"),
            "metadata missing a key": lambda: self.engine_from(
                DEFAULT_MODEL_PATH, {k: v for k, v in self.metadata().items() if k != "artifact"}),
            "metadata with a wrong type": lambda: self.engine_from(DEFAULT_MODEL_PATH, self.metadata(artifact="x")),
            "truncated model": lambda: self.engine_from(*self.damaged_model(model_bytes_head)),
            "not a pickle": lambda: self.engine_from(*self.damaged_model(b"definitely not a pickle")),
            # a pickle that refers to a class which does not exist (incompatible artifact)
            "incompatible artifact": lambda: self.engine_from(
                *self.damaged_model(b"cbuiltins\nno_such_class_in_this_version\n.")),
            "missing module": lambda: self.engine_from(*self.damaged_model(b"cno_such_module_xyz\nThing\n.")),
        }
        for name, factory in cases.items():
            with self.subTest(case=name):
                st.cache_resource.clear()
                app, logged = self.run_with(engine_factory=factory())
                self.assertSafeFailure(app, logged, sv.MODEL_UNAVAILABLE_MESSAGE,
                                       secrets=(str(self.dir), self.tmp.name, "absent.joblib"))

    def test_real_checksum_mismatch(self):
        meta = self.metadata(artifact={**self.metadata()["artifact"], "sha256": "0" * 64})
        app, logged = self.run_with(engine_factory=self.engine_from(DEFAULT_MODEL_PATH, meta))
        self.assertSafeFailure(app, logged, sv.MODEL_INTEGRITY_MESSAGE, secrets=(str(self.dir), "0" * 64))

    def test_sidebar_and_overview_show_no_absolute_database_path(self):
        logs_before = logs_database_files()
        app = run_app(db_path=str(self.dir / "SECRET-FOLDER" / "events.db"))
        sidebar = " ".join(c.value for c in app.sidebar.caption)
        self.assertIn("Event database: a custom event database location", sidebar)
        self.assertNotIn("SECRET-FOLDER", displayed_text(app))
        self.assertNotIn(self.tmp.name, displayed_text(app))
        default = run_app(db_path=None)                          # the real default path, read-only check
        sidebar = " ".join(c.value for c in default.sidebar.caption)
        self.assertIn("Event database: the default event database (logs/ips_events.db", sidebar)
        self.assertNotIn(str(ROOT), displayed_text(default))
        self.assertEqual(logs_database_files(), logs_before)     # nothing created or changed

    def test_successful_loading(self):
        app = run_app()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertIn("ips", app.session_state)
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH),
                         json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))["artifact"]["sha256"])


if __name__ == "__main__":
    unittest.main()
