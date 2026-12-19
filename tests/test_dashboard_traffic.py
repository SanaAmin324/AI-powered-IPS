"""Streamlit AppTest tests for the Traffic Analysis page (Day 11, stage 2).

The page is rendered with AppTest.from_function, uploading CSV bytes through
the real st.file_uploader. Each test uses a database path that does not
exist, which proves the page never writes the SQLite event log.
"""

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
from dashboard.pages import traffic_analysis as ta
from src.ml.prediction_engine import DEFAULT_MODEL_PATH, sha256_of_file
from src.security.ips_simulator import Enforcement

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "sample_flows.csv"
_FRAME = pd.read_csv(FIXTURE)
FEATURES = _FRAME.drop(columns=[c for c in _FRAME.columns if c.startswith("_")])
LABELS = _FRAME["_true_label"]


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def traffic_page():
    """Script run by AppTest: the app's session setup, then the Traffic Analysis page."""
    from dashboard.app import get_engine, init_session_state
    from dashboard.pages import traffic_analysis
    init_session_state(get_engine())
    traffic_analysis.render()


class TrafficPageTestCase(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "must-not-be-created.db"
        self.app = AppTest.from_function(traffic_page, default_timeout=60)
        self.app.session_state["db_path"] = str(self.db)
        self.app.run()

    def tearDown(self):
        self.assertFalse(self.db.exists(), "the Traffic Analysis page must not write the event log")
        self.tmp.cleanup()

    # -- helpers ---------------------------------------------------------------
    def upload(self, data, name="flows.csv"):
        self.app.get("file_uploader")[0].upload(name, data, "text/csv").run()
        self.assertNoExceptions()

    def choose_mode(self, mode):
        self.app.radio(key="traffic_ip_mode").set_value(mode).run()

    def click_process(self):
        self.app.button(key="traffic_process").click().run()
        self.assertNoExceptions()

    def assertNoExceptions(self):
        self.assertEqual(len(self.app.exception), 0, [e.value for e in self.app.exception])

    def markup(self):
        return " ".join(element.value for element in self.app.html)

    def metrics(self):
        """Every figure of the page: {label: exact value} (dashboard/ui.py numerals)."""
        return {html.unescape(label): html.unescape(value) for label, value in
                re.findall(r'data-stat-label="([^"]*)" data-stat-value="([^"]*)"', self.markup())}

    def notices(self, *kinds):
        """Text of the designed notices of these kinds, and of empty states for kind "empty"."""
        found = []
        for kind in kinds:
            pattern = (r'<div class="aiips-empty".*?</div></div>' if kind == "empty" else
                       rf'<div class="aiips-notice[^>]*data-notice="{kind}">.*?</div></div>')
            found += re.findall(pattern, self.markup(), flags=re.S)
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", " ".join(found))))

    def stages(self):
        return dict(re.findall(r'data-stage="(\w+)" data-state="(\w+)"', self.markup()))

    @property
    def batches(self):
        return self.app.session_state["processed_batches"]

    def texts(self, kind):
        return " ".join(element.value for element in getattr(self.app, kind))


class TestUploadAndValidation(TrafficPageTestCase):

    def test_page_without_an_upload(self):
        self.assertNoExceptions()
        self.assertEqual(self.app.title[0].value, "Traffic Analysis")
        self.assertIn("Upload a CSV file to begin", self.notices("empty"))
        self.assertEqual(len(self.app.button), 0)
        self.assertEqual(self.batches, [])
        self.assertIn("Academic simulation", self.notices("simulation"))
        self.assertIn("uncalibrated", self.notices("simulation"))
        self.assertEqual(self.stages(), {"Upload": "current", "Validate": "todo", "Process": "todo",
                                         "Inspect": "todo"})
        self.assertEqual(self.metrics(), {})                       # no figures before a batch exists

    def test_valid_upload_is_validated_but_not_processed(self):
        self.upload(csv_bytes(FEATURES))
        self.assertIn("Valid: 50 records with the 77 model features", self.notices("success"))
        self.assertEqual(self.stages(), {"Upload": "done", "Validate": "done", "Process": "current",
                                         "Inspect": "todo"})
        self.assertEqual([b.label for b in self.app.button], ["Process batch"])
        self.assertEqual(self.batches, [])                         # nothing before the click
        self.app.run()
        self.assertEqual(self.batches, [])

    def test_synthetic_mode_choice_is_offered_without_source_ip(self):
        self.upload(csv_bytes(FEATURES))
        radio = self.app.radio(key="traffic_ip_mode")
        self.assertEqual(radio.options, ["No synthetic IPs", "Single synthetic host (192.0.2.10)",
                                         "Unique synthetic sources"])
        self.assertIsNone(radio.value)
        self.assertIn("REVIEW", self.texts("caption"))

    def test_invalid_csv_is_reported_without_crashing(self):
        self.upload(csv_bytes(FEATURES.drop(columns=["Destination Port"])))
        self.assertIn("missing model feature", self.texts("error"))
        self.assertEqual(self.stages(), {"Upload": "done", "Validate": "failed", "Process": "todo",
                                         "Inspect": "todo"})
        self.assertEqual(len(self.app.button), 0)
        self.upload(b"")
        self.assertIn("empty", self.texts("error"))
        self.assertEqual(self.batches, [])

    def test_csv_source_ips_take_priority(self):
        self.upload(csv_bytes(FEATURES.assign(source_ip=["203.0.113.40"] * 50)))
        self.assertEqual(len(self.app.radio), 0)                    # no override offered
        self.assertIn("take priority", self.notices("info"))
        self.click_process()
        batch = self.batches[0]
        self.assertEqual(batch.prepared.ip_mode, sv.IP_MODE_CSV)
        self.assertEqual({o.source_ip for o in batch.outcomes}, {"203.0.113.40"})

    def test_raw_cic_duplicate_column_is_accepted(self):
        frame = FEATURES.copy()
        frame.insert(len(frame.columns), "Fwd Header Length", FEATURES["Fwd Header Length"],
                     allow_duplicates=True)
        self.upload(csv_bytes(frame))
        self.assertIn("reduced to one copy", self.notices("info"))

    def test_uploaded_column_names_cannot_inject_markup(self):
        self.upload(csv_bytes(FEATURES.assign(**{"<img src=x onerror=alert(1)>": 1})))
        self.assertNotIn("<img", self.markup())


class TestProcessing(TrafficPageTestCase):

    def test_processing_happens_only_on_click_and_once(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.assertEqual(self.batches, [])
        self.click_process()
        self.assertEqual(len(self.batches), 1)
        self.assertIs(self.app.session_state["last_batch"], self.batches[0])
        self.assertIn("have **not** been logged", self.texts("success"))   # shown on the click's run
        self.app.run()                                              # reruns must not re-process
        self.app.run()
        self.assertEqual(len(self.batches), 1)

    def test_single_host_mode_and_summary_counts(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.click_process()
        batch = self.batches[0]
        self.assertEqual({o.source_ip for o in batch.outcomes}, {"192.0.2.10"})
        values = self.metrics()
        expected = sv.batch_summary(batch)
        self.assertEqual(values["Records processed"], "50")
        for action in sv.ACTION_NAMES:
            self.assertEqual(values[f"Policy {action}"], str(expected["policy_actions"][action]))
            self.assertEqual(values[f"Final {action}"], str(expected["final_actions"][action]))
        self.assertEqual(values["Newly blocked source IPs"], "1")
        self.assertEqual(values["Blocked by existing rules"], str(expected["blocked_by_existing_rule"]))
        self.assertEqual(values["Without a valid source IP"], "0")
        # policy and final actions really differ here (existing rule overrides ALLOW)
        self.assertNotEqual(values["Policy ALLOW"], values["Final ALLOW"])
        self.assertEqual(values["Final differs from policy"], str(expected["policy_differs_from_final"]))
        self.assertEqual(len(values), 11)                           # all 11 figures of the old page
        self.assertIn("SYNTHETIC", self.notices("caution"))
        self.assertEqual(self.stages(), {"Upload": "done", "Validate": "done", "Process": "done",
                                         "Inspect": "current"})

    def test_demo_file_gives_the_documented_result(self):
        self.upload((ROOT / "demo_assets" / "dashboard_demo.csv").read_bytes(), name="dashboard_demo.csv")
        self.choose_mode("unique")
        self.click_process()
        values = self.metrics()
        self.assertEqual([values[k] for k in ("Records processed", "Final ALLOW", "Final BLOCK", "Final REVIEW")],
                         ["50", "8", "35", "7"])

    def test_tracker_follows_the_uploaded_file_not_the_last_batch(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("unique")
        self.click_process()
        self.assertEqual(self.stages()["Inspect"], "current")
        self.upload(csv_bytes(FEATURES.head(10)), name="other.csv")
        self.assertEqual((self.stages()["Process"], self.stages()["Inspect"]), ("current", "todo"))
        self.assertEqual(self.metrics()["Records processed"], "50")     # the last batch stays visible

    def test_unique_mode(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("unique")
        self.click_process()
        ips = [o.source_ip for o in self.batches[0].outcomes]
        self.assertEqual(len(set(ips)), 50)
        self.assertTrue(all(sv.is_documentation_ip(ip) for ip in ips))
        self.assertEqual(self.metrics()["Blocked by existing rules"], "0")

    def test_no_synthetic_ips_gives_review(self):
        self.upload(csv_bytes(FEATURES))
        self.click_process()                                        # default: no synthetic IPs
        values = self.metrics()
        self.assertEqual((values["Final REVIEW"], values["Without a valid source IP"]), ("50", "50"))
        self.assertEqual(len(self.app.session_state["ips"].blocklist), 0)

    def test_results_table_shows_policy_and_final_columns(self):
        self.upload(csv_bytes(FEATURES.assign(record_id=[f"flow-{i}" for i in range(50)])))
        self.choose_mode("single")
        self.click_process()
        preview = self.app.dataframe[0].value
        self.assertEqual(len(preview), 20)
        for column in ("Record ID", "Source IP", "Source IP origin", "Predicted class", "Malicious score",
                       "Predicted-class score", "Imputed features", "Policy action", "Final action",
                       "Enforcement"):
            self.assertIn(column, preview.columns)
        self.assertEqual(preview["Record ID"].tolist(), [f"flow-{i}" for i in range(20)])
        full = self.app.dataframe[1].value
        self.assertEqual(len(full), 50)
        overridden = full[(full["policy_action"] == "ALLOW") & (full["final_action"] == "BLOCK")]
        self.assertTrue((overridden["enforcement"] == Enforcement.BLOCKED_BY_EXISTING_RULE).all())
        self.assertGreater(len(overridden), 0)
        self.assertIn("uncalibrated", self.texts("caption"))

    def test_failed_processing_stores_nothing(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        with mock.patch("dashboard.services.process_batch", side_effect=RuntimeError("simulated failure")):
            self.click_process()
        self.assertIn("Processing failed; no result was stored", self.texts("error"))
        self.assertEqual(self.batches, [])
        self.assertIsNone(self.app.session_state["last_batch"])
        self.assertEqual(len(self.app.session_state["ips"].blocklist), 0)

    def test_blocklist_is_reused_across_batches(self):
        ips = self.app.session_state["ips"]
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.click_process()
        self.assertIn("has been processed 1 time(s)", self.notices("info"))
        self.click_process()                                        # same file again: new run
        self.assertIs(self.app.session_state["ips"], ips)
        self.assertEqual(len(self.batches), 2)
        self.assertNotEqual(self.batches[0].run_id, self.batches[1].run_id)
        self.assertEqual(len(ips.blocklist), 1)
        second = [o.enforcement for o in self.batches[1].outcomes]
        self.assertEqual(set(second), {Enforcement.BLOCKED_BY_EXISTING_RULE})   # host already blocked

    def test_label_comparison_only_with_labels(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("unique")
        self.click_process()
        self.assertNotIn("Supplied label vs. predicted class", self.markup())
        self.upload(csv_bytes(FEATURES.assign(Label=LABELS)), name="labelled.csv")
        self.choose_mode("unique")
        self.click_process()
        self.assertIn("Supplied label vs. predicted class", self.markup())
        self.assertIn("comparable records match", self.markup())
        self.assertIn("Only meaningful if the supplied labels are trustworthy", self.texts("caption"))
        self.assertIn("Label (supplied)", self.app.dataframe[0].value.columns)

    def test_multiple_batch_history(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.click_process()
        self.choose_mode("unique")
        self.click_process()
        history = self.app.dataframe[-1].value
        self.assertEqual(len(history), 2)
        self.assertEqual(history["run_id"].tolist(), [b.run_id for b in self.batches])
        self.assertEqual(history["source_ips"].tolist(), ["SYNTHETIC - single documentation host",
                                                          "SYNTHETIC - unique documentation address"])

    def test_charts_are_shown(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("unique")
        self.click_process()
        run_id = self.batches[0].run_id
        charts = [e.key for e in self.app.main if getattr(e, "type", None) == "echarts_chart"]
        self.assertEqual(charts, [f"traffic_flow_{run_id}_still", f"traffic_actions_{run_id}_still"])

    def test_action_chart_shows_the_summary_counts(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.click_process()
        summary = sv.batch_summary(self.batches[0])
        spec = ta.action_spec(sv.action_comparison_frame(self.batches[0]))
        self.assertEqual(spec["xAxis"]["data"], list(sv.ACTION_NAMES))
        for series, name, key in zip(spec["series"], ("Policy", "Final"), ("policy_actions", "final_actions")):
            self.assertEqual(series["name"], name)
            self.assertEqual([d["value"] for d in series["data"]], [summary[key][a] for a in sv.ACTION_NAMES])
        self.assertEqual({d["itemStyle"]["color"] for d in spec["series"][0]["data"]}, {ui.COBALT})
        self.assertEqual([d["itemStyle"]["color"] for d in spec["series"][1]["data"]],
                         [ui.DECISIONS[a]["color"] for a in sv.ACTION_NAMES])
        self.assertFalse(spec["animation"])                         # reduced motion is the default
        self.assertTrue(ta.action_spec(sv.action_comparison_frame(self.batches[0]), reduced=False)["animation"])

    def test_no_logging_and_no_model_fitting(self):
        before = sha256_of_file(DEFAULT_MODEL_PATH)
        refuse = mock.Mock(side_effect=AssertionError("must not be called"))
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        with mock.patch.object(Pipeline, "fit", refuse), mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse), \
             mock.patch("src.database.event_store.SQLiteEventStore.log_outcomes", refuse), \
             mock.patch("src.database.event_store.SQLiteEventStore.insert_events", refuse):
            self.click_process()
        refuse.assert_not_called()
        self.assertEqual(len(self.batches), 1)
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), before)
        self.assertEqual(self.app.session_state["log_tracker"].logged, {})


def events_page():
    from dashboard.app import get_engine, init_session_state
    from dashboard.pages import event_logs
    init_session_state(get_engine())
    event_logs.render()


class TestEventLoggingControl(TrafficPageTestCase):
    """The explicit 'Log this batch to the event database' button (stage 6).

    Uses its own temporary database, which IS created by a successful log."""

    def setUp(self):
        super().setUp()
        self.spy = mock.patch("dashboard.services.log_processed_batch", wraps=sv.log_processed_batch)
        self.log_calls = self.spy.start()

    def tearDown(self):
        self.spy.stop()
        self.tmp.cleanup()                       # (no "database must not exist" check here)

    def process_single(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.click_process()
        return self.batches[-1]

    def log_button(self):
        return self.app.button(key="traffic_log_batch")

    def click_log(self):
        self.log_button().click().run()
        self.assertNoExceptions()

    def stored_count(self):
        return sv.count_events(self.db) if self.db.exists() else 0

    def test_button_appears_only_after_processing_and_nothing_is_logged_on_load(self):
        self.assertEqual(len(self.app.button), 0)                       # nothing processed yet
        self.upload(csv_bytes(FEATURES))
        self.assertEqual([b.key for b in self.app.button], ["traffic_process"])
        self.choose_mode("single")
        self.click_process()
        self.assertEqual(self.log_button().label, "Log this batch to the event database")
        self.assertFalse(self.log_button().disabled)
        for _ in range(3):                                              # ordinary reruns
            self.app.run()
        self.log_calls.assert_not_called()
        self.assertFalse(self.db.exists())
        self.assertEqual(self.app.session_state["log_tracker"].logged, {})

    def test_click_logs_once_and_shows_count_and_batch_id(self):
        batch = self.process_single()
        before = [o.to_dict() for o in batch.outcomes]
        self.click_log()
        self.assertEqual(self.log_calls.call_count, 1)
        args = self.log_calls.call_args.args
        self.assertIs(args[0], batch)                                   # exactly the displayed batch
        self.assertIs(args[1], self.app.session_state["log_tracker"])
        self.assertEqual(args[2], str(self.db))
        batch_id = self.app.session_state["log_tracker"].batch_id_for(batch.run_id)
        self.assertIsNotNone(batch_id)
        success = self.texts("success")
        self.assertIn(f"50 events were logged to the event database (batch ID `{batch_id}`)", success)
        self.assertIn("Security Event Logs", success)
        self.assertEqual(sv.count_events(self.db, batch_id=batch_id), 50)
        self.assertEqual([o.to_dict() for o in batch.outcomes], before)   # results unchanged

    def test_logged_batch_cannot_be_logged_again(self):
        from streamlit.testing.v1.errors import AppTestError
        batch = self.process_single()
        self.click_log()
        batch_id = self.app.session_state["log_tracker"].batch_id_for(batch.run_id)
        for _ in range(3):                                              # reruns after logging
            self.app.run()
        self.assertTrue(self.log_button().disabled)
        self.assertIn(f"This batch is logged (batch ID {batch_id})", self.notices("success"))
        with self.assertRaisesRegex(AppTestError, "disabled"):
            self.log_button().click()
        self.assertEqual(self.log_calls.call_count, 1)
        self.assertEqual(self.stored_count(), 50)                       # no duplicate rows

    def test_database_failure_shows_error_and_allows_retry(self):
        from src.database.event_store import EventStoreError
        batch = self.process_single()
        with mock.patch("src.database.event_store.SQLiteEventStore.log_outcomes",
                        side_effect=EventStoreError(r"database is locked: C:\secret\logs\ips_events.db")), \
                self.assertLogs("aiips.dashboard", "ERROR") as logged:
            self.click_log()
        self.assertIn("Logging failed; the batch was NOT logged", self.texts("error"))
        self.assertIn("locked by another program", self.texts("error"))      # safe explanation
        self.assertNotIn("secret", self.texts("error"))                      # raw message not shown
        self.assertIn(r"C:\secret\logs", "\n".join(logged.output))           # but kept for developers
        self.assertEqual(self.texts("success").count("events were logged"), 0)
        self.assertIsNone(self.app.session_state["log_tracker"].batch_id_for(batch.run_id))
        self.assertEqual(self.stored_count(), 0)
        self.assertFalse(self.log_button().disabled)                    # retry possible
        self.click_log()
        self.assertIn("50 events were logged", self.texts("success"))
        self.assertEqual(self.stored_count(), 50)

    def test_event_validation_failure_is_safe_and_retryable(self):
        from src.event_logging.events import EventValidationError
        batch = self.process_single()
        with mock.patch("src.database.event_store.SQLiteEventStore.log_outcomes",
                        side_effect=EventValidationError("unsupported record ID value 'SECRET-ID'")), \
                self.assertLogs("aiips.dashboard", "ERROR") as logged:
            self.click_log()
        errors = self.texts("error")
        self.assertIn("Logging failed; the batch was NOT logged and can be retried", errors)
        self.assertIn("consistency checks", errors)
        self.assertNotIn("SECRET", errors)
        self.assertIn("SECRET-ID", "\n".join(logged.output))
        self.assertIsNone(self.app.session_state["log_tracker"].batch_id_for(batch.run_id))
        self.assertEqual(self.stored_count(), 0)
        self.assertFalse(self.log_button().disabled)                    # retry possible

    def test_missing_database_folder_is_reported(self):
        self.app.session_state["db_path"] = str(Path(self.tmp.name) / "missing" / "events.db")
        batch = self.process_single()
        self.click_log()
        self.assertIn("Logging failed", self.texts("error"))
        self.assertIsNone(self.app.session_state["log_tracker"].batch_id_for(batch.run_id))

    def test_only_the_displayed_batch_is_logged(self):
        first = self.process_single()
        self.choose_mode("unique")
        self.click_process()
        second = self.batches[-1]
        self.assertIs(self.app.session_state["last_batch"], second)
        self.click_log()
        tracker = self.app.session_state["log_tracker"]
        self.assertIsNone(tracker.batch_id_for(first.run_id))
        self.assertIsNotNone(tracker.batch_id_for(second.run_id))
        self.assertEqual(self.stored_count(), 50)

    def test_event_logs_page_shows_the_new_events(self):
        self.process_single()
        self.click_log()
        events = AppTest.from_function(events_page, default_timeout=60)
        events.session_state["db_path"] = str(self.db)
        for key in ("ips", "log_tracker", "processed_batches"):
            events.session_state[key] = self.app.session_state[key]
        events.run()
        self.assertEqual(len(events.exception), 0)
        self.assertIn('data-stat-label="Logged events (all time)" data-stat-value="50"',
                      " ".join(element.value for element in events.html))
        status = next(d.value for d in events.dataframe if "logged" in d.value.columns)
        self.assertEqual(status["logged"].tolist(), [True])
        self.assertEqual(self.log_calls.call_count, 1)                  # the Event Logs page logged nothing
        self.assertEqual(self.stored_count(), 50)


class TestOverviewStillWorks(TrafficPageTestCase):

    def test_overview_reflects_batches_from_traffic_analysis(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.click_process()
        state = self.app.session_state
        overview = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60)
        overview.session_state["db_path"] = str(self.db)
        for key in ("ips", "log_tracker", "processed_batches"):
            overview.session_state[key] = state[key]
        overview.run()
        self.assertEqual(len(overview.exception), 0)
        values = {}                                   # the Overview's count-up numerals (dashboard/ui.py)
        for element in overview.html:
            for label, value in re.findall(r'data-stat-label="([^"]*)" data-stat-value="([^"]*)"', element.value):
                values[html.unescape(label)] = html.unescape(value)
        summary = sv.batch_summary(self.batches[0])
        self.assertEqual(values["Records processed"], "50")
        for action in sv.ACTION_NAMES:
            self.assertEqual(values[action], str(summary["final_actions"][action]))
        self.assertEqual(values["Blocked IPs"], "1")
        self.assertEqual(values["Events logged"], "0")


class TestRejectedUploads(TrafficPageTestCase):
    """Stage 13.2: malformed or invalid files are rejected before processing."""

    def assertRejectedBeforeProcessing(self, data, expected_text):
        self.upload(data)
        self.assertIn(expected_text, self.texts("error"))
        self.assertIn("Nothing was processed", self.texts("error"))
        self.assertNotIn("Process batch", [b.label for b in self.app.button])   # no way to process
        self.assertEqual(self.batches, [])
        self.assertIsNone(self.app.session_state["last_batch"])
        self.assertEqual(len(self.app.session_state["ips"].blocklist), 0)

    def test_truncated_row_is_rejected(self):
        lines = csv_bytes(FEATURES).decode().splitlines()
        lines[1] = ",".join(lines[1].split(",")[:-2])
        self.assertRejectedBeforeProcessing(("\n".join(lines) + "\n").encode(), "line 2 has 75 field(s)")

    def test_repeated_header_row_is_rejected(self):
        lines = csv_bytes(FEATURES).decode().splitlines()
        lines.insert(20, lines[0])
        self.assertRejectedBeforeProcessing(("\n".join(lines) + "\n").encode(), "repeat the header row")

    def test_text_values_are_rejected(self):
        frame = FEATURES.astype(object)
        frame.loc[0, "Flow Duration"] = "NA"
        self.assertRejectedBeforeProcessing(csv_bytes(frame), "line 2: 'Flow Duration'")

    def test_record_without_values_is_rejected(self):
        frame = FEATURES.astype(object)
        frame.loc[3, :] = ""
        self.assertRejectedBeforeProcessing(csv_bytes(frame), "no usable feature value")

    def test_rejection_at_processing_stores_nothing(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        with mock.patch("dashboard.services.process_batch",
                        side_effect=sv.CSVValidationError("line 9 rejected. Nothing was processed.")):
            self.click_process()
        self.assertIn("The batch was not processed: line 9 rejected", self.texts("error"))
        self.assertEqual(self.batches, [])
        self.assertEqual(len(self.app.session_state["ips"].blocklist), 0)

    def test_valid_file_with_empty_cells_is_still_processed(self):
        self.upload(csv_bytes(FEATURES))                             # the fixture has empty cells
        self.choose_mode("unique")
        self.click_process()
        self.assertEqual(len(self.batches), 1)
        self.assertEqual(len(self.batches[0].outcomes), 50)

    def test_unexpected_processing_error_is_logged_but_not_shown(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        with mock.patch("dashboard.services.process_batch",
                        side_effect=RuntimeError(r"SECRET-DETAIL at C:\secret\path.py")), \
                self.assertLogs("aiips.dashboard", "ERROR") as logged:
            self.click_process()
        errors = self.texts("error")
        self.assertIn("Processing failed; no result was stored", errors)
        self.assertIn("terminal running Streamlit", errors)
        for leaked in ("SECRET", "secret", "RuntimeError", "Traceback"):
            self.assertNotIn(leaked, errors)
        self.assertIn("SECRET-DETAIL", "\n".join(logged.output))           # diagnosable by the developer
        self.assertEqual(self.batches, [])

    def test_download_uses_the_formula_safe_export(self):
        self.upload(csv_bytes(FEATURES.assign(record_id=["=1+1"] + [f"f{i}" for i in range(1, 50)])))
        self.choose_mode("unique")
        with mock.patch("dashboard.services.export_csv", wraps=sv.export_csv) as export:
            self.click_process()
        self.assertGreaterEqual(export.call_count, 1)
        self.assertIn("'=1+1", sv.export_csv(export.call_args.args[0]).decode("utf-8"))
        self.assertEqual(self.batches[0].outcomes[0].record_id, "=1+1")      # session data unchanged

    def test_tables_given_to_streamlit_are_formula_safe_copies(self):
        # CSV record IDs are stripped by validate_csv(), so all four prefixes are tested directly here;
        # leading whitespace / control characters are covered in test_dashboard_services.TestSafeTable.
        frame = FEATURES.assign(record_id=["=1+1", "+2", "-3", "@x"] + [f"f{i}" for i in range(4, 50)],
                                source_ip=["SECRET-IP"] + ["192.0.2.20"] * 49,
                                Label=["=SUM(1)"] + list(LABELS[1:]))
        self.upload(csv_bytes(frame))
        self.click_process()
        preview, full = self.app.dataframe[0].value, self.app.dataframe[1].value
        self.assertEqual(preview["Record ID"].tolist()[:5], ["'=1+1", "'+2", "'-3", "'@x", "f4"])
        self.assertEqual(full["record_id"].tolist()[:4], ["'=1+1", "'+2", "'-3", "'@x"])
        self.assertEqual(full["source_ip_error"].iloc[0],
                         "not a valid IPv4 or IPv6 address (the submitted value is not shown)")
        self.assertEqual(full["malicious_score"].dtype.kind, "f")                    # numbers stay numbers
        crosstab = next(d.value for d in self.app.dataframe if "'=SUM(1)" in list(d.value.index))
        self.assertGreater(crosstab.to_numpy().sum(), 0)
        shown = " ".join(d.value.to_csv() for d in self.app.dataframe)
        self.assertNotIn("SECRET", shown)
        batch = self.batches[0]                                                       # session data unchanged
        self.assertEqual([o.record_id for o in batch.outcomes[:4]], ["=1+1", "+2", "-3", "@x"])
        self.assertEqual(batch.prepared.labels[0], "=SUM(1)")
        self.assertIn("SECRET-IP", batch.outcomes[0].source_ip_error)

    def test_logging_caption_shows_no_database_path(self):
        self.upload(csv_bytes(FEATURES))
        self.choose_mode("single")
        self.click_process()
        captions = self.texts("caption")
        self.assertIn("a custom event database location", captions)
        self.assertNotIn(str(self.db), captions)
        self.assertNotIn(self.tmp.name, captions)

    def test_expected_input_explains_the_rule(self):
        text = " ".join(m.value for m in self.app.markdown)
        self.assertIn("truncated rows and repeated header rows are rejected", text)
        self.assertIn("`NA`, `null` or `None` is rejected", text)


if __name__ == "__main__":
    unittest.main()
