"""Streamlit AppTest tests for the Security Event Logs page (Day 11, stage 5).

The test database is written with the Day 10 store and a fixed clock (two
logging days). While the page runs, every store write method, prediction,
IPS processing and model fitting is patched to fail, and the database file's
SHA-256 is compared before and after - the page must be strictly read-only.
"""

import hashlib
import html
import re
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from dashboard import services as sv
from dashboard.pages import event_logs as ev
from src.database.event_store import SQLiteEventStore
from src.ml.prediction_engine import DEFAULT_MODEL_PATH, PredictionEngine, sha256_of_file
from src.security.ips_simulator import Enforcement, SimulatedIPS
from tests.test_ip_blocklist import FakeClock

ROOT = Path(__file__).resolve().parents[1]
_FRAME = pd.read_csv(ROOT / "tests" / "fixtures" / "sample_flows.csv")
CSV = _FRAME.drop(columns=[c for c in _FRAME.columns if c.startswith("_")]).to_csv(
    index=False, lineterminator="\n").encode("utf-8")


def events_page():
    from dashboard.app import get_engine, init_session_state
    from dashboard.pages import event_logs
    init_session_state(get_engine())
    event_logs.render()


class EventsPageTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "events.db"
        cls.ips = sv.create_session_ips(cls.engine)
        columns = cls.engine.feature_columns
        cls.single = sv.process_batch(cls.ips, sv.validate_csv(CSV, columns, synthetic_ip_mode="single"))
        cls.unique = sv.process_batch(cls.ips, sv.validate_csv(CSV, columns, synthetic_ip_mode="unique"))
        cls.no_ip = sv.process_batch(cls.ips, sv.validate_csv(CSV, columns))
        clock = FakeClock()                                        # 2026-01-01 12:00 UTC
        with SQLiteEventStore(cls.db, clock=clock) as store:
            store.log_outcomes(list(cls.single.outcomes))
            store.log_outcomes(list(cls.unique.outcomes))
            clock.advance(24 * 3600)                               # next day
            store.log_outcomes(list(cls.no_ip.outcomes))
        cls.blocklist_before = cls.ips.blocklist.entries()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.db_hash = hashlib.sha256(self.db.read_bytes()).hexdigest()
        self.refuse = mock.Mock(side_effect=AssertionError("must not be called by the Event Logs page"))

    def tearDown(self):
        self.assertEqual(hashlib.sha256(self.db.read_bytes()).hexdigest(), self.db_hash)   # history unchanged
        self.assertEqual(self.ips.blocklist.entries(), self.blocklist_before)            # blocklist unchanged

    def guarded(self):
        return [mock.patch.object(SimulatedIPS, "process", self.refuse),
                mock.patch.object(PredictionEngine, "predict", self.refuse),
                mock.patch.object(Pipeline, "fit", self.refuse),
                mock.patch.object(SimpleImputer, "fit", self.refuse),
                mock.patch.object(RandomForestClassifier, "fit", self.refuse),
                mock.patch.object(SQLiteEventStore, "log_outcomes", self.refuse),
                mock.patch.object(SQLiteEventStore, "insert_events", self.refuse),
                mock.patch("dashboard.services.log_processed_batch", self.refuse)]

    def start(self, db_path=None, **state):
        self.app = AppTest.from_function(events_page, default_timeout=60)
        self.app.session_state["db_path"] = str(db_path or self.db)
        self.app.session_state["ips"] = self.ips
        for key, value in state.items():
            self.app.session_state[key] = value
        self.rerun()
        return self.app

    def rerun(self, element=None):
        patches = self.guarded()
        for patch in patches:
            patch.start()
        try:
            (element or self.app).run()
        finally:
            for patch in patches:
                patch.stop()
        self.refuse.assert_not_called()
        self.assertEqual(len(self.app.exception), 0, [e.value for e in self.app.exception])

    def markup(self):
        return " ".join(element.value for element in self.app.html)

    def metrics(self):
        """Every figure of the page: {label: exact value} (dashboard/ui.py numerals)."""
        return {html.unescape(label): html.unescape(value) for label, value in
                re.findall(r'data-stat-label="([^"]*)" data-stat-value="([^"]*)"', self.markup())}

    @staticmethod
    def plain(markup):
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup))).strip()

    def page_text(self):
        """Visible text of the designed components."""
        return self.plain(re.sub(r"<style>.*?</style>", "", self.markup(), flags=re.S))

    def empty_states(self):
        return " ".join(html.unescape(m) for m in re.findall(r'data-message="([^"]*)"', self.markup()))

    def fields(self):
        """{field name: text} of the inspected event."""
        return {html.unescape(name): self.plain(value) for name, value in
                re.findall(r'data-field="([^"]*)"><dt>.*?</dt><dd>(.*?)</dd>', self.markup(), flags=re.S)}

    def bars(self, label):
        """{name: count} of one labelled bar list."""
        block = self.markup().split(f'aria-label="{label}">', 1)[1].split('role="list"')[0]
        return {html.unescape(n): int(c) for n, c in re.findall(r'data-bar="([^"]*)" data-count="(\d+)"', block)}

    def text(self, kind):
        return " ".join(element.value for element in getattr(self.app, kind))

    def matching(self):
        return next(m.value for m in self.app.markdown if "matching event" in m.value)

    def events_table(self):
        return next(d.value for d in self.app.dataframe if "Event ID" in d.value.columns)

    def store_count(self, **filters):
        with SQLiteEventStore(self.db) as store:
            return store.count_events(**filters)


class TestDatabaseStates(EventsPageTestCase):

    def test_missing_database(self):
        missing = Path(self.tmp.name) / "missing.db"
        self.start(missing)
        self.assertIn("No event database exists yet", self.empty_states())
        self.assertIn("does not create it", self.page_text())
        self.assertFalse(missing.exists())
        self.assertEqual(len(self.app.selectbox), 0)               # no search on a missing database

    def test_empty_database(self):
        empty = Path(self.tmp.name) / "empty.db"
        SQLiteEventStore(empty).close()
        self.start(empty)
        self.assertEqual(self.metrics()["Logged events (all time)"], "0")
        self.assertIn("contains no events yet", self.empty_states())
        self.assertEqual(set(self.metrics().values()), {"0"})
        self.assertEqual(len(self.app.selectbox), 0)
        self.assertEqual(len(self.app.dataframe), 0)

    def test_corrupt_and_incompatible_databases(self):
        corrupt = Path(self.tmp.name) / "corrupt.db"
        corrupt.write_bytes(b"not a database" * 100)
        self.start(corrupt)
        self.assertIn("could not be read", self.text("error"))
        incompatible = Path(self.tmp.name) / "v2.db"
        conn = sqlite3.connect(incompatible)
        conn.execute("PRAGMA user_version = 2")
        conn.execute("CREATE TABLE security_events (x)")
        conn.commit()
        conn.close()
        self.start(incompatible)
        self.assertIn("corrupt or incompatible", self.text("error"))

    def test_query_failure_is_reported(self):
        from src.database.event_store import EventStoreError
        with mock.patch("dashboard.services.count_events",
                        side_effect=EventStoreError(r"disk I/O error in C:\secret\events.db")):
            self.start()
        self.assertIn("The search failed: the event database could not be used", self.text("error"))
        self.assertNotIn("disk I/O", self.text("error"))                     # raw message not shown
        self.assertNotIn("secret", self.text("error"))

    def test_failures_after_the_count_are_reported_and_the_rest_still_shows(self):
        from src.database.event_store import EventStoreError
        for service, message in (("event_page", "The search failed"),
                                 ("filtered_breakdown", "Statistics could not be calculated"),
                                 ("activity_over_time", "Activity could not be read")):
            with self.subTest(service=service), \
                    mock.patch(f"dashboard.services.{service}", side_effect=EventStoreError(r"C:\secret\events.db")):
                self.start()
                self.assertIn(f"{message}: the event database could not be used", self.text("error"))
                self.assertNotIn("secret", self.text("error") + self.markup())
                self.assertEqual(self.metrics()["Logged events (all time)"], "150")
                self.assertIn("Events are not logged automatically", self.page_text())


class TestOverviewAndCharts(EventsPageTestCase):

    def test_global_statistics(self):
        self.start()
        with SQLiteEventStore(self.db) as store:
            stats = store.statistics()
        values = self.metrics()
        self.assertEqual(len(values), 9)
        self.assertEqual(values["Logged events (all time)"], str(stats["total_events"]))
        self.assertEqual(values["Distinct source IPs"], str(stats["distinct_source_ips"]))
        self.assertEqual(values["Events without a valid IP"], "50")
        for action in sv.ACTION_NAMES:
            self.assertEqual(values[f"Final {action}"], str(stats["by_final_action"][action]))
            self.assertEqual(values[f"Policy {action}"], str(stats["by_policy_action"][action]))
        captions = self.text("caption")
        self.assertIn("2026-01-01T12:00:00.000000Z", captions)
        self.assertIn("not the original traffic capture times", captions)

    def test_charts_global_and_filtered(self):
        self.start()
        charts = [e.key for e in self.app.main if getattr(e, "type", None) == "echarts_chart"]
        self.assertEqual(charts, ["event_logs_activity_still", "event_logs_actions_still"])
        self.assertEqual(self.page_text().count("Current search only"), 2)
        with SQLiteEventStore(self.db) as store:
            stats = store.statistics()
        top = sorted(((k, v) for k, v in stats["by_predicted_class"].items() if v), key=lambda i: (-i[1], i[0]))[:8]
        classes = self.bars("Events per predicted class, all events")
        self.assertEqual(list(classes.items()), top)
        self.assertEqual(self.bars("Events per enforcement result, current search"),
                         {k: v for k, v in stats["by_enforcement"].items() if v})
        self.rerun(self.app.selectbox(key="ev_final_action").set_value("REVIEW"))
        self.assertEqual(self.bars("Events per predicted class, all events"), classes)            # unfiltered
        self.assertEqual(sum(self.bars("Events per enforcement result, current search").values()),
                         self.store_count(final_action="REVIEW"))

    def test_charts_follow_the_motion_preference(self):
        for preference, suffix in ((False, "motion"), (True, "still")):
            self.start(aiips_reduced_motion=preference)
            keys = [e.key for e in self.app.main if getattr(e, "type", None) == "echarts_chart"]
            self.assertEqual(keys, [f"event_logs_activity_{suffix}", f"event_logs_actions_{suffix}"])

    def test_filtered_breakdown_uses_only_counts(self):
        with mock.patch.object(SQLiteEventStore, "query_events") as rows:
            result = sv.filtered_breakdown(self.db, {"final_action": "BLOCK"}, self.engine.classes)
        rows.assert_not_called()
        self.assertEqual(result["total"], self.store_count(final_action="BLOCK"))
        self.assertEqual(result["final_actions"], {"BLOCK": result["total"]})
        self.assertEqual(sum(result["policy_actions"].values()), result["total"])
        self.assertEqual(sum(result["enforcement"].values()), result["total"])


class TestSearch(EventsPageTestCase):

    def test_default_view_count_and_first_page(self):
        self.start()
        self.assertEqual(self.matching(), "**150 matching event(s)** - page 1 of 6")
        table = self.events_table()
        self.assertEqual(len(table), 25)
        self.assertEqual(list(table.columns), ["Event ID", "Logged at (UTC)", "Record ID", "Source IP",
                                               "Predicted class", "Malicious score", "Policy action",
                                               "Final action", "Enforcement"])
        self.assertEqual(table["Event ID"].tolist(), list(range(150, 125, -1)))      # newest first

    def test_action_filters(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_final_action").set_value("BLOCK"))
        self.assertIn(f"**{self.store_count(final_action='BLOCK')} matching", self.matching())
        self.assertEqual(set(self.events_table()["Final action"]), {"BLOCK"})
        self.rerun(self.app.selectbox(key="ev_policy_action").set_value("ALLOW"))
        expected = self.store_count(final_action="BLOCK", policy_action="ALLOW")
        self.assertIn(f"**{expected} matching", self.matching())
        self.assertGreater(expected, 0)                             # ALLOW turned into BLOCK by a rule
        self.assertEqual(set(self.events_table()["Enforcement"]), {Enforcement.BLOCKED_BY_EXISTING_RULE})

    def test_predicted_class_and_enforcement_filters(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_class").set_value("DoS Hulk"))
        self.assertIn(f"**{self.store_count(predicted_class='DoS Hulk')} matching", self.matching())
        self.assertEqual(set(self.events_table()["Predicted class"]), {"DoS Hulk"})
        self.rerun(self.app.selectbox(key="ev_enforcement").set_value(Enforcement.NEW_BLOCK))
        self.assertIn(f"**{self.store_count(predicted_class='DoS Hulk', enforcement='NEW_BLOCK')} matching",
                      self.matching())

    def test_source_ip_search(self):
        self.start()
        self.rerun(self.app.text_input(key="ev_ip").input("192.0.2.10"))
        self.assertIn(f"**{self.store_count(source_ip='192.0.2.10')} matching", self.matching())
        self.rerun(self.app.text_input(key="ev_ip").input(" 192.0.2.1 "))            # spaces trimmed
        self.assertIn("**1 matching", self.matching())
        self.rerun(self.app.text_input(key="ev_ip").input("not-an-ip"))
        self.assertIn("Invalid filter", self.text("error"))
        self.rerun(self.app.text_input(key="ev_ip").input("203.0.113.250"))
        self.assertIn("No logged events match", self.empty_states())
        self.assertEqual(self.fields(), {})

    def test_date_range_filters(self):
        self.start()
        self.rerun(self.app.checkbox(key="ev_use_dates").check())
        self.rerun(self.app.date_input(key="ev_from").set_value(date(2026, 1, 1)))
        self.rerun(self.app.date_input(key="ev_to").set_value(date(2026, 1, 1)))
        self.assertIn("**100 matching", self.matching())                            # first day only
        self.rerun(self.app.date_input(key="ev_to").set_value(date(2026, 1, 2)))
        self.assertIn("**150 matching", self.matching())                            # inclusive end day
        self.rerun(self.app.date_input(key="ev_from").set_value(date(2026, 1, 3)))
        self.assertIn("Invalid date range", self.text("error"))

    def test_date_range_helper(self):
        start, end = sv.date_range_to_utc(date(2026, 1, 1), date(2026, 1, 1))
        self.assertEqual((end - start), timedelta(days=1))
        self.assertEqual(start.utcoffset(), timedelta(0))
        with self.assertRaises(ValueError):
            sv.date_range_to_utc(date(2026, 1, 2), date(2026, 1, 1))

    def test_pagination_and_boundaries(self):
        self.start()
        self.rerun(self.app.number_input(key="ev_page").set_value(6))
        self.assertEqual(self.matching(), "**150 matching event(s)** - page 6 of 6")
        self.assertEqual(self.events_table()["Event ID"].tolist(), list(range(25, 0, -1)))  # last page
        self.rerun(self.app.selectbox(key="ev_page_size").set_value(100))                    # 2 pages now
        self.assertEqual(self.matching(), "**150 matching event(s)** - page 2 of 2")         # clamped
        self.assertEqual(len(self.events_table()), 50)
        self.rerun(self.app.selectbox(key="ev_order").set_value("Oldest first"))
        self.assertEqual(self.events_table()["Event ID"].tolist()[0], 101)

    def test_page_clamps_when_filters_narrow_results(self):
        self.start()
        self.rerun(self.app.number_input(key="ev_page").set_value(6))
        self.rerun(self.app.text_input(key="ev_ip").input("192.0.2.10"))
        matches = self.store_count(source_ip="192.0.2.10")          # 51 -> 3 pages of 25
        self.assertEqual(self.matching(), f"**{matches} matching event(s)** - page 3 of 3")   # clamped to last
        self.assertEqual(len(self.events_table()), matches - 50)

    def test_clear_filters(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_final_action").set_value("REVIEW"))
        self.rerun(self.app.text_input(key="ev_ip").input("192.0.2.10"))
        self.rerun(self.app.button(key="ev_clear").click())
        self.assertEqual(self.matching(), "**150 matching event(s)** - page 1 of 6")
        self.assertEqual(self.app.session_state["ev_final_action"], "All")
        self.assertIn("no record ID filter", self.text("caption"))

    def test_clear_filters_also_clears_the_date_range_but_keeps_the_view(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_page_size").set_value(50))
        self.rerun(self.app.selectbox(key="ev_order").set_value("Oldest first"))
        self.rerun(self.app.checkbox(key="ev_use_dates").check())
        self.rerun(self.app.date_input(key="ev_from").set_value(date(2026, 1, 2)))
        self.rerun(self.app.date_input(key="ev_to").set_value(date(2026, 1, 2)))
        self.assertIn("**50 matching", self.matching())
        self.rerun(self.app.button(key="ev_clear").click())
        self.assertEqual(self.matching(), "**150 matching event(s)** - page 1 of 3")
        self.assertEqual(len(self.app.date_input), 0)
        self.assertEqual(self.events_table()["Event ID"].tolist()[0], 1)


class TestEventDetails(EventsPageTestCase):

    def event(self, **filters):
        with SQLiteEventStore(self.db) as store:
            return store.query_events(**filters, limit=1, order="desc")[0]

    def test_event_details_show_stored_fields(self):
        self.start()
        stored = self.event()
        self.rerun(self.app.selectbox(key="ev_detail").set_value(stored["event_id"]))
        shown = self.fields()
        for name, value in {"Event ID": str(stored["event_id"]), "Batch ID": stored["batch_id"],
                            "Logged at": f"{stored['logged_at']} (UTC)",
                            "Policy reason": stored["policy_primary_reason"],
                            "Final action": stored["final_action"], "Enforcement": stored["enforcement"]}.items():
            self.assertEqual(shown[name], value, name)
        self.assertTrue(shown["Policy action"].startswith(stored["policy_action"]))
        self.assertIn(self.plain(html.escape(stored["policy_explanation"])), self.page_text())

    def test_every_stored_field_of_a_blocked_event_is_shown(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_enforcement").set_value(Enforcement.NEW_BLOCK))
        stored = self.event(enforcement=Enforcement.NEW_BLOCK)
        self.rerun(self.app.selectbox(key="ev_detail").set_value(stored["event_id"]))
        self.assertEqual(self.fields(), {
            "Event ID": str(stored["event_id"]), "Batch ID": stored["batch_id"],
            "Position in batch": str(stored["position"]), "Logged at": f"{stored['logged_at']} (UTC)",
            "Record ID": "-" if stored["record_id"] is None else str(stored["record_id"]), "Simulated": "yes",
            "Predicted class": stored["predicted_class"], "Binary label": stored["binary_label"],
            "Malicious score": f"{stored['malicious_score']:.3f}",
            "Predicted-class score": f"{stored['predicted_class_score']:.3f}",
            "Imputed features": str(stored["imputed_feature_count"]),
            "Policy action": "BLOCK" + (f" (priority {stored['policy_priority']})" if stored["policy_priority"] else ""),
            "Policy reason": stored["policy_primary_reason"],
            "Warning flags": " ".join(stored["policy_warning_flags"]) or "none",
            "Policy version": stored["policy_version"], "Final action": "BLOCK", "Enforcement": "NEW_BLOCK",
            "Source IP": sv.label_ip(stored["source_ip"]), "IP version": f"IPv{stored['source_ip_version']}",
            "Policy wanted a block": "yes", "Block triggers (at logging)": str(stored["block_trigger_count"]),
            "Records dropped (at logging)": str(stored["block_dropped_count"]),
            "Blocked at": stored["block_blocked_at"], "Block expires": "never (until unblocked)"})

    def test_missing_ip_is_labelled_on_a_page_that_also_has_valid_ips(self):
        """pandas turns None into NaN in a mixed column; the table must never show "nan"."""
        self.start()
        self.rerun(self.app.selectbox(key="ev_page_size").set_value(100))            # 50 without + 50 with an IP
        shown = self.events_table()["Source IP"]
        self.assertEqual((shown == "missing (no valid source IP)").sum(), 50)
        self.assertEqual(shown.str.contains("documentation / synthetic").sum(), 50)

    def test_review_priority_is_shown(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_policy_action").set_value("REVIEW"))
        stored = self.event(policy_action="REVIEW")
        self.assertIsNotNone(stored["policy_priority"])
        self.rerun(self.app.selectbox(key="ev_detail").set_value(stored["event_id"]))
        self.assertIn(f"priority {stored['policy_priority']}", self.fields()["Policy action"])

    def test_policy_vs_final_and_documentation_ip(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_final_action").set_value("BLOCK"))
        self.rerun(self.app.selectbox(key="ev_policy_action").set_value("ALLOW"))
        stored = self.event(final_action="BLOCK", policy_action="ALLOW")
        self.rerun(self.app.selectbox(key="ev_detail").set_value(stored["event_id"]))
        shown = self.fields()
        self.assertEqual(shown["Policy action"], "ALLOW")
        self.assertEqual(shown["Final action"], "BLOCK")
        self.assertEqual(shown["Source IP"], "192.0.2.10 (documentation / synthetic)")
        self.assertEqual(shown["Block triggers (at logging)"], str(stored["block_trigger_count"]))
        captions = self.text("caption")
        self.assertIn("does not record whether an IP came from the CSV or a synthetic mode", captions)
        self.assertIn("**Policy action** = the policy's decision", captions)
        self.assertTrue(self.events_table()["Source IP"].str.contains("documentation / synthetic").all())

    def test_missing_source_ip(self):
        self.start()
        self.rerun(self.app.selectbox(key="ev_enforcement").set_value(Enforcement.NO_VALID_SOURCE_IP))
        stored = self.event(enforcement=Enforcement.NO_VALID_SOURCE_IP)
        self.assertEqual(set(self.events_table()["Source IP"]), {"missing (no valid source IP)"})
        self.rerun(self.app.selectbox(key="ev_detail").set_value(stored["event_id"]))
        self.assertEqual(self.fields()["Source IP"], "missing (no valid source IP)")
        self.assertEqual(self.fields()["IP error"], "no source IP was supplied")
        self.assertNotIn("IP version", self.fields())


class TestLoggingWorkflow(EventsPageTestCase):

    def test_no_automatic_logging_and_status_is_shown(self):
        tracker = sv.LoggingTracker()
        tracker.logged[self.single.run_id] = "batch-123"
        self.start(processed_batches=[self.single, self.no_ip], log_tracker=tracker)
        self.assertEqual(self.store_count(), 150)                   # nothing written on page load
        self.assertIn("Events are not logged automatically", self.page_text())
        status = next(d.value for d in self.app.dataframe if "logged" in d.value.columns)
        self.assertEqual(status["logged"].tolist(), [True, False])
        self.assertEqual(status["event_batch_id"].tolist()[0], "batch-123")

    def test_duplicate_run_protection_in_the_logging_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "dup.db"
            tracker = sv.LoggingTracker()
            batch_id = sv.log_processed_batch(self.single, tracker, db)
            with self.assertRaises(sv.DuplicateLoggingError):
                sv.log_processed_batch(self.single, tracker, db)
            self.assertEqual(sv.count_events(db, batch_id=batch_id), 50)
            self.assertEqual(sv.count_events(db), 50)


class TestSafety(EventsPageTestCase):

    def test_model_checksum_and_page_imports(self):
        before = sha256_of_file(DEFAULT_MODEL_PATH)
        self.start()
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), before)
        self.assertEqual(before, "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143")
        import ast
        tree = ast.parse((ROOT / "dashboard" / "pages" / "event_logs.py").read_text(encoding="utf-8"))
        imported = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        imported |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual(imported & {"sqlite3", "subprocess", "socket", "os", "requests", "urllib", "http"}, set())


class TestSafeMessages(EventsPageTestCase):
    """Stage 13.3: no raw exception text, database paths or stored submitted values."""

    def all_text(self):
        return " ".join([self.markup(), self.page_text(),
                         *(self.text(kind) for kind in ("error", "info", "markdown", "caption", "warning"))])

    def test_stored_record_ids_are_shown_as_plain_text(self):
        db = Path(self.tmp.name) / "markup-events.db"
        record_id = "r1` ![px](http://example.invalid/a.png) ` <img src=x onerror=alert(1)>"
        frame = sv.validate_csv(CSV, self.engine.feature_columns).features.iloc[:1]
        with SQLiteEventStore(db) as store:
            store.log_outcomes(SimulatedIPS(self.engine).process(frame, ["192.0.2.1"], [record_id]))
        self.start(db_path=db)
        self.assertEqual(self.fields()["Record ID"], record_id)
        self.assertIn(html.escape(record_id), self.markup())                # shown, escaped
        self.assertNotIn("<img", self.markup())
        for kind in ("markdown", "caption", "info", "error", "warning"):    # never interpreted as Markdown
            self.assertNotIn("example.invalid", self.text(kind))

    def test_simulation_and_read_only_wording(self):
        self.start()
        self.assertIn("not a production SIEM or firewall. No real traffic is blocked.", self.page_text())
        self.assertIn("Read-only SQLite history", self.page_text())
        shown = self.all_text()
        self.assertIsNone(re.search(r"\bDay \d", shown))

    def test_corrupt_database_error_shows_no_path_or_sqlite_text(self):
        corrupt = Path(self.tmp.name) / "SECRET-FOLDER-corrupt.db"
        corrupt.write_bytes(b"this is not a database")
        with self.assertLogs("aiips.dashboard", "ERROR") as logged:
            self.start(db_path=corrupt)
        errors = self.text("error")
        self.assertIn("The event database could not be read", errors)
        self.assertIn("corrupt or incompatible", errors)
        self.assertNotIn("SECRET-FOLDER", errors)
        self.assertNotIn("file is not a database", errors)
        self.assertIn("file is not a database", "\n".join(logged.output))

    def test_events_table_is_a_formula_safe_copy_and_the_database_is_unchanged(self):
        db = Path(self.tmp.name) / "formula-events.db"
        frame = sv.validate_csv(CSV, self.engine.feature_columns).features.iloc[:4]
        outcomes = SimulatedIPS(self.engine).process(frame, ["192.0.2.1"] * 4,
                                                     ["=cmd|' /C calc'!A0", " +1", "@SUM(1)", None])
        with SQLiteEventStore(db) as store:
            store.log_outcomes(outcomes)
        before = hashlib.sha256(db.read_bytes()).hexdigest()
        self.start(db_path=db)
        table = self.events_table().sort_values("Event ID")
        self.assertEqual(table["Record ID"].tolist(), ["'=cmd|' /C calc'!A0", "' +1", "'@SUM(1)", "(none)"])
        self.assertEqual(table["Malicious score"].dtype.kind, "f")
        self.assertEqual(hashlib.sha256(db.read_bytes()).hexdigest(), before)         # stored values untouched
        with SQLiteEventStore(db) as store:
            self.assertEqual(sorted(e["record_id"] or "" for e in store.query_events()),
                             ["", " +1", "=cmd|' /C calc'!A0", "@SUM(1)"])

    def test_database_location_text_has_no_absolute_path(self):
        missing = Path(self.tmp.name) / "SECRET-FOLDER" / "absent.db"
        self.start(db_path=missing)
        self.assertIn("No event database exists yet (a custom event database location", self.empty_states())
        self.assertNotIn("SECRET-FOLDER", self.all_text())
        self.start()                                                          # existing database
        self.assertIn("Database: a custom event database location", self.text("caption"))
        self.assertNotIn(self.tmp.name, self.all_text())

    def test_invalid_ip_filter_does_not_echo_the_typed_value(self):
        self.start()
        self.rerun(self.app.text_input(key="ev_ip").set_value("SECRET-not-an-ip"))
        errors = self.text("error")
        self.assertIn("Invalid filter: the source IP must be one valid IPv4 or IPv6 address", errors)
        self.assertNotIn("SECRET", errors)

    def test_stored_invalid_input_and_ip_errors_are_shown_without_submitted_values(self):
        db = Path(self.tmp.name) / "invalid-events.db"
        frame = sv.validate_csv(CSV, self.engine.feature_columns).features.iloc[:3].astype(object)
        frame.loc[0, "Flow Duration"] = "SECRET-VALUE"            # library input: Day 8 INVALID_INPUT
        outcomes = SimulatedIPS(self.engine).process(frame, ["SECRET-IP", "192.0.2.5", "192.0.2.6"])
        self.assertEqual(outcomes[0].policy_decision.primary_reason, "INVALID_INPUT")
        self.assertIn("SECRET-VALUE", outcomes[0].policy_decision.error)          # raw data really has it
        with SQLiteEventStore(db) as store:
            store.log_outcomes(outcomes)
            stored = next(e for e in store.query_events() if e["position"] == 0)
        self.start(db_path=db)
        self.rerun(self.app.selectbox(key="ev_detail").set_value(stored["event_id"]))
        shown = self.all_text()
        self.assertIn("Input error: Column 'Flow Duration' contains non-numeric values (the values are not shown)",
                      self.text("error"))
        self.assertIn(self.plain(sv.INVALID_INPUT_EXPLANATION), self.page_text())
        self.assertIn("not a valid IPv4 or IPv6 address", self.fields()["IP error"])
        self.assertEqual(self.fields()["Predicted class"], ev.NO_CLASS)
        self.assertNotIn("SECRET", shown)


if __name__ == "__main__":
    unittest.main()
