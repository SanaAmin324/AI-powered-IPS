"""Tests for src/database/event_store.py (Day 10).

Every test uses a temporary folder (or ":memory:"), so no database is left in
the project. Events come from real Day 9 outcomes (see test_security_events).
"""

import ast
import dataclasses
import hashlib
import sqlite3
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.database import event_store as es
from src.database.event_store import EventStoreError, SQLiteEventStore
from src.event_logging import events as ev
from src.event_logging.events import events_from_outcomes
from src.ml.prediction_engine import PredictionEngine
from src.security.ip_blocklist import SimulatedBlocklist
from src.security.ips_simulator import SimulatedIPS
from tests.test_ip_blocklist import START, FakeClock
from tests.test_security_events import build_outcomes

ROOT = Path(__file__).resolve().parents[1]


def logs_database_files():
    """Name -> SHA-256 of every database file in the project's REAL logs/ folder. A legitimate
    event database may exist there (it is created when a batch is logged); tests must never
    create, change or remove such files."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "logs").glob("*.db*"))}


LOGS_DATABASES_AT_IMPORT = logs_database_files()     # taken before any test of this module runs
FIXTURE = Path(__file__).parent / "fixtures" / "sample_flows.csv"


class StoreTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.outcomes, _ = build_outcomes()
        cls.events = events_from_outcomes(cls.outcomes)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "events.db"
        self.clock = FakeClock()
        self.store = SQLiteEventStore(self.db_path, clock=self.clock)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def log_three_batches(self):
        """Batches at t=0, t=60 s and t=120 s."""
        ids = [self.store.insert_events(self.events)]
        self.clock.advance(60)
        ids.append(self.store.insert_events(self.events[:3]))
        self.clock.advance(60)
        ids.append(self.store.insert_events(self.events[3:5]))
        return ids


class TestInitialisation(StoreTestCase):

    def test_new_database_gets_schema_version_1(self):
        conn = sqlite3.connect(self.db_path)
        try:
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 1)
            columns = [r[1] for r in conn.execute("PRAGMA table_info(security_events)")]
            indexes = {r[1] for r in conn.execute("PRAGMA index_list(security_events)")}
        finally:
            conn.close()
        self.assertEqual(columns[0], "event_id")
        self.assertEqual(columns[1:], list(es.INSERT_COLUMNS))
        self.assertTrue({"idx_events_logged_at", "idx_events_source_ip",
                         "idx_events_final_action", "idx_events_predicted_class"} <= indexes)

    def test_no_feature_columns_are_stored(self):
        feature_names = set(PredictionEngine().feature_columns)
        self.assertEqual(feature_names & set(es.INSERT_COLUMNS), set())

    def test_reopening_keeps_the_schema(self):
        self.store.close()
        with SQLiteEventStore(self.db_path) as again:
            self.assertEqual(again.count_events(), 0)

    def test_other_schema_versions_are_refused_without_changes(self):
        for version in (2, 99):
            path = Path(self.tmp.name) / f"v{version}.db"
            conn = sqlite3.connect(path)
            conn.execute(f"PRAGMA user_version = {version}")
            conn.execute("CREATE TABLE security_events (x)")
            conn.commit()
            conn.close()
            with self.assertRaisesRegex(EventStoreError, "unsupported"):
                SQLiteEventStore(path)
            conn = sqlite3.connect(path)
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], version)
            conn.close()

    def test_unknown_database_with_tables_is_refused(self):
        path = Path(self.tmp.name) / "other.db"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE something_else (x)")
        conn.execute("INSERT INTO something_else VALUES (1)")
        conn.commit()
        conn.close()
        with self.assertRaises(EventStoreError):
            SQLiteEventStore(path)
        conn = sqlite3.connect(path)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM something_else").fetchone()[0], 1)
        conn.close()

    def test_version_1_without_events_table_is_refused(self):
        path = Path(self.tmp.name) / "broken.db"
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA user_version = 1")
        conn.execute("CREATE TABLE unrelated (x)")
        conn.commit()
        conn.close()
        with self.assertRaisesRegex(EventStoreError, "security_events"):
            SQLiteEventStore(path)

    def test_missing_folder(self):
        with self.assertRaisesRegex(EventStoreError, "folder does not exist"):
            SQLiteEventStore(Path(self.tmp.name) / "missing" / "events.db")
        self.assertFalse((Path(self.tmp.name) / "missing").exists())

    def test_unexpected_error_during_open_closes_the_connection(self):
        class Unexpected(Exception):
            pass

        original = Unexpected("unexpected failure while initialising")
        path = Path(self.tmp.name) / "unexpected.db"
        with mock.patch.object(SQLiteEventStore, "_initialise_schema", side_effect=original):
            with self.assertRaises(Unexpected) as caught:
                SQLiteEventStore(path)
        self.assertIs(caught.exception, original)               # same object, not replaced
        self.assertIsNone(caught.exception.__context__)         # no cleanup error chained in
        path.unlink()                                           # fails on Windows if still open
        self.assertFalse(path.exists())

    def test_keyboard_interrupt_during_open_also_closes(self):
        path = Path(self.tmp.name) / "interrupt.db"
        with mock.patch.object(SQLiteEventStore, "_initialise_schema", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                SQLiteEventStore(path)
        path.unlink()

    def test_corrupt_database(self):
        path = Path(self.tmp.name) / "corrupt.db"
        path.write_bytes(b"this is not an sqlite database" * 100)
        with self.assertRaisesRegex(EventStoreError, "cannot open"):
            SQLiteEventStore(path)

    def test_memory_database_and_constructor_validation(self):
        with SQLiteEventStore(":memory:", clock=self.clock) as memory:
            memory.insert_events(self.events[:1])
            self.assertEqual(memory.count_events(), 1)
        with self.assertRaises(TypeError):
            SQLiteEventStore(":memory:", clock="now")
        for bad in (-1, True, "5"):
            with self.assertRaises(ValueError):
                SQLiteEventStore(":memory:", timeout=bad)

    def test_default_path_is_logs_folder(self):
        self.assertEqual(es.DEFAULT_DB_PATH, ROOT / "logs" / "ips_events.db")


class TestInsert(StoreTestCase):

    def test_batch_is_stored_with_one_time_and_batch_id(self):
        batch_id = self.store.insert_events(self.events)
        rows = self.store.query_events()
        self.assertEqual(len(rows), len(self.events))
        self.assertEqual({r["batch_id"] for r in rows}, {batch_id})
        self.assertEqual({r["logged_at"] for r in rows}, {"2026-01-01T12:00:00.000000Z"})
        self.assertEqual([r["position"] for r in rows], list(range(len(self.events))))

    def test_round_trip_values(self):
        self.store.insert_events(self.events)
        rows = {r["enforcement"]: r for r in self.store.query_events()}
        new = rows["NEW_BLOCK"]
        self.assertEqual((new["source_ip"], new["source_ip_version"]), ("203.0.113.7", 4))
        self.assertEqual(new["block_blocked_at"], "2026-01-01T12:00:00.000000Z")
        self.assertEqual(new["block_expires_at"], "2026-01-01T12:10:00.000000Z")
        self.assertIs(new["policy_wanted_block"], True)
        self.assertIs(new["simulated"], True)
        self.assertIsInstance(new["policy_warning_flags"], list)
        self.assertEqual(new["malicious_score"], self.events[0].malicious_score)
        self.assertEqual(new["record_id"], "flow-1")
        conn = sqlite3.connect(self.db_path)
        try:
            stored = [r[0] for r in conn.execute(
                "SELECT record_id FROM security_events ORDER BY event_id LIMIT 4")]
        finally:
            conn.close()
        self.assertEqual(stored, ['"flow-1"', "2", '["flow",3]', None])     # JSON in the database
        self.assertIsNone(rows["NO_VALID_SOURCE_IP"]["source_ip"])
        self.assertTrue(rows["NO_VALID_SOURCE_IP"]["source_ip_error"])
        invalid = self.store.query_events()[7]
        self.assertEqual(invalid["policy_primary_reason"], "INVALID_INPUT")
        self.assertIsNone(invalid["predicted_class"])
        self.assertEqual((invalid["source_ip"], invalid["source_ip_version"]), ("2001:db8::25", 6))

    def test_record_ids_round_trip_with_their_type(self):
        self.store.insert_events(self.events[:4])
        self.assertEqual([r["record_id"] for r in self.store.query_events()],
                         ["flow-1", 2, ("flow", 3), None])

    def test_colliding_record_ids_stay_distinct_in_the_database(self):
        base = self.events[0]
        values = [5, "5", ("flow", 3), '["flow",3]', (), "[]", (None,), "[null]", (-1,), "[-1]",
                  None, "null"]
        batch = [dataclasses.replace(base, position=i, record_id=v) for i, v in enumerate(values)]
        self.store.insert_events(batch)
        returned = [r["record_id"] for r in self.store.query_events()]
        self.assertEqual(returned, values)
        self.assertEqual([type(v) for v in returned], [type(v) for v in values])

    def test_insert_validation(self):
        for bad in (None, "x", self.events[0], set(self.events)):
            with self.assertRaises(TypeError):
                self.store.insert_events(bad)
        with self.assertRaises(ValueError):
            self.store.insert_events([])
        with self.assertRaises(TypeError):
            self.store.insert_events([self.events[0], self.events[1].to_dict()])
        with self.assertRaises(ValueError):
            self.store.insert_events([self.events[0], dataclasses.replace(self.events[1], position=0)])
        self.assertEqual(self.store.count_events(), 0)

    def test_naive_clock_is_rejected(self):
        from datetime import datetime
        store = SQLiteEventStore(":memory:", clock=lambda: datetime(2026, 1, 1))
        with self.assertRaises(ValueError):
            store.insert_events(self.events[:1])
        store.close()

    def test_batch_insert_is_atomic(self):
        self.store.insert_events(self.events[:2])
        real_row = SQLiteEventStore._row
        calls = {"n": 0}

        def row_with_bad_value(event, logged_at, batch_id):
            calls["n"] += 1
            values = list(real_row(event, logged_at, batch_id))
            if calls["n"] == 3:
                values[es.INSERT_COLUMNS.index("malicious_score")] = 7.0   # violates CHECK
            return tuple(values)

        with mock.patch.object(SQLiteEventStore, "_row", staticmethod(row_with_bad_value)):
            with self.assertRaisesRegex(EventStoreError, "could not store"):
                self.store.insert_events(self.events)
        self.assertEqual(self.store.count_events(), 2)          # the failed batch left nothing

    def test_log_outcomes(self):
        batch_id = self.store.log_outcomes(self.outcomes)
        self.assertEqual(self.store.count_events(batch_id=batch_id), len(self.outcomes))


class TestDirectSqlConstraints(StoreTestCase):
    """Rows written WITHOUT the store (raw SQL) must still obey the reliable rules."""

    def setUp(self):
        super().setUp()
        self.store.insert_events(self.events)
        self.raw = sqlite3.connect(self.db_path)
        rows = self.raw.execute(f"SELECT {', '.join(es.INSERT_COLUMNS)} FROM security_events "
                                "ORDER BY event_id").fetchall()
        self.valid = {r[es.INSERT_COLUMNS.index("enforcement")]: dict(zip(es.INSERT_COLUMNS, r))
                      for r in rows}
        self.valid["INVALID_INPUT"] = dict(zip(es.INSERT_COLUMNS, rows[7]))
        self.position = 1000

    def tearDown(self):
        self.raw.close()
        super().tearDown()

    def insert(self, base, **changes):
        row = dict(self.valid[base], **changes)
        self.position += 1
        row["position"] = self.position
        self.raw.execute(es.INSERT_SQL, [row[c] for c in es.INSERT_COLUMNS])
        self.raw.rollback()

    def assertRejected(self, base, **changes):
        with self.assertRaises(sqlite3.IntegrityError, msg=f"{base} {changes}"):
            self.insert(base, **changes)

    def test_unchanged_valid_rows_are_accepted(self):
        for base in self.valid:
            self.insert(base)

    def test_unknown_enforcement_code(self):
        self.assertRejected("NEW_BLOCK", enforcement="BOGUS")
        self.assertRejected("POLICY_ALLOW", enforcement="new_block")

    def test_impossible_action_combinations(self):
        self.assertRejected("NEW_BLOCK", final_action="ALLOW")
        self.assertRejected("POLICY_ALLOW", final_action="BLOCK")
        self.assertRejected("NO_VALID_SOURCE_IP", final_action="ALLOW")
        self.assertRejected("NEW_BLOCK", policy_action="ALLOW", policy_wanted_block=0)
        self.assertRejected("POLICY_REVIEW", policy_action="ALLOW", policy_priority=None)
        self.assertRejected("NO_VALID_SOURCE_IP", policy_action="BLOCK", policy_wanted_block=1,
                            policy_priority=None)
        self.assertRejected("NEW_BLOCK", policy_wanted_block=0)
        self.assertRejected("POLICY_ALLOW", policy_priority="LOW")
        self.assertRejected("POLICY_REVIEW", policy_priority=None)

    def test_missing_required_fields(self):
        self.assertRejected("NEW_BLOCK", block_trigger_count=None)
        self.assertRejected("NEW_BLOCK", block_dropped_count=None)
        self.assertRejected("NEW_BLOCK", block_blocked_at=None, block_expires_at=None)
        self.assertRejected("POLICY_ALLOW", binary_label=None)
        self.assertRejected("POLICY_ALLOW", malicious_score=None)
        self.assertRejected("POLICY_ALLOW", predicted_class_score=None)
        self.assertRejected("POLICY_ALLOW", imputed_feature_count=None)
        self.assertRejected("POLICY_ALLOW", source_ip=None, source_ip_version=None)
        self.assertRejected("NO_VALID_SOURCE_IP", source_ip_error=None)
        self.assertRejected("INVALID_INPUT", policy_error=None)

    def test_block_detail_rules(self):
        self.assertRejected("NEW_BLOCK", block_trigger_count=2)
        self.assertRejected("NEW_BLOCK", block_dropped_count=1)
        self.assertRejected("BLOCKED_BY_EXISTING_RULE", block_dropped_count=0)
        self.assertRejected("POLICY_ALLOW", block_trigger_count=1, block_dropped_count=0,
                            block_blocked_at="2026-01-01T12:00:00.000000Z")
        self.assertRejected("NEW_BLOCK", block_expires_at="2026-01-01T11:00:00.000000Z")

    def test_prediction_consistency(self):
        self.assertRejected("POLICY_ALLOW", binary_label="MALICIOUS")
        self.assertRejected("NEW_BLOCK", binary_label="BENIGN")
        self.assertRejected("POLICY_ALLOW", predicted_class_score=0.3)
        self.assertRejected("NEW_BLOCK", malicious_score=0.81, predicted_class_score=0.99)
        self.assertRejected("INVALID_INPUT", predicted_class="BENIGN")
        self.assertRejected("INVALID_INPUT", policy_priority="HIGH")

    def test_format_rules(self):
        self.assertRejected("NEW_BLOCK", logged_at="yesterday")
        self.assertRejected("NEW_BLOCK", logged_at="2026-01-01 12:00:00")
        self.assertRejected("NEW_BLOCK", block_blocked_at="2026-01-01")
        self.assertRejected("NEW_BLOCK", record_id="not json")
        self.assertRejected("NEW_BLOCK", record_id='{"an": "object"}')
        self.assertRejected("NEW_BLOCK", record_id="1.5")
        self.assertRejected("NEW_BLOCK", batch_id="")
        self.assertRejected("POLICY_ALLOW", source_ip_error="also an error")
        self.assertRejected("NEW_BLOCK", source_ip_version=None)

    def test_every_enforcement_code_is_listed_in_the_schema(self):
        for code in ev.ENFORCEMENT_CODES:
            self.assertIn(f"'{code}'", es.SCHEMA_SQL)


class TestQueries(StoreTestCase):

    def setUp(self):
        super().setUp()
        self.batch_ids = self.log_three_batches()     # 8 + 3 + 2 events

    def test_each_filter(self):
        q = self.store.query_events
        self.assertEqual(len(q()), 13)
        self.assertEqual(len(q(final_action="BLOCK")), 2 + 2 + 0)
        self.assertEqual(len(q(policy_action="BLOCK")), 3 + 1 + 1)
        self.assertEqual(len(q(source_ip="203.0.113.7")), 2 + 2)
        self.assertEqual(len(q(source_ip="::ffff:203.0.113.7")), 4)         # normalised
        self.assertEqual(len(q(source_ip="2001:DB8:0::25")), 1)            # IPv6 normalised
        self.assertEqual(len(q(enforcement="NEW_BLOCK")), 2)
        self.assertEqual(len(q(batch_id=self.batch_ids[1])), 3)
        benign = q(predicted_class="BENIGN")
        self.assertTrue(benign and all(r["predicted_class"] == "BENIGN" for r in benign))
        self.assertEqual(q(predicted_class="NotAClass"), [])

    def test_combined_filters(self):
        rows = self.store.query_events(final_action="BLOCK", source_ip="203.0.113.7",
                                       start=START + timedelta(seconds=60))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["logged_at"] == "2026-01-01T12:01:00.000000Z" for r in rows))
        self.assertEqual(self.store.count_events(final_action="BLOCK", source_ip="203.0.113.7",
                                                 start=START + timedelta(seconds=60)), 2)

    def test_time_range_start_included_end_excluded(self):
        q = self.store.query_events
        t60 = START + timedelta(seconds=60)
        self.assertEqual(len(q(start=t60)), 3 + 2)                              # 60 included
        self.assertEqual(len(q(end=t60)), 8)                                    # 60 excluded
        self.assertEqual(len(q(start=t60, end=t60 + timedelta(seconds=60))), 3)
        self.assertEqual(len(q(start=t60 + timedelta(microseconds=1))), 2)
        self.assertEqual(len(q(end=START)), 0)

    def test_pagination_and_sorting(self):
        everything = self.store.query_events()
        ids = [r["event_id"] for r in everything]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual([r["event_id"] for r in self.store.query_events(order="desc")], ids[::-1])
        self.assertEqual([r["event_id"] for r in self.store.query_events(order="DESC", limit=3)],
                         ids[::-1][:3])
        page = [r["event_id"] for r in self.store.query_events(limit=4, offset=4)]
        self.assertEqual(page, ids[4:8])
        self.assertEqual(self.store.query_events(offset=100), [])

    def test_invalid_query_arguments(self):
        from datetime import datetime
        q = self.store.query_events
        bad_calls = [
            dict(limit=0), dict(limit=es.MAX_LIMIT + 1), dict(limit=True), dict(limit="5"),
            dict(offset=-1), dict(offset=1.5), dict(order="sideways"), dict(order=None),
            dict(final_action="DROP"), dict(policy_action="allow"), dict(enforcement="X"),
            dict(source_ip="not-an-ip"), dict(source_ip="10.0.0.0/8"), dict(predicted_class=""),
            dict(predicted_class=5), dict(batch_id=""), dict(start=datetime(2026, 1, 1)),
            dict(end="2026-01-01"), dict(start=START + timedelta(seconds=1), end=START),
            dict(start=START, end=START),
        ]
        for kwargs in bad_calls:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                q(**kwargs)
        with self.assertRaises(TypeError):
            q("positional-not-allowed")

    def test_sql_injection_attempts_are_treated_as_plain_values(self):
        attacks = ["x' OR '1'='1", "BENIGN'; DROP TABLE security_events; --",
                   "\" OR 1=1 --", "%", "*"]
        for text in attacks:
            self.assertEqual(self.store.query_events(predicted_class=text), [])
            self.assertEqual(self.store.query_events(batch_id=text), [])
        for text in ("203.0.113.7' OR '1'='1", "1; DROP TABLE security_events"):
            with self.assertRaises(ValueError):
                self.store.query_events(source_ip=text)
        with self.assertRaises(ValueError):
            self.store.query_events(order="ASC; DROP TABLE security_events")
        self.assertEqual(self.store.count_events(), 13)               # table intact

    def test_injection_text_inside_stored_values_round_trips(self):
        nasty = dataclasses.replace(self.events[0], record_id="r'); DROP TABLE security_events; --")
        batch = self.store.insert_events([nasty])
        [row] = self.store.query_events(batch_id=batch)
        self.assertEqual(row["record_id"], "r'); DROP TABLE security_events; --")
        self.assertEqual(self.store.count_events(), 14)


class TestStatistics(StoreTestCase):

    def test_empty_database(self):
        stats = self.store.statistics()
        self.assertEqual(stats["total_events"], 0)
        self.assertEqual(stats["by_final_action"], {"ALLOW": 0, "BLOCK": 0, "REVIEW": 0})
        self.assertEqual(set(stats["by_enforcement"]), set(ev.ENFORCEMENT_CODES))
        self.assertEqual(sum(stats["by_enforcement"].values()), 0)
        self.assertEqual(stats["by_predicted_class"], {})
        self.assertEqual((stats["events_without_valid_source_ip"], stats["distinct_source_ips"]), (0, 0))
        self.assertIsNone(stats["first_logged_at"])

    def test_populated_database(self):
        self.log_three_batches()
        stats = self.store.statistics()
        self.assertEqual(stats["total_events"], 13)
        self.assertEqual(sum(stats["by_final_action"].values()), 13)
        self.assertEqual(stats["by_final_action"]["BLOCK"], 4)
        self.assertEqual(stats["by_enforcement"]["NEW_BLOCK"], 2)
        self.assertEqual(stats["by_predicted_class"]["(none)"], 1)      # Day 8 invalid input
        self.assertEqual(sum(stats["by_predicted_class"].values()), 13)
        self.assertEqual(stats["events_without_valid_source_ip"], 2)
        self.assertEqual(stats["distinct_source_ips"], 4)
        self.assertEqual((stats["first_logged_at"], stats["last_logged_at"]),
                         ("2026-01-01T12:00:00.000000Z", "2026-01-01T12:02:00.000000Z"))

    def test_statistics_time_range(self):
        self.log_three_batches()
        stats = self.store.statistics(start=START + timedelta(seconds=60),
                                      end=START + timedelta(seconds=120))
        self.assertEqual(stats["total_events"], 3)
        with self.assertRaises(ValueError):
            self.store.statistics(start=START, end=START)


class TestPersistenceAndErrors(StoreTestCase):

    def test_events_survive_close_and_reopen(self):
        batch_id = self.store.insert_events(self.events)
        before = self.store.query_events()
        self.store.close()
        with SQLiteEventStore(self.db_path, clock=self.clock) as reopened:
            self.assertEqual(reopened.query_events(), before)
            self.clock.advance(5)
            reopened.insert_events(self.events[:1])
            self.assertEqual(reopened.count_events(), len(self.events) + 1)
            self.assertEqual(reopened.count_events(batch_id=batch_id), len(self.events))

    def test_closed_store(self):
        self.store.close()
        self.store.close()                         # safe twice
        self.assertTrue(self.store.closed)
        for call in (lambda: self.store.insert_events(self.events[:1]),
                     lambda: self.store.query_events(), lambda: self.store.count_events(),
                     lambda: self.store.statistics()):
            with self.assertRaisesRegex(EventStoreError, "closed"):
                call()

    def test_context_manager_closes(self):
        with SQLiteEventStore(Path(self.tmp.name) / "ctx.db") as store:
            self.assertFalse(store.closed)
        self.assertTrue(store.closed)

    def test_locked_database(self):
        locker = sqlite3.connect(self.db_path, timeout=0)
        locker.execute("BEGIN EXCLUSIVE")
        try:
            # a new store cannot even read the schema while the file is locked
            with self.assertRaisesRegex(EventStoreError, "locked|cannot open"):
                SQLiteEventStore(self.db_path, timeout=0.1)
            self.store._conn.execute("PRAGMA busy_timeout = 100")
            with self.assertRaisesRegex(EventStoreError, "locked"):
                self.store.insert_events(self.events[:1])
        finally:
            locker.rollback()
            locker.close()
        self.assertEqual(self.store.count_events(), 0)
        self.store.insert_events(self.events[:1])                  # works after unlock
        self.assertEqual(self.store.count_events(), 1)


class TestEndToEndAndSafety(unittest.TestCase):

    def test_ips_to_database(self):
        engine = PredictionEngine()
        frame = pd.read_csv(FIXTURE)
        features = frame.drop(columns=[c for c in frame.columns if c.startswith("_")])
        protected = [ROOT / p for p in ("models/multiclass_rf_pipeline_v1.joblib",
                                        "models/model_metadata_v1.json")]
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
        refuse = mock.Mock(side_effect=AssertionError("fit() must not be called"))
        ips = SimulatedIPS(engine, blocklist=SimulatedBlocklist(clock=FakeClock()))
        source_ips = ["203.0.113.7"] * 10 + ["198.51.100.20"] * (len(features) - 11) + [None]
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(Pipeline, "fit", refuse), \
             mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse):
            outcomes = ips.process(features, source_ips,
                                   record_ids=[f"flow-{i}" for i in range(len(features))])
            with SQLiteEventStore(Path(tmp) / "e2e.db", clock=FakeClock()) as store:
                store.log_outcomes(outcomes)
                rows = store.query_events()
                stats = store.statistics()
        refuse.assert_not_called()
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected})
        self.assertEqual(len(rows), len(outcomes))
        self.assertEqual([r["final_action"] for r in rows], [o.final_action.value for o in outcomes])
        self.assertEqual([r["enforcement"] for r in rows], [o.enforcement for o in outcomes])
        self.assertEqual(stats["total_events"], len(features))
        self.assertEqual(stats["events_without_valid_source_ip"], 1)

    def test_store_and_events_modules_are_decoupled_from_ml_and_security(self):
        for module in (es, ev):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
            bad = [m for m in imported if m.startswith(("src.ml", "src.security", "sklearn",
                                                         "joblib", "numpy", "pandas"))]
            self.assertEqual(bad, [], module.__name__)

    def test_no_database_file_left_in_logs(self):
        self.assertEqual(logs_database_files(), LOGS_DATABASES_AT_IMPORT)   # none created or changed

    def test_demo_runs_and_leaves_no_files(self):
        import contextlib
        import io
        from src.event_logging import demo_event_logging
        before = sorted(p.name for p in (ROOT / "logs").iterdir())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            demo_event_logging.main()
        text = output.getvalue()
        for expected in ("LOCAL ACADEMIC SIMULATION", "Database reopened: 8 events found",
                         "NEW_BLOCK", "BLOCKED_BY_EXISTING_RULE", "Temporary database deleted: True"):
            self.assertIn(expected, text)
        self.assertEqual(sorted(p.name for p in (ROOT / "logs").iterdir()), before)


if __name__ == "__main__":
    unittest.main()
