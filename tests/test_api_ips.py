"""Stage 12.3 tests: POST /ips/process, POST /ips/process/batch, GET /ips/blocklist,
POST /events/log, the run cache and the shared lock.

Every test uses a temporary SQLite path (never logs/ips_events.db) and the
deterministic fixture tests/fixtures/sample_flows.csv. NaN and +-inf are sent
as null and "Infinity" text (strict JSON), which the engine treats as missing.
"""

import math
import shutil
import tempfile
import threading
import time
import unittest
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd
from fastapi.testclient import TestClient

from backend.app import main as api_main
from backend.app.config import ApiSettings
from backend.app.main import create_app
from backend.app.run_cache import OversizedRunError, RunCache
from src.database.event_store import DEFAULT_DB_PATH, EventStoreError, SQLiteEventStore
from src.ml.prediction_engine import DEFAULT_MODEL_PATH, PredictionEngine, sha256_of_file
from src.security.ip_blocklist import BlocklistConfig, SimulatedBlocklist
from src.security.ips_simulator import IPSOutcome, SimulatedIPS

warnings.filterwarnings("ignore", category=DeprecationWarning)  # harmless TestClient/Starlette notice

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_flows.csv"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA = "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143"


def _json_value(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, float) and math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _load_fixture():
    frame = pd.read_csv(FIXTURE_PATH)
    expected_cols = [c for c in frame.columns if c.startswith("_")]
    records = [{k: _json_value(v) for k, v in row.items()}
               for row in frame.drop(columns=expected_cols).to_dict("records")]
    return records, frame["_expected_class"].tolist()


RECORDS, CLASSES = _load_fixture()
BENIGN = RECORDS[CLASSES.index("BENIGN")]
ATTACK = RECORDS[CLASSES.index("DoS Hulk")]              # policy BLOCK (score 1.0)
REVIEW_ATTACK = RECORDS[CLASSES.index("Heartbleed")]     # review-only class -> policy REVIEW


def _with(record, **changes):
    updated = dict(record)
    updated.update(changes)
    return updated


class FakeClock:
    def __init__(self):
        self.now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


class RecordingLock:
    def __init__(self):
        self._lock = threading.Lock()
        self.acquired = 0

    def __enter__(self):
        self._lock.acquire()
        self.acquired += 1
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False

    def locked(self):
        return self._lock.locked()


def _event_rows(db_path):
    if not Path(db_path).exists():
        return []
    with SQLiteEventStore(db_path) as store:
        return store.query_events(limit=10_000)


class ApiCase(unittest.TestCase):
    """A fresh app (and temporary database folder) for every test."""
    run_cache_size = 200
    run_cache_max_outcomes = 10_000
    max_batch_size = 1_000
    blocklist_config = None
    use_clock = False

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="aiips_ips_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.db_path = self.tmp / "events.db"
        self.clock = FakeClock() if self.use_clock else None
        self.settings = ApiSettings(db_path=self.db_path, run_cache_size=self.run_cache_size,
                                    run_cache_max_outcomes=self.run_cache_max_outcomes,
                                    max_batch_size=self.max_batch_size)
        self.client = TestClient(create_app(self.settings, blocklist_config=self.blocklist_config,
                                            clock=self.clock), raise_server_exceptions=False)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.state = self.client.app.state

    # helpers
    def process(self, features, source_ip=None, record_id=None):
        body = {"features": features}
        if source_ip is not None:
            body["source_ip"] = source_ip
        if record_id is not None:
            body["record_id"] = record_id
        return self.client.post("/ips/process", json=body)

    def process_batch(self, records):
        return self.client.post("/ips/process/batch", json={"records": records})

    def log(self, run_id):
        return self.client.post("/events/log", json={"run_id": run_id})

    def blocklist(self):
        response = self.client.get("/ips/blocklist")
        self.assertEqual(response.status_code, 200)
        return response.json()

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertEqual(set(body), {"error"})
        self.assertEqual(set(body["error"]), {"code", "message", "details"})
        self.assertEqual(body["error"]["code"], code)
        self.assertNotIn("Traceback", response.text)
        self.assertNotIn(str(PROJECT_ROOT), response.text)
        self.assertNotIn(str(self.tmp), response.text)
        return body["error"]


# ----------------------------------------------------------------------
# POST /ips/process
# ----------------------------------------------------------------------
class TestProcessSingle(ApiCase):
    def test_benign_record_allowed(self):
        response = self.process(BENIGN, "192.0.2.10", "flow-1")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(len(body["run_id"]), 32)
        self.assertFalse(body["logged"])
        self.assertTrue(body["simulated"])
        self.assertIn("NOT been logged", body["logging_note"])
        self.assertIn("SIMULATION ONLY", body["note"])
        self.assertIn("UNCALIBRATED", body["score_note"])
        outcome = body["outcome"]
        self.assertEqual((outcome["final_action"], outcome["enforcement"]), ("ALLOW", "POLICY_ALLOW"))
        self.assertEqual(outcome["policy_decision"]["action"], "ALLOW")
        self.assertEqual(outcome["policy_decision"]["predicted_class"], "BENIGN")
        self.assertEqual((outcome["record_id"], outcome["source_ip"], outcome["source_ip_status"]),
                         ("flow-1", "192.0.2.10", "valid"))
        self.assertIsNone(outcome["block_entry"])
        self.assertEqual(self.blocklist()["active_count"], 0)

    def test_attack_gives_simulated_block(self):
        outcome = self.process(ATTACK, "192.0.2.20", 7).json()["outcome"]
        self.assertEqual((outcome["final_action"], outcome["enforcement"]), ("BLOCK", "NEW_BLOCK"))
        self.assertEqual(outcome["policy_decision"]["action"], "BLOCK")
        self.assertTrue(outcome["policy_wanted_block"])
        self.assertTrue(outcome["simulated"])
        self.assertEqual(outcome["record_id"], 7)
        self.assertEqual(outcome["block_entry"]["ip"], "192.0.2.20")
        self.assertEqual(outcome["block_entry"]["trigger_count"], 1)
        self.assertEqual(outcome["block_entry"]["first_trigger"]["record_id"], 7)
        self.assertEqual([e["ip"] for e in self.blocklist()["entries"]], ["192.0.2.20"])

    def test_review_only_attack(self):
        outcome = self.process(REVIEW_ATTACK, "192.0.2.30").json()["outcome"]
        self.assertEqual(outcome["policy_decision"]["predicted_class"], "Heartbleed")
        self.assertEqual(outcome["policy_decision"]["action"], "REVIEW")
        self.assertEqual((outcome["final_action"], outcome["enforcement"]), ("REVIEW", "POLICY_REVIEW"))
        self.assertEqual(self.blocklist()["active_count"], 0)

    def test_missing_ip_never_allowed_or_blocked(self):
        for features, enforcement in ((BENIGN, "NO_VALID_SOURCE_IP"), (ATTACK, "BLOCK_NOT_ENFORCED_INVALID_IP")):
            with self.subTest(enforcement=enforcement):
                outcome = self.process(features).json()["outcome"]
                self.assertEqual((outcome["final_action"], outcome["enforcement"]), ("REVIEW", enforcement))
                self.assertEqual(outcome["source_ip_status"], "missing")
                self.assertIsNone(outcome["source_ip"])
        self.assertEqual(self.blocklist()["active_count"], 0)

    def test_invalid_ip_never_allowed_or_blocked(self):
        for ip in ("not-an-ip", "192.0.2.0/24", "999.1.1.1", "224.0.0.1", "192.0.2.1:80"):
            for features in (BENIGN, ATTACK):
                with self.subTest(ip=ip):
                    response = self.process(features, ip)
                    self.assertEqual(response.status_code, 200)
                    outcome = response.json()["outcome"]
                    self.assertEqual(outcome["final_action"], "REVIEW")
                    self.assertEqual(outcome["source_ip_status"], "invalid")
                    self.assertEqual(outcome["submitted_source_ip"], ip)
                    self.assertTrue(outcome["source_ip_error"])
        self.assertEqual(self.blocklist()["active_count"], 0)

    def test_ip_is_normalised(self):
        outcome = self.process(ATTACK, " 2001:DB8::0001 ").json()["outcome"]
        self.assertEqual(outcome["source_ip"], "2001:db8::1")
        self.assertEqual(self.blocklist()["entries"][0]["ip"], "2001:db8::1")

    def test_previously_blocked_ip(self):
        self.process(ATTACK, "192.0.2.40")
        outcome = self.process(BENIGN, "192.0.2.40").json()["outcome"]
        # Policy says ALLOW, the simulated IPS drops it: decision and action are distinct
        self.assertEqual(outcome["policy_decision"]["action"], "ALLOW")
        self.assertEqual((outcome["final_action"], outcome["enforcement"]), ("BLOCK", "BLOCKED_BY_EXISTING_RULE"))
        self.assertFalse(outcome["policy_wanted_block"])
        self.assertEqual(outcome["block_entry"]["dropped_count"], 1)
        again = self.process(ATTACK, "192.0.2.40").json()["outcome"]
        self.assertEqual(again["enforcement"], "BLOCKED_BY_EXISTING_RULE")
        entry = self.blocklist()["entries"][0]
        self.assertEqual((entry["trigger_count"], entry["dropped_count"]), (2, 2))

    def test_metadata_never_given_to_model(self):
        engine = self.state.engine
        with mock.patch.object(engine, "predict", wraps=engine.predict) as predict, \
                mock.patch.object(engine, "prepare_features", wraps=engine.prepare_features) as prepare:
            self.process(ATTACK, "192.0.2.50", "secret-id")
        self.assertTrue(predict.called and prepare.called)
        for call in predict.call_args_list + prepare.call_args_list:
            for features in call.args[0]:
                self.assertEqual(set(features), set(ATTACK))
                self.assertNotIn("source_ip", features)
                self.assertNotIn("record_id", features)

    def test_invalid_features_rejected_before_processing(self):
        engine = self.state.engine
        for features in (_with(BENIGN, **{"Flow Duration": "SECRET"}), {k: v for k, v in BENIGN.items()
                                                                      if k != "Flow Duration"},
                         _with(BENIGN, Label="x"), _with(ATTACK, source_ip="192.0.2.1")):
            with self.subTest(keys=len(features)), \
                    mock.patch.object(self.state.ips, "process", wraps=self.state.ips.process) as process, \
                    mock.patch.object(engine, "predict", wraps=engine.predict) as predict:
                response = self.process(features, "192.0.2.60", "r1")
                error = self.assert_error(response, 422, "invalid_features")
                self.assertNotIn("SECRET", response.text)
                self.assertEqual(error["details"]["records"][0]["index"], 0)
                self.assertEqual(error["details"]["records"][0]["record_id"], "r1")
                process.assert_not_called()
                predict.assert_not_called()
        self.assertEqual(len(self.state.run_cache), 0)
        self.assertEqual(self.blocklist()["active_count"], 0)

    def test_malformed_requests(self):
        for body in ({}, {"features": None}, {"features": BENIGN, "source_ip": 5},
                     {"features": BENIGN, "record_id": 1.5}, {"features": BENIGN, "extra": 1},
                     {"features": BENIGN, "include_class_scores": True}):
            with self.subTest(body=str(body)[:50]):
                self.assert_error(self.client.post("/ips/process", json=body), 422, "invalid_request")

    def test_processing_never_writes_to_sqlite(self):
        with mock.patch("backend.app.api.routes.events.SQLiteEventStore") as store_cls, \
                mock.patch.object(SQLiteEventStore, "__init__", side_effect=AssertionError("no store")):
            self.assertEqual(self.process(ATTACK, "192.0.2.70").status_code, 200)
            self.assertEqual(self.process_batch([{"features": BENIGN, "source_ip": "192.0.2.71"}]).status_code, 200)
        store_cls.assert_not_called()
        self.assertFalse(self.db_path.exists())
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_each_request_gets_a_new_run_id(self):
        ids = {self.process(BENIGN, "192.0.2.80").json()["run_id"] for _ in range(3)}
        self.assertEqual(len(ids), 3)
        self.assertEqual(len(self.state.run_cache), 3)

    def test_invalid_input_explanation_is_sanitised(self):
        from backend.app import service
        from src.security.threat_assessment import invalid_input_decision
        decision = invalid_input_decision(ValueError("Column 'x' contains non-numeric values, e.g. ['SECRET']"))
        info = service.policy_decision_info(decision)
        self.assertNotIn("SECRET", info.model_dump_json())
        self.assertEqual(info.primary_reason, "INVALID_INPUT")


class TestProtectedIp(ApiCase):
    blocklist_config = BlocklistConfig(protected_networks=("192.0.2.0/28",))

    def test_protected_ip_never_blocked(self):
        outcome = self.process(ATTACK, "192.0.2.5").json()["outcome"]
        self.assertEqual(outcome["policy_decision"]["action"], "BLOCK")
        self.assertEqual((outcome["final_action"], outcome["enforcement"]),
                         ("REVIEW", "BLOCK_SUPPRESSED_PROTECTED_IP"))
        self.assertEqual(self.blocklist()["active_count"], 0)
        self.assertEqual(self.blocklist()["settings"]["protected_networks"], ["192.0.2.0/28"])
        self.assertEqual(self.client.get("/model/info").json()["blocklist"]["protected_networks"],
                         ["192.0.2.0/28"])
        # an address outside the protected network is blocked normally
        self.assertEqual(self.process(ATTACK, "192.0.2.100").json()["outcome"]["enforcement"], "NEW_BLOCK")


# ----------------------------------------------------------------------
# POST /ips/process/batch
# ----------------------------------------------------------------------
class TestProcessBatch(ApiCase):
    def test_valid_batch_order_ids_and_counts(self):
        records = [{"features": r, "source_ip": f"198.51.100.{i + 1}", "record_id": f"r{i}"}
                   for i, r in enumerate(RECORDS)]
        response = self.process_batch(records)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["logged"])
        self.assertEqual(body["total"], 50)
        self.assertEqual([o["index"] for o in body["outcomes"]], list(range(50)))
        self.assertEqual([o["record_id"] for o in body["outcomes"]], [f"r{i}" for i in range(50)])
        self.assertEqual([o["policy_decision"]["predicted_class"] for o in body["outcomes"]], CLASSES)
        finals = [o["final_action"] for o in body["outcomes"]]
        self.assertEqual(body["final_action_counts"], {a: finals.count(a) for a in ("ALLOW", "BLOCK", "REVIEW")})
        policies = [o["policy_decision"]["action"] for o in body["outcomes"]]
        self.assertEqual(body["policy_action_counts"], {a: policies.count(a) for a in ("ALLOW", "BLOCK", "REVIEW")})
        self.assertEqual(sum(body["enforcement_counts"].values()), 50)
        self.assertGreater(body["final_action_counts"]["BLOCK"], 0)
        self.assertGreater(body["final_action_counts"]["ALLOW"], 0)
        self.assertGreater(body["final_action_counts"]["REVIEW"], 0)
        self.assertEqual(self.blocklist()["active_count"], body["enforcement_counts"]["NEW_BLOCK"])

    def test_matches_simulator_directly(self):
        ips = SimulatedIPS(PredictionEngine(), self.state.policy_config, SimulatedBlocklist())
        ips_list = [f"203.0.113.{i % 7 + 1}" for i in range(50)]
        expected = ips.process(RECORDS, ips_list, list(range(50)))
        body = self.process_batch([{"features": r, "source_ip": ip, "record_id": i}
                                   for i, (r, ip) in enumerate(zip(RECORDS, ips_list))]).json()
        self.assertEqual([(o["final_action"], o["enforcement"]) for o in body["outcomes"]],
                         [(o.final_action.value, o.enforcement) for o in expected])
        self.assertEqual([o["policy_decision"]["malicious_score"] for o in body["outcomes"]],
                         [o.policy_decision.malicious_score for o in expected])

    def test_mixed_valid_and_invalid_ips(self):
        records = [{"features": ATTACK, "source_ip": "192.0.2.1"}, {"features": ATTACK, "source_ip": "bad"},
                   {"features": ATTACK}, {"features": BENIGN, "source_ip": ""},
                   {"features": BENIGN, "source_ip": "192.0.2.2"}]
        body = self.process_batch(records).json()
        self.assertEqual([(o["source_ip_status"], o["final_action"], o["enforcement"]) for o in body["outcomes"]], [
            ("valid", "BLOCK", "NEW_BLOCK"),
            ("invalid", "REVIEW", "BLOCK_NOT_ENFORCED_INVALID_IP"),
            ("missing", "REVIEW", "BLOCK_NOT_ENFORCED_INVALID_IP"),
            ("missing", "REVIEW", "NO_VALID_SOURCE_IP"),
            ("valid", "ALLOW", "POLICY_ALLOW")])
        self.assertEqual(body["final_action_counts"], {"ALLOW": 1, "BLOCK": 1, "REVIEW": 3})

    def test_blocks_apply_sequentially_within_batch(self):
        records = [{"features": BENIGN, "source_ip": "192.0.2.9", "record_id": "before"},
                   {"features": ATTACK, "source_ip": "192.0.2.9", "record_id": "trigger"},
                   {"features": BENIGN, "source_ip": "192.0.2.9", "record_id": "after"},
                   {"features": ATTACK, "source_ip": "192.0.2.9", "record_id": "again"}]
        body = self.process_batch(records).json()
        self.assertEqual([o["enforcement"] for o in body["outcomes"]],
                         ["POLICY_ALLOW", "NEW_BLOCK", "BLOCKED_BY_EXISTING_RULE", "BLOCKED_BY_EXISTING_RULE"])
        entry = self.blocklist()["entries"][0]
        self.assertEqual((entry["trigger_count"], entry["dropped_count"]), (2, 2))
        self.assertEqual(entry["first_trigger"]["record_id"], "trigger")
        # a later request sees the block too (shared state across requests)
        later = self.process(BENIGN, "192.0.2.9").json()["outcome"]
        self.assertEqual(later["enforcement"], "BLOCKED_BY_EXISTING_RULE")

    def test_empty_batch(self):
        with mock.patch.object(self.state.ips, "process") as process:
            self.assert_error(self.process_batch([]), 422, "invalid_request")
        process.assert_not_called()

    def test_oversized_batch_rejected_before_inference(self):
        records = [{"features": r, "source_ip": "192.0.2.1"} for r in RECORDS * 20]
        records.append({"features": BENIGN})
        engine = self.state.engine
        with mock.patch.object(engine, "prepare_features") as prepare, \
                mock.patch.object(engine, "predict") as predict, \
                mock.patch.object(self.state.ips, "process") as process:
            error = self.assert_error(self.process_batch(records), 422, "batch_too_large")
        self.assertEqual(error["details"], {"max_batch_size": 1000, "received": 1001})
        for patched in (prepare, predict, process):
            patched.assert_not_called()
        self.assertEqual(len(self.state.run_cache), 0)

    def test_batch_at_limit(self):
        records = [{"features": r, "source_ip": f"198.51.100.{i % 200 + 1}"} for i, r in enumerate(RECORDS * 20)]
        body = self.process_batch(records).json()
        self.assertEqual(body["total"], 1000)
        self.assertEqual(sum(body["final_action_counts"].values()), 1000)

    def test_invalid_features_reject_whole_batch(self):
        records = [{"features": ATTACK, "source_ip": "192.0.2.1", "record_id": "ok"},
                   {"features": _with(BENIGN, **{"Flow Duration": "SECRET"}), "record_id": "bad"},
                   {"features": {k: v for k, v in BENIGN.items() if k != "Flow Duration"}, "record_id": 3}]
        with mock.patch.object(self.state.ips, "process", wraps=self.state.ips.process) as process:
            response = self.process_batch(records)
        error = self.assert_error(response, 422, "invalid_features")
        self.assertNotIn("SECRET", response.text)
        self.assertEqual(error["details"]["invalid_count"], 2)
        self.assertEqual([(r["index"], r["record_id"], r["reason"]) for r in error["details"]["records"]],
                         [(1, "bad", "non_numeric_value"), (2, 3, "missing_features")])
        process.assert_not_called()
        self.assertEqual(self.blocklist()["active_count"], 0)      # nothing enforced
        self.assertEqual(len(self.state.run_cache), 0)

    def test_missing_feature_cannot_be_masked_by_other_records(self):
        """Day 8's batch call would impute this record; the API must reject it."""
        records = [{"features": BENIGN, "source_ip": "192.0.2.1"},
                   {"features": {k: v for k, v in BENIGN.items() if k != "Flow Duration"},
                    "source_ip": "192.0.2.2"}]
        error = self.assert_error(self.process_batch(records), 422, "invalid_features")
        self.assertEqual(error["details"]["records"][0]["features"], ["Flow Duration"])

    def test_unexpected_failure_rolls_back_whole_batch(self):
        self.process(ATTACK, "192.0.2.200")                   # existing state to preserve
        before = self.blocklist()["entries"]
        original = SimulatedBlocklist.apply_record
        calls = {"n": 0}

        def failing(blocklist, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("boom")
            return original(blocklist, *args, **kwargs)

        records = [{"features": ATTACK, "source_ip": f"192.0.2.{i}"} for i in (1, 2, 3, 4)]
        records.insert(1, {"features": BENIGN, "source_ip": "192.0.2.200"})
        with mock.patch.object(SimulatedBlocklist, "apply_record", failing), \
                self.assertLogs("aiips.api", level="ERROR"):
            error = self.assert_error(self.process_batch(records), 500, "internal_error")
        self.assertNotIn("boom", str(error))
        self.assertEqual(calls["n"], 3)
        self.assertEqual(self.blocklist()["entries"], before)   # no partial enforcement
        self.assertEqual(len(self.state.run_cache), 1)          # no run for the failed batch
        self.assertFalse(self.state.lock.locked())
        self.assertEqual(self.process(ATTACK, "192.0.2.1").json()["outcome"]["enforcement"], "NEW_BLOCK")

    def test_run_cache_stores_original_outcomes(self):
        body = self.process_batch([{"features": ATTACK, "source_ip": "192.0.2.1", "record_id": "a"},
                                   {"features": BENIGN, "record_id": "b"}]).json()
        run = self.state.run_cache.get(body["run_id"])
        self.assertEqual(run.kind, "batch")
        self.assertFalse(run.logged)
        self.assertEqual(len(run.outcomes), 2)
        self.assertTrue(all(isinstance(o, IPSOutcome) for o in run.outcomes))
        self.assertEqual([o.record_id for o in run.outcomes], ["a", "b"])
        self.assertEqual(run.outcomes[0].enforcement, "NEW_BLOCK")
        self.assertFalse(self.db_path.exists())


class TestModelUnavailable(unittest.TestCase):
    def test_ips_endpoints_503_blocklist_and_log_still_answer(self):
        tmp = Path(tempfile.mkdtemp(prefix="aiips_ips_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        settings = ApiSettings(model_path=tmp / "missing.joblib", db_path=tmp / "events.db")
        with self.assertLogs("aiips.api", level="ERROR"), TestClient(create_app(settings)) as client:
            single = client.post("/ips/process", json={"features": BENIGN, "source_ip": "192.0.2.1"})
            batch = client.post("/ips/process/batch", json={"records": [{"features": BENIGN}]})
            blocklist = client.get("/ips/blocklist")
            log = client.post("/events/log", json={"run_id": "0" * 32})
        for response in (single, batch):
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error"]["code"], "model_unavailable")
        self.assertEqual(blocklist.status_code, 200)
        self.assertEqual(blocklist.json()["active_count"], 0)
        self.assertEqual(log.status_code, 404)
        self.assertFalse((tmp / "events.db").exists())


# ----------------------------------------------------------------------
# GET /ips/blocklist
# ----------------------------------------------------------------------
class TestBlocklistEndpoint(ApiCase):
    def test_initially_empty(self):
        body = self.blocklist()
        self.assertEqual((body["active_count"], body["entries"]), (0, []))
        self.assertTrue(body["simulated"])
        self.assertIn("In-memory simulation", body["note"])
        self.assertEqual(body["settings"], {"block_duration_seconds": None, "protected_networks": [],
                                            "shared_by_all_api_clients": True,
                                            "separate_from_dashboard_sessions": True, "persistent": False})

    def test_new_and_existing_blocks_appear_oldest_first(self):
        self.process(ATTACK, "192.0.2.2", "first")
        self.process(ATTACK, "192.0.2.1", "second")
        self.process(BENIGN, "192.0.2.2")
        entries = self.blocklist()["entries"]
        self.assertEqual([e["ip"] for e in entries], ["192.0.2.2", "192.0.2.1"])
        self.assertEqual(entries[0]["dropped_count"], 1)
        self.assertEqual(entries[0]["first_trigger"]["record_id"], "first")
        self.assertEqual(entries[0]["first_trigger"]["predicted_class"], "DoS Hulk")
        self.assertIsNone(entries[0]["expires_at"])

    def test_read_only(self):
        self.process(ATTACK, "192.0.2.3")
        before = self.blocklist()
        for _ in range(3):
            self.assertEqual(self.blocklist()["entries"], before["entries"])
        for method in ("post", "put", "patch", "delete"):
            with self.subTest(method=method):
                self.assert_error(getattr(self.client, method)("/ips/blocklist"), 405, "method_not_allowed")
        for path in ("/ips/unblock", "/ips/blocklist/192.0.2.3", "/ips/blocklist/unblock"):
            self.assertEqual(self.client.post(path, json={"ip": "192.0.2.3"}).status_code, 404)
            self.assertEqual(self.client.delete(path).status_code, 404)
        self.assertEqual(self.blocklist()["entries"], before["entries"])
        paths = self.client.get("/openapi.json").json()["paths"]
        self.assertEqual(set(paths["/ips/blocklist"]), {"get"})
        self.assertFalse([p for p in paths if "unblock" in p])

    def test_one_shared_blocklist_reused(self):
        blocklist, ips = self.state.blocklist, self.state.ips
        self.assertIs(ips.blocklist, blocklist)
        self.assertIs(ips.engine, self.state.engine)
        with mock.patch.object(api_main, "SimulatedBlocklist", wraps=SimulatedBlocklist) as created, \
                mock.patch.object(api_main, "SimulatedIPS", wraps=SimulatedIPS) as created_ips:
            self.process(ATTACK, "192.0.2.4")
            self.process_batch([{"features": ATTACK, "source_ip": "192.0.2.5"}])
            self.blocklist()
        created.assert_not_called()
        created_ips.assert_not_called()
        self.assertIs(self.state.blocklist, blocklist)
        self.assertEqual({e["ip"] for e in self.blocklist()["entries"]}, {"192.0.2.4", "192.0.2.5"})

    def test_separate_apps_and_dashboard_have_separate_blocklists(self):
        self.process(ATTACK, "192.0.2.6")
        with TestClient(create_app(self.settings)) as other:
            self.assertEqual(other.get("/ips/blocklist").json()["active_count"], 0)
        self.assertEqual(self.blocklist()["active_count"], 1)
        backend_sources = "\n".join(p.read_text(encoding="utf-8")
                                    for p in (PROJECT_ROOT / "backend").rglob("*.py"))
        dashboard_sources = "\n".join(p.read_text(encoding="utf-8")
                                      for p in (PROJECT_ROOT / "dashboard").rglob("*.py"))
        self.assertNotRegex(backend_sources, r"(?m)^\s*(import|from)\s+dashboard\b")
        self.assertNotRegex(dashboard_sources, r"(?m)^\s*(import|from)\s+backend\b")


class TestBlocklistExpiry(ApiCase):
    blocklist_config = BlocklistConfig(block_duration_seconds=60)
    use_clock = True

    def test_expired_entries_follow_day9_semantics(self):
        first = self.process(ATTACK, "192.0.2.7").json()["outcome"]
        self.assertEqual(first["block_entry"]["expires_at"], "2026-01-01T12:01:00Z")
        self.clock.advance(59)
        self.assertEqual(self.blocklist()["active_count"], 1)
        self.assertEqual(self.process(BENIGN, "192.0.2.7").json()["outcome"]["enforcement"],
                         "BLOCKED_BY_EXISTING_RULE")
        self.clock.advance(1)                                   # now == expires_at -> expired
        body = self.blocklist()
        self.assertEqual((body["active_count"], body["entries"]), (0, []))
        self.assertEqual(body["as_of"], "2026-01-01T12:01:00Z")
        self.assertEqual(self.process(BENIGN, "192.0.2.7").json()["outcome"]["enforcement"], "POLICY_ALLOW")
        renewed = self.process(ATTACK, "192.0.2.7").json()["outcome"]
        self.assertEqual(renewed["enforcement"], "NEW_BLOCK")
        self.assertEqual(renewed["block_entry"]["trigger_count"], 1)


# ----------------------------------------------------------------------
# POST /events/log
# ----------------------------------------------------------------------
class TestEventLogging(ApiCase):
    def test_log_single_run(self):
        run_id = self.process(ATTACK, "192.0.2.10", "one").json()["run_id"]
        self.assertEqual(_event_rows(self.db_path), [])
        response = self.log(run_id)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["run_id"], body["events_written"], body["logged"]), (run_id, 1, True))
        rows = _event_rows(self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["batch_id"], body["batch_id"])
        self.assertEqual((rows[0]["record_id"], rows[0]["source_ip"], rows[0]["enforcement"]),
                         ("one", "192.0.2.10", "NEW_BLOCK"))
        self.assertEqual(self.state.run_cache.get(run_id).batch_id, body["batch_id"])

    def test_log_batch_run_exact_events(self):
        records = [{"features": r, "source_ip": f"198.51.100.{i + 1}" if i % 5 else None, "record_id": i}
                   for i, r in enumerate(RECORDS)]
        processed = self.process_batch(records).json()
        body = self.log(processed["run_id"]).json()
        self.assertEqual(body["events_written"], 50)
        rows = _event_rows(self.db_path)
        self.assertEqual(len(rows), 50)
        self.assertEqual({row["batch_id"] for row in rows}, {body["batch_id"]})
        with SQLiteEventStore(self.db_path) as store:
            self.assertEqual(store.count_events(batch_id=body["batch_id"]), 50)
        by_position = sorted(rows, key=lambda row: row["position"])
        self.assertEqual([row["record_id"] for row in by_position], list(range(50)))
        self.assertEqual([row["final_action"] for row in by_position],
                         [o["final_action"] for o in processed["outcomes"]])
        self.assertEqual([row["enforcement"] for row in by_position],
                         [o["enforcement"] for o in processed["outcomes"]])

    def test_duplicate_logging_returns_409_with_existing_batch_id(self):
        run_id = self.process(ATTACK, "192.0.2.11").json()["run_id"]
        batch_id = self.log(run_id).json()["batch_id"]
        for _ in range(2):
            error = self.assert_error(self.log(run_id), 409, "already_logged")
            self.assertEqual(error["details"], {"run_id": run_id, "batch_id": batch_id})
        self.assertEqual(len(_event_rows(self.db_path)), 1)

    def test_unknown_run_returns_404_without_writing(self):
        for run_id in ("0" * 32, "unknown"):
            error = self.assert_error(self.log(run_id), 404, "run_not_found")
            self.assertEqual(error["details"], {"run_id": run_id})
        self.assertFalse(self.db_path.exists())

    def test_malformed_log_requests(self):
        for body in ({}, {"run_id": None}, {"run_id": 5}, {"run_id": ""}, {"run_id": "x" * 65},
                     {"run_id": "a", "extra": 1}):
            with self.subTest(body=body):
                self.assert_error(self.client.post("/events/log", json=body), 422, "invalid_request")

    def test_database_failure_returns_503_and_stays_retryable(self):
        missing_folder = self.tmp / "not-created-yet"
        self.client.app.state.settings = ApiSettings(db_path=missing_folder / "events.db")
        run_id = self.process(ATTACK, "192.0.2.12").json()["run_id"]
        blocklist_before = self.blocklist()["entries"]
        with self.assertLogs("aiips.api", level="ERROR"):
            error = self.assert_error(self.log(run_id), 503, "event_store_unavailable")
        self.assertEqual(error["details"], {"run_id": run_id, "retryable": True})
        self.assertNotIn("not-created-yet", str(error))
        run = self.state.run_cache.get(run_id)
        self.assertFalse(run.logged)
        self.assertIn(run_id, self.state.run_cache)
        # enforcement is not undone by the logging failure
        self.assertEqual(self.blocklist()["entries"], blocklist_before)
        missing_folder.mkdir()
        retry = self.log(run_id)
        self.assertEqual(retry.status_code, 200)
        self.assertEqual(len(_event_rows(missing_folder / "events.db")), 1)
        self.assert_error(self.log(run_id), 409, "already_logged")

    def test_sqlite_error_during_write_is_retryable(self):
        run_id = self.process_batch([{"features": ATTACK, "source_ip": "192.0.2.13"},
                                     {"features": BENIGN, "source_ip": "192.0.2.14"}]).json()["run_id"]
        with mock.patch.object(SQLiteEventStore, "insert_events",
                               side_effect=EventStoreError("disk full at C:\\secret\\path")), \
                self.assertLogs("aiips.api", level="ERROR"):
            response = self.log(run_id)
        self.assert_error(response, 503, "event_store_unavailable")
        self.assertNotIn("secret", response.text)
        self.assertFalse(self.state.run_cache.get(run_id).logged)
        self.assertEqual(_event_rows(self.db_path), [])
        self.assertEqual(self.log(run_id).json()["events_written"], 2)
        self.assertEqual(len(_event_rows(self.db_path)), 2)

    def test_unexpected_logging_error_is_500_and_retryable(self):
        run_id = self.process(BENIGN, "192.0.2.15").json()["run_id"]
        with mock.patch("src.database.event_store.SQLiteEventStore.log_outcomes",
                        side_effect=RuntimeError("boom")), self.assertLogs("aiips.api", level="ERROR"):
            self.assert_error(self.log(run_id), 500, "internal_error")
        self.assertFalse(self.state.run_cache.get(run_id).logged)
        self.assertFalse(self.state.lock.locked())
        self.assertEqual(self.log(run_id).status_code, 200)

    def test_concurrent_duplicate_logging_writes_once(self):
        run_id = self.process_batch([{"features": ATTACK, "source_ip": "192.0.2.16"},
                                     {"features": BENIGN}]).json()["run_id"]
        original = SQLiteEventStore.log_outcomes
        writes = []

        def slow_log(store, outcomes):
            writes.append(1)
            time.sleep(0.3)                      # widen the race window
            return original(store, outcomes)

        responses = []
        with mock.patch.object(SQLiteEventStore, "log_outcomes", slow_log):
            threads = [threading.Thread(target=lambda: responses.append(self.log(run_id))) for _ in range(5)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        statuses = sorted(r.status_code for r in responses)
        self.assertEqual(statuses, [200, 409, 409, 409, 409])
        self.assertEqual(len(writes), 1)
        batch_id = next(r.json()["batch_id"] for r in responses if r.status_code == 200)
        for response in responses:
            if response.status_code == 409:
                self.assertEqual(response.json()["error"]["details"]["batch_id"], batch_id)
        rows = _event_rows(self.db_path)
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["batch_id"] for row in rows}, {batch_id})

    def test_logging_does_not_change_enforcement_state(self):
        run_id = self.process_batch([{"features": ATTACK, "source_ip": "192.0.2.17"},
                                     {"features": BENIGN, "source_ip": "192.0.2.17"}]).json()["run_id"]
        before = self.blocklist()["entries"]
        with mock.patch.object(SimulatedBlocklist, "apply_record") as apply_record, \
                mock.patch.object(self.state.engine, "predict") as predict:
            self.assertEqual(self.log(run_id).status_code, 200)
        apply_record.assert_not_called()
        predict.assert_not_called()
        self.assertEqual(self.blocklist()["entries"], before)

    def test_never_uses_project_database(self):
        self.assertNotEqual(self.state.settings.db_path.resolve(), Path(DEFAULT_DB_PATH).resolve())


class TestRunCacheEviction(ApiCase):
    run_cache_size = 3

    def test_eviction_is_fifo_and_evicted_runs_return_404(self):
        ids = [self.process(BENIGN, "192.0.2.20", i).json()["run_id"] for i in range(3)]
        self.assertEqual(self.log(ids[1]).status_code, 200)          # logging does not reorder
        self.assertEqual(self.state.run_cache.run_ids(), ids)
        newer = [self.process(BENIGN, "192.0.2.21", 10 + i).json()["run_id"] for i in range(2)]
        self.assertEqual(self.state.run_cache.run_ids(), [ids[2]] + newer)
        self.assert_error(self.log(ids[0]), 404, "run_not_found")    # evicted, never logged
        self.assert_error(self.log(ids[1]), 404, "run_not_found")    # evicted after logging
        self.assertEqual(len(_event_rows(self.db_path)), 1)          # nothing extra written
        self.assertEqual(self.log(ids[2]).status_code, 200)

    def test_failed_logging_does_not_evict_or_mark(self):
        ids = [self.process(BENIGN, "192.0.2.22").json()["run_id"] for _ in range(3)]
        self.client.app.state.settings = ApiSettings(db_path=self.tmp / "missing" / "events.db")
        with self.assertLogs("aiips.api", level="ERROR"):
            self.assert_error(self.log(ids[0]), 503, "event_store_unavailable")
        self.assertEqual(self.state.run_cache.run_ids(), ids)
        self.assertFalse(any(self.state.run_cache.get(i).logged for i in ids))


class TestRunCacheUnit(unittest.TestCase):
    def test_capacity_and_order(self):
        cache = RunCache(2)
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        a = cache.add("single", ["o1"], now)
        b = cache.add("batch", ["o2", "o3"], now)
        cache.mark_logged(a.run_id, "batch-a")
        c = cache.add("single", ["o4"], now)
        self.assertEqual(cache.run_ids(), [b.run_id, c.run_id])
        self.assertIsNone(cache.get(a.run_id))
        self.assertEqual(len({a.run_id, b.run_id, c.run_id}), 3)

    def test_validation(self):
        for capacity in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                RunCache(capacity)
        cache = RunCache(1)
        with self.assertRaises(ValueError):
            cache.add("single", [], None)
        with self.assertRaises(ValueError):
            cache.add("other", ["o"], None)
        run = cache.add("single", ["o"], None)
        cache.mark_logged(run.run_id, "b1")
        with self.assertRaises(RuntimeError):
            cache.mark_logged(run.run_id, "b2")
        self.assertEqual(run.batch_id, "b1")


# ----------------------------------------------------------------------
# Stage 13.4 - total-outcome limit of the run cache
# ----------------------------------------------------------------------
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class TestRunCacheOutcomeLimit(unittest.TestCase):

    def fill(self, cache, sizes):
        return [cache.add("batch", [f"o{i}"] * size, NOW).run_id for i, size in enumerate(sizes)]

    def assertConsistent(self, cache):
        self.assertEqual(cache.outcome_count, sum(len(cache.get(r).outcomes) for r in cache.run_ids()))
        self.assertLessEqual(cache.outcome_count, cache.max_outcomes)
        self.assertLessEqual(len(cache), cache.capacity)

    def test_defaults(self):
        cache = RunCache(200)
        self.assertEqual((cache.capacity, cache.max_outcomes, cache.outcome_count), (200, 10_000, 0))

    def test_200_run_limit(self):
        cache = RunCache(200, 10_000)
        ids = self.fill(cache, [1] * 201)
        self.assertEqual(cache.run_ids(), ids[1:])                  # only the oldest was evicted
        self.assertEqual(len(cache), 200)
        self.assertIsNone(cache.get(ids[0]))
        self.assertConsistent(cache)

    def test_10000_outcome_limit_and_exact_boundary(self):
        cache = RunCache(200, 10_000)
        ids = self.fill(cache, [1_000] * 10)                        # exactly 10,000: nothing evicted
        self.assertEqual((len(cache), cache.outcome_count), (10, 10_000))
        new = cache.add("single", ["x"], NOW).run_id                 # 10,001 -> oldest run goes
        self.assertEqual(cache.run_ids(), ids[1:] + [new])
        self.assertEqual(cache.outcome_count, 9_001)
        self.assertConsistent(cache)

    def test_either_limit_triggers_fifo_eviction(self):
        by_runs = RunCache(3, 1_000)
        ids = self.fill(by_runs, [1, 1, 1, 1])                       # run limit first
        self.assertEqual(by_runs.run_ids(), ids[1:])
        by_outcomes = RunCache(200, 10)
        ids = self.fill(by_outcomes, [4, 4, 4])                      # outcome limit first
        self.assertEqual(by_outcomes.run_ids(), ids[1:])
        self.assertEqual(by_outcomes.outcome_count, 8)

    def test_several_oldest_runs_are_evicted_when_needed(self):
        cache = RunCache(200, 1_000)
        ids = self.fill(cache, [400, 300, 300])
        new = cache.add("batch", ["n"] * 500, NOW).run_id            # needs 400 AND 300 removed
        self.assertEqual(cache.run_ids(), [ids[2], new])
        self.assertEqual(cache.outcome_count, 800)
        everything = cache.add("batch", ["m"] * 1_000, NOW).run_id   # exactly the cap: all others go
        self.assertEqual(cache.run_ids(), [everything])
        self.assertConsistent(cache)

    def test_oversized_run_is_refused_without_evicting_anything(self):
        cache = RunCache(200, 1_000)
        ids = self.fill(cache, [10, 20])
        with self.assertRaises(OversizedRunError):
            cache.add("batch", ["o"] * 1_001, NOW)
        self.assertEqual(cache.run_ids(), ids)                       # nothing evicted, nothing stored
        self.assertEqual(cache.outcome_count, 30)
        self.assertTrue(issubclass(OversizedRunError, ValueError))

    def test_lookup_and_marking_after_eviction(self):
        cache = RunCache(200, 2)
        first = cache.add("single", ["a"], NOW)
        cache.mark_logged(first.run_id, "batch-1")
        second = cache.add("single", ["b"], NOW)
        third = cache.add("single", ["c"], NOW)                      # evicts the (logged) first run
        self.assertIsNone(cache.get(first.run_id))
        self.assertNotIn(first.run_id, cache)
        with self.assertRaises(KeyError):
            cache.mark_logged(first.run_id, "again")
        self.assertIs(cache.get(second.run_id), second)
        self.assertIs(cache.get(third.run_id), third)
        self.assertFalse(second.logged)

    def test_invalid_limits_are_rejected(self):
        for value in (0, -1, True, 1.5, "10", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RunCache(200, value)


class TestOutcomeLimitSettings(unittest.TestCase):

    def test_default_and_environment(self):
        from backend.app.config import DEFAULT_RUN_CACHE_MAX_OUTCOMES, ENV_VARIABLES
        self.assertEqual(ApiSettings().run_cache_max_outcomes, DEFAULT_RUN_CACHE_MAX_OUTCOMES)
        self.assertEqual(DEFAULT_RUN_CACHE_MAX_OUTCOMES, 10_000)
        self.assertEqual(ApiSettings().max_batch_size, 1_000)        # request limit unchanged
        variable = ENV_VARIABLES["run_cache_max_outcomes"]
        self.assertEqual(variable, "AIIPS_RUN_CACHE_MAX_OUTCOMES")
        self.assertEqual(ApiSettings.from_env({variable: " 5000 "}).run_cache_max_outcomes, 5_000)
        for raw in ("-1", "0", "abc", "2.5"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    ApiSettings.from_env({variable: raw})

    def test_limit_must_hold_a_full_batch(self):
        self.assertEqual(ApiSettings(run_cache_max_outcomes=1_000).run_cache_max_outcomes, 1_000)   # boundary
        with self.assertRaisesRegex(ValueError, "at least max_batch_size"):
            ApiSettings(run_cache_max_outcomes=999)
        with self.assertRaises(ValueError):
            ApiSettings(max_batch_size=10_000, run_cache_max_outcomes=9_999)
        for value in (True, 1.0, "10000"):
            with self.assertRaises(ValueError):
                ApiSettings(run_cache_max_outcomes=value)

    def test_app_uses_the_configured_limits(self):
        with TestClient(create_app(ApiSettings(run_cache_size=7, run_cache_max_outcomes=1_234))) as client:
            cache = client.app.state.run_cache
            self.assertEqual((cache.capacity, cache.max_outcomes), (7, 1_234))
        with TestClient(create_app(ApiSettings())) as client:
            cache = client.app.state.run_cache
            self.assertEqual((cache.capacity, cache.max_outcomes), (200, 10_000))


class TestRunCacheOutcomeEvictionThroughTheApi(ApiCase):
    run_cache_max_outcomes = 6
    max_batch_size = 3

    def batch(self, ip, first_id):
        return self.process_batch([{"features": BENIGN, "source_ip": ip, "record_id": first_id + i}
                                   for i in range(3)]).json()["run_id"]

    def test_outcome_limit_evicts_oldest_runs_and_evicted_runs_cannot_be_logged(self):
        a = self.batch("192.0.2.30", 0)
        b = self.batch("192.0.2.31", 10)
        self.assertEqual((self.state.run_cache.run_ids(), self.state.run_cache.outcome_count), ([a, b], 6))
        c = self.batch("192.0.2.32", 20)                              # 9 > 6: the oldest run goes
        self.assertEqual(self.state.run_cache.run_ids(), [b, c])
        self.assert_error(self.log(a), 404, "run_not_found")          # evicted before logging: lost
        self.assertEqual(_event_rows(self.db_path), [])
        first = self.log(b)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["events_written"], 3)
        duplicate = self.log(b)                                       # duplicate protection kept
        self.assert_error(duplicate, 409, "already_logged")
        self.assertEqual(duplicate.json()["error"]["details"]["batch_id"], first.json()["batch_id"])
        single = self.process(BENIGN, "192.0.2.33", "s").json()["run_id"]   # 7 > 6: b goes
        self.assertEqual(self.state.run_cache.run_ids(), [c, single])
        self.assert_error(self.log(b), 404, "run_not_found")          # evicted after logging
        self.assertEqual(self.log(c).status_code, 200)
        rows = _event_rows(self.db_path)
        self.assertEqual(sorted(r["record_id"] for r in rows), [10, 11, 12, 20, 21, 22])

    def test_existing_batch_limit_is_unchanged(self):
        response = self.process_batch([{"features": BENIGN, "source_ip": "192.0.2.34"}] * 4)
        self.assert_error(response, 422, "batch_too_large")
        self.assertEqual(len(self.state.run_cache), 0)


# ----------------------------------------------------------------------
# Lock and lifecycle
# ----------------------------------------------------------------------
class TestLockAndLifecycle(ApiCase):
    def test_all_shared_operations_use_the_app_lock(self):
        lock = RecordingLock()
        self.client.app.state.lock = lock
        held = []
        engine, ips = self.state.engine, self.state.ips

        def checked(method):
            def call(*args, **kwargs):
                held.append(lock.locked())
                return method(*args, **kwargs)
            return call

        original_log = SQLiteEventStore.log_outcomes
        with mock.patch.object(engine, "prepare_features", side_effect=checked(engine.prepare_features)), \
                mock.patch.object(ips, "process", side_effect=checked(ips.process)), \
                mock.patch.object(self.state.blocklist, "entries", side_effect=checked(self.state.blocklist.entries)), \
                mock.patch.object(SQLiteEventStore, "log_outcomes",
                                  lambda store, outcomes: (held.append(lock.locked()),
                                                           original_log(store, outcomes))[1]):
            run_id = self.process(ATTACK, "192.0.2.30").json()["run_id"]
            self.process_batch([{"features": BENIGN, "source_ip": "192.0.2.31"}])
            self.blocklist()
            self.log(run_id)
            self.log(run_id)                                      # 409 path
            self.log("unknown")                                   # 404 path
        self.assertEqual(lock.acquired, 6)
        self.assertGreaterEqual(len(held), 5)
        self.assertTrue(all(held))
        self.assertFalse(lock.locked())

    def test_model_loaded_once(self):
        with mock.patch.object(api_main, "PredictionEngine", wraps=PredictionEngine) as engine_cls, \
                TestClient(create_app(self.settings)) as client:
            for i in range(3):
                client.post("/ips/process", json={"features": BENIGN, "source_ip": "192.0.2.40"})
                client.post("/ips/process/batch", json={"records": [{"features": ATTACK, "source_ip": "192.0.2.41"}]})
            self.assertIs(client.app.state.ips.engine, client.app.state.engine)
        self.assertEqual(engine_cls.call_count, 1)

    def test_concurrent_processing_is_consistent(self):
        """8 clients block the same address at once: exactly one NEW_BLOCK."""
        results = []

        def worker():
            results.append(self.process(ATTACK, "192.0.2.50").json()["outcome"]["enforcement"])

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(results), ["BLOCKED_BY_EXISTING_RULE"] * 7 + ["NEW_BLOCK"])
        entry = self.blocklist()["entries"][0]
        self.assertEqual((entry["trigger_count"], entry["dropped_count"]), (8, 7))
        self.assertEqual(len(self.state.run_cache), 8)

    def test_existing_endpoints_still_work(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/model/info").status_code, 200)
        self.assertEqual(self.client.post("/predict", json={"features": BENIGN}).status_code, 200)
        self.assertEqual(self.client.post("/predict/batch", json={"records": [{"features": BENIGN}]}).status_code, 200)
        self.assertEqual(self.blocklist()["active_count"], 0)    # /predict never enforces
        self.assertEqual(len(self.state.run_cache), 0)           # nor creates runs
        endpoints = self.client.get("/").json()["endpoints"]
        for endpoint in ("POST /ips/process", "POST /ips/process/batch", "GET /ips/blocklist", "POST /events/log"):
            self.assertIn(endpoint, endpoints)

    def test_checksum_unchanged(self):
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), EXPECTED_SHA)


if __name__ == "__main__":
    unittest.main()
