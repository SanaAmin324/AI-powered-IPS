"""End-to-end integration tests (Day 13, stage 13.4).

These tests connect the REAL components - the Day 7 PredictionEngine, Day 8
policy, Day 9 SimulatedIPS, Day 10 event store, the Day 11 dashboard services
and the Day 12 FastAPI app - using only the existing fixture
(tests/fixtures/sample_flows.csv), documentation IP addresses and temporary
folders. Nothing is written to the project's logs/ or models/ folders, and
every model fit() is patched to fail for the whole module.

Interface contracts that differ ON PURPOSE (and are tested as such):
* An invalid feature value rejects the whole request in both interfaces, but
  with different formats: the dashboard raises CSVValidationError (CSV line
  numbers), the API answers HTTP 422 invalid_features (record indexes).
* A missing number is an EMPTY CSV cell in the dashboard and JSON null in the
  API. The JSON empty string "" is rejected by the API (it is text, not a
  missing number). Both missing forms give identical results.
* Each dashboard session has its own blocklist; the API has one shared
  blocklist. They never affect each other.
"""

import math
import sqlite3
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from backend.app.config import ApiSettings
from backend.app.main import create_app
from dashboard import services as sv
from src.database.event_store import EventStoreError, SQLiteEventStore
from src.ml.prediction_engine import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, PredictionEngine, sha256_of_file
from src.security.ips_simulator import Enforcement, SimulatedIPS
from src.security.threat_assessment import Action, assess_records, decide

warnings.filterwarnings("ignore", category=DeprecationWarning)   # harmless TestClient/Starlette notice

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "sample_flows.csv"
EXPECTED_SHA = "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143"

_RAW = pd.read_csv(FIXTURE)
FEATURES = _RAW.drop(columns=[c for c in _RAW.columns if c.startswith("_")])
EXPECTED_CLASS = _RAW["_expected_class"].tolist()

_PATCHES = []
_MODEL_STATE = {}


def setUpModule():
    """Every fit() fails for the whole module, and the model file is fingerprinted."""
    _MODEL_STATE["sha"] = sha256_of_file(DEFAULT_MODEL_PATH)
    _MODEL_STATE["mtime"] = DEFAULT_MODEL_PATH.stat().st_mtime_ns
    _MODEL_STATE["logs"] = sorted(p.name for p in (ROOT / "logs").iterdir())
    refuse = mock.Mock(side_effect=AssertionError("integration tests must never train a model"))
    for target in (Pipeline, RandomForestClassifier, SimpleImputer):
        patch = mock.patch.object(target, "fit", refuse)
        patch.start()
        _PATCHES.append(patch)
    _MODEL_STATE["refuse"] = refuse


def tearDownModule():
    for patch in _PATCHES:
        patch.stop()
    _MODEL_STATE["refuse"].assert_not_called()
    assert sha256_of_file(DEFAULT_MODEL_PATH) == EXPECTED_SHA == _MODEL_STATE["sha"]
    assert DEFAULT_MODEL_PATH.stat().st_mtime_ns == _MODEL_STATE["mtime"]
    assert sorted(p.name for p in (ROOT / "logs").iterdir()) == _MODEL_STATE["logs"]   # nothing left


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def json_value(value):
    """NaN -> null, +/-inf -> "Infinity" text (strict JSON has no NaN/inf)."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, float) and math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def json_features(frame):
    return [{k: json_value(v) for k, v in row.items()} for row in frame.to_dict("records")]


def api_records(frame, ips=None, ids=None):
    records = []
    for i, features in enumerate(json_features(frame)):
        record = {"features": features}
        if ips is not None and ips[i] is not None:
            record["source_ip"] = ips[i]
        if ids is not None:
            record["record_id"] = ids[i]
        records.append(record)
    return records


class IntegrationCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        decisions = assess_records(cls.engine, FEATURES)
        cls.block_row = next(i for i, d in enumerate(decisions) if d.action is Action.BLOCK)
        cls.allow_row = next(i for i, d in enumerate(decisions) if d.action is Action.ALLOW)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.api_db = cls.dir / "api-events.db"
        cls.client = TestClient(create_app(ApiSettings(db_path=cls.api_db)), raise_server_exceptions=False)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.tmp.cleanup()

    def rows(self, *positions):
        return FEATURES.iloc[list(positions)].reset_index(drop=True)

    def api_blocklist(self):
        return {entry["ip"]: entry for entry in self.client.get("/ips/blocklist").json()["entries"]}


# ----------------------------------------------------------------------------
# 1. Prediction -> threat assessment -> simulated IPS
# ----------------------------------------------------------------------------
class TestPredictionToEnforcement(IntegrationCase):

    def test_valid_records_give_consistent_predictions_decisions_and_enforcement(self):
        predictions = self.engine.predict(FEATURES)
        self.assertEqual(predictions["predicted_class"].tolist(), EXPECTED_CLASS)
        decisions = assess_records(self.engine, FEATURES)
        for (_, row), decision in zip(predictions.iterrows(), decisions):
            direct = decide(row.to_dict())
            self.assertEqual((direct.action, direct.primary_reason, direct.warning_flags, direct.priority),
                             (decision.action, decision.primary_reason, decision.warning_flags, decision.priority))
        ips = list(sv.unique_documentation_ips(len(FEATURES)))
        outcomes = SimulatedIPS(self.engine).process(FEATURES, ips)
        self.assertEqual({d.action for d in decisions}, set(Action))        # all three paths exercised
        expected_code = {Action.BLOCK: Enforcement.NEW_BLOCK, Action.ALLOW: Enforcement.POLICY_ALLOW,
                         Action.REVIEW: Enforcement.POLICY_REVIEW}
        for outcome, decision in zip(outcomes, decisions):
            self.assertEqual(outcome.policy_decision.action, decision.action)
            self.assertEqual(outcome.final_action, decision.action)           # unique valid IPs
            self.assertEqual(outcome.enforcement, expected_code[decision.action])

    def test_masked_record_cannot_become_allow_on_any_path(self):
        allow = FEATURES.iloc[self.allow_row].to_dict()
        short = {k: v for k, v in allow.items() if k != "Flow Duration"}
        # library (Day 7 engine fix): the short record is INVALID_INPUT -> REVIEW, never ALLOW
        outcomes = SimulatedIPS(self.engine).process([allow, short], ["192.0.2.101", "192.0.2.102"])
        self.assertEqual(outcomes[0].final_action, Action.ALLOW)
        self.assertEqual(outcomes[1].policy_decision.primary_reason, "INVALID_INPUT")
        self.assertEqual(outcomes[1].final_action, Action.REVIEW)
        # API: the whole request is rejected before any processing
        before = self.api_blocklist()
        records = [{"features": json_features(pd.DataFrame([allow]))[0], "source_ip": "192.0.2.103"},
                   {"features": {k: json_value(v) for k, v in short.items()}, "source_ip": "192.0.2.104"}]
        response = self.client.post("/ips/process/batch", json={"records": records})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "invalid_features")
        self.assertEqual([r["index"] for r in response.json()["error"]["details"]["records"]], [1])
        self.assertEqual(self.api_blocklist(), before)
        # dashboard: a truncated CSV row (the CSV form of a missing feature) is rejected
        lines = csv_bytes(self.rows(self.allow_row, self.block_row)).decode().splitlines()
        lines[1] = ",".join(lines[1].split(",")[:-1])
        with self.assertRaisesRegex(sv.CSVValidationError, "line 2 has 76 field"):
            sv.validate_csv(("\n".join(lines) + "\n").encode(), self.engine.feature_columns, engine=self.engine)

    def test_invalid_source_ips_are_never_allowed_or_blocked(self):
        bad_ips = ["not-an-ip", None, "10.0.0.0/8", "0.0.0.0"]
        frame = self.rows(*([self.block_row] * 2 + [self.allow_row] * 2))
        expected = [Enforcement.BLOCK_NOT_ENFORCED_INVALID_IP] * 2 + [Enforcement.NO_VALID_SOURCE_IP] * 2
        # library
        ips = SimulatedIPS(self.engine)
        outcomes = ips.process(frame, bad_ips)
        self.assertEqual([o.enforcement for o in outcomes], expected)
        self.assertEqual({o.final_action for o in outcomes}, {Action.REVIEW})
        self.assertEqual(len(ips.blocklist), 0)
        # dashboard (CSV source_ip column; an empty cell is a missing IP)
        session = sv.create_session_ips(self.engine)
        prepared = sv.validate_csv(csv_bytes(frame.assign(source_ip=bad_ips)), self.engine.feature_columns,
                                   engine=self.engine)
        dashboard = sv.process_batch(session, prepared).outcomes
        self.assertEqual([o.enforcement for o in dashboard], expected)
        self.assertEqual(len(session.blocklist), 0)
        # API
        before = self.api_blocklist()
        response = self.client.post("/ips/process/batch", json={"records": api_records(frame, bad_ips)})
        self.assertEqual(response.status_code, 200)
        self.assertEqual([o["enforcement"] for o in response.json()["outcomes"]], expected)
        self.assertEqual({o["final_action"] for o in response.json()["outcomes"]}, {"REVIEW"})
        self.assertEqual(self.api_blocklist(), before)

    def test_existing_block_is_enforced_in_library_dashboard_and_api(self):
        frame = self.rows(self.block_row, self.allow_row)
        expected = [Enforcement.NEW_BLOCK, Enforcement.BLOCKED_BY_EXISTING_RULE]
        library = SimulatedIPS(self.engine).process(frame, ["192.0.2.110"] * 2)
        self.assertEqual([o.enforcement for o in library], expected)
        self.assertEqual(library[1].policy_decision.action, Action.ALLOW)     # evidence kept
        session = sv.create_session_ips(self.engine)
        prepared = sv.validate_csv(csv_bytes(frame.assign(source_ip=["192.0.2.111"] * 2)),
                                   self.engine.feature_columns, engine=self.engine)
        self.assertEqual([o.enforcement for o in sv.process_batch(session, prepared).outcomes], expected)
        later = sv.validate_csv(csv_bytes(self.rows(self.allow_row).assign(source_ip=["192.0.2.111"])),
                                self.engine.feature_columns, engine=self.engine)
        self.assertEqual(sv.process_batch(session, later).outcomes[0].enforcement,
                         Enforcement.BLOCKED_BY_EXISTING_RULE)                    # across batches
        response = self.client.post("/ips/process/batch",
                                    json={"records": api_records(frame, ["192.0.2.112"] * 2)})
        self.assertEqual([o["enforcement"] for o in response.json()["outcomes"]], expected)
        single = self.client.post("/ips/process", json={"features": json_features(self.rows(self.allow_row))[0],
                                                        "source_ip": "192.0.2.112"})
        self.assertEqual(single.json()["outcome"]["enforcement"], Enforcement.BLOCKED_BY_EXISTING_RULE)
        # separate blocklists: the dashboard session never saw the API's block, and vice versa
        self.assertNotIn("192.0.2.112", [e.ip for e in session.blocklist.entries()])
        self.assertNotIn("192.0.2.111", self.api_blocklist())


# ----------------------------------------------------------------------------
# 2. Dashboard / API parity
# ----------------------------------------------------------------------------
class TestDashboardApiParity(IntegrationCase):

    def test_fixture_includes_missing_and_infinite_values(self):
        values = FEATURES.to_numpy(dtype=float)
        self.assertTrue(pd.isna(values).any())                                  # empty CSV cells
        self.assertTrue((values == float("inf")).any())

    def test_same_records_give_the_same_predictions_and_decisions(self):
        prepared = sv.validate_csv(csv_bytes(FEATURES), self.engine.feature_columns,
                                   synthetic_ip_mode="unique", engine=self.engine)
        ips = list(prepared.source_ips)
        dashboard = sv.process_batch(sv.create_session_ips(self.engine), prepared).outcomes
        # use a fresh API app so the shared API blocklist starts empty, like the new dashboard session
        with TestClient(create_app(ApiSettings(db_path=self.dir / "parity.db"))) as client:
            response = client.post("/ips/process/batch", json={"records": api_records(FEATURES, ips)})
            predict = client.post("/predict/batch", json={"records": [{"features": f} for f in
                                                                     json_features(FEATURES)]})
        self.assertEqual(response.status_code, 200)
        api = response.json()["outcomes"]
        self.assertEqual(len(api), len(dashboard))
        for outcome, other in zip(dashboard, api):
            decision, policy = outcome.policy_decision, other["policy_decision"]
            self.assertEqual(decision.predicted_class, policy["predicted_class"])
            self.assertEqual(decision.binary_label, policy["binary_label"])
            self.assertEqual(decision.malicious_score, policy["malicious_score"])          # exactly equal
            self.assertEqual(decision.predicted_class_score, policy["predicted_class_score"])
            self.assertEqual(decision.imputed_feature_count, policy["imputed_feature_count"])
            self.assertEqual(decision.action.value, policy["action"])
            self.assertEqual(decision.primary_reason, policy["primary_reason"])
            self.assertEqual(list(decision.warning_flags), policy["warning_flags"])
            self.assertEqual(decision.priority, policy["priority"])
            self.assertEqual(decision.explanation, policy["explanation"])
            self.assertEqual(outcome.final_action.value, other["final_action"])
            self.assertEqual(outcome.enforcement, other["enforcement"])
            self.assertEqual(outcome.source_ip, other["source_ip"])
        engine = self.engine.predict(FEATURES)
        for (_, row), result in zip(engine.iterrows(), predict.json()["results"]):
            self.assertEqual(result["prediction"]["predicted_class"], row["predicted_class"])
            self.assertEqual(result["prediction"]["malicious_probability"], row["malicious_probability"])

    def test_missing_number_forms_are_equivalent(self):
        frame = self.rows(self.allow_row).astype(object)
        frame.loc[0, "Flow Duration"] = None                                    # empty CSV cell / JSON null
        dashboard = sv.process_batch(sv.create_session_ips(self.engine), sv.validate_csv(
            csv_bytes(frame), self.engine.feature_columns, engine=self.engine)).outcomes[0].policy_decision
        api = self.client.post("/predict", json={"features": json_features(frame)[0]}).json()["prediction"]
        self.assertEqual(dashboard.imputed_feature_count, 1)
        self.assertEqual((dashboard.predicted_class, dashboard.malicious_score, dashboard.imputed_feature_count),
                         (api["predicted_class"], api["malicious_probability"], api["imputed_feature_count"]))
        # the JSON empty STRING is text, not a missing number: the API rejects it
        features = {**json_features(frame)[0], "Flow Duration": ""}
        self.assertEqual(self.client.post("/predict", json={"features": features}).status_code, 422)

    def test_invalid_values_are_rejected_by_both_with_different_formats(self):
        frame = self.rows(self.block_row, self.allow_row).astype(object)
        frame.loc[1, "Flow Duration"] = "NA"
        session = sv.create_session_ips(self.engine)
        with self.assertRaisesRegex(sv.CSVValidationError, r"line 3: 'Flow Duration'.*Nothing was processed"):
            sv.validate_csv(csv_bytes(frame), self.engine.feature_columns, engine=self.engine)
        self.assertEqual(len(session.blocklist), 0)
        before = self.api_blocklist()
        runs_before = len(self.client.app.state.run_cache)
        response = self.client.post("/ips/process/batch",
                                    json={"records": api_records(frame, ["192.0.2.120"] * 2)})
        self.assertEqual(response.status_code, 422)
        details = response.json()["error"]["details"]
        self.assertEqual((details["invalid_count"], details["records"][0]["index"]), (1, 1))
        self.assertEqual(details["records"][0]["features"], ["Flow Duration"])
        self.assertNotIn('"NA"', response.text)                                  # value never echoed
        self.assertEqual(self.api_blocklist(), before)                           # BLOCK record not enforced
        self.assertEqual(len(self.client.app.state.run_cache), runs_before)


# ----------------------------------------------------------------------------
# 3. Event logging (explicit, exact, duplicate-safe, atomic)
# ----------------------------------------------------------------------------
def stored_events(path):
    with SQLiteEventStore(path) as store:
        return sorted(store.query_events(limit=10_000), key=lambda e: (e["batch_id"], e["position"]))


def fail_inserts_at_position(path, position):
    """Make the (real) database abort an INSERT part-way through a batch."""
    with SQLiteEventStore(path):
        pass                                                   # creates schema version 1
    with sqlite3.connect(path) as conn:
        conn.execute(f"CREATE TRIGGER fail_mid_batch BEFORE INSERT ON security_events "
                     f"WHEN NEW.position = {int(position)} BEGIN SELECT RAISE(ABORT, 'simulated failure'); END")
    conn.close()


def remove_failure(path):
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TRIGGER fail_mid_batch")
    conn.close()


class TestEventLogging(IntegrationCase):

    def dashboard_batch(self, ids=None):
        frame = FEATURES if ids is None else FEATURES.assign(record_id=ids)
        prepared = sv.validate_csv(csv_bytes(frame), self.engine.feature_columns,
                                   synthetic_ip_mode="unique", engine=self.engine)
        return sv.process_batch(sv.create_session_ips(self.engine), prepared)

    def assertEventsMatch(self, events, expected):
        self.assertEqual(len(events), len(expected))
        for event, (record_id, ip, policy, final, code, cls) in zip(events, expected):
            self.assertEqual((event["record_id"], event["source_ip"], event["policy_action"],
                              event["final_action"], event["enforcement"], event["predicted_class"]),
                             (record_id, ip, policy, final, code, cls))

    def test_dashboard_logging_stores_exactly_the_outcomes(self):
        db = self.dir / "dashboard-exact.db"
        processed = self.dashboard_batch([f"flow-{i}" for i in range(len(FEATURES))])
        self.assertFalse(db.exists())                                            # processing never logs
        batch_id = sv.log_processed_batch(processed, sv.LoggingTracker(), db)
        events = stored_events(db)
        self.assertEqual({e["batch_id"] for e in events}, {batch_id})
        self.assertEventsMatch(events, [
            (o.record_id, o.source_ip, o.policy_decision.action.value, o.final_action.value, o.enforcement,
             o.policy_decision.predicted_class) for o in processed.outcomes])
        self.assertEqual([e["malicious_score"] for e in events],
                         [o.policy_decision.malicious_score for o in processed.outcomes])

    def test_api_logging_stores_exactly_the_outcomes(self):
        db = self.dir / "api-exact.db"
        with TestClient(create_app(ApiSettings(db_path=db))) as client:
            ids = list(range(len(FEATURES)))
            ips = list(sv.unique_documentation_ips(len(FEATURES)))
            body = client.post("/ips/process/batch", json={"records": api_records(FEATURES, ips, ids)}).json()
            self.assertFalse(db.exists())                                        # processing never logs
            logged = client.post("/events/log", json={"run_id": body["run_id"]}).json()
            duplicate = client.post("/events/log", json={"run_id": body["run_id"]})
        self.assertEqual(logged["events_written"], len(FEATURES))
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(duplicate.json()["error"]["details"]["batch_id"], logged["batch_id"])
        events = stored_events(db)
        self.assertEventsMatch(events, [
            (o["record_id"], o["source_ip"], o["policy_decision"]["action"], o["final_action"],
             o["enforcement"], o["policy_decision"]["predicted_class"]) for o in body["outcomes"]])

    def test_dashboard_duplicate_logging_is_rejected(self):
        db = self.dir / "dashboard-duplicate.db"
        processed, tracker = self.dashboard_batch(), sv.LoggingTracker()
        first = sv.log_processed_batch(processed, tracker, db)
        with self.assertRaisesRegex(sv.DuplicateLoggingError, first):
            sv.log_processed_batch(processed, tracker, db)
        self.assertEqual(len(stored_events(db)), len(FEATURES))

    def test_failed_logging_writes_nothing_and_can_be_retried(self):
        # dashboard: the database aborts the 26th insert of a 50-event batch
        db = self.dir / "dashboard-atomic.db"
        fail_inserts_at_position(db, 25)
        processed, tracker = self.dashboard_batch(), sv.LoggingTracker()
        with self.assertRaises(EventStoreError):
            sv.log_processed_batch(processed, tracker, db)
        self.assertEqual(stored_events(db), [])                                  # no partial batch
        self.assertIsNone(tracker.batch_id_for(processed.run_id))
        remove_failure(db)
        sv.log_processed_batch(processed, tracker, db)
        self.assertEqual(len(stored_events(db)), len(FEATURES))
        # API: same failure -> 503 retryable, nothing stored, then a successful retry
        api_db = self.dir / "api-atomic.db"
        fail_inserts_at_position(api_db, 25)
        with TestClient(create_app(ApiSettings(db_path=api_db))) as client:
            ips = list(sv.unique_documentation_ips(len(FEATURES)))
            run_id = client.post("/ips/process/batch", json={"records": api_records(FEATURES, ips)}).json()["run_id"]
            with self.assertLogs("aiips.api", "ERROR"):
                failed = client.post("/events/log", json={"run_id": run_id})
            self.assertEqual(failed.status_code, 503)
            self.assertTrue(failed.json()["error"]["details"]["retryable"])
            self.assertNotIn(str(api_db), failed.text)
            self.assertEqual(stored_events(api_db), [])
            remove_failure(api_db)
            self.assertEqual(client.post("/events/log", json={"run_id": run_id}).status_code, 200)
        self.assertEqual(len(stored_events(api_db)), len(FEATURES))


# ----------------------------------------------------------------------------
# 4. Model integrity
# ----------------------------------------------------------------------------
class TestModelIntegrity(IntegrationCase):

    def test_every_component_uses_the_same_verified_model(self):
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), EXPECTED_SHA)
        self.assertEqual(self.engine.metadata["artifact"]["sha256"], EXPECTED_SHA)
        self.assertEqual(sv.metadata_summary()["sha256"], EXPECTED_SHA)
        health = self.client.get("/health").json()
        self.assertEqual((health["model_sha256"], health["model_sha256_verified"]), (EXPECTED_SHA, True))
        self.assertEqual(self.client.get("/model/info").json()["sha256"], EXPECTED_SHA)
        self.assertEqual(DEFAULT_METADATA_PATH.resolve(), (ROOT / "models" / "model_metadata_v1.json").resolve())

    def test_training_is_impossible_during_these_tests(self):
        with self.assertRaisesRegex(AssertionError, "never train"):
            Pipeline([("m", RandomForestClassifier())]).fit([[0]], [0])
        _MODEL_STATE["refuse"].reset_mock()                  # this deliberate call is not a violation


# ----------------------------------------------------------------------------
# 5. Unseen attacks - a documented LIMITATION, never presented as detection
# ----------------------------------------------------------------------------
class TestUnseenAttackLimitation(IntegrationCase):
    UNSEEN = ("DDoS", "PortScan", "Bot")

    def test_unseen_classes_are_not_part_of_the_model(self):
        for name in self.UNSEEN:
            self.assertNotIn(name, self.engine.classes)
            with self.assertRaises(ValueError):                # the policy cannot act on an unknown class
                decide({"predicted_class": name, "binary_label": "MALICIOUS", "is_malicious": True,
                        "malicious_probability": 0.99, "predicted_class_probability": 0.99,
                        "imputed_feature_count": 0})

    def test_friday_report_is_labelled_as_a_limitation_not_detection(self):
        report = pd.read_csv(ROOT / "reports" / "day8_policy_evaluation.csv").drop_duplicates()
        friday = report[report["section"].str.startswith("Friday")]
        self.assertTrue(friday["section_note"].str.contains("NOT A DETECTION RESULT").all())
        unseen = friday[friday["true_label"] == "ALL UNSEEN ATTACKS"].set_index("action")
        self.assertGreater(unseen.loc["ALLOW", "percent_of_true_label"], 50)    # most were ALLOWED
        portscan = friday[friday["true_label"] == "PortScan"].set_index("action")
        self.assertGreater(portscan.loc["ALLOW", "percent_of_true_label"], 90)

    def test_limitation_is_stated_where_users_and_developers_look(self):
        metadata = " ".join(self.engine.metadata["limitations"])
        self.assertIn("unseen attack types", metadata)
        sources = {
            "threat_assessment": (ROOT / "src" / "security" / "threat_assessment.py").read_text(encoding="utf-8"),
            "dashboard traffic": (ROOT / "dashboard" / "pages" / "traffic_analysis.py").read_text(encoding="utf-8"),
            "README": (ROOT / "README.md").read_text(encoding="utf-8"),
            "architecture": (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8"),
        }
        for name, text in sources.items():
            with self.subTest(source=name):
                self.assertRegex(text, r"(?i)unseen|never trained")
                self.assertIn("PortScan", text)
        for name in ("README", "architecture"):
            self.assertRegex(sources[name], r"(?i)uncalibrated")
            self.assertNotRegex(sources[name], r"(?i)detects? (ddos|portscan|bot)\b")


if __name__ == "__main__":
    unittest.main()
