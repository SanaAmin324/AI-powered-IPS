"""Stage 12.2 tests: POST /predict and POST /predict/batch.

Records come from tests/fixtures/sample_flows.csv (50 Day 6 holdout records
with the predictions the saved model gave them when it was built). NaN and
+-inf are not valid JSON, so they are sent as null and "Infinity" text, which
the engine treats as missing exactly like NaN.
"""

import math
import threading
import unittest
import warnings
from pathlib import Path
from unittest import mock

import pandas as pd
from fastapi.testclient import TestClient

from backend.app import main as api_main
from backend.app import service
from backend.app.config import ApiSettings
from backend.app.main import create_app
from src.ml.prediction_engine import (DEFAULT_MODEL_PATH, ModelIntegrityError, PredictionEngine,
                                      SchemaError, sha256_of_file)

warnings.filterwarnings("ignore", category=DeprecationWarning)  # harmless TestClient/Starlette notice

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_flows.csv"
EXPECTED_SHA = "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143"
PREDICTION_FIELDS = {"predicted_class", "binary_label", "is_malicious", "malicious_probability",
                     "predicted_class_probability", "imputed_feature_count", "class_probabilities"}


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
    return records, frame[expected_cols].reset_index(drop=True)


RECORDS, EXPECTED = _load_fixture()
BENIGN_POS = int(EXPECTED.index[EXPECTED["_expected_class"] == "BENIGN"][0])
ATTACK_POS = int(EXPECTED.index[EXPECTED["_expected_class"] == "DoS Hulk"][0])


def _with(record, **changes):
    updated = dict(record)
    updated.update(changes)
    return updated


def _without(record, *names):
    return {k: v for k, v in record.items() if k not in names}


class RecordingLock:
    """Stand-in for app.state.lock that records use and whether it is held."""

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


class ApiTestCase(unittest.TestCase):
    """One real app (real model) per test class."""
    settings = None

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(cls.settings or ApiSettings()), raise_server_exceptions=False)
        cls.client.__enter__()
        cls.engine = cls.client.app.state.engine

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def predict(self, body):
        return self.client.post("/predict", json=body)

    def batch(self, records, **extra):
        return self.client.post("/predict/batch", json={"records": records, **extra})

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        body = response.json()
        self.assertEqual(set(body), {"error"})
        self.assertEqual(set(body["error"]), {"code", "message", "details"})
        self.assertEqual(body["error"]["code"], code)
        self.assertNotIn("Traceback", response.text)
        self.assertNotIn(str(Path(DEFAULT_MODEL_PATH).parents[1]), response.text)
        return body["error"]


# ----------------------------------------------------------------------
# POST /predict
# ----------------------------------------------------------------------
class TestPredictSingle(ApiTestCase):
    def test_valid_record_structure(self):
        response = self.predict({"features": RECORDS[0]})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(set(body), {"record_id", "source_ip", "model_version", "prediction", "score_note"})
        self.assertEqual(set(body["prediction"]), PREDICTION_FIELDS)
        self.assertEqual(body["model_version"], "v1")
        self.assertIn("UNCALIBRATED", body["score_note"])
        self.assertIsNone(body["record_id"])
        self.assertIsNone(body["source_ip"])

    def test_benign_and_attack_match_engine_and_fixture(self):
        for position in (BENIGN_POS, ATTACK_POS):
            with self.subTest(position=position):
                prediction = self.predict({"features": RECORDS[position]}).json()["prediction"]
                direct = self.engine.predict_one(RECORDS[position])
                self.assertEqual(prediction["predicted_class"], EXPECTED["_expected_class"][position])
                self.assertEqual(prediction["predicted_class"], direct["predicted_class"])
                self.assertEqual(prediction["binary_label"], direct["binary_label"])
                self.assertEqual(prediction["is_malicious"], direct["is_malicious"])
                self.assertEqual(prediction["malicious_probability"], direct["malicious_probability"])
                self.assertEqual(prediction["predicted_class_probability"],
                                 direct["predicted_class_probability"])
                self.assertEqual(prediction["imputed_feature_count"], direct["imputed_feature_count"])
                self.assertAlmostEqual(prediction["malicious_probability"],
                                       EXPECTED["_expected_malicious_probability"][position], places=12)
        benign = self.predict({"features": RECORDS[BENIGN_POS]}).json()["prediction"]
        attack = self.predict({"features": RECORDS[ATTACK_POS]}).json()["prediction"]
        self.assertEqual((benign["binary_label"], benign["is_malicious"]), ("BENIGN", False))
        self.assertEqual((attack["binary_label"], attack["is_malicious"]), ("MALICIOUS", True))

    def test_metadata_preserved_and_never_given_to_model(self):
        with mock.patch.object(self.engine, "predict_one", wraps=self.engine.predict_one) as predict_one:
            for record_id in ("flow-7", 42):
                body = self.predict({"features": RECORDS[0], "source_ip": "192.0.2.10",
                                     "record_id": record_id}).json()
                self.assertEqual(body["record_id"], record_id)
                self.assertEqual(type(body["record_id"]), type(record_id))
                self.assertEqual(body["source_ip"], "192.0.2.10")
        for call in predict_one.call_args_list:
            features = call.args[0]
            self.assertEqual(set(features), set(RECORDS[0]))
            self.assertNotIn("source_ip", features)
            self.assertNotIn("record_id", features)

    def test_source_ip_not_validated_in_this_stage(self):
        body = self.predict({"features": RECORDS[0], "source_ip": "not-an-ip"}).json()
        self.assertEqual(body["source_ip"], "not-an-ip")

    def test_missing_features(self):
        error = self.assert_error(self.predict({"features": _without(RECORDS[0], "Flow Duration",
                                                                     "Destination Port")}),
                                  422, "invalid_features")
        self.assertEqual(error["details"], {"reason": "missing_features",
                                            "features": ["Destination Port", "Flow Duration"],
                                            "feature_count": 2})

    def test_extra_features_rejected_not_dropped(self):
        error = self.assert_error(self.predict({"features": _with(RECORDS[0], Label="DoS")}),
                                  422, "invalid_features")
        self.assertEqual(error["details"]["reason"], "unexpected_features")
        self.assertEqual(error["details"]["features"], ["Label"])
        self.assertNotIn("DoS", str(error))

    def test_metadata_inside_features_is_an_unexpected_feature(self):
        error = self.assert_error(self.predict({"features": _with(RECORDS[0], source_ip="192.0.2.1")}),
                                  422, "invalid_features")
        self.assertEqual(error["details"]["features"], ["source_ip"])

    def test_nonnumeric_values_not_echoed(self):
        for value in ("SECRET-TEXT", True, [1, 2], {"nested": "SECRET-TEXT"}, ""):
            with self.subTest(value=value):
                response = self.predict({"features": _with(RECORDS[0], **{"Flow Duration": value})})
                error = self.assert_error(response, 422, "invalid_features")
                expected = "boolean_value" if value is True else "non_numeric_value"
                self.assertEqual(error["details"]["reason"], expected)
                self.assertEqual(error["details"]["features"], ["Flow Duration"])
                self.assertNotIn("SECRET", response.text)

    def test_numeric_text_and_missing_values_accepted(self):
        record = _with(RECORDS[0], **{"Flow Duration": "  1500 ", "Destination Port": None})
        prediction = self.predict({"features": record}).json()["prediction"]
        self.assertEqual(prediction["imputed_feature_count"],
                         self.engine.predict_one(record)["imputed_feature_count"])

    def test_no_usable_values(self):
        error = self.assert_error(self.predict({"features": {k: None for k in RECORDS[0]}}),
                                  422, "invalid_features")
        self.assertEqual(error["details"]["reason"], "no_usable_values")

    def test_missing_or_null_feature_object(self):
        for body in ({}, {"features": None}, {"features": [1, 2]}, {"features": "x"},
                     {"source_ip": "192.0.2.1"}):
            with self.subTest(body=body):
                self.assert_error(self.predict(body), 422, "invalid_request")

    def test_envelope_rejects_unknown_fields_and_bad_metadata_types(self):
        for body in ({"features": RECORDS[0], "feature": {}},
                     {"features": RECORDS[0], "record_id": 1.5},
                     {"features": RECORDS[0], "record_id": True},
                     {"features": RECORDS[0], "source_ip": 123},
                     {"features": RECORDS[0], "include_class_scores": "maybe"}):
            with self.subTest(body=body):
                self.assert_error(self.predict(body), 422, "invalid_request")

    def test_malformed_json(self):
        response = self.client.post("/predict", content=b"{bad", headers={"content-type": "application/json"})
        self.assert_error(response, 422, "invalid_request")

    def test_class_scores_off_by_default_on_when_requested(self):
        off = self.predict({"features": RECORDS[ATTACK_POS]}).json()["prediction"]
        self.assertIsNone(off["class_probabilities"])
        on = self.predict({"features": RECORDS[ATTACK_POS], "include_class_scores": True}).json()["prediction"]
        direct = self.engine.predict_one(RECORDS[ATTACK_POS], include_class_scores=True)
        self.assertEqual(list(on["class_probabilities"]), self.engine.classes)
        for label, score in on["class_probabilities"].items():
            self.assertEqual(score, direct[f"probability_{label}"])
        self.assertAlmostEqual(sum(on["class_probabilities"].values()), 1.0, places=9)
        self.assertEqual(on["predicted_class_probability"], max(on["class_probabilities"].values()))


# ----------------------------------------------------------------------
# POST /predict/batch
# ----------------------------------------------------------------------
class TestPredictBatch(ApiTestCase):
    def test_valid_batch_preserves_order_and_matches_fixture(self):
        records = [{"features": r, "record_id": i} for i, r in enumerate(RECORDS)]
        body = self.batch(records).json()
        self.assertEqual((body["total"], body["succeeded"], body["failed"]), (50, 50, 0))
        self.assertEqual([r["index"] for r in body["results"]], list(range(50)))
        self.assertEqual([r["record_id"] for r in body["results"]], list(range(50)))
        self.assertEqual([r["prediction"]["predicted_class"] for r in body["results"]],
                         EXPECTED["_expected_class"].tolist())
        self.assertTrue(all(r["status"] == "ok" and r["error"] is None for r in body["results"]))

    def test_batch_equals_individual_predictions(self):
        batch = self.batch([{"features": r} for r in RECORDS[:12]], include_class_scores=True).json()
        for position, result in enumerate(batch["results"]):
            single = self.predict({"features": RECORDS[position], "include_class_scores": True}).json()
            self.assertEqual(result["prediction"], single["prediction"])

    def test_reversed_order(self):
        records = [{"features": r, "record_id": f"r{i}"} for i, r in enumerate(RECORDS)][::-1]
        body = self.batch(records).json()
        self.assertEqual([r["record_id"] for r in body["results"]], [f"r{i}" for i in range(49, -1, -1)])
        self.assertEqual([r["prediction"]["predicted_class"] for r in body["results"]],
                         EXPECTED["_expected_class"].tolist()[::-1])

    def test_mixed_valid_and_invalid_isolated(self):
        records = [
            {"features": RECORDS[BENIGN_POS], "record_id": "ok-benign", "source_ip": "192.0.2.1"},
            {"features": _with(RECORDS[0], **{"Flow Duration": "SECRET"}), "record_id": "bad-text"},
            {"features": _without(RECORDS[0], "Flow Duration"), "record_id": "missing"},
            {"features": RECORDS[ATTACK_POS], "record_id": "ok-attack"},
            {"features": _with(RECORDS[0], Label="x"), "record_id": "extra"},
            {"features": {k: None for k in RECORDS[0]}, "record_id": "empty"},
            {"features": _with(RECORDS[0], **{"Destination Port": False})},
            {"features": RECORDS[5], "record_id": 7},
        ]
        response = self.batch(records)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("SECRET", response.text)
        body = response.json()
        self.assertEqual((body["total"], body["succeeded"], body["failed"]), (8, 3, 5))
        results = body["results"]
        self.assertEqual([r["index"] for r in results], list(range(8)))
        self.assertEqual([r["status"] for r in results],
                         ["ok", "error", "error", "ok", "error", "error", "error", "ok"])
        self.assertEqual([r["error"]["details"]["reason"] for r in results if r["error"]],
                         ["non_numeric_value", "missing_features", "unexpected_features",
                          "no_usable_values", "boolean_value"])
        self.assertEqual(results[0]["source_ip"], "192.0.2.1")
        self.assertEqual(results[6]["record_id"], None)
        self.assertEqual(results[7]["record_id"], 7)
        for result in results:
            if result["status"] == "error":
                self.assertIsNone(result["prediction"])
                self.assertEqual(result["error"]["code"], "invalid_features")
        for position, fixture_position in ((0, BENIGN_POS), (3, ATTACK_POS), (7, 5)):
            self.assertEqual(results[position]["prediction"],
                             self.predict({"features": RECORDS[fixture_position]}).json()["prediction"])

    def test_missing_feature_not_masked_by_other_records(self):
        """The engine's raw batch path would impute this; the API must reject it."""
        records = [{"features": RECORDS[0]}, {"features": _without(RECORDS[1], "Flow Duration")}]
        results = self.batch(records).json()["results"]
        self.assertEqual([r["status"] for r in results], ["ok", "error"])
        self.assertEqual(results[1]["error"]["details"]["features"], ["Flow Duration"])

    def test_scattered_invalid_values(self):
        records = [{"features": r} for r in RECORDS * 4]
        bad = {3, 17, 18, 120, 199}
        for position in bad:
            records[position] = {"features": _with(RECORDS[0], **{"Flow IAT Mean": "bad"})}
        records[60] = {"features": {k: None for k in RECORDS[0]}}
        body = self.batch(records).json()
        failed = {r["index"] for r in body["results"] if r["status"] == "error"}
        self.assertEqual(failed, bad | {60})
        self.assertEqual(body["failed"], 6)
        self.assertEqual(body["succeeded"], 194)

    def test_all_invalid(self):
        records = [{"features": _without(RECORDS[0], "Flow Duration")},
                   {"features": _with(RECORDS[1], **{"Flow Duration": "x"})},
                   {"features": {}}]
        body = self.batch(records).json()
        self.assertEqual((body["total"], body["succeeded"], body["failed"]), (3, 0, 3))
        self.assertTrue(all(r["prediction"] is None for r in body["results"]))
        self.assertEqual(body["results"][2]["error"]["details"]["feature_count"], 77)
        self.assertEqual(len(body["results"][2]["error"]["details"]["features"]), service.MAX_LISTED_FEATURES)

    def test_empty_batch(self):
        with mock.patch.object(self.engine, "prepare_features") as prepare:
            error = self.assert_error(self.batch([]), 422, "invalid_request")
        prepare.assert_not_called()
        self.assertEqual(error["details"][0]["location"], ["body", "records"])

    def test_malformed_envelope_rejects_whole_request(self):
        for body in ({}, {"records": None}, {"records": {"features": RECORDS[0]}},
                     {"records": [{"features": RECORDS[0]}, {"no_features": 1}]},
                     {"records": [{"features": RECORDS[0]}, {"features": None}]},
                     {"records": [{"features": RECORDS[0], "record_id": [1]}]},
                     {"records": [{"features": RECORDS[0]}], "extra": 1}):
            with self.subTest(body=str(body)[:60]):
                self.assert_error(self.client.post("/predict/batch", json=body), 422, "invalid_request")

    def test_batch_at_default_limit(self):
        records = [{"features": r} for r in RECORDS * 20]
        self.assertEqual(len(records), 1000)
        body = self.batch(records).json()
        self.assertEqual((body["total"], body["succeeded"], body["failed"]), (1000, 1000, 0))
        self.assertEqual([r["prediction"]["predicted_class"] for r in body["results"][-50:]],
                         EXPECTED["_expected_class"].tolist())

    def test_batch_over_default_limit_rejected_before_inference(self):
        records = [{"features": r} for r in RECORDS * 20] + [{"features": RECORDS[0]}]
        with mock.patch.object(self.engine, "prepare_features") as prepare, \
                mock.patch.object(self.engine, "predict") as predict:
            error = self.assert_error(self.batch(records), 422, "batch_too_large")
        prepare.assert_not_called()
        predict.assert_not_called()
        self.assertEqual(error["details"], {"max_batch_size": 1000, "received": 1001})

    def test_class_scores_option(self):
        records = [{"features": RECORDS[ATTACK_POS]}]
        self.assertIsNone(self.batch(records).json()["results"][0]["prediction"]["class_probabilities"])
        scores = self.batch(records, include_class_scores=True).json()["results"][0]["prediction"]
        self.assertEqual(list(scores["class_probabilities"]), self.engine.classes)

    def test_metadata_never_given_to_model(self):
        records = [{"features": RECORDS[0], "source_ip": "192.0.2.5", "record_id": "a"},
                   {"features": _with(RECORDS[1], **{"Flow Duration": "x"}), "record_id": "b"}]
        with mock.patch.object(self.engine, "prepare_features", wraps=self.engine.prepare_features) as prep, \
                mock.patch.object(self.engine, "predict", wraps=self.engine.predict) as predict:
            self.batch(records)
        for call in prep.call_args_list + predict.call_args_list:
            for features in call.args[0]:
                self.assertNotIn("source_ip", features)
                self.assertNotIn("record_id", features)
                self.assertEqual(len(features), 77)


class TestBatchConfiguredLimit(ApiTestCase):
    settings = ApiSettings(max_batch_size=5)

    def test_at_and_over_configured_limit(self):
        at_limit = self.batch([{"features": r} for r in RECORDS[:5]])
        self.assertEqual(at_limit.status_code, 200)
        self.assertEqual(at_limit.json()["succeeded"], 5)
        error = self.assert_error(self.batch([{"features": r} for r in RECORDS[:6]]), 422, "batch_too_large")
        self.assertEqual(error["details"], {"max_batch_size": 5, "received": 6})


# ----------------------------------------------------------------------
# Unexpected errors are not treated as invalid records
# ----------------------------------------------------------------------
class TestUnexpectedErrors(ApiTestCase):
    def _assert_internal(self, response):
        error = self.assert_error(response, 500, "internal_error")
        self.assertNotIn("boom", response.text)
        self.assertNotIn("checksum", response.text.lower())
        return error

    def test_single_unexpected_errors(self):
        for exc in (RuntimeError("boom"), ValueError("boom"), TypeError("boom"),
                    ModelIntegrityError("checksum boom")):
            with self.subTest(exc=type(exc).__name__), \
                    mock.patch.object(self.engine, "predict_one", side_effect=exc), \
                    self.assertLogs("aiips.api", level="ERROR"):
                self._assert_internal(self.predict({"features": RECORDS[0]}))

    def test_batch_unexpected_errors_in_validation_and_prediction(self):
        for method in ("prepare_features", "predict"):
            for exc in (RuntimeError("boom"), ValueError("boom"), ModelIntegrityError("checksum boom")):
                with self.subTest(method=method, exc=type(exc).__name__), \
                        mock.patch.object(self.engine, method, side_effect=exc), \
                        self.assertLogs("aiips.api", level="ERROR"):
                    self._assert_internal(self.batch([{"features": RECORDS[0]}, {"features": RECORDS[1]}]))

    def test_schema_error_is_the_only_per_record_failure(self):
        """A SchemaError subclass of ValueError is per-record; a plain ValueError is not."""
        self.assertTrue(issubclass(SchemaError, ValueError))
        with mock.patch.object(self.engine, "predict", side_effect=ValueError("boom")), \
                self.assertLogs("aiips.api", level="ERROR"):
            response = self.batch([{"features": RECORDS[0]}])
        self.assertEqual(response.status_code, 500)

    def test_engine_still_works_after_errors(self):
        self.assertEqual(self.predict({"features": RECORDS[0]}).status_code, 200)


# ----------------------------------------------------------------------
# Model unavailable
# ----------------------------------------------------------------------
class TestModelUnavailable(unittest.TestCase):
    def test_both_endpoints_return_503(self):
        settings = ApiSettings(model_path=Path(DEFAULT_MODEL_PATH).with_name("missing_model.joblib"))
        with self.assertLogs("aiips.api", level="ERROR"), TestClient(create_app(settings)) as client:
            single = client.post("/predict", json={"features": RECORDS[0]})
            batch = client.post("/predict/batch", json={"records": [{"features": RECORDS[0]}]})
        for response in (single, batch):
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["error"]["code"], "model_unavailable")
            self.assertNotIn("missing_model", response.text)


# ----------------------------------------------------------------------
# Lifecycle and the shared lock
# ----------------------------------------------------------------------
class TestLifecycleAndLock(unittest.TestCase):
    def test_engine_loaded_once_and_reused(self):
        with mock.patch.object(api_main, "PredictionEngine", wraps=PredictionEngine) as engine_cls, \
                TestClient(create_app(ApiSettings())) as client:
            engine = client.app.state.engine
            for _ in range(3):
                client.post("/predict", json={"features": RECORDS[0]})
                client.post("/predict/batch", json={"records": [{"features": r} for r in RECORDS[:3]]})
            self.assertIs(client.app.state.engine, engine)
        self.assertEqual(engine_cls.call_count, 1)

    def test_engine_calls_happen_under_the_app_lock(self):
        with TestClient(create_app(ApiSettings())) as client:
            lock = RecordingLock()
            client.app.state.lock = lock
            engine = client.app.state.engine
            held = []

            def checked(method):
                def call(*args, **kwargs):
                    held.append(lock.locked())
                    return method(*args, **kwargs)
                return call

            with mock.patch.object(engine, "predict_one", side_effect=checked(engine.predict_one)), \
                    mock.patch.object(engine, "prepare_features", side_effect=checked(engine.prepare_features)), \
                    mock.patch.object(engine, "predict", side_effect=checked(engine.predict)):
                self.assertEqual(client.post("/predict", json={"features": RECORDS[0]}).status_code, 200)
                self.assertEqual(lock.acquired, 1)
                batch = [{"features": RECORDS[0]}, {"features": _with(RECORDS[1], **{"Flow Duration": "x"})}]
                self.assertEqual(client.post("/predict/batch", json={"records": batch}).status_code, 200)
                self.assertEqual(lock.acquired, 2)       # one acquisition per request
                client.post("/predict", json={"features": {}})            # invalid: still under lock
                self.assertEqual(lock.acquired, 3)
        self.assertTrue(held)
        self.assertTrue(all(held))
        self.assertFalse(lock.locked())

    def test_lock_released_after_unexpected_error(self):
        with TestClient(create_app(ApiSettings()), raise_server_exceptions=False) as client:
            lock = RecordingLock()
            client.app.state.lock = lock
            with mock.patch.object(client.app.state.engine, "predict_one", side_effect=RuntimeError("x")), \
                    self.assertLogs("aiips.api", level="ERROR"):
                self.assertEqual(client.post("/predict", json={"features": RECORDS[0]}).status_code, 500)
            self.assertFalse(lock.locked())
            self.assertEqual(client.post("/predict", json={"features": RECORDS[0]}).status_code, 200)

    def test_concurrent_requests_are_serialised_and_correct(self):
        with TestClient(create_app(ApiSettings())) as client:
            expected = client.post("/predict", json={"features": RECORDS[ATTACK_POS]}).json()["prediction"]
            results, errors = [], []

            def worker():
                try:
                    results.append(client.post("/predict", json={"features": RECORDS[ATTACK_POS]}).json())
                except Exception as error:  # pragma: no cover - reported below
                    errors.append(error)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 8)
        self.assertTrue(all(result["prediction"] == expected for result in results))


# ----------------------------------------------------------------------
# Service helpers and safeguards
# ----------------------------------------------------------------------
class TestServiceHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()

    def test_unrecognised_schema_error_gets_generic_reason(self):
        details = service.describe_schema_error(self.engine, RECORDS[0], SchemaError("something new: SECRET"))
        self.assertEqual(details.model_dump(), {"reason": "invalid_features", "features": [],
                                                "feature_count": 0})

    def test_long_unexpected_names_are_truncated(self):
        name = "x" * 500
        features = _with(RECORDS[0], **{name: 1})
        with self.assertRaises(SchemaError) as caught:
            self.engine.predict_one(features)
        details = service.describe_schema_error(self.engine, features, caught.exception)
        self.assertEqual(details.features, ["x" * service.MAX_NAME_LENGTH + "..."])

    def test_duplicate_names_after_stripping(self):
        features = _with(RECORDS[0], **{" Flow Duration ": 5})
        with self.assertRaises(SchemaError) as caught:
            self.engine.predict_one(features)
        details = service.describe_schema_error(self.engine, features, caught.exception)
        self.assertEqual((details.reason, details.features), ("duplicate_feature_names", ["Flow Duration"]))

    def test_duplicate_feature_column(self):
        same = _with(RECORDS[0], **{"Fwd Header Length.1": RECORDS[0]["Fwd Header Length"]})
        self.assertEqual(len(service.predict_isolated(self.engine, [same], False)), 1)
        self.assertIsInstance(service.predict_isolated(self.engine, [same], False)[0], service.Prediction)
        different = _with(RECORDS[0], **{"Fwd Header Length.1": -12345})
        outcome = service.predict_isolated(self.engine, [same, different, same], False)
        self.assertIsInstance(outcome[1], service.RecordError)
        self.assertEqual(outcome[1].details.reason, "duplicate_feature_mismatch")
        self.assertIsInstance(outcome[0], service.Prediction)
        self.assertIsInstance(outcome[2], service.Prediction)

    def test_checksum_unchanged(self):
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), EXPECTED_SHA)


if __name__ == "__main__":
    unittest.main()
