"""Stage 12.1 tests: settings, startup/model loading, degraded mode, system
endpoints, common error format and OpenAPI metadata."""

import json
import re
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from fastapi import APIRouter
from fastapi.testclient import TestClient
from pydantic import BaseModel

from backend.app import main as api_main
from backend.app.config import (DEFAULT_MAX_BATCH_SIZE, DEFAULT_RUN_CACHE_SIZE, ENV_VARIABLES,
                                MAX_ALLOWED_BATCH_SIZE, ApiSettings)
from backend.app.main import create_app
from src.ml.prediction_engine import (DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, PredictionEngine,
                                      sha256_of_file)
from src.security.threat_assessment import PolicyConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
EXPECTED_SHA = "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143"
METADATA = json.loads(Path(DEFAULT_METADATA_PATH).read_text(encoding="utf-8"))

warnings.filterwarnings("ignore", category=DeprecationWarning)  # harmless TestClient/Starlette notice


def _client(settings=None, **kwargs):
    return TestClient(create_app(settings or ApiSettings()), **kwargs)


def _assert_no_paths(test, text):
    """Responses must not leak absolute filesystem paths or stack traces."""
    test.assertNotIn(str(PROJECT_ROOT), text)
    test.assertNotIn(tempfile.gettempdir(), text)
    test.assertIsNone(re.search(r"[A-Za-z]:\\\\", text))
    test.assertNotIn("Traceback", text)


class SharedClient(unittest.TestCase):
    """One real app (real model) shared by the endpoint tests."""

    @classmethod
    def setUpClass(cls):
        cls.client = _client()
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)


# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
class TestApiSettings(unittest.TestCase):
    def test_defaults_use_project_constants(self):
        settings = ApiSettings()
        self.assertEqual(settings.model_path, Path(DEFAULT_MODEL_PATH))
        self.assertEqual(settings.metadata_path, Path(DEFAULT_METADATA_PATH))
        self.assertEqual(settings.max_batch_size, DEFAULT_MAX_BATCH_SIZE)
        self.assertEqual(settings.run_cache_size, DEFAULT_RUN_CACHE_SIZE)

    def test_from_env_overrides_and_ignores_blank(self):
        env = {ENV_VARIABLES["model_path"]: "x/model.joblib", ENV_VARIABLES["max_batch_size"]: " 50 ",
               ENV_VARIABLES["metadata_path"]: "   "}
        settings = ApiSettings.from_env(env)
        self.assertEqual(settings.model_path, Path("x/model.joblib"))
        self.assertEqual(settings.max_batch_size, 50)
        self.assertEqual(settings.metadata_path, Path(DEFAULT_METADATA_PATH))

    def test_from_env_empty_gives_defaults(self):
        self.assertEqual(ApiSettings.from_env({}), ApiSettings())

    def test_invalid_values_raise(self):
        for env in ({ENV_VARIABLES["max_batch_size"]: "abc"},
                    {ENV_VARIABLES["max_batch_size"]: "0"},
                    {ENV_VARIABLES["max_batch_size"]: str(MAX_ALLOWED_BATCH_SIZE + 1)},
                    {ENV_VARIABLES["run_cache_size"]: "-3"},
                    {ENV_VARIABLES["run_cache_size"]: "2.5"}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                ApiSettings.from_env(env)
        for kwargs in ({"max_batch_size": True}, {"run_cache_size": 1.0}, {"model_path": ""},
                       {"db_path": None}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ApiSettings(**kwargs)

    def test_settings_are_frozen(self):
        with self.assertRaises(Exception):
            ApiSettings().max_batch_size = 5

    def test_module_app_reads_environment_only_through_from_env(self):
        with mock.patch.object(ApiSettings, "from_env", wraps=ApiSettings.from_env) as from_env:
            create_app()
        from_env.assert_called_once_with()
        with mock.patch.object(ApiSettings, "from_env") as from_env:
            create_app(ApiSettings())
        from_env.assert_not_called()


# ----------------------------------------------------------------------
# Startup and model loading
# ----------------------------------------------------------------------
class TestStartup(unittest.TestCase):
    def test_model_loaded_once_per_startup(self):
        with mock.patch.object(api_main, "PredictionEngine", wraps=PredictionEngine) as engine_cls:
            app = create_app(ApiSettings())
            engine_cls.assert_not_called()           # nothing loads at app creation
            with TestClient(app) as client:
                for _ in range(3):
                    client.get("/health")
                    client.get("/model/info")
            self.assertEqual(engine_cls.call_count, 1)

    def test_state_after_startup(self):
        with TestClient(create_app(ApiSettings())) as client:
            state = client.app.state
            self.assertIsInstance(state.engine, PredictionEngine)
            self.assertEqual(state.model_status, {"loaded": True, "reason": None})
            self.assertTrue(hasattr(state.lock, "acquire") and hasattr(state.lock, "release"))
            self.assertEqual(state.policy_config, PolicyConfig())
        self.assertIsNone(client.app.state.engine)  # released on shutdown

    def test_startup_does_not_fit_or_change_artifacts(self):
        before = (sha256_of_file(DEFAULT_MODEL_PATH), Path(DEFAULT_METADATA_PATH).read_bytes())
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
        with mock.patch.object(RandomForestClassifier, "fit") as rf_fit, \
                mock.patch.object(Pipeline, "fit") as pipe_fit, \
                TestClient(create_app(ApiSettings())) as client:
            self.assertEqual(client.get("/health").status_code, 200)
        rf_fit.assert_not_called()
        pipe_fit.assert_not_called()
        after = (sha256_of_file(DEFAULT_MODEL_PATH), Path(DEFAULT_METADATA_PATH).read_bytes())
        self.assertEqual(before, after)
        self.assertEqual(after[0], EXPECTED_SHA)


# ----------------------------------------------------------------------
# Degraded mode (real integrity check against temporary files)
# ----------------------------------------------------------------------
class TestDegradedMode(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="aiips_api_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _check_degraded(self, settings, reason):
        with self.assertLogs("aiips.api", level="ERROR"), \
                TestClient(create_app(settings), raise_server_exceptions=False) as client:
            root = client.get("/")
            health = client.get("/health")
            info = client.get("/model/info")
        self.assertEqual(root.status_code, 200)
        self.assertFalse(root.json()["model_loaded"])
        self.assertEqual(health.status_code, 503)
        self.assertEqual(health.json(), {"status": "unavailable", "model_loaded": False,
                                         "model_version": None, "model_sha256": None,
                                         "model_sha256_verified": False, "reason": reason,
                                         "simulated": True})
        self.assertEqual(info.status_code, 503)
        self.assertEqual(info.json()["error"]["code"], "model_unavailable")
        for response in (root, health, info):
            _assert_no_paths(self, response.text)

    def test_checksum_mismatch(self):
        tampered = dict(METADATA, artifact=dict(METADATA["artifact"], sha256="0" * 64))
        metadata_path = self.tmp / "metadata.json"
        metadata_path.write_text(json.dumps(tampered), encoding="utf-8")
        self._check_degraded(ApiSettings(metadata_path=metadata_path), "model_integrity_failed")

    def test_missing_model_file(self):
        self._check_degraded(ApiSettings(model_path=self.tmp / "missing.joblib"), "model_load_failed")

    def test_missing_metadata_file(self):
        self._check_degraded(ApiSettings(metadata_path=self.tmp / "missing.json"), "model_load_failed")

    def test_corrupt_metadata_file(self):
        metadata_path = self.tmp / "metadata.json"
        metadata_path.write_text("{not json", encoding="utf-8")
        self._check_degraded(ApiSettings(metadata_path=metadata_path), "model_load_failed")

    def test_real_artifacts_untouched_by_degraded_tests(self):
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), EXPECTED_SHA)


# ----------------------------------------------------------------------
# System endpoints
# ----------------------------------------------------------------------
class TestSystemEndpoints(SharedClient):
    def test_root(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["api_version"], api_main.API_VERSION)
        self.assertIn("simulation", body["disclaimer"].lower())
        self.assertEqual(body["documentation"]["swagger_ui"], "/docs")
        self.assertIn("GET /health", body["endpoints"])

    def test_health_ok(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"] and body["model_sha256_verified"] and body["simulated"])
        self.assertEqual(body["model_version"], METADATA["version"])
        self.assertEqual(body["model_sha256"], EXPECTED_SHA)
        self.assertEqual(body["model_sha256"], sha256_of_file(DEFAULT_MODEL_PATH))
        self.assertIsNone(body["reason"])

    def test_model_info_matches_metadata(self):
        response = self.client.get("/model/info")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model_name"], METADATA["model_name"])
        self.assertEqual(body["model_version"], METADATA["version"])
        self.assertEqual(body["created_utc"], METADATA["created_utc"])
        self.assertEqual(body["artifact_path"], METADATA["artifact"]["path"])
        self.assertEqual(body["sha256"], EXPECTED_SHA)
        self.assertTrue(body["sha256_verified"])
        self.assertEqual(body["classifier_parameters"], METADATA["pipeline"]["classifier_parameters"])
        self.assertEqual(body["feature_count"], 77)
        self.assertEqual(body["feature_names"], METADATA["features"]["columns"])
        self.assertEqual(len(body["classes"]), 12)
        self.assertEqual(body["classes"], METADATA["classes"]["labels"])
        self.assertEqual(body["benign_label"], "BENIGN")
        self.assertEqual(body["training_data"], METADATA["training_data"])
        self.assertEqual(body["internal_validation"], METADATA["internal_validation"])
        self.assertEqual(body["limitations"], METADATA["limitations"])
        self.assertEqual(body["score_note"], METADATA["outputs"]["note"])
        self.assertEqual(body["environment"], METADATA["environment"])
        _assert_no_paths(self, response.text)

    def test_model_info_policy_blocklist_and_limits(self):
        body = self.client.get("/model/info").json()
        policy = PolicyConfig()
        self.assertEqual(body["policy"], {
            "version": policy.version,
            "block_min_malicious_score": 0.80, "allow_max_malicious_score": 0.20,
            "high_priority_min_malicious_score": 0.50, "subtype_uncertain_below": 0.70,
            "max_imputed_features": 2,
            "review_only_classes": ["Heartbleed", "Infiltration", "Web Attack - SQL Injection"]})
        self.assertEqual(body["blocklist"], {
            "block_duration_seconds": None, "protected_networks": [],
            "shared_by_all_api_clients": True, "separate_from_dashboard_sessions": True,
            "persistent": False})
        self.assertEqual(body["api_limits"], {"max_batch_size": 1000, "run_cache_size": 200,
                                              "run_cache_max_outcomes": 10000})

    def test_api_limits_follow_settings(self):
        with _client(ApiSettings(max_batch_size=25, run_cache_size=7, run_cache_max_outcomes=300)) as client:
            self.assertEqual(client.get("/model/info").json()["api_limits"],
                             {"max_batch_size": 25, "run_cache_size": 7, "run_cache_max_outcomes": 300})


# ----------------------------------------------------------------------
# Common error format
# ----------------------------------------------------------------------
class _Probe(BaseModel):
    value: int


def _app_with_probe_routes():
    app = create_app(ApiSettings())
    router = APIRouter()

    @router.post("/_test/validate")
    def validate(probe: _Probe):
        return {"value": probe.value}

    @router.get("/_test/crash")
    def crash():
        raise RuntimeError("secret detail C:\\private\\path")

    app.include_router(router)
    return app


class TestErrorFormat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(_app_with_probe_routes(), raise_server_exceptions=False)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def _assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        body = response.json()
        self.assertEqual(set(body), {"error"})
        self.assertEqual(set(body["error"]), {"code", "message", "details"})
        self.assertEqual(body["error"]["code"], code)
        _assert_no_paths(self, response.text)
        return body["error"]

    def test_404(self):
        self._assert_error(self.client.get("/does-not-exist"), 404, "not_found")

    def test_405(self):
        self._assert_error(self.client.delete("/health"), 405, "method_not_allowed")

    def test_422_does_not_echo_input(self):
        error = self._assert_error(self.client.post("/_test/validate", json={"value": "SECRET-VALUE"}),
                                   422, "invalid_request")
        self.assertEqual(error["details"][0]["location"], ["body", "value"])
        self.assertNotIn("SECRET-VALUE", json.dumps(error))

    def test_422_malformed_json(self):
        response = self.client.post("/_test/validate", content=b"{bad",
                                    headers={"content-type": "application/json"})
        self._assert_error(response, 422, "invalid_request")

    def test_500_is_generic_and_logged(self):
        with self.assertLogs("aiips.api", level="ERROR") as logs:
            error = self._assert_error(self.client.get("/_test/crash"), 500, "internal_error")
        self.assertNotIn("secret", error["message"])
        self.assertIn("RuntimeError", "\n".join(logs.output))


# ----------------------------------------------------------------------
# OpenAPI / Swagger
# ----------------------------------------------------------------------
class TestOpenApi(SharedClient):
    def test_openapi_metadata(self):
        spec = self.client.get("/openapi.json").json()
        self.assertEqual(spec["info"]["title"], api_main.API_TITLE)
        self.assertEqual(spec["info"]["version"], api_main.API_VERSION)
        self.assertIn("Simulation only", spec["info"]["description"])
        self.assertIn("one Uvicorn worker", spec["info"]["description"])
        self.assertEqual(set(spec["paths"]),
                         {"/", "/health", "/model/info", "/predict", "/predict/batch",
                          "/ips/process", "/ips/process/batch", "/ips/blocklist", "/events/log"})
        self.assertIn("503", spec["paths"]["/health"]["get"]["responses"])
        self.assertIn("503", spec["paths"]["/model/info"]["get"]["responses"])
        self.assertEqual(spec["paths"]["/health"]["get"]["tags"], ["System"])

    def test_docs_pages_served(self):
        for path in ("/docs", "/redoc"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertIn("text/html", response.headers["content-type"])


# ----------------------------------------------------------------------
# Source safeguards
# ----------------------------------------------------------------------
class TestBackendSourceSafeguards(unittest.TestCase):
    FORBIDDEN = re.compile(r"^\s*(import|from)\s+(subprocess|socket|requests|urllib|http\.client|"
                           r"httpx|aiohttp|ctypes|multiprocessing)\b", re.MULTILINE)

    def _sources(self):
        files = sorted(BACKEND_DIR.rglob("*.py"))
        self.assertTrue(files)
        return {path.relative_to(PROJECT_ROOT).as_posix(): path.read_text(encoding="utf-8")
                for path in files}

    def test_no_forbidden_imports(self):
        for name, text in self._sources().items():
            with self.subTest(file=name):
                self.assertIsNone(self.FORBIDDEN.search(text))

    def test_os_used_only_in_config(self):
        for name, text in self._sources().items():
            uses_os = re.search(r"^\s*(import os\b|from os\b)", text, re.MULTILINE) is not None
            with self.subTest(file=name):
                self.assertEqual(uses_os, name == "backend/app/config.py")

    def test_backend_does_not_depend_on_dashboard(self):
        for name, text in self._sources().items():
            with self.subTest(file=name):
                self.assertNotRegex(text, r"^\s*(import|from)\s+dashboard\b")


if __name__ == "__main__":
    unittest.main()
