"""FastAPI application for the AI-IPS simulation (Day 12).

Run (one worker only - the model, blocklist and run cache live in memory):

    .venv\\Scripts\\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

Startup loads the Day 7 model exactly once and verifies its SHA-256 checksum.
If loading fails, the API still starts in a *degraded* state: GET / works,
GET /health reports HTTP 503 with a reason code, and model-dependent
endpoints return the common 503 ``model_unavailable`` error. The full error is
written to the server log only, never to a response.
"""

import logging
import pickle
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.routes import events, ips, predict, system
from backend.app.config import ApiSettings
from backend.app.errors import install_error_handlers
from backend.app.run_cache import RunCache
from src.ml.prediction_engine import ModelIntegrityError, PredictionEngine
from src.security.ip_blocklist import BlocklistConfig, SimulatedBlocklist
from src.security.ips_simulator import SimulatedIPS
from src.security.threat_assessment import PolicyConfig

logger = logging.getLogger("aiips.api")

API_TITLE = "AI-IPS Simulation API"
API_VERSION = "1.0.0"

API_DESCRIPTION = """
REST interface to the **AI-powered Intrusion Prevention System** academic prototype
(CIC-IDS2017, multiclass Random Forest, 12 classes).

**Important limitations**

* **Simulation only.** No firewall, operating-system or network blocking is ever performed.
* Model scores are **uncalibrated** and are not guaranteed real-world probabilities.
* Validation results are internal (grouped holdout on CIC-IDS2017) and do not prove
  real-world performance.
* Use documentation IP addresses (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24, 2001:db8::/32)
  in examples.
* The API keeps **one in-memory blocklist shared by all API clients**. It is separate from
  the Streamlit dashboard's per-session blocklists and is lost when the server stops.
* **Event logging is a separate, explicit step.** `/ips/process*` never writes to the database;
  `POST /events/log` writes a processed run once. Simulated enforcement has already happened by
  then, and a database failure never undoes it.
* Run with **one Uvicorn worker only**: the blocklist and the processed-run cache live in this
  process's memory.
* The run cache keeps at most **200 runs and 10,000 outcomes in total** (configurable). The oldest
  runs are evicted first; an evicted run - logged or not - can no longer be logged (HTTP 404).
"""

OPENAPI_TAGS = [
    {"name": "System", "description": "Service information, health and model details."},
    {"name": "Prediction", "description": "Model predictions only (no policy, enforcement or logging). "
                                          "Scores are uncalibrated."},
    {"name": "IPS", "description": "Prediction + Day 8 policy + Day 9 simulated enforcement on the "
                                   "API's shared in-memory blocklist. Nothing is blocked for real and "
                                   "nothing is logged automatically."},
    {"name": "Events", "description": "Explicitly write a processed run to the SQLite event database."},
]

# Errors that mean "the model could not be loaded" (anything else is a bug and propagates)
_LOAD_ERRORS = (OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError)


def load_engine(settings):
    """Load the model once. Returns (engine or None, status dict without paths)."""
    try:
        engine = PredictionEngine(settings.model_path, settings.metadata_path)
    except ModelIntegrityError:
        logger.exception("Model integrity check failed; starting in degraded mode")
        return None, {"loaded": False, "reason": "model_integrity_failed"}
    except _LOAD_ERRORS:
        logger.exception("Model could not be loaded; starting in degraded mode")
        return None, {"loaded": False, "reason": "model_load_failed"}
    logger.info("Model %s loaded and checksum verified", engine.metadata.get("version"))
    return engine, {"loaded": True, "reason": None}


def create_app(settings=None, *, blocklist_config=None, clock=None):
    """Application factory.

    settings         : ApiSettings; defaults to ApiSettings.from_env()
    blocklist_config : Day 9 BlocklistConfig for the shared API blocklist
                       (default: permanent blocks, no protected networks)
    clock            : optional clock for the blocklist and run timestamps
                       (tests use a fake clock to check expiry)
    """
    settings = ApiSettings.from_env() if settings is None else settings
    blocklist_config = BlocklistConfig() if blocklist_config is None else blocklist_config
    if not isinstance(blocklist_config, BlocklistConfig):
        raise TypeError("blocklist_config must be a BlocklistConfig")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.lock = threading.Lock()   # one lock for all shared model/IPS/blocklist/run-cache work
        app.state.policy_config = PolicyConfig()
        app.state.blocklist_config = blocklist_config
        app.state.engine, app.state.model_status = load_engine(settings)
        # ONE simulated blocklist shared by all API clients, created once per
        # server start (separate from the dashboard's per-session blocklists).
        app.state.blocklist = SimulatedBlocklist(blocklist_config, clock=clock)
        app.state.ips = (None if app.state.engine is None else
                         SimulatedIPS(app.state.engine, app.state.policy_config, app.state.blocklist))
        app.state.run_cache = RunCache(settings.run_cache_size, settings.run_cache_max_outcomes)
        try:
            yield
        finally:
            app.state.engine = None
            app.state.ips = None

    app = FastAPI(title=API_TITLE, version=API_VERSION, description=API_DESCRIPTION,
                  openapi_tags=OPENAPI_TAGS, lifespan=lifespan)
    install_error_handlers(app)
    app.include_router(system.router)
    app.include_router(predict.router)
    app.include_router(ips.router)
    app.include_router(events.router)
    return app


app = create_app()
