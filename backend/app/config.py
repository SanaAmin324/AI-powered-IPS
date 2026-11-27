"""API settings for the AI-IPS FastAPI service (Day 12).

Defaults come from the existing project constants (Day 7 model paths, Day 10
event database path). Each value can be overridden with an environment
variable - this is how tests point the API at temporary files:

    AIIPS_MODEL_PATH       path to the saved Day 7 pipeline (.joblib)
    AIIPS_METADATA_PATH    path to model_metadata_v1.json
    AIIPS_EVENT_DB         path to the SQLite event database
    AIIPS_MAX_BATCH_SIZE   records per batch request (default 1000)
    AIIPS_RUN_CACHE_SIZE   processed runs kept in memory for /events/log (default 200)
    AIIPS_RUN_CACHE_MAX_OUTCOMES
                           total outcomes kept over all cached runs (default 10000);
                           must be >= the batch size limit, so every run fits

Invalid values raise ValueError at startup instead of being corrected.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from src.database.event_store import DEFAULT_DB_PATH
from src.ml.prediction_engine import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH

DEFAULT_MAX_BATCH_SIZE = 1_000
MAX_ALLOWED_BATCH_SIZE = 10_000          # the Day 10 store's own query limit
DEFAULT_RUN_CACHE_SIZE = 200
DEFAULT_RUN_CACHE_MAX_OUTCOMES = 10_000

ENV_VARIABLES = {
    "model_path": "AIIPS_MODEL_PATH",
    "metadata_path": "AIIPS_METADATA_PATH",
    "db_path": "AIIPS_EVENT_DB",
    "max_batch_size": "AIIPS_MAX_BATCH_SIZE",
    "run_cache_size": "AIIPS_RUN_CACHE_SIZE",
    "run_cache_max_outcomes": "AIIPS_RUN_CACHE_MAX_OUTCOMES",
}


def _positive_int(name, value, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value!r}")
    return value


@dataclass(frozen=True)
class ApiSettings:
    """Read-only, validated API configuration."""
    model_path: Path = DEFAULT_MODEL_PATH
    metadata_path: Path = DEFAULT_METADATA_PATH
    db_path: Path = DEFAULT_DB_PATH
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    run_cache_size: int = DEFAULT_RUN_CACHE_SIZE
    run_cache_max_outcomes: int = DEFAULT_RUN_CACHE_MAX_OUTCOMES

    def __post_init__(self):
        for name in ("model_path", "metadata_path", "db_path"):
            value = getattr(self, name)
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{name} must be a non-empty path")
            object.__setattr__(self, name, Path(value))
        _positive_int("max_batch_size", self.max_batch_size, MAX_ALLOWED_BATCH_SIZE)
        _positive_int("run_cache_size", self.run_cache_size)
        _positive_int("run_cache_max_outcomes", self.run_cache_max_outcomes)
        if self.run_cache_max_outcomes < self.max_batch_size:
            # Otherwise a full batch could be processed (and enforced) but not cached.
            raise ValueError(f"run_cache_max_outcomes ({self.run_cache_max_outcomes}) must be at least "
                             f"max_batch_size ({self.max_batch_size}), so every processed run fits")

    @classmethod
    def from_env(cls, environ=None):
        """Build settings from environment variables (defaults for unset ones)."""
        environ = os.environ if environ is None else environ
        values = {}
        for field, variable in ENV_VARIABLES.items():
            raw = environ.get(variable)
            if raw is None or raw.strip() == "":
                continue
            if field in ("max_batch_size", "run_cache_size", "run_cache_max_outcomes"):
                try:
                    values[field] = int(raw.strip())
                except ValueError:
                    raise ValueError(f"{variable} must be an integer, got {raw!r}") from None
            else:
                values[field] = raw.strip()
        return cls(**values)
