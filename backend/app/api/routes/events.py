"""Explicit event logging: POST /events/log (Day 12, stage 12.3).

The ONLY endpoint that writes to the SQLite event database. It stores a run
previously created by /ips/process or /ips/process/batch, using the Day 10
SQLiteEventStore.log_outcomes() (Day 10 event conversion and validation, one
transaction, short-lived connection opened and closed per call).

* Unknown or evicted run_id    -> 404 run_not_found (nothing written)
* Already logged               -> 409 already_logged with the existing batch_id
* Database error               -> 503 event_store_unavailable; the run is NOT
                                  marked logged and can be retried
* The whole check -> write -> mark sequence runs under the application lock,
  so two concurrent requests for one run cannot both write it.

Simulated enforcement happened when the run was processed. Logging only
records it: a logging failure never rolls back or changes the blocklist.
"""

import logging

from fastapi import APIRouter, Request

from backend.app.errors import ALREADY_LOGGED, EVENT_STORE_UNAVAILABLE, RUN_NOT_FOUND, ApiError
from backend.app.schemas import ErrorResponse, EventLogRequest, EventLogResponse
from src.database.event_store import EventStoreError, SQLiteEventStore

logger = logging.getLogger("aiips.api")
router = APIRouter(tags=["Events"])


@router.post("/events/log", response_model=EventLogResponse, summary="Store a processed run in the event log",
             responses={404: {"model": ErrorResponse, "description": "Unknown or evicted run_id"},
                        409: {"model": ErrorResponse, "description": "Run already logged (batch_id in details)"},
                        422: {"model": ErrorResponse, "description": "Malformed request"},
                        503: {"model": ErrorResponse, "description": "Event database unavailable; retry later"},
                        500: {"model": ErrorResponse, "description": "Unexpected internal error"}})
def log_run(request: Request, body: EventLogRequest):
    """Writes every outcome of a processed run to the SQLite event database in one transaction
    and returns the store's ``batch_id``. Each run can be logged once. Runs are kept in memory
    only, within two limits (by default at most 200 runs and 10,000 outcomes in total, see
    GET /model/info api_limits); the oldest runs are evicted first. A run evicted from the cache -
    logged or not - or created before a server restart cannot be logged (404). Logging never
    changes the simulated blocklist."""
    state = request.app.state
    with state.lock:
        run = state.run_cache.get(body.run_id)
        if run is None:
            raise ApiError(404, RUN_NOT_FOUND,
                           "No processed run with this run_id is available (unknown, evicted from the "
                           "run cache, or created before a server restart).", {"run_id": body.run_id})
        if run.logged:
            raise ApiError(409, ALREADY_LOGGED, "This run has already been logged.",
                           {"run_id": run.run_id, "batch_id": run.batch_id})
        try:
            with SQLiteEventStore(state.settings.db_path) as store:
                batch_id = store.log_outcomes(list(run.outcomes))
        except EventStoreError:
            logger.exception("Event logging failed for run %s; the run remains retryable", run.run_id)
            raise ApiError(503, EVENT_STORE_UNAVAILABLE,
                           "The event database is unavailable. Nothing was stored; the run can be "
                           "logged again later.", {"run_id": run.run_id, "retryable": True}) from None
        state.run_cache.mark_logged(run.run_id, batch_id)   # only after the commit succeeded
        events_written = len(run.outcomes)
    return EventLogResponse(run_id=run.run_id, batch_id=batch_id, events_written=events_written)
