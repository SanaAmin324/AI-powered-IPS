"""IPS endpoints: POST /ips/process, POST /ips/process/batch, GET /ips/blocklist
(Day 12, stage 12.3).

Processing = Day 7 prediction + Day 8 policy + Day 9 simulated enforcement,
all through the existing SimulatedIPS.process(). The API's ONE shared
SimulatedIPS / SimulatedBlocklist is created at startup. Nothing is blocked
for real and nothing is written to the event database here: a successful
request only stores the run in the bounded run cache for POST /events/log.

Feature validation happens BEFORE any IPS work: if the engine rejects any
record's features, the whole request gets HTTP 422 and nothing is assessed,
enforced or cached. (The Day 8 batch assessment builds one table from all
records, so a record missing a feature could otherwise be imputed and even
allowed; rejecting first also keeps Day 9's all-or-nothing batch semantics.)
Invalid or missing source IPs are NOT request errors: Day 9 turns them into
REVIEW outcomes (HTTP 200).
"""

from collections import Counter

from fastapi import APIRouter, Body, Request

from backend.app import service
from backend.app.api.routes.predict import _EXAMPLE
from backend.app.errors import BATCH_TOO_LARGE, ApiError
from backend.app.schemas import (ActionCounts, BatchIpsRequest, BlocklistResponse, BlocklistSettings,
                                 ErrorResponse, IpsBatchResponse, IpsProcessResponse, IpsRequest)

router = APIRouter(tags=["IPS"])

_ERRORS = {
    422: {"model": ErrorResponse, "description": "Malformed request, invalid features, or batch size"},
    503: {"model": ErrorResponse, "description": "Model not loaded"},
    500: {"model": ErrorResponse, "description": "Unexpected internal error (no details returned)"},
}


def _process(request, records, kind):
    """Validate features, run SimulatedIPS.process() and cache the run - all under the app lock."""
    app = request.app
    ips = service.require_ips(app)
    feature_dicts = [dict(record.features) for record in records]
    with app.state.lock:
        _, errors = service.screen_records(ips.engine, feature_dicts)
        if errors:
            raise service.invalid_records_error(records, errors)
        # Only features go to the model; IPs and record IDs travel separately.
        outcomes = ips.process(feature_dicts, [record.source_ip for record in records],
                               [record.record_id for record in records])
        if len(outcomes) != len(records):
            raise RuntimeError("IPS returned an unexpected number of outcomes")
        run = app.state.run_cache.add(kind, outcomes, app.state.blocklist.now())
        version = ips.engine.metadata["version"]
    infos = [service.outcome_info(outcome, record.source_ip) for outcome, record in zip(outcomes, records)]
    return run, version, infos


@router.post("/ips/process", response_model=IpsProcessResponse, responses=_ERRORS,
             summary="Assess one record and apply simulated enforcement")
def process_one(request: Request, body: IpsRequest = Body(openapi_examples={"median record": {
        "summary": "All 77 features (training medians) from a documentation IP",
        "value": {"features": _EXAMPLE, "source_ip": "192.0.2.10", "record_id": "flow-1"}}})):
    """Runs the model and Day 8 policy on ``features`` only, then the Day 9 simulated enforcement
    for ``source_ip`` on the API's shared in-memory blocklist. ``policy_decision`` (what the
    policy concluded) and ``final_action`` / ``enforcement`` (what the simulated IPS did) are
    reported separately. A missing or invalid IP gives final_action REVIEW, never ALLOW or a block.

    The run is **not logged**: pass ``run_id`` to ``POST /events/log``. Scores are uncalibrated."""
    run, version, infos = _process(request, [body], "single")
    return IpsProcessResponse(run_id=run.run_id, model_version=version, outcome=infos[0])


@router.post("/ips/process/batch", response_model=IpsBatchResponse, responses=_ERRORS,
             summary="Assess a batch and apply simulated enforcement in order")
def process_batch(request: Request, body: BatchIpsRequest = Body(openapi_examples={"two records": {
        "summary": "Two records: a documentation IP and a missing IP",
        "value": {"records": [{"features": _EXAMPLE, "source_ip": "198.51.100.7", "record_id": 1},
                              {"features": _EXAMPLE, "record_id": 2}]}}})):
    """Processes records in input order as one all-or-nothing Day 9 transaction: either every
    record's simulated enforcement is applied to the shared blocklist, or (on an unexpected
    error) none is. Earlier records' blocks affect later records in the same batch.

    The whole request is rejected (HTTP 422, nothing processed) if the envelope is malformed,
    the batch is empty or larger than the configured limit, or any record's features are invalid.
    The run is **not logged**: pass ``run_id`` to ``POST /events/log``."""
    limit = request.app.state.settings.max_batch_size
    service.require_ips(request.app)
    if len(body.records) > limit:
        raise ApiError(422, BATCH_TOO_LARGE, f"A batch may contain at most {limit} records.",
                       {"max_batch_size": limit, "received": len(body.records)})
    run, version, infos = _process(request, body.records, "batch")
    final = Counter(info.final_action for info in infos)
    policy = Counter(info.policy_decision.action for info in infos)
    return IpsBatchResponse(
        run_id=run.run_id, model_version=version, total=len(infos),
        final_action_counts=ActionCounts(**final), policy_action_counts=ActionCounts(**policy),
        enforcement_counts=dict(sorted(Counter(info.enforcement for info in infos).items())),
        outcomes=infos)


@router.get("/ips/blocklist", response_model=BlocklistResponse, summary="Read the shared API blocklist")
def blocklist(request: Request):
    """Read-only view of the API's simulated blocklist: active entries, oldest block first.
    Expired entries are not shown (Day 9 semantics: an expired block no longer applies).
    In-memory only, shared by all API clients, lost on restart, and separate from the
    Streamlit dashboard's blocklists. There is no unblock endpoint. Works without the model."""
    state = request.app.state
    with state.lock:
        now = state.blocklist.now()
        entries = state.blocklist.entries(now)
    config = state.blocklist_config
    return BlocklistResponse(
        as_of=now, active_count=len(entries),
        entries=[service.block_entry_info(entry) for entry in entries],
        settings=BlocklistSettings(block_duration_seconds=config.block_duration_seconds,
                                   protected_networks=[str(n) for n in config.protected_networks]))
