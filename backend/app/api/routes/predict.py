"""Prediction endpoints: POST /predict, POST /predict/batch (Day 12, stage 12.2).

Prediction only - no policy decision, IP enforcement or event logging.
"""

import json

from fastapi import APIRouter, Body, Request

from backend.app import service
from backend.app.errors import BATCH_TOO_LARGE, INVALID_FEATURES, ApiError
from backend.app.schemas import (BatchPredictRequest, BatchPredictResponse, BatchRecordResult,
                                 ErrorResponse, Prediction, PredictRequest, PredictResponse)
from src.ml.prediction_engine import DEFAULT_METADATA_PATH, SchemaError

router = APIRouter(tags=["Prediction"])


def _example_features():
    """A complete 77-feature example for Swagger: the training medians from the metadata."""
    try:
        with open(DEFAULT_METADATA_PATH, encoding="utf-8") as handle:
            return dict(json.load(handle)["pipeline"]["imputer_medians"])
    except (OSError, ValueError, KeyError):
        return {"Destination Port": 80, "Flow Duration": 108009}


_EXAMPLE = _example_features()

_ERRORS = {
    422: {"model": ErrorResponse, "description": "Malformed request or invalid features"},
    503: {"model": ErrorResponse, "description": "Model not loaded"},
    500: {"model": ErrorResponse, "description": "Unexpected internal error (no details returned)"},
}


@router.post("/predict", response_model=PredictResponse, responses=_ERRORS,
             summary="Predict one network-flow record")
def predict(request: Request, body: PredictRequest = Body(openapi_examples={"median record": {
        "summary": "All 77 features (training medians)",
        "value": {"features": _EXAMPLE, "source_ip": "192.0.2.10", "record_id": "flow-1",
                  "include_class_scores": False}}})):
    """Runs the saved model on one record's ``features``. ``source_ip`` and ``record_id`` are
    echoed back and never given to the model. Invalid features give HTTP 422
    ``invalid_features`` with a reason code and the feature names involved (never values).
    Scores are **uncalibrated** model scores."""
    engine = service.require_engine(request.app)
    with request.app.state.lock:
        try:
            prediction = service.predict_single(engine, body.features, body.include_class_scores)
        except SchemaError as error:
            details = service.describe_schema_error(engine, body.features, error)
            raise ApiError(422, INVALID_FEATURES, service.INVALID_FEATURES_MESSAGE,
                           details.model_dump()) from None
        version = engine.metadata["version"]
    return PredictResponse(record_id=body.record_id, source_ip=body.source_ip,
                           model_version=version, prediction=prediction)


@router.post("/predict/batch", response_model=BatchPredictResponse, responses=_ERRORS,
             summary="Predict a batch of network-flow records")
def predict_batch(request: Request, body: BatchPredictRequest = Body(openapi_examples={"two records": {
        "summary": "Two records, the second with an invalid feature value",
        "value": {"records": [
            {"features": _EXAMPLE, "source_ip": "198.51.100.7", "record_id": 1},
            {"features": {**_EXAMPLE, "Flow Duration": "not-a-number"}, "record_id": 2}],
            "include_class_scores": False}}})):
    """Predicts every record in input order. The whole request is rejected (HTTP 422) if the
    envelope is malformed, the batch is empty, or it exceeds the configured maximum batch size.
    A record whose features are invalid gets ``status: "error"`` without affecting the others;
    no prediction is invented for it. Scores are **uncalibrated** model scores."""
    engine = service.require_engine(request.app)
    limit = request.app.state.settings.max_batch_size
    if len(body.records) > limit:
        raise ApiError(422, BATCH_TOO_LARGE, f"A batch may contain at most {limit} records.",
                       {"max_batch_size": limit, "received": len(body.records)})

    with request.app.state.lock:
        outcomes = service.predict_isolated(engine, [record.features for record in body.records],
                                            body.include_class_scores)
        version = engine.metadata["version"]

    results = []
    for index, (record, outcome) in enumerate(zip(body.records, outcomes)):
        ok = isinstance(outcome, Prediction)
        results.append(BatchRecordResult(
            index=index, record_id=record.record_id, source_ip=record.source_ip,
            status="ok" if ok else "error",
            prediction=outcome if ok else None, error=None if ok else outcome))
    succeeded = sum(result.status == "ok" for result in results)
    return BatchPredictResponse(model_version=version, total=len(results), succeeded=succeeded,
                                failed=len(results) - succeeded, results=results)
