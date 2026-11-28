"""System endpoints: GET /, GET /health, GET /model/info (Day 12, stage 12.1)."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from backend.app.errors import model_unavailable
from backend.app.schemas import (BlocklistSettings, ErrorResponse, HealthResponse,
                                 ModelInfoResponse, PolicySettings, RootResponse)

router = APIRouter(tags=["System"])

DISCLAIMER = ("Academic simulation. No real firewall or operating-system blocking is performed. "
              "Scores are uncalibrated and validation is internal to CIC-IDS2017.")


def _engine(request):
    return getattr(request.app.state, "engine", None)


@router.get("/", response_model=RootResponse, summary="Service information")
def root(request: Request):
    """Basic information about the API. Always available, even when the model is not loaded."""
    return RootResponse(
        name=request.app.title,
        api_version=request.app.version,
        description="REST interface to the AI-IPS academic prototype (CIC-IDS2017, 12 classes).",
        disclaimer=DISCLAIMER,
        model_loaded=_engine(request) is not None,
        documentation={"swagger_ui": "/docs", "redoc": "/redoc", "openapi": "/openapi.json"},
        endpoints=["GET /", "GET /health", "GET /model/info", "POST /predict", "POST /predict/batch",
                   "POST /ips/process", "POST /ips/process/batch", "GET /ips/blocklist", "POST /events/log"],
    )


@router.get("/health", response_model=HealthResponse, summary="Health check",
            responses={503: {"model": HealthResponse, "description": "Model not loaded (degraded mode)"}})
def health(request: Request):
    """HTTP 200 when the model is loaded and its checksum was verified; HTTP 503 otherwise."""
    engine = _engine(request)
    if engine is None:
        status = getattr(request.app.state, "model_status", {}) or {}
        body = HealthResponse(status="unavailable", model_loaded=False, model_sha256_verified=False,
                              reason=status.get("reason") or "model_not_loaded")
        return JSONResponse(status_code=503, content=body.model_dump())
    return HealthResponse(status="ok", model_loaded=True,
                          model_version=engine.metadata["version"],
                          model_sha256=engine.metadata["artifact"]["sha256"],
                          model_sha256_verified=True)


@router.get("/model/info", response_model=ModelInfoResponse, summary="Model, policy and limit details",
            responses={503: {"model": ErrorResponse, "description": "Model not loaded"}})
def model_info(request: Request):
    """Model metadata (from the saved metadata file), the active prevention policy
    thresholds, blocklist settings and API limits."""
    engine = _engine(request)
    if engine is None:
        raise model_unavailable()
    meta = engine.metadata
    state = request.app.state
    policy, blocklist, settings = state.policy_config, state.blocklist_config, state.settings
    return ModelInfoResponse(
        model_name=meta["model_name"],
        model_version=meta["version"],
        created_utc=meta["created_utc"],
        artifact_path=meta["artifact"]["path"],
        sha256=meta["artifact"]["sha256"],
        sha256_verified=True,
        classifier_parameters=meta["pipeline"]["classifier_parameters"],
        feature_count=len(engine.feature_columns),
        feature_names=list(engine.feature_columns),
        classes=list(engine.classes),
        benign_label=meta["classes"]["benign_label"],
        training_data=meta["training_data"],
        internal_validation=meta["internal_validation"],
        limitations=list(meta["limitations"]),
        score_note=meta["outputs"]["note"],
        environment=meta["environment"],
        policy=PolicySettings(
            version=policy.version,
            block_min_malicious_score=policy.block_min_malicious_score,
            allow_max_malicious_score=policy.allow_max_malicious_score,
            high_priority_min_malicious_score=policy.high_priority_min_malicious_score,
            subtype_uncertain_below=policy.subtype_uncertain_below,
            max_imputed_features=policy.max_imputed_features,
            review_only_classes=sorted(policy.review_only_classes),
        ),
        blocklist=BlocklistSettings(
            block_duration_seconds=blocklist.block_duration_seconds,
            protected_networks=[str(network) for network in blocklist.protected_networks],
        ),
        api_limits={"max_batch_size": settings.max_batch_size, "run_cache_size": settings.run_cache_size,
                    "run_cache_max_outcomes": settings.run_cache_max_outcomes},
    )
