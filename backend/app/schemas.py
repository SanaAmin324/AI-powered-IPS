"""Pydantic request/response models for the AI-IPS API (Day 12).

Stage 12.1: shared and system models. Stage 12.2: prediction models.
Stage 12.3: IPS processing, blocklist and explicit event logging models.
"""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints

from backend.app.config import MAX_ALLOWED_BATCH_SIZE

SCORE_NOTE = ("All scores (malicious_probability, predicted_class_probability, class_probabilities) are "
              "UNCALIBRATED model scores - the weighted fraction of trees voting for a class. They are useful "
              "for ranking and thresholds but are not guaranteed real-world probabilities. binary_label comes "
              "from the predicted class, not from a 0.5 threshold on malicious_probability.")

RecordId = Annotated[str, StringConstraints(strict=True, max_length=256)] | StrictInt
SourceIp = Annotated[str, StringConstraints(strict=True, max_length=256)]


class ErrorBody(BaseModel):
    code: str = Field(description="Machine-readable error code, e.g. model_unavailable")
    message: str = Field(description="Human-readable explanation (no internal details)")
    details: Any | None = Field(default=None, description="Optional structured details")


class ErrorResponse(BaseModel):
    error: ErrorBody

    model_config = {"json_schema_extra": {"examples": [
        {"error": {"code": "model_unavailable", "message": "The model is not loaded (see GET /health).",
                   "details": None}}]}}


class RootResponse(BaseModel):
    name: str
    api_version: str
    description: str
    disclaimer: str
    model_loaded: bool
    documentation: dict[str, str]
    endpoints: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_version: str | None = None
    model_sha256: str | None = Field(default=None, description="Checksum verified when the model was loaded")
    model_sha256_verified: bool
    reason: str | None = Field(default=None, description="Why the model is unavailable (code only)")
    simulated: bool = Field(default=True, description="Always true: nothing is blocked for real")

    model_config = {"json_schema_extra": {"examples": [
        {"status": "ok", "model_loaded": True, "model_version": "v1",
         "model_sha256": "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143",
         "model_sha256_verified": True, "reason": None, "simulated": True}]}}


class PolicySettings(BaseModel):
    version: str
    block_min_malicious_score: float
    allow_max_malicious_score: float
    high_priority_min_malicious_score: float
    subtype_uncertain_below: float
    max_imputed_features: int
    review_only_classes: list[str]


class BlocklistSettings(BaseModel):
    block_duration_seconds: float | None = Field(description="None = permanent until unblocked")
    protected_networks: list[str]
    shared_by_all_api_clients: bool = True
    separate_from_dashboard_sessions: bool = True
    persistent: bool = False


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    created_utc: str
    artifact_path: str = Field(description="Project-relative path of the saved pipeline")
    sha256: str
    sha256_verified: bool
    classifier_parameters: dict[str, Any]
    feature_count: int
    feature_names: list[str]
    classes: list[str]
    benign_label: str
    training_data: dict[str, Any]
    internal_validation: dict[str, Any]
    limitations: list[str]
    score_note: str
    environment: dict[str, str]
    policy: PolicySettings
    blocklist: BlocklistSettings
    api_limits: dict[str, int]


# ----------------------------------------------------------------------
# Stage 12.2 - prediction
# ----------------------------------------------------------------------
class PredictRecord(BaseModel):
    """One network-flow record. Only ``features`` is given to the model."""
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any] = Field(
        description="Network-flow feature names and values: exactly the model's 77 features "
                    "(see GET /model/info). Missing, extra or non-numeric features are rejected by the "
                    "prediction engine, never silently dropped. null / NaN / +-Infinity mean 'missing' "
                    "and are imputed with the training median.")
    source_ip: SourceIp | None = Field(
        default=None, description="Optional API metadata echoed back. Not a model feature and not "
                                  "validated or enforced in this endpoint.")
    record_id: RecordId | None = Field(
        default=None, description="Optional client identifier (string or integer) echoed back. "
                                  "Not a model feature.")


class PredictRequest(PredictRecord):
    include_class_scores: bool = Field(default=False, description="Also return the score of every class")


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[PredictRecord] = Field(
        min_length=1, max_length=MAX_ALLOWED_BATCH_SIZE,
        description="Records in the order they should be answered. The configured maximum batch size "
                    "(default 1000, see GET /model/info api_limits) is enforced before any prediction.")
    include_class_scores: bool = Field(default=False, description="Also return the score of every class")


class Prediction(BaseModel):
    """The prediction engine's own output fields (scores are uncalibrated)."""
    predicted_class: str
    binary_label: Literal["BENIGN", "MALICIOUS"] = Field(description="Derived from predicted_class")
    is_malicious: bool
    malicious_probability: float = Field(description="Uncalibrated score: 1 - score(BENIGN)")
    predicted_class_probability: float = Field(description="Uncalibrated score of the predicted class")
    imputed_feature_count: int = Field(description="Features that were missing and filled with the median")
    class_probabilities: dict[str, float] | None = Field(
        default=None, description="Uncalibrated score per class (only when include_class_scores is true)")


class PredictResponse(BaseModel):
    record_id: RecordId | None
    source_ip: str | None
    model_version: str
    prediction: Prediction
    score_note: str = SCORE_NOTE


class FeatureErrorDetails(BaseModel):
    reason: str = Field(description="missing_features, unexpected_features, duplicate_feature_names, "
                                    "non_numeric_value, boolean_value, duplicate_feature_mismatch, "
                                    "no_usable_values or invalid_features")
    features: list[str] = Field(default_factory=list,
                                description="Feature names involved (never their submitted values)")
    feature_count: int = Field(default=0, description="Total number of feature names involved")


class RecordError(BaseModel):
    code: Literal["invalid_features"] = "invalid_features"
    message: str
    details: FeatureErrorDetails


class BatchRecordResult(BaseModel):
    index: int = Field(description="Position of the record in the request (0-based)")
    record_id: RecordId | None
    source_ip: str | None
    status: Literal["ok", "error"]
    prediction: Prediction | None = None
    error: RecordError | None = None


class BatchPredictResponse(BaseModel):
    model_version: str
    total: int
    succeeded: int
    failed: int
    results: list[BatchRecordResult]
    score_note: str = SCORE_NOTE


# ----------------------------------------------------------------------
# Stage 12.3 - IPS processing, blocklist and explicit event logging
# ----------------------------------------------------------------------
IPS_NOTE = ("SIMULATION ONLY: a BLOCK final_action only updates the API's in-memory blocklist; no firewall, "
            "operating-system or network change is made. policy_decision is what the Day 8 model + policy "
            "concluded from the features; final_action/enforcement is what the simulated IPS did. A missing "
            "or invalid source IP is never ALLOWed and never blocked (final_action REVIEW).")
LOGGING_NOTE = ("This run has NOT been logged. Nothing is written to the event database automatically: "
                "call POST /events/log with this run_id to store it (once).")
BLOCKLIST_NOTE = ("In-memory simulation, shared by all API clients and lost when the server restarts. "
                  "Separate from the Streamlit dashboard's per-session blocklists. Read-only: the API "
                  "has no unblock endpoint.")


class IpsRequest(PredictRecord):
    """One record for IPS processing (same structure as POST /predict, without class scores)."""


class BatchIpsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[PredictRecord] = Field(
        min_length=1, max_length=MAX_ALLOWED_BATCH_SIZE,
        description="Records in arrival order; enforcement is applied in this order as one "
                    "all-or-nothing transaction. The configured maximum batch size (default 1000) "
                    "is enforced before any processing.")


class BlockEntryInfo(BaseModel):
    ip: str
    blocked_at: datetime
    expires_at: datetime | None = Field(description="None = permanent until unblocked")
    trigger_count: int = Field(description="Policy BLOCK decisions for this address")
    last_triggered_at: datetime
    dropped_count: int = Field(description="Later records dropped because the address was already blocked")
    last_dropped_at: datetime | None
    first_trigger: dict[str, Any] = Field(description="The decision that created the block")


class PolicyDecisionInfo(BaseModel):
    """The unchanged Day 8 decision (evidence). Scores are uncalibrated."""
    action: Literal["ALLOW", "BLOCK", "REVIEW"]
    primary_reason: str
    warning_flags: list[str]
    priority: str | None = Field(description="Review-queue label for REVIEW decisions, not a severity")
    explanation: str
    predicted_class: str | None
    binary_label: str | None
    malicious_score: float | None
    predicted_class_score: float | None
    imputed_feature_count: int | None
    policy_version: str


class IpsOutcomeInfo(BaseModel):
    index: int = Field(description="Position of the record in the request (0-based)")
    record_id: RecordId | None
    submitted_source_ip: str | None = Field(description="The source_ip exactly as supplied")
    source_ip: str | None = Field(description="Standard form of a valid source IP, else null")
    source_ip_status: Literal["valid", "missing", "invalid"]
    source_ip_error: str | None
    policy_decision: PolicyDecisionInfo
    final_action: Literal["ALLOW", "BLOCK", "REVIEW"] = Field(description="What the simulated IPS did")
    enforcement: str = Field(description="Day 9 reason code for final_action, e.g. NEW_BLOCK")
    policy_wanted_block: bool
    block_entry: BlockEntryInfo | None = Field(description="Blocklist entry after this record, if blocked")
    simulated: bool = True


class IpsProcessResponse(BaseModel):
    run_id: str = Field(description="Pass to POST /events/log to store this run")
    logged: bool = False
    simulated: bool = True
    model_version: str
    outcome: IpsOutcomeInfo
    note: str = IPS_NOTE
    logging_note: str = LOGGING_NOTE
    score_note: str = SCORE_NOTE


class ActionCounts(BaseModel):
    ALLOW: int = 0
    BLOCK: int = 0
    REVIEW: int = 0


class IpsBatchResponse(BaseModel):
    run_id: str = Field(description="Pass to POST /events/log to store this run")
    logged: bool = False
    simulated: bool = True
    model_version: str
    total: int
    final_action_counts: ActionCounts
    policy_action_counts: ActionCounts
    enforcement_counts: dict[str, int]
    outcomes: list[IpsOutcomeInfo]
    note: str = IPS_NOTE
    logging_note: str = LOGGING_NOTE
    score_note: str = SCORE_NOTE


class BlocklistResponse(BaseModel):
    as_of: datetime
    active_count: int
    entries: list[BlockEntryInfo] = Field(description="Active entries, oldest block first")
    settings: BlocklistSettings
    simulated: bool = True
    note: str = BLOCKLIST_NOTE


class EventLogRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=64)] = Field(
        description="run_id returned by POST /ips/process or /ips/process/batch")


class EventLogResponse(BaseModel):
    run_id: str
    batch_id: str = Field(description="Event batch ID assigned by the SQLite event store")
    events_written: int
    logged: bool = True
    note: str = ("Stored in one database transaction. Logging records what the simulated IPS already "
                 "did; it does not change the blocklist.")
