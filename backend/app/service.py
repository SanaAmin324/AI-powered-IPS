"""Prediction and IPS helpers shared by the API routes (Day 12, stages 12.2-12.3).

All feature validation, preprocessing and inference is done by the Day 7
PredictionEngine. This module only:

* passes each record's ``features`` (never source_ip / record_id) to the engine,
* isolates per-record SchemaError failures in a batch,
* turns engine output into response models, and
* describes a SchemaError safely (reason code + model feature names only;
  the engine's message can contain submitted values and is never returned).

Callers must hold the application lock (``app.state.lock``) while calling the
engine through these helpers.
"""

import math
import re
from collections.abc import Mapping

from backend.app.errors import INVALID_FEATURES, ApiError, model_unavailable
from backend.app.schemas import (BlockEntryInfo, FeatureErrorDetails, IpsOutcomeInfo, PolicyDecisionInfo,
                                 Prediction, RecordError)
from src.event_logging.events import INVALID_INPUT_REASON
from src.ml.prediction_engine import DUPLICATE_FEATURE, DUPLICATE_OF, SchemaError

MAX_LISTED_FEATURES = 20      # cap on names returned in error details
MAX_NAME_LENGTH = 100         # submitted names are truncated to this length

INVALID_FEATURES_MESSAGE = "The record's features do not match the model's input schema."

# Errors decided by the feature NAMES alone. Every record with the same set of
# names fails in the same way, so a batch group failing with one of these does
# not need to be split. (An unrecognised message is treated as value-level:
# that only costs speed, never correctness.)
_NAME_LEVEL_REASONS = {"missing_features", "unexpected_features", "duplicate_feature_names"}
_COLUMN_IN_MESSAGE = re.compile(r"^Column '(?P<name>.*)' contains (?P<kind>boolean|non-numeric) values")


def require_engine(app):
    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise model_unavailable()
    return engine


def _safe_names(names):
    names = [str(name) for name in names]
    return [name if len(name) <= MAX_NAME_LENGTH else name[:MAX_NAME_LENGTH] + "..."
            for name in names[:MAX_LISTED_FEATURES]], len(names)


def describe_schema_error(engine, features, error):
    """Return FeatureErrorDetails for a SchemaError raised on ``features``."""
    message = str(error)
    names = [str(name).strip() for name in features]
    model_features = set(engine.feature_columns)

    if message.startswith("Duplicated column names"):
        seen, duplicated = set(), []
        for name in names:
            if name in seen and name not in duplicated:
                duplicated.append(name)
            seen.add(name)
        reason, involved = "duplicate_feature_names", duplicated
    elif "required feature(s) missing" in message:
        reason = "missing_features"
        involved = [name for name in engine.feature_columns if name not in set(names)]
    elif message.startswith("Unexpected column(s)"):
        reason = "unexpected_features"
        involved = [name for name in names if name not in model_features and name != DUPLICATE_FEATURE]
    elif message.startswith(f"'{DUPLICATE_FEATURE}' differs"):
        reason, involved = "duplicate_feature_mismatch", [DUPLICATE_FEATURE, DUPLICATE_OF]
    elif "no usable feature values" in message:
        reason, involved = "no_usable_values", []
    else:
        match = _COLUMN_IN_MESSAGE.match(message)
        if match:
            reason = "boolean_value" if match["kind"] == "boolean" else "non_numeric_value"
            column = match["name"]
            # Only name a column the model knows (it always is, since unexpected
            # names are rejected first - this is a safety net).
            involved = [column] if column in model_features or column == DUPLICATE_FEATURE else []
        else:
            reason, involved = "invalid_features", []

    listed, count = _safe_names(involved)
    return FeatureErrorDetails(reason=reason, features=listed, feature_count=count)


def record_error(engine, features, error):
    return RecordError(message=INVALID_FEATURES_MESSAGE,
                       details=describe_schema_error(engine, features, error))


def to_prediction(row, classes, include_class_scores):
    """Convert one engine result (dict or Series row) to the Prediction model."""
    scores = None
    if include_class_scores:
        scores = {label: float(row[f"probability_{label}"]) for label in classes}
    prediction = Prediction(
        predicted_class=str(row["predicted_class"]),
        binary_label=str(row["binary_label"]),
        is_malicious=bool(row["is_malicious"]),
        malicious_probability=float(row["malicious_probability"]),
        predicted_class_probability=float(row["predicted_class_probability"]),
        imputed_feature_count=int(row["imputed_feature_count"]),
        class_probabilities=scores,
    )
    if not (math.isfinite(prediction.malicious_probability)
            and math.isfinite(prediction.predicted_class_probability)):
        raise RuntimeError("Prediction engine returned a non-finite score")
    return prediction


def predict_single(engine, features, include_class_scores):
    """Predict one record. Raises SchemaError for invalid features."""
    result = engine.predict_one(dict(features), include_class_scores=include_class_scores)
    return to_prediction(result, engine.classes, include_class_scores)


def screen_records(engine, feature_dicts):
    """Find the records the engine rejects, judging each record on its own.

    Returns (valid_groups, errors):
      valid_groups : list of position lists; each list shares one set of
                     feature names and passed the engine's validation
      errors       : {position: FeatureErrorDetails} for rejected records

    Only SchemaError counts as a rejection; any other exception propagates.

    Why not validate the whole list in one call: the engine builds one table
    from the union of all records' feature names, so a record missing a
    feature would be imputed instead of rejected when another record has it.
    Records are therefore grouped by their exact set of feature names. Each
    group is validated with the engine's own prepare_features (no inference);
    a failing group is narrowed down until the invalid records are found
    (name-level failures apply to the whole group and need no splitting).
    Every valid/invalid verdict comes from the engine.

    Cost: one validation call takes ~40 ms whatever its size, so a batch with
    many invalid values needs roughly one call per invalid record.
    """
    errors = {}
    groups = {}
    for position, features in enumerate(feature_dicts):
        groups.setdefault(frozenset(features), []).append(position)

    def screen(positions):
        """Validate with the engine's prepare_features; return the valid positions."""
        if not positions:
            return []
        records = [feature_dicts[p] for p in positions]
        try:
            engine.prepare_features([dict(record) for record in records])
            return list(positions)
        except SchemaError as error:
            details = describe_schema_error(engine, records[0], error)
            if len(positions) == 1:
                errors[positions[0]] = details
                return []
            if details.reason in _NAME_LEVEL_REASONS:      # same names -> same failure for all
                for position in positions:
                    errors[position] = details
                return []
            if details.reason == "no_usable_values":       # the engine lists the exact rows
                failed = _positions_in_message(error, len(positions))
                if failed:
                    for offset in failed:
                        errors[positions[offset]] = details
                    return screen([p for i, p in enumerate(positions) if i not in failed])
            # Value-level failure. If the engine named a column, try first the
            # records whose value there is not a plain JSON number/null (only they
            # can have caused it); the rest are re-checked separately. Otherwise,
            # or if that does not narrow the group, split it in half.
            suspects = _suspects(records, positions, details)
            if 0 < len(suspects) < len(positions):
                suspect_set = set(suspects)
                clean = [p for p in positions if p not in suspect_set]
                return sorted(screen(suspects) + screen(clean))
            middle = len(positions) // 2
            return screen(positions[:middle]) + screen(positions[middle:])

    valid_groups = [valid for valid in (screen(positions) for positions in groups.values()) if valid]
    return valid_groups, errors


def predict_isolated(engine, feature_dicts, include_class_scores):
    """Predict a batch, isolating invalid records (see screen_records).

    Returns a list (same order as the input) whose items are either a
    Prediction or a RecordError. Only SchemaError is treated as a per-record
    failure; any other exception propagates unchanged.
    """
    outcomes = [None] * len(feature_dicts)
    valid_groups, errors = screen_records(engine, feature_dicts)
    for position, details in errors.items():
        outcomes[position] = RecordError(message=INVALID_FEATURES_MESSAGE, details=details)
    for valid in valid_groups:
        # Records that pass individually also pass together (all checks are
        # per value or per row, and they share one set of feature names).
        frame = engine.predict([dict(feature_dicts[p]) for p in valid],
                               include_class_scores=include_class_scores)
        if len(frame) != len(valid):
            raise RuntimeError("Prediction engine returned an unexpected number of results")
        for position, row in zip(valid, frame.to_dict("records")):
            outcomes[position] = to_prediction(row, engine.classes, include_class_scores)
    return outcomes


def _positions_in_message(error, size):
    match = re.search(r"position \[([\d,\s]*)\]", str(error))
    if not match:
        return set()
    failed = {int(part) for part in match.group(1).split(",") if part.strip()}
    return failed if all(0 <= offset < size for offset in failed) else set()


def _is_plain_number(value):
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _suspects(records, positions, details):
    if details.reason not in ("non_numeric_value", "boolean_value") or not details.features:
        return []
    column = details.features[0]
    suspects = []
    for position, record in zip(positions, records):
        values = [value for key, value in record.items() if str(key).strip() == column]
        if not all(_is_plain_number(value) for value in values):
            suspects.append(position)
    return suspects


# ----------------------------------------------------------------------
# Stage 12.3 - IPS outcomes and blocklist entries -> response models
# ----------------------------------------------------------------------
INVALID_INPUT_EXPLANATION = "The record could not be assessed: its features do not match the model's input schema."


def require_ips(app):
    ips = getattr(app.state, "ips", None)
    if ips is None:
        raise model_unavailable()
    return ips


def block_entry_info(entry):
    if entry is None:
        return None
    return BlockEntryInfo(ip=entry.ip, blocked_at=entry.blocked_at, expires_at=entry.expires_at,
                          trigger_count=entry.trigger_count, last_triggered_at=entry.last_triggered_at,
                          dropped_count=entry.dropped_count, last_dropped_at=entry.last_dropped_at,
                          first_trigger=_plain(entry.first_trigger))


def _plain(value):
    """Read-only mappings/tuples from Day 8/9 snapshots -> plain JSON-friendly values."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def policy_decision_info(decision):
    # An INVALID_INPUT explanation embeds the engine's message, which can
    # contain submitted values: replace it with a safe text.
    invalid = decision.primary_reason == INVALID_INPUT_REASON
    return PolicyDecisionInfo(
        action=decision.action.value, primary_reason=decision.primary_reason,
        warning_flags=list(decision.warning_flags), priority=decision.priority,
        explanation=INVALID_INPUT_EXPLANATION if invalid else decision.explanation,
        predicted_class=decision.predicted_class, binary_label=decision.binary_label,
        malicious_score=decision.malicious_score, predicted_class_score=decision.predicted_class_score,
        imputed_feature_count=decision.imputed_feature_count, policy_version=decision.policy_version)


def outcome_info(outcome, submitted_source_ip):
    if outcome.source_ip is not None:
        status = "valid"
    elif submitted_source_ip is None or not str(submitted_source_ip).strip():
        status = "missing"
    else:
        status = "invalid"
    return IpsOutcomeInfo(
        index=outcome.position, record_id=outcome.record_id, submitted_source_ip=submitted_source_ip,
        source_ip=outcome.source_ip, source_ip_status=status,
        source_ip_error=None if status == "valid" else
        ("no source IP was supplied" if status == "missing" else outcome.source_ip_error),
        policy_decision=policy_decision_info(outcome.policy_decision),
        final_action=outcome.final_action.value, enforcement=outcome.enforcement,
        policy_wanted_block=outcome.policy_wanted_block,
        block_entry=block_entry_info(outcome.block_entry), simulated=outcome.simulated)


def invalid_records_error(records, errors):
    """HTTP 422 for an IPS request with records whose features the engine rejects."""
    listed = [{"index": index, "record_id": records[index].record_id, **errors[index].model_dump()}
              for index in sorted(errors)][:MAX_LISTED_RECORDS]
    return ApiError(422, INVALID_FEATURES,
                    "Some records' features do not match the model's input schema. Nothing was "
                    "processed or enforced.",
                    {"invalid_count": len(errors), "records": listed})


MAX_LISTED_RECORDS = 50
