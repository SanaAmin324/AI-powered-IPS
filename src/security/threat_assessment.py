"""Threat assessment and prevention decisions for the AI-IPS (Day 8).

ACADEMIC SIMULATION ONLY. This module never blocks real traffic. "BLOCK" is
just a value in a decision record; no network, firewall or operating-system
action is taken.

Two layers - keep them apart
----------------------------
* What the MODEL establishes (Day 7, fixed): "these 77 flow features look most
  like class X". It can only compare a flow with the 12 classes it learned.
  Its scores are uncalibrated: a malicious_score of 0.9 does NOT mean a 90%
  chance of attack.
* What our POLICY chooses (this module): given that output and the model's
  known weaknesses, should the simulated IPS ALLOW, BLOCK or send the flow to
  human REVIEW? The thresholds below are policy choices, not risk levels.

Decision rules (checked in order; the first match sets the action and the
primary reason; other conditions that also apply are kept as warning flags)

  1. invalid record (engine raised SchemaError)        -> REVIEW  INVALID_INPUT
  2. more imputed features than allowed (default 2)    -> REVIEW  DATA_QUALITY
  3. weak/rare predicted class (Heartbleed,
     Infiltration, Web Attack - SQL Injection)          -> REVIEW  WEAK_CLASS_EVIDENCE
  4. predicted attack, malicious_score >= 0.80         -> BLOCK   ATTACK_HIGH_MALICIOUS_SCORE
  5. predicted attack, malicious_score <  0.80         -> REVIEW  ATTACK_BELOW_BLOCK_THRESHOLD
  6. predicted BENIGN, malicious_score <  0.20         -> ALLOW   BENIGN_LOW_MALICIOUS_SCORE
  7. predicted BENIGN, malicious_score >= 0.20         -> REVIEW  BENIGN_BUT_SUSPICIOUS

Review priority (REVIEW decisions only) is a REVIEW-QUEUE LABEL to help a
human decide what to look at first. It is NOT a measured threat severity:
  HIGH - weak/rare class, or malicious_score >= 0.50
  LOW  - otherwise (including invalid input, which has no prediction)

Known limitation: the model cannot reliably recognise attack types it was
never trained on. In a Friday demonstration, most PortScan and Bot flows were
predicted BENIGN with high scores and would be ALLOWED by this policy. An
ALLOW decision therefore means "no known attack pattern matched", never
"this traffic is safe".
"""

import datetime
import decimal
import functools
import ipaddress
import json
import math
import numbers
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from src.ml.prediction_engine import DEFAULT_METADATA_PATH, SchemaError

BENIGN_LABEL = "BENIGN"
MALICIOUS_LABEL = "MALICIOUS"

# Web attack classes the model often confuses with each other (Day 6)
WEB_ATTACK_CLASSES = frozenset({"Web Attack - Brute Force", "Web Attack - XSS"})

SCORE_NOTE = ("malicious_score and predicted_class_score are uncalibrated model scores, "
              "not calibrated real-world probabilities")


@functools.lru_cache(maxsize=None)
def supported_classes(metadata_path=DEFAULT_METADATA_PATH):
    """The 12 class names the saved Day 7 model supports, read from its metadata.

    Only the small JSON metadata file is read (the model itself is not
    loaded). The result is cached. decide() uses it by default, so an unknown
    class name such as "PortScan" can never produce a decision.
    """
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    labels = metadata["classes"]["labels"]
    if (not isinstance(labels, list) or not labels
            or not all(isinstance(c, str) and c for c in labels) or BENIGN_LABEL not in labels):
        raise ValueError(f"invalid class list in {Path(metadata_path).name}")
    return frozenset(labels)


# --------------------------------------------------------------------------
# Read-only context
# --------------------------------------------------------------------------

# Values that cannot be changed after creation and may appear in a context
_IMMUTABLE_SCALARS = (str, bytes, bool, int, float, complex, decimal.Decimal, type(None),
                      datetime.date, datetime.time, datetime.timedelta, uuid.UUID, Enum,
                      ipaddress.IPv4Address, ipaddress.IPv6Address,
                      ipaddress.IPv4Network, ipaddress.IPv6Network, np.generic)


def _check_key(key, path):
    """Validate a context dictionary key and return it unchanged.

    Allowed keys are the same immutable scalars as values, or tuples /
    frozensets built only from them. Anything else (e.g. a custom object that
    happens to be hashable) raises TypeError; keys are never converted to text.
    """
    if isinstance(key, (tuple, frozenset)):
        for item in key:
            _check_key(item, path)
        return key
    if isinstance(key, _IMMUTABLE_SCALARS):
        return key
    raise TypeError(f"context key {key!r} at {path} has unsupported type {type(key).__name__}; "
                    "use strings, numbers or other immutable values as keys")


def _freeze(value, path):
    """Return a read-only copy of a context value (recursively).

    dict -> read-only mapping (keys validated), list/tuple -> tuple,
    set -> frozenset. Other mutable objects are rejected, because they could
    be changed later.
    """
    if isinstance(value, Mapping):
        return MappingProxyType({
            _check_key(key, path): _freeze(item, f"{path}[{key!r}]")
            for key, item in value.items()
        })
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{path}[{i}]") for i, item in enumerate(value))
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item, f"{path}{{...}}") for item in value)
    if isinstance(value, _IMMUTABLE_SCALARS):
        return value
    raise TypeError(f"context value at {path} has unsupported type {type(value).__name__}; "
                    "use numbers, strings, dates, IP addresses, or dicts/lists of these")


def freeze_context(context):
    """Validate and freeze a context. Used by every decision path, so invalid
    context types always raise TypeError."""
    if context is None:
        return MappingProxyType({})
    if not isinstance(context, Mapping):
        raise TypeError(f"context must be a mapping or None, got {type(context).__name__}")
    return _freeze(context, "context")


def _thaw(value):
    """Plain-dict copy of a frozen context (for to_dict / DataFrames)."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


class Action(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"      # simulated only - nothing is blocked
    REVIEW = "REVIEW"


class Reason:
    """Reason codes used as primary reasons and/or warning flags."""
    INVALID_INPUT = "INVALID_INPUT"
    DATA_QUALITY = "DATA_QUALITY"
    WEAK_CLASS_EVIDENCE = "WEAK_CLASS_EVIDENCE"
    ATTACK_HIGH_MALICIOUS_SCORE = "ATTACK_HIGH_MALICIOUS_SCORE"
    ATTACK_BELOW_BLOCK_THRESHOLD = "ATTACK_BELOW_BLOCK_THRESHOLD"
    BENIGN_LOW_MALICIOUS_SCORE = "BENIGN_LOW_MALICIOUS_SCORE"
    BENIGN_BUT_SUSPICIOUS = "BENIGN_BUT_SUSPICIOUS"
    # warning flags only
    WEB_ATTACK_SUBTYPE_UNCERTAIN = "WEB_ATTACK_SUBTYPE_UNCERTAIN"
    SUBTYPE_UNCERTAIN = "SUBTYPE_UNCERTAIN"


class Priority:
    HIGH = "HIGH"
    LOW = "LOW"


# --------------------------------------------------------------------------
# Policy configuration
# --------------------------------------------------------------------------

def _check_score_setting(name, value, low_inclusive, high_inclusive, low=0.0, high=1.0):
    """A threshold must be a real, finite number within its allowed range."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    above_low = value >= low if low_inclusive else value > low
    below_high = value <= high if high_inclusive else value < high
    if not (above_low and below_high):
        left = "[" if low_inclusive else "("
        right = "]" if high_inclusive else ")"
        raise ValueError(f"{name} must be in {left}{low}, {high}{right}, got {value!r}")


@dataclass(frozen=True)
class PolicyConfig:
    """All policy settings in one validated, read-only object.

    Invalid settings raise ValueError; they are never silently corrected.
    Thresholds are policy choices applied to UNCALIBRATED scores.
    """
    block_min_malicious_score: float = 0.80   # BLOCK if attack and score >= this
    allow_max_malicious_score: float = 0.20   # ALLOW if BENIGN and score <  this
    high_priority_min_malicious_score: float = 0.50
    subtype_uncertain_below: float = 0.70     # flag attack subtype if class score < this
    max_imputed_features: int = 2             # training never had more than 2
    review_only_classes: frozenset = frozenset(
        {"Heartbleed", "Infiltration", "Web Attack - SQL Injection"}
    )
    version: str = "v1"

    def __post_init__(self):
        _check_score_setting("block_min_malicious_score", self.block_min_malicious_score,
                             low_inclusive=False, high_inclusive=True)
        _check_score_setting("allow_max_malicious_score", self.allow_max_malicious_score,
                             low_inclusive=False, high_inclusive=True)
        _check_score_setting("high_priority_min_malicious_score",
                             self.high_priority_min_malicious_score,
                             low_inclusive=True, high_inclusive=True)
        _check_score_setting("subtype_uncertain_below", self.subtype_uncertain_below,
                             low_inclusive=True, high_inclusive=True)
        if self.allow_max_malicious_score > self.block_min_malicious_score:
            raise ValueError("allow_max_malicious_score must not exceed block_min_malicious_score")

        imputed = self.max_imputed_features
        if isinstance(imputed, bool) or not isinstance(imputed, numbers.Integral) or imputed < 0:
            raise ValueError(f"max_imputed_features must be a non-negative integer, got {imputed!r}")

        classes = self.review_only_classes
        if not isinstance(classes, frozenset) or not all(
            isinstance(c, str) and c.strip() for c in classes
        ):
            raise ValueError("review_only_classes must be a frozenset of non-empty class names")
        if BENIGN_LABEL in classes:
            raise ValueError("BENIGN cannot be a review-only attack class")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a non-empty string")


# --------------------------------------------------------------------------
# Decision record
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ThreatDecision:
    action: Action
    primary_reason: str
    warning_flags: tuple
    priority: str | None          # REVIEW only; a review-queue label, not severity
    explanation: str
    predicted_class: str | None
    binary_label: str | None
    malicious_score: float | None
    predicted_class_score: float | None
    imputed_feature_count: int | None
    policy_version: str
    score_note: str = SCORE_NOTE
    # Read-only copy of the caller's context (nested values frozen too).
    # Passed through for later stages (e.g. Day 9); never used by the policy.
    context: Mapping = field(default_factory=lambda: MappingProxyType({}))
    error: str | None = None                     # only for INVALID_INPUT

    def __post_init__(self):
        # Guarantee read-only context even if ThreatDecision is built directly
        object.__setattr__(self, "context", freeze_context(self.context))

    def to_dict(self):
        result = {name: getattr(self, name) for name in self.__dataclass_fields__}
        result["action"] = self.action.value
        result["warning_flags"] = list(self.warning_flags)
        result["context"] = _thaw(self.context)   # an independent plain copy
        return result


# --------------------------------------------------------------------------
# Validation of one prediction row from the Day 7 engine
# --------------------------------------------------------------------------

REQUIRED_FIELDS = (
    "predicted_class", "binary_label", "is_malicious",
    "malicious_probability", "predicted_class_probability", "imputed_feature_count",
)
_TOLERANCE = 1e-9


def _score(prediction, name):
    value = prediction[name]
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"'{name}' must be a finite number, got {value!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"'{name}' must be between 0 and 1, got {value!r}")
    return float(value)


def _validate_prediction(prediction, known_classes):
    """Check a Day 7 prediction row. A malformed row indicates a bug, so it
    raises ValueError instead of guessing a decision."""
    if not isinstance(prediction, Mapping):
        raise ValueError(f"prediction must be a mapping, got {type(prediction).__name__}")
    missing = [f for f in REQUIRED_FIELDS if f not in prediction]
    if missing:
        raise ValueError(f"prediction is missing field(s): {missing}")

    predicted = prediction["predicted_class"]
    if not isinstance(predicted, str) or not predicted:
        raise ValueError(f"'predicted_class' must be a non-empty string, got {predicted!r}")
    if known_classes is not None and predicted not in known_classes:
        raise ValueError(f"unknown predicted_class {predicted!r}")

    expected_binary = BENIGN_LABEL if predicted == BENIGN_LABEL else MALICIOUS_LABEL
    if prediction["binary_label"] != expected_binary:
        raise ValueError(f"binary_label {prediction['binary_label']!r} contradicts "
                         f"predicted_class {predicted!r}")
    is_malicious = prediction["is_malicious"]
    if not isinstance(is_malicious, (bool, np.bool_)):
        raise ValueError(f"'is_malicious' must be a boolean, got {is_malicious!r}")
    if bool(is_malicious) != (predicted != BENIGN_LABEL):
        raise ValueError("is_malicious contradicts predicted_class")

    malicious_score = _score(prediction, "malicious_probability")
    class_score = _score(prediction, "predicted_class_probability")
    # Consistency of the two scores (both come from the same score vector)
    if predicted == BENIGN_LABEL and abs(class_score - (1.0 - malicious_score)) > _TOLERANCE:
        raise ValueError("for BENIGN, predicted_class_probability must equal 1 - malicious_probability")
    if predicted != BENIGN_LABEL and class_score > malicious_score + _TOLERANCE:
        raise ValueError("an attack class score cannot exceed the malicious score")

    imputed = prediction["imputed_feature_count"]
    if isinstance(imputed, bool) or not isinstance(imputed, numbers.Integral) or imputed < 0:
        raise ValueError(f"'imputed_feature_count' must be a non-negative integer, got {imputed!r}")

    return predicted, expected_binary, malicious_score, class_score, int(imputed)


# --------------------------------------------------------------------------
# The policy
# --------------------------------------------------------------------------

def _resolve_known_classes(known_classes, config):
    """Return the set of classes a prediction may have.

    * Default: the 12 classes in the saved model metadata.
    * An explicit list may NARROW that set, but never widen it: any class
      outside the metadata (e.g. PortScan, DDoS, Bot) raises ValueError, so an
      unsupported class can never become eligible for ALLOW or BLOCK.
    * BENIGN and the configured weak-evidence classes must be included.
    """
    supported = supported_classes()
    if known_classes is None:
        known = supported
    else:
        if isinstance(known_classes, str):
            raise ValueError("known_classes must be a collection of class names, not a string")
        known = frozenset(known_classes)
        if not all(isinstance(c, str) for c in known):
            raise ValueError("known_classes must contain only class-name strings")
        unsupported = known - supported
        if unsupported:
            raise ValueError(f"known_classes contains classes not supported by the model: "
                             f"{sorted(unsupported)}")
    if BENIGN_LABEL not in known:
        raise ValueError("known_classes must include BENIGN")
    unknown_weak = set(config.review_only_classes) - known
    if unknown_weak:
        raise ValueError(f"review_only_classes not supported by the model: {sorted(unknown_weak)}")
    return known


def decide(prediction, config=PolicyConfig(), context=None, known_classes=None):
    """Turn ONE prediction row from the Day 7 engine into a decision.

    Pure function: no model, no I/O, the input is not modified.

    prediction    : mapping with the Day 7 output fields (see REQUIRED_FIELDS)
    config        : PolicyConfig
    context       : optional mapping (e.g. flow id, source IP). A read-only copy
                    is stored in the decision; it never influences the decision.
                    A non-mapping or a mutable/unsupported value raises TypeError.
    known_classes : valid class names. Defaults to the 12 classes in the saved
                    model metadata, so an unknown class raises ValueError.
    """
    if not isinstance(config, PolicyConfig):
        raise TypeError("config must be a PolicyConfig")
    frozen_context = freeze_context(context)
    known = _resolve_known_classes(known_classes, config)

    predicted, binary, m, class_score, imputed = _validate_prediction(prediction, known)
    is_attack = predicted != BENIGN_LABEL

    # Every condition is evaluated, so later warnings are not hidden
    conditions = {
        Reason.DATA_QUALITY: imputed > config.max_imputed_features,
        Reason.WEAK_CLASS_EVIDENCE: predicted in config.review_only_classes,
        Reason.WEB_ATTACK_SUBTYPE_UNCERTAIN: predicted in WEB_ATTACK_CLASSES,
        Reason.SUBTYPE_UNCERTAIN: is_attack and class_score < config.subtype_uncertain_below,
    }

    # Rules in order - the first match sets the action and primary reason
    if conditions[Reason.DATA_QUALITY]:
        action, primary = Action.REVIEW, Reason.DATA_QUALITY
        text = (f"{imputed} features were missing or infinite and had to be imputed "
                f"(policy limit {config.max_imputed_features}); the prediction is not trusted.")
    elif conditions[Reason.WEAK_CLASS_EVIDENCE]:
        action, primary = Action.REVIEW, Reason.WEAK_CLASS_EVIDENCE
        text = (f"Predicted {predicted}, a class with very few training examples; "
                "always sent to human review.")
    elif is_attack and m >= config.block_min_malicious_score:
        action, primary = Action.BLOCK, Reason.ATTACK_HIGH_MALICIOUS_SCORE
        text = (f"Predicted {predicted} with malicious score {m:.3f} "
                f"(>= {config.block_min_malicious_score:.2f}): simulated block.")
    elif is_attack:
        action, primary = Action.REVIEW, Reason.ATTACK_BELOW_BLOCK_THRESHOLD
        text = (f"Predicted {predicted} with malicious score {m:.3f} "
                f"(< {config.block_min_malicious_score:.2f} block threshold).")
    elif m < config.allow_max_malicious_score:
        action, primary = Action.ALLOW, Reason.BENIGN_LOW_MALICIOUS_SCORE
        text = (f"Predicted BENIGN with malicious score {m:.3f} "
                f"(< {config.allow_max_malicious_score:.2f}). No known attack pattern matched; "
                "attack types not seen in training cannot be ruled out.")
    else:
        action, primary = Action.REVIEW, Reason.BENIGN_BUT_SUSPICIOUS
        text = (f"Predicted BENIGN, but malicious score {m:.3f} "
                f"(>= {config.allow_max_malicious_score:.2f}) is too high to allow automatically.")

    flags = tuple(code for code, applies in conditions.items() if applies and code != primary)
    if Reason.WEB_ATTACK_SUBTYPE_UNCERTAIN in flags:
        text += " Brute Force and XSS are often confused; the web-attack subtype is uncertain."
    elif Reason.SUBTYPE_UNCERTAIN in flags:
        text += f" The attack subtype is uncertain (class score {class_score:.3f})."
    if Reason.WEAK_CLASS_EVIDENCE in flags:
        text += f" Warning: {predicted} has very few training examples."

    priority = None
    if action is Action.REVIEW:
        high = (conditions[Reason.WEAK_CLASS_EVIDENCE]
                or m >= config.high_priority_min_malicious_score)
        priority = Priority.HIGH if high else Priority.LOW

    return ThreatDecision(
        action=action,
        primary_reason=primary,
        warning_flags=flags,
        priority=priority,
        explanation=text,
        predicted_class=predicted,
        binary_label=binary,
        malicious_score=m,
        predicted_class_score=class_score,
        imputed_feature_count=imputed,
        policy_version=config.version,
        context=frozen_context,
    )


def invalid_input_decision(error, config=PolicyConfig(), context=None):
    """Decision for a record the engine rejected (no prediction exists).

    Context is validated exactly like in decide(): TypeError if invalid.
    """
    if not isinstance(config, PolicyConfig):
        raise TypeError("config must be a PolicyConfig")
    frozen_context = freeze_context(context)
    return ThreatDecision(
        action=Action.REVIEW,
        primary_reason=Reason.INVALID_INPUT,
        warning_flags=(),
        priority=Priority.LOW,
        explanation=f"The record could not be assessed: {error}",
        predicted_class=None,
        binary_label=None,
        malicious_score=None,
        predicted_class_score=None,
        imputed_feature_count=None,
        policy_version=config.version,
        context=frozen_context,
        error=str(error),
    )


# --------------------------------------------------------------------------
# Connecting to the Day 7 prediction engine
# --------------------------------------------------------------------------

def _count_records(records):
    """Number of records in a batch, without predicting (same forms the engine accepts)."""
    if isinstance(records, pd.DataFrame):
        return len(records)
    if isinstance(records, (dict, pd.Series)):
        return 1
    if isinstance(records, (list, tuple)):
        return len(records)
    raise TypeError(f"unsupported records type {type(records).__name__}")


def _split_records(records):
    """Split a batch into single records (same forms the engine accepts)."""
    if isinstance(records, pd.DataFrame):
        return [records.iloc[[i]] for i in range(len(records))]
    if isinstance(records, (dict, pd.Series)):
        return [records]
    if isinstance(records, (list, tuple)):
        return list(records)
    raise TypeError(f"unsupported records type {type(records).__name__}")


def assess_records(engine, records, config=PolicyConfig(), contexts=None):
    """Predict with the Day 7 engine and decide an action for every record.

    * Returns one ThreatDecision per record, in input order.
    * If the batch contains invalid records (the engine raises SchemaError),
      each record is re-checked on its own: invalid ones get
      REVIEW / INVALID_INPUT, the others are assessed normally.
    * Only SchemaError is recovered from. Wrong input types (TypeError), model
      integrity failures and any other error stop the assessment.
    * Contexts are checked (count and types) BEFORE the engine is called.
    * The engine is only asked to predict; nothing is trained or changed.
    """
    if not isinstance(config, PolicyConfig):
        raise TypeError("config must be a PolicyConfig")
    known = _resolve_known_classes(engine.classes, config)

    # Validate everything about the request before any prediction work
    n_records = _count_records(records)
    if contexts is None:
        frozen_contexts = [MappingProxyType({})] * n_records
    else:
        contexts = list(contexts)
        if len(contexts) != n_records:
            raise ValueError(f"got {len(contexts)} contexts for {n_records} records")
        frozen_contexts = [freeze_context(c) for c in contexts]

    try:
        predictions = engine.predict(records)
        results = [row.to_dict() for _, row in predictions.iterrows()]
    except SchemaError:
        singles = _split_records(records)
        if not singles:
            raise  # an empty batch has nothing to assess
        results = []
        for single in singles:
            try:
                results.append(engine.predict(single).iloc[0].to_dict())
            except SchemaError as error:
                results.append(error)

    if len(results) != n_records:
        raise RuntimeError(f"engine returned {len(results)} results for {n_records} records")

    decisions = []
    for result, context in zip(results, frozen_contexts):
        if isinstance(result, Exception):
            decisions.append(invalid_input_decision(result, config, context))
        else:
            decisions.append(decide(result, config, context, known_classes=known))
    return decisions


def decisions_to_frame(decisions):
    """Convert decisions to a DataFrame (warning flags joined with ';')."""
    rows = []
    for decision in decisions:
        row = decision.to_dict()
        row["warning_flags"] = ";".join(row["warning_flags"])
        rows.append(row)
    return pd.DataFrame(rows)
