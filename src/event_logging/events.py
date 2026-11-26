"""Security event model for the AI-IPS event log (Day 10).

LOCAL ACADEMIC SIMULATION - not a production security logging service.

This module turns one Day 9 IPSOutcome into a plain, validated, read-only
SecurityEvent that the SQLite store can save. It deliberately imports nothing
from src.ml or src.security (only the Python standard library): it reads the
outcome by attribute name, so the event log is not coupled to the model or the
policy code.

What is (and is not) recorded
-----------------------------
* Recorded: position, record ID, source IP (when valid), the Day 8 policy
  decision (class, binary label, uncalibrated scores, action, reason, warning
  flags, priority, explanation, error), the Day 9 final action and enforcement
  reason, and block counts/times when an IP block applies.
* Not recorded: the 77 model feature values (they are not part of an outcome
  and are not needed for any query).
* Scores are uncalibrated model scores, not real-world probabilities.
* Source IPs are stored as plain text. The project only uses documentation
  addresses, but in a real deployment IP addresses can be personal data.

Record IDs
----------
Accepted: None, strings, integers (not bool) and tuples built from these
(nested tuples allowed). A SecurityEvent keeps the validated value itself;
the database stores it as compact JSON, which keeps every type distinct:
    5 -> 5        "5" -> "5" (with quotes)       ("flow", 3) -> ["flow",3]
    '["flow",3]' -> "[\\"flow\\",3]"             None -> SQL NULL
so different IDs can never be stored as the same text.

Supported classes
-----------------
Predicted class names are checked against the 12 classes listed in
models/model_metadata_v1.json (read as plain JSON; the model is not loaded).
"""

import functools
import ipaddress
import json
import math
import numbers
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata_v1.json"
SCORE_TOLERANCE = 1e-9

ACTIONS = ("ALLOW", "BLOCK", "REVIEW")
BINARY_LABELS = ("BENIGN", "MALICIOUS")
PRIORITIES = ("HIGH", "LOW")
INVALID_INPUT_REASON = "INVALID_INPUT"

# Copy of the Day 9 Enforcement codes (a test checks they stay in sync).
# Each code allows exactly one final action.
ENFORCEMENT_FINAL_ACTION = {
    "NEW_BLOCK": "BLOCK",
    "BLOCKED_BY_EXISTING_RULE": "BLOCK",
    "POLICY_ALLOW": "ALLOW",
    "POLICY_REVIEW": "REVIEW",
    "BLOCK_SUPPRESSED_PROTECTED_IP": "REVIEW",
    "BLOCK_NOT_ENFORCED_INVALID_IP": "REVIEW",
    "NO_VALID_SOURCE_IP": "REVIEW",
}
ENFORCEMENT_CODES = tuple(ENFORCEMENT_FINAL_ACTION)
CODES_WITH_BLOCK_ENTRY = frozenset({"NEW_BLOCK", "BLOCKED_BY_EXISTING_RULE"})
CODES_WITHOUT_SOURCE_IP = frozenset({"BLOCK_NOT_ENFORCED_INVALID_IP", "NO_VALID_SOURCE_IP"})
# Policy action each code requires (None = any policy action)
ENFORCEMENT_POLICY_ACTION = {
    "NEW_BLOCK": "BLOCK",
    "BLOCKED_BY_EXISTING_RULE": None,
    "POLICY_ALLOW": "ALLOW",
    "POLICY_REVIEW": "REVIEW",
    "BLOCK_SUPPRESSED_PROTECTED_IP": "BLOCK",
    "BLOCK_NOT_ENFORCED_INVALID_IP": "BLOCK",
    "NO_VALID_SOURCE_IP": None,          # ALLOW or REVIEW (BLOCK is checked below)
}


class EventValidationError(ValueError):
    """An event (or the outcome it came from) is malformed."""


# --------------------------------------------------------------------------
# Small validated value helpers (shared with the store)
# --------------------------------------------------------------------------

def format_utc(value):
    """Aware datetime -> fixed-width UTC text 'YYYY-MM-DDTHH:MM:SS.ffffffZ'.

    Fixed width means text order equals time order, so SQLite can compare
    and sort these strings directly.
    """
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise EventValidationError(f"expected a timezone-aware datetime, got {value!r}")
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def normalize_source_ip(value):
    """Validate a source IP; return (standard text, version) or (None, None).

    Same rules as Day 9: IPv4/IPv6 only; IPv4 written as IPv6 becomes IPv4;
    ranges, ports, zone suffixes, unspecified, multicast and the IPv4
    broadcast address are rejected.
    """
    if value is None:
        return None, None
    if isinstance(value, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        address = value
    elif isinstance(value, str):
        text = value.strip()
        if not text or "/" in text or "%" in text:
            raise EventValidationError(f"invalid source IP {value!r}")
        try:
            address = ipaddress.ip_address(text)
        except ValueError:
            raise EventValidationError(f"invalid source IP {value!r}") from None
    else:
        raise EventValidationError(f"source IP must be text, got {type(value).__name__}")
    if isinstance(address, ipaddress.IPv6Address):
        if address.scope_id is not None:
            raise EventValidationError(f"invalid source IP {value!r} (zone suffix)")
        if address.ipv4_mapped is not None:
            address = address.ipv4_mapped
    if (address.is_unspecified or address.is_multicast
            or address == ipaddress.IPv4Address("255.255.255.255")):
        raise EventValidationError(f"{address} is not a valid single source address")
    return str(address), address.version


@functools.lru_cache(maxsize=None)
def supported_classes(metadata_path=MODEL_METADATA_PATH):
    """The 12 class names in the saved model metadata (cached, plain JSON read)."""
    try:
        labels = json.loads(Path(metadata_path).read_text(encoding="utf-8"))["classes"]["labels"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise EventValidationError(
            f"cannot read the supported class list from {metadata_path}: {error}") from error
    if (not isinstance(labels, list) or not labels
            or not all(isinstance(c, str) and c for c in labels) or "BENIGN" not in labels):
        raise EventValidationError(f"invalid class list in {metadata_path}")
    return frozenset(labels)


def _record_id_json_value(value):
    """Validate a record ID (recursively) and convert tuples to JSON lists."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, tuple):
        return [_record_id_json_value(item) for item in value]
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise EventValidationError(f"unsupported record ID value {value!r} ({type(value).__name__})")
    return int(value)


def serialize_record_id(value):
    """Record ID -> compact, type-preserving JSON text; None -> None (SQL NULL)."""
    if value is None:
        return None
    return json.dumps(_record_id_json_value(value), separators=(",", ":"), ensure_ascii=False)


def deserialize_record_id(text):
    """Inverse of serialize_record_id(): JSON text -> str / int / tuple / None."""
    if text is None:
        return None

    def back(item):
        return tuple(back(x) for x in item) if isinstance(item, list) else item

    return back(json.loads(text))


def normalize_record_id(value):
    """Validated record ID in a standard Python form (nested lists never appear)."""
    return deserialize_record_id(serialize_record_id(value))


def _optional_text(name, value, allow_empty=False):
    if value is None:
        return None
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise EventValidationError(f"{name} must be a non-empty string or None, got {value!r}")
    return value


def _required_text(name, value):
    if value is None:
        raise EventValidationError(f"{name} is required")
    return _optional_text(name, value)


def _choice(name, value, allowed, optional=False):
    if value is None and optional:
        return None
    if value not in allowed:
        raise EventValidationError(f"{name} must be one of {list(allowed)}, got {value!r}")
    return value


def _score(name, value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise EventValidationError(f"{name} must be a finite number, got {value!r}")
    if not 0.0 <= value <= 1.0:
        raise EventValidationError(f"{name} must be between 0 and 1, got {value!r}")
    return float(value)


def _count(name, value, minimum):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise EventValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _aware(name, value):
    if value is None:
        return None
    format_utc(value)                     # raises if naive / not a datetime
    return value.astimezone(timezone.utc)


# --------------------------------------------------------------------------
# The event
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SecurityEvent:
    """One logged IPS outcome: plain, validated, read-only values."""
    position: int
    record_id: object
    source_ip: object
    source_ip_error: str | None
    predicted_class: str | None
    binary_label: str | None
    malicious_score: float | None
    predicted_class_score: float | None
    imputed_feature_count: int | None
    policy_action: str
    policy_primary_reason: str
    policy_warning_flags: tuple
    policy_priority: str | None
    policy_version: str
    policy_explanation: str
    policy_error: str | None
    final_action: str
    enforcement: str
    policy_wanted_block: bool
    block_trigger_count: int | None = None
    block_dropped_count: int | None = None
    block_blocked_at: datetime | None = None
    block_expires_at: datetime | None = None
    source_ip_version: int | None = None
    simulated: bool = True

    def __post_init__(self):
        set_ = lambda name, value: object.__setattr__(self, name, value)

        # -- individual fields ------------------------------------------------
        set_("position", _count("position", self.position, 0))
        set_("record_id", normalize_record_id(self.record_id))

        ip, version = normalize_source_ip(self.source_ip)
        if self.source_ip_version is not None and self.source_ip_version != version:
            raise EventValidationError(
                f"source_ip_version {self.source_ip_version!r} does not match {self.source_ip!r}")
        set_("source_ip", ip)
        set_("source_ip_version", version)
        set_("source_ip_error", _optional_text("source_ip_error", self.source_ip_error))

        set_("predicted_class", _optional_text("predicted_class", self.predicted_class))
        if self.predicted_class is not None and self.predicted_class not in supported_classes():
            raise EventValidationError(f"unknown predicted_class {self.predicted_class!r}")
        set_("binary_label", _choice("binary_label", self.binary_label, BINARY_LABELS, optional=True))
        set_("malicious_score", _score("malicious_score", self.malicious_score))
        set_("predicted_class_score", _score("predicted_class_score", self.predicted_class_score))
        set_("imputed_feature_count", _count("imputed_feature_count", self.imputed_feature_count, 0))

        set_("policy_action", _choice("policy_action", self.policy_action, ACTIONS))
        set_("policy_primary_reason", _required_text("policy_primary_reason", self.policy_primary_reason))
        flags = self.policy_warning_flags
        if isinstance(flags, str) or not isinstance(flags, (tuple, list)) or not all(
                isinstance(f, str) and f.strip() for f in flags):
            raise EventValidationError("policy_warning_flags must be a list/tuple of non-empty strings")
        set_("policy_warning_flags", tuple(flags))
        set_("policy_priority", _choice("policy_priority", self.policy_priority, PRIORITIES, optional=True))
        set_("policy_version", _required_text("policy_version", self.policy_version))
        set_("policy_explanation", _required_text("policy_explanation", self.policy_explanation))
        set_("policy_error", _optional_text("policy_error", self.policy_error))

        set_("final_action", _choice("final_action", self.final_action, ACTIONS))
        set_("enforcement", _choice("enforcement", self.enforcement, ENFORCEMENT_CODES))
        if not isinstance(self.policy_wanted_block, bool):
            raise EventValidationError("policy_wanted_block must be True or False")
        set_("block_trigger_count", _count("block_trigger_count", self.block_trigger_count, 1))
        set_("block_dropped_count", _count("block_dropped_count", self.block_dropped_count, 0))
        set_("block_blocked_at", _aware("block_blocked_at", self.block_blocked_at))
        set_("block_expires_at", _aware("block_expires_at", self.block_expires_at))
        if self.simulated is not True:
            raise EventValidationError("simulated must be True: this log only holds simulated events")

        self._check_consistency()

    def _check_consistency(self):
        """Cross-field rules that mirror Day 8 and Day 9 behaviour."""
        # Source IP: exactly one of "valid IP" or "reason the IP was rejected"
        if self.source_ip is not None and self.source_ip_error is not None:
            raise EventValidationError("an event cannot have both a source IP and a source IP error")
        if self.source_ip is None and self.source_ip_error is None:
            raise EventValidationError("an event without a valid source IP needs a source_ip_error")

        # Prediction fields: all present, or (for invalid input) all absent
        prediction = (self.predicted_class, self.binary_label, self.malicious_score,
                      self.predicted_class_score, self.imputed_feature_count)
        if self.policy_primary_reason == INVALID_INPUT_REASON:
            if any(v is not None for v in prediction):
                raise EventValidationError("invalid-input events cannot have prediction values")
            if self.policy_error is None:
                raise EventValidationError("invalid-input events need a policy_error")
            if self.policy_action != "REVIEW":
                raise EventValidationError("invalid-input events must have policy action REVIEW")
            if self.policy_priority != "LOW":
                raise EventValidationError("invalid-input events have LOW review priority (Day 8)")
        else:
            if any(v is None for v in prediction):
                raise EventValidationError("assessed events need all prediction values")
            expected = "BENIGN" if self.predicted_class == "BENIGN" else "MALICIOUS"
            if self.binary_label != expected:
                raise EventValidationError("binary_label contradicts predicted_class")
            # Both scores come from one score vector (Day 7/8)
            if self.predicted_class == "BENIGN":
                if abs(self.predicted_class_score - (1.0 - self.malicious_score)) > SCORE_TOLERANCE:
                    raise EventValidationError(
                        "for BENIGN, predicted_class_score must equal 1 - malicious_score")
            elif self.predicted_class_score > self.malicious_score + SCORE_TOLERANCE:
                raise EventValidationError("an attack class score cannot exceed the malicious score")

        # Policy action vs. flags
        if self.policy_wanted_block != (self.policy_action == "BLOCK"):
            raise EventValidationError("policy_wanted_block contradicts policy_action")
        if (self.policy_priority is not None) != (self.policy_action == "REVIEW"):
            raise EventValidationError("policy_priority is set for (and only for) REVIEW decisions")

        # Enforcement code vs. final action, policy action and source IP
        code = self.enforcement
        if self.final_action != ENFORCEMENT_FINAL_ACTION[code]:
            raise EventValidationError(f"final_action {self.final_action} is impossible for {code}")
        required_policy = ENFORCEMENT_POLICY_ACTION[code]
        if required_policy is not None and self.policy_action != required_policy:
            raise EventValidationError(f"{code} requires policy action {required_policy}")
        if code == "NO_VALID_SOURCE_IP" and self.policy_action == "BLOCK":
            raise EventValidationError("a BLOCK decision without a valid IP is BLOCK_NOT_ENFORCED_INVALID_IP")
        if (self.source_ip is None) != (code in CODES_WITHOUT_SOURCE_IP):
            raise EventValidationError(f"{code} is inconsistent with source_ip={self.source_ip!r}")

        # Block details exist exactly when an IP block applies
        block = (self.block_trigger_count, self.block_dropped_count, self.block_blocked_at)
        if code in CODES_WITH_BLOCK_ENTRY:
            if any(v is None for v in block):
                raise EventValidationError(f"{code} events need block trigger/drop counts and blocked_at")
            if code == "NEW_BLOCK" and (self.block_trigger_count, self.block_dropped_count) != (1, 0):
                raise EventValidationError("a NEW_BLOCK entry has exactly 1 trigger and 0 drops")
            if code == "BLOCKED_BY_EXISTING_RULE" and self.block_dropped_count < 1:
                raise EventValidationError("BLOCKED_BY_EXISTING_RULE means at least 1 dropped record")
        elif any(v is not None for v in block) or self.block_expires_at is not None:
            raise EventValidationError(f"{code} events cannot have block details")
        if (self.block_expires_at is not None
                and self.block_expires_at <= self.block_blocked_at):
            raise EventValidationError("block_expires_at must be after block_blocked_at")

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


# --------------------------------------------------------------------------
# Converting Day 9 outcomes
# --------------------------------------------------------------------------

_MISSING = object()


def _get(obj, name, owner):
    value = getattr(obj, name, _MISSING)
    if value is _MISSING:
        raise EventValidationError(f"{owner} is missing attribute '{name}'")
    return value


def _plain(value):
    """Enum members (e.g. Day 8 Action) -> their string value."""
    inner = getattr(value, "value", None)
    return inner if isinstance(inner, str) and not isinstance(value, str) else value


def event_from_outcome(outcome):
    """Convert one Day 9 IPSOutcome into a validated SecurityEvent.

    Reads attributes only (no imports from src.ml / src.security). Raises
    EventValidationError if the outcome is incomplete or inconsistent.
    """
    decision = _get(outcome, "policy_decision", "outcome")
    entry = _get(outcome, "block_entry", "outcome")
    if entry is not None:
        block = {name: _get(entry, attr, "block_entry") for name, attr in (
            ("block_trigger_count", "trigger_count"), ("block_dropped_count", "dropped_count"),
            ("block_blocked_at", "blocked_at"), ("block_expires_at", "expires_at"))}
    else:
        block = {}

    return SecurityEvent(
        position=_get(outcome, "position", "outcome"),
        record_id=_get(outcome, "record_id", "outcome"),
        source_ip=_get(outcome, "source_ip", "outcome"),
        source_ip_error=_get(outcome, "source_ip_error", "outcome"),
        predicted_class=_get(decision, "predicted_class", "policy_decision"),
        binary_label=_get(decision, "binary_label", "policy_decision"),
        malicious_score=_get(decision, "malicious_score", "policy_decision"),
        predicted_class_score=_get(decision, "predicted_class_score", "policy_decision"),
        imputed_feature_count=_get(decision, "imputed_feature_count", "policy_decision"),
        policy_action=_plain(_get(decision, "action", "policy_decision")),
        policy_primary_reason=_get(decision, "primary_reason", "policy_decision"),
        policy_warning_flags=_get(decision, "warning_flags", "policy_decision"),
        policy_priority=_get(decision, "priority", "policy_decision"),
        policy_version=_get(decision, "policy_version", "policy_decision"),
        policy_explanation=_get(decision, "explanation", "policy_decision"),
        policy_error=_get(decision, "error", "policy_decision"),
        final_action=_plain(_get(outcome, "final_action", "outcome")),
        enforcement=_get(outcome, "enforcement", "outcome"),
        policy_wanted_block=_get(outcome, "policy_wanted_block", "outcome"),
        simulated=_get(outcome, "simulated", "outcome"),
        **block,
    )


def events_from_outcomes(outcomes):
    """Convert a list/tuple of outcomes; fails on the first invalid one."""
    if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, (list, tuple)):
        raise TypeError("outcomes must be a list or tuple")
    return [event_from_outcome(outcome) for outcome in outcomes]
