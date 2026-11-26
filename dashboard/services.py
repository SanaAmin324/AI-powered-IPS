"""Service layer for the AI-IPS Streamlit dashboard (Day 11).

LOCAL ACADEMIC SIMULATION. Nothing here blocks real traffic, contacts a
network or changes a firewall.

This module contains all dashboard logic that does not need Streamlit, so it
can be unit-tested on its own (it must never import streamlit). It only
connects existing project APIs:

    PredictionEngine (Day 7) -> SimulatedIPS + PolicyConfig (Days 8-9)
    -> SQLiteEventStore (Day 10)

It does not contain a second prediction, policy or blocking implementation.

Uploaded CSV files
------------------
* At most 5 MB and 5,000 records; empty files are rejected.
* Column names are stripped of surrounding spaces; duplicate names are
  rejected (checked on the raw header, because pandas would silently rename
  duplicates).
* Optional non-feature columns are removed before prediction:
      Label      - ground-truth label, kept only for display
      source_ip  - passed separately to the IPS (never to the model)
      record_id  - passed separately to the IPS
* The remaining columns must be exactly the 77 model features (any order).
  Missing or unexpected columns are reported; nothing is fabricated, dropped
  or renamed. Raw CIC-IDS2017 files contain the duplicated header
  "Fwd Header Length" and must have that duplicate removed first.
* Feature VALUES are checked by the existing PredictionEngine: invalid rows
  become REVIEW / INVALID_INPUT outcomes instead of being silently accepted.

Source IPs
----------
The CIC-IDS2017 files used by this project contain no source IPs.
* If the CSV has a source_ip column, its values are used (empty -> missing).
  CSV values always take priority over synthetic assignment.
* Otherwise, if a synthetic mode is explicitly chosen:
    "single" - every record gets the documentation address 192.0.2.10, i.e.
               many records from ONE host (shows repeat-offender blocking);
    "unique" - every record gets its own documentation address, assigned
               deterministically by row position: the RFC 5737 IPv4 ranges
               first (762 hosts), then 2001:db8::/32 (RFC 3849) for the rest.
  These addresses are SYNTHETIC and are never real CIC-IDS2017 sources.
* Otherwise every source IP is None, and the IPS returns REVIEW outcomes.

Duplicate columns
-----------------
Raw CIC-IDS2017 files contain the header "Fwd Header Length" twice. Exactly
two copies are accepted if their values are identical in every row (matching
missing values count as equal); the second copy is dropped. Any other
duplicate column name is rejected.
"""

import csv
import io
import ipaddress
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.database.event_store import DEFAULT_DB_PATH, SQLiteEventStore
from src.ml.prediction_engine import DEFAULT_METADATA_PATH, PredictionEngine
from src.security.ip_blocklist import BlocklistConfig, InvalidIPError, SimulatedBlocklist, canonical_ip
from src.security.ips_simulator import Enforcement, SimulatedIPS, outcomes_to_frame
from src.security.threat_assessment import PolicyConfig

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_RECORDS = 5_000
LABEL_COLUMN = "Label"
SOURCE_IP_COLUMN = "source_ip"
RECORD_ID_COLUMN = "record_id"
NON_FEATURE_COLUMNS = (LABEL_COLUMN, SOURCE_IP_COLUMN, RECORD_ID_COLUMN)
DOCUMENTATION_IP = "192.0.2.10"          # RFC 5737 documentation address, never a real host
KNOWN_DUPLICATE_COLUMN = "Fwd Header Length"   # appears twice in raw CIC-IDS2017 files

# Documentation ranges: RFC 5737 (IPv4) and RFC 3849 (IPv6)
DOCUMENTATION_IPV4_NETWORKS = tuple(ipaddress.ip_network(n) for n in
                                    ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24"))
DOCUMENTATION_IPV6_NETWORK = ipaddress.ip_network("2001:db8::/32")
DOCUMENTATION_NETWORKS = DOCUMENTATION_IPV4_NETWORKS + (DOCUMENTATION_IPV6_NETWORK,)

SYNTHETIC_SINGLE = "single"               # one synthetic host for every record
SYNTHETIC_UNIQUE = "unique"               # one synthetic address per record
SYNTHETIC_MODES = (SYNTHETIC_SINGLE, SYNTHETIC_UNIQUE)

IP_MODE_CSV = "csv"                       # taken from the uploaded source_ip column
IP_MODE_SINGLE = "synthetic_single_host"
IP_MODE_UNIQUE = "synthetic_unique_sources"
IP_MODE_SIMULATED = IP_MODE_SINGLE        # backward-compatible name
IP_MODE_MISSING = "missing"
SYNTHETIC_IP_MODES = (IP_MODE_SINGLE, IP_MODE_UNIQUE)

IP_ORIGIN_LABELS = {
    IP_MODE_CSV: "from CSV",
    IP_MODE_SINGLE: "SYNTHETIC - single documentation host",
    IP_MODE_UNIQUE: "SYNTHETIC - unique documentation address",
    IP_MODE_MISSING: "missing",
}


class CSVValidationError(ValueError):
    """The uploaded CSV cannot be used (the message explains why)."""


class DuplicateLoggingError(RuntimeError):
    """This processed batch has already been written to the event log."""


# --------------------------------------------------------------------------
# Model metadata (plain JSON - the model itself is not loaded)
# --------------------------------------------------------------------------

def load_model_metadata(path=DEFAULT_METADATA_PATH):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def feature_columns_from_metadata(metadata=None):
    metadata = metadata or load_model_metadata()
    return list(metadata["features"]["columns"])


def metadata_summary(metadata=None):
    """The facts the dashboard shows about the saved model."""
    metadata = metadata or load_model_metadata()
    validation = metadata["internal_validation"]
    return {
        "model_name": metadata["model_name"],
        "version": metadata["version"],
        "created_utc": metadata["created_utc"],
        "artifact_path": metadata["artifact"]["path"],
        "sha256": metadata["artifact"]["sha256"],
        "classifier_parameters": metadata["pipeline"]["classifier_parameters"],
        "feature_count": metadata["features"]["count"],
        "classes": list(metadata["classes"]["labels"]),
        "training_records": metadata["training_data"]["training_records"],
        "validation_records": metadata["training_data"]["validation_records"],
        "training_source": metadata["training_data"]["source"],
        "holdout_overall": validation["holdout_overall"],
        "validation_warning": validation["warning"],
        "limitations": list(metadata["limitations"]),
        "score_note": metadata["outputs"]["note"],
        "environment": metadata["environment"],
    }


# --------------------------------------------------------------------------
# Engine and per-session IPS
# --------------------------------------------------------------------------

def load_engine():
    """Load the saved Day 7 model (checksum-verified). Never trains anything."""
    return PredictionEngine()


def create_session_ips(engine, policy_config=None, blocklist_config=None, clock=None):
    """A fresh simulator with its OWN in-memory blocklist (one per browser session)."""
    blocklist = SimulatedBlocklist(blocklist_config or BlocklistConfig(), clock=clock)
    return SimulatedIPS(engine, policy_config=policy_config or PolicyConfig(), blocklist=blocklist)


# --------------------------------------------------------------------------
# Synthetic documentation IPs
# --------------------------------------------------------------------------

def unique_documentation_ips(count):
    """`count` distinct documentation addresses, deterministic by position.

    First the usable hosts of the three RFC 5737 IPv4 ranges (x.x.x.1-254,
    762 addresses), then 2001:db8::1, 2001:db8::2, ... from RFC 3849.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    addresses = []
    for network in DOCUMENTATION_IPV4_NETWORKS:
        for host in network.hosts():
            if len(addresses) == count:
                return tuple(addresses)
            addresses.append(str(host))
    base = int(DOCUMENTATION_IPV6_NETWORK.network_address)
    offset = 1
    while len(addresses) < count:
        addresses.append(str(ipaddress.IPv6Address(base + offset)))
        offset += 1
    return tuple(addresses)


def is_documentation_ip(value):
    """True if the address lies in a documentation range (i.e. not a real host)."""
    try:
        address = ipaddress.ip_address(str(value).strip())
    except ValueError:
        return False
    return any(address.version == net.version and address in net for net in DOCUMENTATION_NETWORKS)


def label_ip(value):
    """Short label for showing an IP: marks documentation (synthetic) addresses."""
    if value is None:
        return "missing"
    return f"{value} (documentation / synthetic)" if is_documentation_ip(value) else str(value)


def _resolve_synthetic_mode(synthetic_ip_mode, simulate_documentation_ips):
    if synthetic_ip_mode is not None and synthetic_ip_mode not in SYNTHETIC_MODES:
        raise ValueError(f"synthetic_ip_mode must be None or one of {list(SYNTHETIC_MODES)}")
    if simulate_documentation_ips:
        if synthetic_ip_mode not in (None, SYNTHETIC_SINGLE):
            raise ValueError("simulate_documentation_ips=True means the 'single' mode; "
                             "use synthetic_ip_mode alone to choose 'unique'")
        return SYNTHETIC_SINGLE
    return synthetic_ip_mode


# --------------------------------------------------------------------------
# CSV validation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PreparedBatch:
    """A validated upload, split into model features and separate IPS inputs."""
    features: pd.DataFrame          # only the 77 model features, input row order
    source_ips: tuple               # one entry per record (str or None)
    record_ids: tuple | None        # one entry per record, or None if not supplied
    labels: tuple | None            # ground-truth labels for display only, or None
    ip_mode: str
    invalid_source_ip_count: int
    missing_source_ip_count: int
    removed_columns: tuple
    notes: tuple = ()

    @property
    def record_count(self):
        return len(self.features)

    @property
    def synthetic_ips(self):
        return self.ip_mode in SYNTHETIC_IP_MODES

    @property
    def ip_origin(self):
        return IP_ORIGIN_LABELS[self.ip_mode]


def _read_bytes(source):
    """Accept bytes, a file-like object (e.g. Streamlit's UploadedFile) or similar."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "getvalue"):
        return bytes(source.getvalue())
    if hasattr(source, "read"):
        return bytes(source.read())
    raise TypeError("CSV input must be bytes or a file-like object")


def _text_column(data, raw_name):
    """Read one column as plain text (empty cells -> None), without any type guessing."""
    values = pd.read_csv(io.BytesIO(data), usecols=[raw_name], dtype=str,
                         keep_default_na=False, encoding="utf-8-sig")[raw_name]
    return [None if value.strip() == "" else value.strip() for value in values]


def _read_header(data, max_bytes=MAX_UPLOAD_BYTES):
    """Check size/encoding and return (raw header, stripped names). Raw, so
    duplicate names stay visible (pandas would rename them)."""
    if len(data) == 0:
        raise CSVValidationError("The file is empty.")
    if len(data) > max_bytes:
        raise CSVValidationError(f"The file is {len(data):,} bytes; the limit is {max_bytes:,} bytes.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CSVValidationError("The file is not valid UTF-8 text.") from None
    try:
        header = next(csv.reader(io.StringIO(text, newline="")), None)   # handles \n and \r\n
    except csv.Error as error:
        raise CSVValidationError(f"The header row could not be read: {error}") from None
    if not header or all(not name.strip() for name in header):
        raise CSVValidationError("The file has no header row.")
    stripped = [name.strip() for name in header]
    if any(name == "" for name in stripped):
        raise CSVValidationError("The header contains an empty column name.")
    return header, stripped


def csv_header_columns(source, max_bytes=MAX_UPLOAD_BYTES):
    """The CSV's column names (spaces stripped), read from the header only.

    Lets the dashboard decide, before full validation, whether the file has its
    own source_ip column (then no synthetic mode is offered).
    """
    return _read_header(_read_bytes(source), max_bytes)[1]


def validate_csv(source, feature_columns, simulate_documentation_ips=False,
                 max_bytes=MAX_UPLOAD_BYTES, max_records=MAX_RECORDS, synthetic_ip_mode=None):
    """Validate an uploaded CSV and prepare it for SimulatedIPS.process().

    feature_columns   : the model's 77 feature names (engine.feature_columns or
                        feature_columns_from_metadata())
    synthetic_ip_mode : None, "single" or "unique" - only used when the CSV has
                        no source_ip column
    simulate_documentation_ips : older flag, the same as synthetic_ip_mode="single"
    Raises CSVValidationError with a readable message.
    """
    synthetic_mode = _resolve_synthetic_mode(synthetic_ip_mode, simulate_documentation_ips)
    data = _read_bytes(source)
    header, stripped = _read_header(data, max_bytes)
    counts = {name: stripped.count(name) for name in stripped}
    duplicates = sorted(name for name, n in counts.items()
                        if n > 1 and not (name == KNOWN_DUPLICATE_COLUMN and n == 2))
    if duplicates:
        raise CSVValidationError(f"Duplicate column names: {duplicates}")
    # The known raw CIC-IDS2017 duplicate: keep the first copy, check the second later
    duplicate_pair = [i for i, name in enumerate(stripped) if name == KNOWN_DUPLICATE_COLUMN]
    drop_position = duplicate_pair[1] if len(duplicate_pair) == 2 else None
    kept_names = [name for i, name in enumerate(stripped) if i != drop_position]
    raw_by_name = {name: header[i] for i, name in enumerate(stripped) if i != drop_position}

    # -- columns -------------------------------------------------------------
    removed = [name for name in NON_FEATURE_COLUMNS if name in raw_by_name]
    present_features = [name for name in kept_names if name not in NON_FEATURE_COLUMNS]
    expected = list(feature_columns)
    missing = [name for name in expected if name not in present_features]
    unexpected = [name for name in present_features if name not in set(expected)]
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"{len(missing)} missing model feature(s): {missing}")
        if unexpected:
            parts.append(f"{len(unexpected)} unexpected column(s): {unexpected}")
        raise CSVValidationError("The columns do not match the model. " + "; ".join(parts))

    # -- rows ----------------------------------------------------------------
    try:
        frame = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise CSVValidationError(f"The CSV could not be parsed: {error}") from None
    if len(frame) == 0:
        raise CSVValidationError("The file has a header but no records.")
    if len(frame) > max_records:
        raise CSVValidationError(f"The file has {len(frame):,} records; the limit is {max_records:,}.")

    notes = []
    frame.columns = range(len(header))                    # positions (pandas renames duplicates)
    if drop_position is not None:
        first, second = frame[duplicate_pair[0]], frame[drop_position]
        same = (first == second) | (first.isna() & second.isna())     # NaN == NaN counts as equal
        if not same.all():
            row = int((~same).to_numpy().argmax()) + 1
            raise CSVValidationError(
                f"The two '{KNOWN_DUPLICATE_COLUMN}' columns differ (first difference in data row "
                f"{row}); only identical copies can be merged.")
        frame = frame.drop(columns=[drop_position])
        notes.append(f"The duplicated '{KNOWN_DUPLICATE_COLUMN}' column (identical in every row, "
                     "as in raw CIC-IDS2017 files) was reduced to one copy.")
    frame.columns = kept_names
    labels = None
    if LABEL_COLUMN in raw_by_name:
        labels = tuple(_text_column(data, raw_by_name[LABEL_COLUMN]))
        notes.append("The Label column was removed from the model input (shown for comparison only).")

    record_ids = None
    if RECORD_ID_COLUMN in raw_by_name:
        record_ids = tuple(_text_column(data, raw_by_name[RECORD_ID_COLUMN]))

    if SOURCE_IP_COLUMN in raw_by_name:                   # CSV values always win
        source_ips = tuple(_text_column(data, raw_by_name[SOURCE_IP_COLUMN]))
        ip_mode = IP_MODE_CSV
        if synthetic_mode:
            notes.append("The CSV provides source_ip values, so no synthetic IPs were assigned.")
    elif synthetic_mode == SYNTHETIC_SINGLE:
        source_ips = (DOCUMENTATION_IP,) * len(frame)
        ip_mode = IP_MODE_SINGLE
        notes.append(f"SYNTHETIC source IPs (single host): every record was given the documentation "
                     f"address {DOCUMENTATION_IP} (RFC 5737), simulating many records from ONE host. "
                     "Once that host is blocked, its later records are blocked by the existing rule. "
                     "It is not a real CIC-IDS2017 source.")
    elif synthetic_mode == SYNTHETIC_UNIQUE:
        source_ips = unique_documentation_ips(len(frame))
        ip_mode = IP_MODE_UNIQUE
        notes.append("SYNTHETIC source IPs (unique sources): each record was given its own "
                     "documentation address by row position (RFC 5737 IPv4 ranges, then "
                     "2001:db8::/32). The same file in the same order always gets the same "
                     "addresses. They are not real CIC-IDS2017 sources.")
    else:
        source_ips = (None,) * len(frame)
        ip_mode = IP_MODE_MISSING
        notes.append("No source IPs were supplied: the simulated IPS will send every record to REVIEW.")

    missing_ips = sum(ip is None for ip in source_ips)
    invalid_ips = 0
    for ip in source_ips:
        if ip is not None:
            try:
                canonical_ip(ip)
            except InvalidIPError:
                invalid_ips += 1
    if ip_mode == IP_MODE_CSV and (missing_ips or invalid_ips):
        notes.append(f"{missing_ips} missing and {invalid_ips} invalid source IP value(s): "
                     "those records will be sent to REVIEW.")

    features = frame.drop(columns=removed).reset_index(drop=True)
    return PreparedBatch(
        features=features,
        source_ips=source_ips,
        record_ids=record_ids,
        labels=labels,
        ip_mode=ip_mode,
        invalid_source_ip_count=invalid_ips,
        missing_source_ip_count=missing_ips,
        removed_columns=tuple(removed),
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------
# Processing (existing Day 7-9 pipeline)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcessedBatch:
    """The result of one processing run (kept in the session until logged)."""
    run_id: str
    processed_at: datetime
    prepared: PreparedBatch
    outcomes: tuple


def process_batch(ips, prepared):
    """Run the existing IPS on a validated batch. Record order is preserved."""
    if not isinstance(prepared, PreparedBatch):
        raise TypeError("prepared must be a PreparedBatch from validate_csv()")
    record_ids = None if prepared.record_ids is None else list(prepared.record_ids)
    outcomes = ips.process(prepared.features, list(prepared.source_ips), record_ids=record_ids)
    return ProcessedBatch(run_id=uuid.uuid4().hex, processed_at=datetime.now(timezone.utc),
                          prepared=prepared, outcomes=tuple(outcomes))


def outcomes_table(processed):
    """Presentation table: every outcome field plus the full policy evidence."""
    frame = outcomes_to_frame(list(processed.outcomes))
    decisions = [o.policy_decision for o in processed.outcomes]
    frame["binary_label"] = [d.binary_label for d in decisions]
    frame["predicted_class_score"] = [d.predicted_class_score for d in decisions]
    frame["imputed_feature_count"] = [d.imputed_feature_count for d in decisions]
    frame["policy_warning_flags"] = [";".join(d.warning_flags) for d in decisions]
    frame["policy_explanation"] = [d.explanation for d in decisions]
    frame["policy_error"] = [d.error for d in decisions]
    frame["policy_version"] = [d.policy_version for d in decisions]
    frame["source_ip_origin"] = [record_ip_origin(processed, o) for o in processed.outcomes]
    if processed.prepared.labels is not None:
        frame["true_label"] = list(processed.prepared.labels)
    return frame


# --------------------------------------------------------------------------
# One batch: summary, distributions and label comparison (pure)
# --------------------------------------------------------------------------

ACTION_NAMES = ("ALLOW", "BLOCK", "REVIEW")
INVALID_CLASS_LABEL = "(invalid input)"


def batch_summary(processed):
    """Counts for one processed batch, taken from the actual outcomes."""
    outcomes = processed.outcomes
    policy = {a: 0 for a in ACTION_NAMES}
    final = {a: 0 for a in ACTION_NAMES}
    for outcome in outcomes:
        policy[outcome.policy_decision.action.value] += 1
        final[outcome.final_action.value] += 1
    codes = [o.enforcement for o in outcomes]
    return {
        "records": len(outcomes),
        "policy_actions": policy,
        "final_actions": final,
        "newly_blocked_ips": len({o.source_ip for o in outcomes if o.enforcement == Enforcement.NEW_BLOCK}),
        "blocked_by_existing_rule": codes.count(Enforcement.BLOCKED_BY_EXISTING_RULE),
        "without_valid_source_ip": sum(o.source_ip is None for o in outcomes),
        "block_suppressed_protected": codes.count(Enforcement.BLOCK_SUPPRESSED_PROTECTED_IP),
        "block_not_enforced_invalid_ip": codes.count(Enforcement.BLOCK_NOT_ENFORCED_INVALID_IP),
        "invalid_input_records": sum(o.policy_decision.primary_reason == "INVALID_INPUT" for o in outcomes),
        "policy_differs_from_final": sum(o.policy_decision.action != o.final_action for o in outcomes),
    }


def predicted_class_counts(processed):
    """Predicted class -> record count (invalid records counted separately)."""
    counts = {}
    for outcome in processed.outcomes:
        name = outcome.policy_decision.predicted_class or INVALID_CLASS_LABEL
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def action_comparison_frame(processed):
    """Long table (stage, action, records) for policy vs. final action charts."""
    summary = batch_summary(processed)
    rows = [{"stage": stage, "action": action, "records": summary[key][action]}
            for stage, key in (("Policy action (Day 8)", "policy_actions"),
                               ("Final action (Day 9)", "final_actions"))
            for action in ACTION_NAMES]
    return pd.DataFrame(rows)


def normalize_label(label):
    """Ground-truth label with the known CIC-IDS2017 spelling fixes applied."""
    from src.ml.sampling import LABEL_MAPPING          # the project's existing label fixes
    return None if label is None else LABEL_MAPPING.get(label.strip(), label.strip())


def label_comparison(processed, known_classes):
    """Compare supplied ground-truth labels with predicted classes.

    Returns None if the batch has no labels. Only records whose (normalised)
    label is one of the model's classes AND that received a prediction are
    "comparable"; labels outside the 12 classes (e.g. PortScan) are listed
    separately, because the model cannot predict them at all.
    """
    labels = processed.prepared.labels
    if labels is None:
        return None
    known = set(known_classes)
    rows = []
    for outcome, raw in zip(processed.outcomes, labels):
        rows.append({"true_label": normalize_label(raw) or "(missing)",
                     "predicted_class": outcome.policy_decision.predicted_class or INVALID_CLASS_LABEL})
    frame = pd.DataFrame(rows)
    comparable = frame[frame["true_label"].isin(known) & frame["predicted_class"].isin(known)]
    return {
        "crosstab": pd.crosstab(frame["true_label"], frame["predicted_class"]),
        "comparable_records": len(comparable),
        "matching_records": int((comparable["true_label"] == comparable["predicted_class"]).sum()),
        "labels_outside_model_classes": sorted(set(frame["true_label"]) - known - {"(missing)"}),
        "records": len(frame),
    }


def record_ip_origin(processed, outcome):
    """Where this record's source IP came from (CSV, synthetic mode, or missing)."""
    if outcome.source_ip is None and processed.prepared.ip_mode == IP_MODE_CSV:
        return IP_ORIGIN_LABELS[IP_MODE_MISSING]
    return processed.prepared.ip_origin


# --------------------------------------------------------------------------
# Threat Assessment (read-only explanations of EXISTING outcomes)
# --------------------------------------------------------------------------

ENFORCEMENT_DESCRIPTIONS = {
    Enforcement.NEW_BLOCK: "The policy said BLOCK and this record added its source IP to the simulated blocklist.",
    Enforcement.BLOCKED_BY_EXISTING_RULE: "The source IP was already on the simulated blocklist, so the record "
                                          "was dropped whatever its own policy decision was.",
    Enforcement.POLICY_ALLOW: "The source IP is not blocked; the policy's ALLOW decision was applied.",
    Enforcement.POLICY_REVIEW: "The source IP is not blocked; the policy's REVIEW decision was applied.",
    Enforcement.BLOCK_SUPPRESSED_PROTECTED_IP: "The policy said BLOCK, but the source IP is in a protected "
                                               "network, so it was sent to REVIEW instead.",
    Enforcement.BLOCK_NOT_ENFORCED_INVALID_IP: "The policy said BLOCK, but there is no valid source IP to "
                                               "block, so it was sent to REVIEW instead.",
    Enforcement.NO_VALID_SOURCE_IP: "There is no valid source IP, so the record was sent to REVIEW "
                                    "(it is never allowed automatically).",
}


def record_ip_status(processed, outcome):
    """IP status according to the ACTUAL enforcement result (not guessed from the action)."""
    code = outcome.enforcement
    if code == Enforcement.NEW_BLOCK:
        return "newly blocked by this record"
    if code == Enforcement.BLOCKED_BY_EXISTING_RULE:
        return "already blocked (existing rule)"
    if code == Enforcement.BLOCK_SUPPRESSED_PROTECTED_IP:
        return "protected network (block suppressed)"
    if outcome.source_ip is None:
        supplied = processed.prepared.source_ips[outcome.position]
        return "unavailable (no source IP supplied)" if supplied is None else "invalid source IP"
    return "not blocked"


def _warning_flags(outcome):
    return tuple(outcome.policy_decision.warning_flags)


def threat_summary(processed):
    """Decision, priority, warning and reason counts for one existing batch."""
    base = batch_summary(processed)
    outcomes = processed.outcomes
    reviews = [o for o in outcomes if o.policy_decision.action.value == "REVIEW"]
    priorities = {"HIGH": 0, "LOW": 0}
    review_classes, warnings, reasons = {}, {}, {}
    for outcome in reviews:
        priorities[outcome.policy_decision.priority] += 1
        name = outcome.policy_decision.predicted_class or INVALID_CLASS_LABEL
        review_classes[name] = review_classes.get(name, 0) + 1
    for outcome in outcomes:
        for flag in _warning_flags(outcome):
            warnings[flag] = warnings.get(flag, 0) + 1
        reason = outcome.policy_decision.primary_reason
        reasons[reason] = reasons.get(reason, 0) + 1

    def ranked(counts):
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return {
        **base,
        "review_priorities": priorities,
        "review_classes": ranked(review_classes),
        "warning_flags": ranked(warnings),
        "records_with_warnings": sum(bool(_warning_flags(o)) for o in outcomes),
        "reasons": ranked(reasons),
    }


def decision_table(processed):
    """Compact one-row-per-record table used to pick a record to inspect."""
    rows = []
    for outcome in processed.outcomes:
        decision = outcome.policy_decision
        rows.append({
            "position": outcome.position,
            "record_id": outcome.record_id,
            "source_ip": outcome.source_ip,
            "predicted_class": decision.predicted_class or INVALID_CLASS_LABEL,
            "malicious_score": decision.malicious_score,
            "policy_action": decision.action.value,
            "review_priority": decision.priority,
            "primary_reason": decision.primary_reason,
            "warning_flags": ", ".join(decision.warning_flags),
            "final_action": outcome.final_action.value,
            "enforcement": outcome.enforcement,
            "policy_differs_from_final": decision.action != outcome.final_action,
        })
    return pd.DataFrame(rows)


def record_explanation(processed, position):
    """Everything the system already recorded about one record, grouped in three parts."""
    outcome = processed.outcomes[position]
    decision = outcome.policy_decision
    entry = outcome.block_entry
    return {
        "position": outcome.position,
        "record_id": outcome.record_id,
        "true_label": None if processed.prepared.labels is None else processed.prepared.labels[position],
        "model": {
            "predicted_class": decision.predicted_class,
            "malicious_score": decision.malicious_score,
            "predicted_class_score": decision.predicted_class_score,
            "imputed_feature_count": decision.imputed_feature_count,
            "score_note": decision.score_note,
        },
        "policy": {
            "action": decision.action.value,
            "priority": decision.priority,
            "primary_reason": decision.primary_reason,
            "explanation": decision.explanation,
            "warning_flags": tuple(decision.warning_flags),
            "error": decision.error,
            "policy_version": decision.policy_version,
        },
        "enforcement": {
            "final_action": outcome.final_action.value,
            "enforcement": outcome.enforcement,
            "description": ENFORCEMENT_DESCRIPTIONS[outcome.enforcement],
            "source_ip": outcome.source_ip,
            "source_ip_origin": record_ip_origin(processed, outcome),
            "source_ip_error": outcome.source_ip_error,
            "ip_status": record_ip_status(processed, outcome),
            "policy_wanted_block": outcome.policy_wanted_block,
            "differs_from_policy": decision.action != outcome.final_action,
            "block_trigger_count": entry.trigger_count if entry else None,
            "block_dropped_count": entry.dropped_count if entry else None,
            "blocked_at": entry.blocked_at if entry else None,
        },
    }


EXAMPLE_CATEGORIES = ("ALLOW", "BLOCK", "REVIEW", "DIFFERS")


def example_records(processed):
    """One real record per category (first match in batch order), or None.

    ALLOW / REVIEW: first record with that FINAL action.
    BLOCK: first NEW_BLOCK record (a block caused by this record's own policy
           decision); if there is none, the first final BLOCK of any kind.
    DIFFERS: first record whose final action differs from its policy action.
    """
    outcomes = processed.outcomes

    def first(predicate):
        return next((o.position for o in outcomes if predicate(o)), None)

    block = first(lambda o: o.enforcement == Enforcement.NEW_BLOCK)
    block_reason = "first record whose own policy BLOCK created a new simulated block"
    if block is None:
        block = first(lambda o: o.final_action.value == "BLOCK")
        block_reason = "first final BLOCK (no record in this batch created a new block)"
    return {
        "ALLOW": (first(lambda o: o.final_action.value == "ALLOW"), "first record with final action ALLOW"),
        "BLOCK": (block, block_reason),
        "REVIEW": (first(lambda o: o.final_action.value == "REVIEW"), "first record with final action REVIEW"),
        "DIFFERS": (first(lambda o: o.policy_decision.action != o.final_action),
                    "first record whose final action differs from its policy action"),
    }


# --------------------------------------------------------------------------
# IP Blocklist page (session-only simulated blocklist, Day 9 API reused)
# --------------------------------------------------------------------------

UNBLOCKED = "unblocked"
NOT_BLOCKED = "not_blocked"
INVALID_IP = "invalid_ip"


def blocklist_rows(blocklist, now=None):
    """One row per ACTIVE entry, read with a single `now` (SimulatedBlocklist.entries()).

    Expired entries are removed by the Day 9 blocklist when it is read, so they
    never appear here and no expiry history exists.
    """
    now = blocklist.now() if now is None else now
    rows = []
    for entry in blocklist.entries(now=now):
        trigger = entry.first_trigger
        rows.append({
            "ip": entry.ip,
            "ip_version": f"IPv{ipaddress.ip_address(entry.ip).version}",
            "documentation_address": is_documentation_ip(entry.ip),
            "blocked_at": entry.blocked_at,
            "expires_at": entry.expires_at,
            "lifetime": "permanent" if entry.expires_at is None else "temporary",
            "active": entry.is_active(now),
            "trigger_count": entry.trigger_count,
            "last_triggered_at": entry.last_triggered_at,
            "dropped_count": entry.dropped_count,
            "last_dropped_at": entry.last_dropped_at,
            "block_reason": trigger.get("primary_reason"),
            "first_trigger_class": trigger.get("predicted_class"),
            "first_trigger_score": trigger.get("malicious_score"),
            "first_trigger_record_id": trigger.get("record_id"),
            "first_trigger_position": trigger.get("position"),
            "policy_version": trigger.get("policy_version"),
        })
    return rows


def blocklist_metrics(rows):
    """Counts over the active rows (nothing is estimated)."""
    return {
        "active": len(rows),
        "ipv4": sum(r["ip_version"] == "IPv4" for r in rows),
        "ipv6": sum(r["ip_version"] == "IPv6" for r in rows),
        "total_triggers": sum(r["trigger_count"] for r in rows),
        "total_dropped": sum(r["dropped_count"] for r in rows),
        "temporary": sum(r["lifetime"] == "temporary" for r in rows),
        "permanent": sum(r["lifetime"] == "permanent" for r in rows),
    }


def filter_blocklist_rows(rows, search="", ip_version=None, lifetime=None, block_reason=None):
    """Display-only filtering; the blocklist itself is never touched."""
    needle = (search or "").strip().lower()
    return [r for r in rows
            if (not needle or needle in r["ip"].lower())
            and (ip_version is None or r["ip_version"] == ip_version)
            and (lifetime is None or r["lifetime"] == lifetime)
            and (block_reason is None or r["block_reason"] == block_reason)]


def unblock_ip(blocklist, ip, now=None):
    """Manually release one simulated block via SimulatedBlocklist.unblock().

    Returns (status, message). Success is reported only when unblock()
    returned True. An IP that is no longer blocked (e.g. it expired) or is
    invalid is reported, never claimed as unblocked. Nothing outside the
    in-memory blocklist is changed (no firewall, no event log).
    """
    try:
        key = canonical_ip(ip)
    except InvalidIPError as error:
        return INVALID_IP, f"Not unblocked: {error}"
    now = blocklist.now() if now is None else now
    if blocklist.unblock(key, now=now):
        return UNBLOCKED, f"{key} was removed from the simulated session blocklist."
    return NOT_BLOCKED, (f"{key} is not currently blocked (it may have expired or already been "
                         "unblocked); nothing was changed.")


def blocklist_config_summary(blocklist):
    config = blocklist.config
    return {
        "block_duration_seconds": config.block_duration_seconds,
        "protected_networks": [str(n) for n in config.protected_networks],
    }


def session_history_table(processed_batches):
    """One row per processed batch in this session (oldest first)."""
    rows = []
    for batch in processed_batches or ():
        summary = batch_summary(batch)
        rows.append({
            "run_id": batch.run_id,
            "processed_at_utc": batch.processed_at.strftime("%Y-%m-%d %H:%M:%S"),
            "records": summary["records"],
            **{f"policy_{a}": summary["policy_actions"][a] for a in ACTION_NAMES},
            **{f"final_{a}": summary["final_actions"][a] for a in ACTION_NAMES},
            "source_ips": batch.prepared.ip_origin,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Session summary (pure; the dashboard keeps the inputs in st.session_state)
# --------------------------------------------------------------------------

def session_summary(processed_batches, blocklist, tracker):
    """Counts for the current browser session. Nothing is invented: with no
    processed batches every count is 0 and `has_data` is False."""
    batches = list(processed_batches or ())
    outcomes = [o for batch in batches for o in batch.outcomes]
    final = {"ALLOW": 0, "BLOCK": 0, "REVIEW": 0}
    policy = {"ALLOW": 0, "BLOCK": 0, "REVIEW": 0}
    for outcome in outcomes:
        final[outcome.final_action.value] += 1
        policy[outcome.policy_decision.action.value] += 1
    logged = [b for b in batches if tracker is not None and tracker.batch_id_for(b.run_id)]
    return {
        "has_data": bool(outcomes),
        "batches_processed": len(batches),
        "records_processed": len(outcomes),
        "final_actions": final,
        "policy_actions": policy,
        "blocked_ips": len(blocklist) if blocklist is not None else 0,
        "batches_logged": len(logged),
        "events_logged": sum(len(b.outcomes) for b in logged),
        "synthetic_ip_batches": sum(b.prepared.synthetic_ips for b in batches),
    }


# --------------------------------------------------------------------------
# Event logging (existing Day 10 store, short-lived connections)
# --------------------------------------------------------------------------

@dataclass
class LoggingTracker:
    """Remembers which processing runs were logged, so a Streamlit rerun (or a
    second click) can never write the same batch twice. Kept per session."""
    logged: dict = field(default_factory=dict)     # run_id -> batch_id

    def batch_id_for(self, run_id):
        return self.logged.get(run_id)


def log_processed_batch(processed, tracker, db_path=DEFAULT_DB_PATH):
    """Write one processed batch to the event log and return its batch_id.

    Raises DuplicateLoggingError if this run was already logged, and lets
    database errors (EventStoreError) propagate - success is only recorded
    after the store has committed the batch.
    """
    if not isinstance(processed, ProcessedBatch):
        raise TypeError("processed must be a ProcessedBatch")
    if not isinstance(tracker, LoggingTracker):
        raise TypeError("tracker must be a LoggingTracker")
    existing = tracker.batch_id_for(processed.run_id)
    if existing is not None:
        raise DuplicateLoggingError(f"This batch was already logged (batch_id {existing}).")
    with SQLiteEventStore(db_path) as store:
        batch_id = store.log_outcomes(list(processed.outcomes))
    tracker.logged[processed.run_id] = batch_id
    return batch_id


def database_exists(db_path=DEFAULT_DB_PATH):
    """True if the event database file exists. Read-only views check this first,
    because opening SQLiteEventStore would CREATE a missing database file."""
    return Path(db_path).is_file()


def parse_logged_at(text):
    """'YYYY-MM-DDTHH:MM:SS.ffffffZ' (as stored by the event store) -> aware datetime."""
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)


def recent_events(db_path=DEFAULT_DB_PATH, limit=10):
    """The newest `limit` events (one small, indexed query), newest first."""
    return query_events(db_path, limit=limit, order="desc")


def activity_over_time(db_path=DEFAULT_DB_PATH, buckets=24):
    """Event counts per time bucket between the first and last logged event.

    Uses only statistics() calls (no full table read). Returns None when no
    events exist. If every event has the same timestamp, a one-minute window
    around it is used.
    """
    stats = get_statistics(db_path)
    if not stats["total_events"]:
        return None
    first = parse_logged_at(stats["first_logged_at"])
    last = parse_logged_at(stats["last_logged_at"])
    if last - first < timedelta(minutes=1):
        first, last = first - timedelta(seconds=30), last + timedelta(seconds=30)
    return event_counts_over_time(db_path, first, last + timedelta(microseconds=1), buckets)


# --------------------------------------------------------------------------
# Security Event Logs page (Day 10 store API, short-lived connections)
# --------------------------------------------------------------------------

EVENT_PAGE_SIZES = (25, 50, 100)
ENFORCEMENT_CODES = tuple(v for k, v in vars(Enforcement).items() if not k.startswith("_"))


def date_range_to_utc(start_date=None, end_date=None):
    """Inclusive calendar dates (UTC) -> (start, end) for the store's
    start <= logged_at < end semantics. Raises ValueError if end < start."""
    if start_date is not None and end_date is not None and end_date < start_date:
        raise ValueError("The end date is before the start date.")
    start = None if start_date is None else datetime(start_date.year, start_date.month,
                                                      start_date.day, tzinfo=timezone.utc)
    end = None if end_date is None else (datetime(end_date.year, end_date.month, end_date.day,
                                                  tzinfo=timezone.utc) + timedelta(days=1))
    return start, end


def event_page(db_path, filters, page=1, page_size=25, order="desc"):
    """One page of matching events via count_events() + query_events(limit, offset).

    Returns a dict with rows, total, pages and the (clamped) page number.
    Store validation errors (bad filter values) are raised as ValueError.
    """
    if page_size not in EVENT_PAGE_SIZES:
        raise ValueError(f"page_size must be one of {EVENT_PAGE_SIZES}")
    with SQLiteEventStore(db_path) as store:
        total = store.count_events(**filters)
        pages = max(1, -(-total // page_size))
        page = min(max(1, int(page)), pages)
        rows = store.query_events(**filters, limit=page_size, offset=(page - 1) * page_size,
                                  order=order) if total else []
    return {"rows": rows, "total": total, "pages": pages, "page": page, "page_size": page_size}


def filtered_breakdown(db_path, filters, classes):
    """Counts for the CURRENT filters, using only COUNT queries in one connection.

    statistics() supports only a time range, so other filters are combined
    with one count_events() call per action / enforcement code / class.
    A dimension that is itself filtered shows only the filtered value.
    """
    def counts(field, values):
        if filters.get(field) is not None:
            values = [filters[field]]
        return {value: store.count_events(**{**filters, field: value}) for value in values}

    with SQLiteEventStore(db_path) as store:
        by_class = counts("predicted_class", list(classes))
        return {
            "total": store.count_events(**filters),
            "final_actions": counts("final_action", ACTION_NAMES),
            "policy_actions": counts("policy_action", ACTION_NAMES),
            "enforcement": counts("enforcement", ENFORCEMENT_CODES),
            "predicted_classes": {k: v for k, v in sorted(by_class.items(), key=lambda i: (-i[1], i[0])) if v},
        }


def session_logging_status(processed_batches, tracker):
    """Which batches of this session have been logged (read-only)."""
    rows = []
    for batch in processed_batches or ():
        batch_id = tracker.batch_id_for(batch.run_id) if tracker is not None else None
        rows.append({"run_id": batch.run_id, "records": len(batch.outcomes),
                     "processed_at_utc": batch.processed_at.strftime("%Y-%m-%d %H:%M:%S"),
                     "logged": batch_id is not None, "event_batch_id": batch_id})
    return pd.DataFrame(rows)


def get_statistics(db_path=DEFAULT_DB_PATH, start=None, end=None):
    with SQLiteEventStore(db_path) as store:
        return store.statistics(start=start, end=end)


def query_events(db_path=DEFAULT_DB_PATH, **filters):
    """One page of events (see SQLiteEventStore.query_events for filters)."""
    with SQLiteEventStore(db_path) as store:
        return store.query_events(**filters)


def count_events(db_path=DEFAULT_DB_PATH, **filters):
    with SQLiteEventStore(db_path) as store:
        return store.count_events(**filters)


def event_counts_over_time(db_path, start, end, buckets=24):
    """Event counts per equal time bucket, using statistics() per bucket.

    The database is never read in full: each bucket is one indexed COUNT
    query. buckets is limited to 1-96.
    """
    if isinstance(buckets, bool) or not isinstance(buckets, int) or not 1 <= buckets <= 96:
        raise ValueError("buckets must be an integer from 1 to 96")
    if start >= end:
        raise ValueError("start must be earlier than end")
    step = (end - start) / buckets
    rows = []
    with SQLiteEventStore(db_path) as store:
        for i in range(buckets):
            bucket_start = start + step * i
            bucket_end = end if i == buckets - 1 else start + step * (i + 1)
            stats = store.statistics(start=bucket_start, end=bucket_end)
            rows.append({"bucket_start": bucket_start, "total_events": stats["total_events"],
                         **{f"final_{k}": v for k, v in stats["by_final_action"].items()}})
    return pd.DataFrame(rows)
