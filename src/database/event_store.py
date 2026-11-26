"""SQLite security event store for the AI-IPS (Day 10).

LOCAL ACADEMIC SIMULATION - not a production-grade security logging service
(no access control, no encryption, no tamper protection, no log shipping,
single-threaded use only).

Usage
-----
    from src.database.event_store import SQLiteEventStore

    outcomes = ips.process(records, source_ips, record_ids)   # Day 9, unchanged
    with SQLiteEventStore() as store:                          # logs/ips_events.db
        batch_id = store.log_outcomes(outcomes)
        blocked = store.query_events(final_action="BLOCK")
        summary = store.statistics()

Design
------
* Python's built-in sqlite3 module; every value is passed as a "?" parameter.
  Column names and sort order come only from fixed lists in this file.
* Add-only: events are inserted, never updated or deleted.
* One batch = one transaction: either every event of a batch is stored or none.
* All events of a batch share one UTC `logged_at` time from the store's clock
  (injectable for tests) and one random `batch_id`; `position` keeps their
  order. The CIC-IDS2017 data has no capture times, so `logged_at` is the time
  of LOGGING, not of the original network traffic.
* Schema version 1, recorded in SQLite's PRAGMA user_version. A new, empty
  database file is initialised; any other version - or an unknown database -
  is refused (EventStoreError). There are no silent migrations.
* Source IPs are stored as plain text. That is acceptable here because only
  documentation addresses are used; real IP addresses can be personal data.
* The 77 model feature values are not stored.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.event_logging.events import (ACTIONS, ENFORCEMENT_CODES, EventValidationError,
                                      SecurityEvent, deserialize_record_id, events_from_outcomes,
                                      format_utc, normalize_source_ip, serialize_record_id)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "logs" / "ips_events.db"
SCHEMA_VERSION = 1
DEFAULT_LIMIT = 1_000
MAX_LIMIT = 10_000

# Fixed-width UTC timestamp written by format_utc(): YYYY-MM-DDTHH:MM:SS.ffffffZ
_TIME_GLOB = ("'[0-9][0-9][0-9][0-9]-[0-1][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:[0-6][0-9]"
              ".[0-9][0-9][0-9][0-9][0-9][0-9]Z'")

# The CHECK constraints below repeat the reliable parts of the Python rules in
# src/event_logging/events.py, so that rows written WITHOUT this store (e.g. by
# hand in an SQLite tool) cannot contradict them either. Rules SQLite cannot
# check reliably - IP address syntax and the supported class names - stay in
# Python only. Remember: a CHECK that evaluates to NULL passes, so required
# values are tested explicitly with IS NOT NULL.
SCHEMA_SQL = f"""
CREATE TABLE security_events (
  event_id               INTEGER PRIMARY KEY AUTOINCREMENT,
  logged_at              TEXT    NOT NULL CHECK (logged_at GLOB {_TIME_GLOB}),
  batch_id               TEXT    NOT NULL CHECK (length(batch_id) > 0),
  position               INTEGER NOT NULL CHECK (position >= 0),
  record_id              TEXT    CHECK (record_id IS NULL
                                        OR (json_valid(record_id)
                                            AND json_type(record_id) IN ('text', 'integer', 'array'))),
  source_ip              TEXT,
  source_ip_version      INTEGER CHECK (source_ip_version IN (4, 6)),
  source_ip_error        TEXT,
  predicted_class        TEXT,
  binary_label           TEXT    CHECK (binary_label IN ('BENIGN', 'MALICIOUS')),
  malicious_score        REAL    CHECK (malicious_score BETWEEN 0 AND 1),
  predicted_class_score  REAL    CHECK (predicted_class_score BETWEEN 0 AND 1),
  imputed_feature_count  INTEGER CHECK (imputed_feature_count >= 0),
  policy_action          TEXT    NOT NULL CHECK (policy_action IN ('ALLOW', 'BLOCK', 'REVIEW')),
  policy_primary_reason  TEXT    NOT NULL,
  policy_warning_flags   TEXT    NOT NULL DEFAULT '[]'
                         CHECK (json_valid(policy_warning_flags)
                                AND json_type(policy_warning_flags) = 'array'),
  policy_priority        TEXT    CHECK (policy_priority IN ('HIGH', 'LOW')),
  policy_version         TEXT    NOT NULL,
  policy_explanation     TEXT    NOT NULL,
  policy_error           TEXT,
  final_action           TEXT    NOT NULL CHECK (final_action IN ('ALLOW', 'BLOCK', 'REVIEW')),
  enforcement            TEXT    NOT NULL CHECK (enforcement IN (
                           'NEW_BLOCK', 'BLOCKED_BY_EXISTING_RULE', 'POLICY_ALLOW', 'POLICY_REVIEW',
                           'BLOCK_SUPPRESSED_PROTECTED_IP', 'BLOCK_NOT_ENFORCED_INVALID_IP',
                           'NO_VALID_SOURCE_IP')),
  policy_wanted_block    INTEGER NOT NULL CHECK (policy_wanted_block IN (0, 1)),
  block_trigger_count    INTEGER CHECK (block_trigger_count >= 1),
  block_dropped_count    INTEGER CHECK (block_dropped_count >= 0),
  block_blocked_at       TEXT    CHECK (block_blocked_at IS NULL OR block_blocked_at GLOB {_TIME_GLOB}),
  block_expires_at       TEXT    CHECK (block_expires_at IS NULL OR block_expires_at GLOB {_TIME_GLOB}),
  simulated              INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
  UNIQUE (batch_id, position),

  -- Source IP: a valid IP (with its version) or the reason it was rejected, never both
  CHECK ((source_ip IS NULL) = (source_ip_version IS NULL)),
  CHECK ((source_ip IS NULL) = (source_ip_error IS NOT NULL)),
  CHECK ((source_ip IS NULL) = (enforcement IN ('BLOCK_NOT_ENFORCED_INVALID_IP', 'NO_VALID_SOURCE_IP'))),

  -- Enforcement code -> the only possible final action
  CHECK (CASE enforcement
           WHEN 'NEW_BLOCK'                     THEN final_action = 'BLOCK'
           WHEN 'BLOCKED_BY_EXISTING_RULE'      THEN final_action = 'BLOCK'
           WHEN 'POLICY_ALLOW'                  THEN final_action = 'ALLOW'
           ELSE final_action = 'REVIEW' END),

  -- Enforcement code -> the policy action it requires
  CHECK (CASE enforcement
           WHEN 'NEW_BLOCK'                     THEN policy_action = 'BLOCK'
           WHEN 'BLOCK_SUPPRESSED_PROTECTED_IP' THEN policy_action = 'BLOCK'
           WHEN 'BLOCK_NOT_ENFORCED_INVALID_IP' THEN policy_action = 'BLOCK'
           WHEN 'POLICY_ALLOW'                  THEN policy_action = 'ALLOW'
           WHEN 'POLICY_REVIEW'                 THEN policy_action = 'REVIEW'
           WHEN 'NO_VALID_SOURCE_IP'            THEN policy_action IN ('ALLOW', 'REVIEW')
           ELSE 1 END),

  -- Policy action <-> wanted-block flag and review priority
  CHECK (policy_wanted_block = (policy_action = 'BLOCK')),
  CHECK ((policy_priority IS NOT NULL) = (policy_action = 'REVIEW')),

  -- Block details exist exactly for the two block codes, with consistent counts
  CHECK (CASE WHEN enforcement IN ('NEW_BLOCK', 'BLOCKED_BY_EXISTING_RULE') THEN
           block_trigger_count IS NOT NULL AND block_dropped_count IS NOT NULL
           AND block_blocked_at IS NOT NULL
           AND (enforcement <> 'NEW_BLOCK' OR (block_trigger_count = 1 AND block_dropped_count = 0))
           AND (enforcement <> 'BLOCKED_BY_EXISTING_RULE' OR block_dropped_count >= 1)
         ELSE
           block_trigger_count IS NULL AND block_dropped_count IS NULL
           AND block_blocked_at IS NULL AND block_expires_at IS NULL
         END),
  CHECK (block_expires_at IS NULL OR block_expires_at > block_blocked_at),

  -- Prediction fields: all absent for invalid input, otherwise all present and consistent
  CHECK (CASE WHEN policy_primary_reason = 'INVALID_INPUT' THEN
           predicted_class IS NULL AND binary_label IS NULL AND malicious_score IS NULL
           AND predicted_class_score IS NULL AND imputed_feature_count IS NULL
           AND policy_error IS NOT NULL AND policy_action = 'REVIEW' AND policy_priority = 'LOW'
         ELSE
           predicted_class IS NOT NULL AND binary_label IS NOT NULL AND malicious_score IS NOT NULL
           AND predicted_class_score IS NOT NULL AND imputed_feature_count IS NOT NULL
           AND binary_label = (CASE WHEN predicted_class = 'BENIGN' THEN 'BENIGN' ELSE 'MALICIOUS' END)
           AND (CASE WHEN predicted_class = 'BENIGN'
                     THEN abs(predicted_class_score - (1.0 - malicious_score)) <= 1e-9
                     ELSE predicted_class_score <= malicious_score + 1e-9 END)
         END)
);
CREATE INDEX idx_events_logged_at       ON security_events (logged_at);
CREATE INDEX idx_events_source_ip       ON security_events (source_ip);
CREATE INDEX idx_events_final_action    ON security_events (final_action);
CREATE INDEX idx_events_predicted_class ON security_events (predicted_class);
"""

# Insert columns, in order (everything except event_id)
INSERT_COLUMNS = (
    "logged_at", "batch_id", "position", "record_id", "source_ip", "source_ip_version",
    "source_ip_error", "predicted_class", "binary_label", "malicious_score",
    "predicted_class_score", "imputed_feature_count", "policy_action", "policy_primary_reason",
    "policy_warning_flags", "policy_priority", "policy_version", "policy_explanation",
    "policy_error", "final_action", "enforcement", "policy_wanted_block", "block_trigger_count",
    "block_dropped_count", "block_blocked_at", "block_expires_at", "simulated",
)
INSERT_SQL = (f"INSERT INTO security_events ({', '.join(INSERT_COLUMNS)}) "
              f"VALUES ({', '.join('?' for _ in INSERT_COLUMNS)})")
BOOLEAN_COLUMNS = ("policy_wanted_block", "simulated")


class EventStoreError(Exception):
    """A database problem (missing folder, locked/corrupt file, wrong schema, closed store)."""


def _utc_now():
    return datetime.now(timezone.utc)


class SQLiteEventStore:
    """Add-only SQLite store for SecurityEvent records.

    path    : database file (default logs/ips_events.db) or ":memory:".
              The parent folder must already exist.
    clock   : optional function returning a timezone-aware datetime.
    timeout : seconds to wait if the database file is locked.
    """

    def __init__(self, path=DEFAULT_DB_PATH, clock=None, timeout=5.0):
        if clock is not None and not callable(clock):
            raise TypeError("clock must be a callable returning a datetime")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout < 0:
            raise ValueError("timeout must be a non-negative number of seconds")
        self._clock = clock or _utc_now
        self.path = path if path == ":memory:" else Path(path)
        if self.path != ":memory:" and not self.path.parent.is_dir():
            raise EventStoreError(f"database folder does not exist: {self.path.parent}")

        self._conn = None
        try:
            self._conn = sqlite3.connect(str(self.path), timeout=timeout)
            self._initialise_schema()
        except sqlite3.Error as error:
            self._close_quietly()
            raise EventStoreError(f"cannot open event database {self.path}: {error}") from error
        except BaseException:
            # ANY other failure (EventStoreError, a bug, KeyboardInterrupt...):
            # close the connection first, then re-raise the ORIGINAL exception
            # unchanged, so the file is never left open.
            self._close_quietly()
            raise

    # -- connection handling ---------------------------------------------------
    def _initialise_schema(self):
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {row[0] for row in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")}
        if version == 0 and not tables:
            # One explicit transaction for table, indexes and version, so a
            # failure cannot leave a half-initialised database. (sqlite3 does
            # not open transactions automatically for CREATE statements.)
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                for statement in SCHEMA_SQL.strip().split(";"):
                    if statement.strip():
                        self._conn.execute(statement)
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        if version != SCHEMA_VERSION:
            raise EventStoreError(
                f"unsupported database (schema version {version}, tables {sorted(tables)}); "
                f"expected an empty file or schema version {SCHEMA_VERSION}. Nothing was changed.")
        if "security_events" not in tables:
            raise EventStoreError("schema version 1 database without a security_events table")

    def _close_quietly(self):
        """Close the connection; a failure while closing never hides another error."""
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    @property
    def closed(self):
        return self._conn is None

    def close(self):
        """Close the connection. Safe to call more than once."""
        self._close_quietly()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False

    def _connection(self):
        if self._conn is None:
            raise EventStoreError("the event store is closed")
        return self._conn

    def _now(self):
        current = self._clock()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        return current

    # -- writing ---------------------------------------------------------------
    @staticmethod
    def _row(event, logged_at, batch_id):
        def time_text(value):
            return None if value is None else format_utc(value)
        return (
            logged_at, batch_id, event.position, serialize_record_id(event.record_id), event.source_ip,
            event.source_ip_version, event.source_ip_error, event.predicted_class,
            event.binary_label, event.malicious_score, event.predicted_class_score,
            event.imputed_feature_count, event.policy_action, event.policy_primary_reason,
            json.dumps(list(event.policy_warning_flags)), event.policy_priority,
            event.policy_version, event.policy_explanation, event.policy_error,
            event.final_action, event.enforcement, int(event.policy_wanted_block),
            event.block_trigger_count, event.block_dropped_count,
            time_text(event.block_blocked_at), time_text(event.block_expires_at),
            int(event.simulated),
        )

    def insert_events(self, events):
        """Store a batch of SecurityEvent objects in ONE transaction.

        Returns the new batch_id. Everything is validated before any SQL runs;
        on any database error nothing from the batch is stored.
        """
        if isinstance(events, (str, bytes)) or not isinstance(events, (list, tuple)):
            raise TypeError("events must be a list or tuple of SecurityEvent objects")
        if not events:
            raise ValueError("cannot log an empty batch")
        if not all(isinstance(e, SecurityEvent) for e in events):
            raise TypeError("events must contain only SecurityEvent objects")
        positions = [e.position for e in events]
        if len(set(positions)) != len(positions):
            raise ValueError("positions must be unique within a batch")

        conn = self._connection()
        logged_at = format_utc(self._now())
        batch_id = uuid.uuid4().hex
        rows = [self._row(event, logged_at, batch_id) for event in events]
        try:
            with conn:                         # commit on success, roll back on error
                conn.executemany(INSERT_SQL, rows)
        except sqlite3.Error as error:
            raise EventStoreError(f"could not store {len(rows)} events: {error}") from error
        return batch_id

    def log_outcomes(self, outcomes):
        """Convert Day 9 IPSOutcome objects to events and store them as one batch."""
        return self.insert_events(events_from_outcomes(outcomes))

    # -- reading ---------------------------------------------------------------
    @staticmethod
    def _time_filter(name, value):
        if value is None:
            return None
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError(f"{name} must be a timezone-aware datetime")
        return format_utc(value)

    def _where(self, start=None, end=None, final_action=None, policy_action=None, source_ip=None,
               predicted_class=None, enforcement=None, batch_id=None):
        """Build a WHERE clause from fixed fragments; values become parameters."""
        clauses, params = [], []
        start_text = self._time_filter("start", start)
        end_text = self._time_filter("end", end)
        if start_text and end_text and start_text >= end_text:
            raise ValueError("start must be earlier than end")
        if start_text:
            clauses.append("logged_at >= ?")                # start is included
            params.append(start_text)
        if end_text:
            clauses.append("logged_at < ?")                 # end is excluded
            params.append(end_text)
        for column, value, allowed in (("final_action", final_action, ACTIONS),
                                       ("policy_action", policy_action, ACTIONS),
                                       ("enforcement", enforcement, ENFORCEMENT_CODES)):
            if value is not None:
                if value not in allowed:
                    raise ValueError(f"{column} must be one of {list(allowed)}, got {value!r}")
                clauses.append(f"{column} = ?")
                params.append(value)
        if source_ip is not None:
            try:
                ip, _ = normalize_source_ip(source_ip)
            except EventValidationError as error:
                raise ValueError(f"invalid source_ip filter: {error}") from None
            clauses.append("source_ip = ?")
            params.append(ip)
        for column, value in (("predicted_class", predicted_class), ("batch_id", batch_id)):
            if value is not None:
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{column} filter must be a non-empty string")
                clauses.append(f"{column} = ?")
                params.append(value)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    @staticmethod
    def _to_dict(cursor, row):
        event = {column[0]: value for column, value in zip(cursor.description, row)}
        event["record_id"] = deserialize_record_id(event["record_id"])    # original type back
        event["policy_warning_flags"] = json.loads(event["policy_warning_flags"])
        for column in BOOLEAN_COLUMNS:
            event[column] = bool(event[column])
        return event

    def query_events(self, *, start=None, end=None, final_action=None, policy_action=None,
                     source_ip=None, predicted_class=None, enforcement=None, batch_id=None,
                     limit=DEFAULT_LIMIT, offset=0, order="asc"):
        """Return matching events as plain dicts.

        Time range: start <= logged_at < end (both timezone-aware). Times are
        returned as UTC text; record_id is returned with its original type
        (str, int, tuple or None). Results are ordered by (logged_at, event_id).
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
            raise ValueError(f"limit must be an integer from 1 to {MAX_LIMIT}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if not isinstance(order, str) or order.lower() not in ("asc", "desc"):
            raise ValueError("order must be 'asc' or 'desc'")
        direction = "ASC" if order.lower() == "asc" else "DESC"      # fixed text only

        where, params = self._where(start, end, final_action, policy_action, source_ip,
                                    predicted_class, enforcement, batch_id)
        sql = (f"SELECT * FROM security_events{where} "
               f"ORDER BY logged_at {direction}, event_id {direction} LIMIT ? OFFSET ?")
        conn = self._connection()
        try:
            cursor = conn.execute(sql, params + [limit, offset])
            return [self._to_dict(cursor, row) for row in cursor.fetchall()]
        except sqlite3.Error as error:
            raise EventStoreError(f"query failed: {error}") from error

    def count_events(self, **filters):
        """Number of events matching the same filters as query_events()."""
        where, params = self._where(**filters)
        try:
            return self._connection().execute(
                f"SELECT COUNT(*) FROM security_events{where}", params).fetchone()[0]
        except sqlite3.Error as error:
            raise EventStoreError(f"count failed: {error}") from error

    def statistics(self, start=None, end=None):
        """Summary counts for events with start <= logged_at < end."""
        where, params = self._where(start=start, end=end)
        conn = self._connection()

        def grouped(column, keys=()):
            counts = {key: 0 for key in keys}
            rows = conn.execute(
                f"SELECT {column}, COUNT(*) FROM security_events{where} "
                f"GROUP BY {column} ORDER BY {column}", params)
            for value, count in rows:
                counts["(none)" if value is None else value] = count
            return counts

        try:
            total, invalid_ip, distinct_ips, first, last = conn.execute(
                "SELECT COUNT(*), SUM(source_ip IS NULL), COUNT(DISTINCT source_ip), "
                f"MIN(logged_at), MAX(logged_at) FROM security_events{where}", params).fetchone()
            return {
                "total_events": total,
                "by_final_action": grouped("final_action", ACTIONS),
                "by_policy_action": grouped("policy_action", ACTIONS),
                "by_enforcement": grouped("enforcement", ENFORCEMENT_CODES),
                "by_predicted_class": grouped("predicted_class"),
                "events_without_valid_source_ip": invalid_ip or 0,
                "distinct_source_ips": distinct_ips,
                "first_logged_at": first,
                "last_logged_at": last,
            }
        except sqlite3.Error as error:
            raise EventStoreError(f"statistics failed: {error}") from error
