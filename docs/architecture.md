# System Architecture

This document describes the architecture of the AI-powered Network Intrusion Prevention System
as it stands after Day 13. It is an **academic simulation**: nothing here changes a firewall, the
operating system or real network traffic.

## 1. Components and data flow

| Stage | Module | Responsibility |
|---|---|---|
| Input | `dashboard/services.py` (CSV), `backend/app/` (JSON) | Receive records; keep model features separate from `source_ip` / `record_id` / `Label` |
| Validation + prediction | `src/ml/prediction_engine.py` | Verify the model's SHA-256, validate the 77 features (each record on its own), convert values, impute with the training medians, `predict_proba` only |
| Threat assessment | `src/security/threat_assessment.py` | Pure policy: ALLOW / BLOCK / REVIEW, reason code, warning flags, review priority |
| Simulated enforcement | `src/security/ips_simulator.py`, `ip_blocklist.py` | Apply the decision per source IP in input order on an in-memory blocklist; all-or-nothing per batch |
| Event model | `src/event_logging/events.py` | Convert an outcome into a validated, read-only `SecurityEvent` |
| Event store | `src/database/event_store.py` | Add-only SQLite table; one transaction and one `batch_id` per logged batch |
| Presentation | `dashboard/` (Streamlit), `backend/app/` (FastAPI) | Show / return results; explicit logging |

There is one implementation of prediction, policy and blocking (in `src/`); the dashboard and the
API only call it.

## 2. Decisions

The policy (version `v1`) checks, in order: invalid input -> REVIEW; more than 2 imputed features
-> REVIEW; weak classes (Heartbleed, Infiltration, Web Attack - SQL Injection) -> REVIEW; attack
with malicious score >= 0.80 -> BLOCK; other attacks -> REVIEW; BENIGN with score < 0.20 -> ALLOW;
otherwise REVIEW. Scores are **uncalibrated** model scores, so these thresholds are policy choices,
not risk levels.

Enforcement keeps the policy decision as evidence and adds a final action:

| Source IP | Policy | Final | Enforcement code |
|---|---|---|---|
| invalid / missing | BLOCK | REVIEW | `BLOCK_NOT_ENFORCED_INVALID_IP` |
| invalid / missing | ALLOW, REVIEW | REVIEW | `NO_VALID_SOURCE_IP` |
| already blocked | any | BLOCK | `BLOCKED_BY_EXISTING_RULE` |
| protected network | BLOCK | REVIEW | `BLOCK_SUPPRESSED_PROTECTED_IP` |
| valid | BLOCK / ALLOW / REVIEW | same | `NEW_BLOCK` / `POLICY_ALLOW` / `POLICY_REVIEW` |

An invalid or missing IP never results in ALLOW, and nothing is ever blocked for real.

## 3. The two interfaces

| | Dashboard (Streamlit) | API (FastAPI) |
|---|---|---|
| Input | CSV upload, max 5 MB / 5,000 records | JSON, max 1,000 records per batch |
| Invalid features | whole file rejected, CSV line numbers listed | whole IPS request rejected (HTTP 422), record indexes listed |
| Missing number | empty cell or `NaN` | `null` or `"NaN"` (the empty string `""` is rejected) |
| Malformed rows | truncated / over-long rows and repeated headers rejected | n/a (JSON schema validation) |
| Blocklist | one per browser session | one shared by all clients, read-only |
| Logging | "Log this batch" button, once per batch | `POST /events/log` with a `run_id`, once per run |
| Errors shown | fixed safe messages; details only in the terminal | fixed error codes; details only in the server log |

For the same valid records and source IPs, both interfaces give identical predictions, scores,
policy decisions and enforcement results (checked by `tests/test_integration.py`).

## 4. State, concurrency and logging

* **The model** is loaded once (per Streamlit server process / per API process), checksum-verified
  and never trained or modified at startup or during prediction.
* **API:** run Uvicorn with **one worker**. One lock protects the engine, the shared blocklist,
  the run cache and logging. The blocklist and the run cache are lost on restart.
* **Run cache (API):** at most 200 runs **and** 10,000 outcomes in total (one 1,000-outcome run is
  about 1.4 MB in memory). The oldest runs are evicted first until a new run fits. An evicted run
  - logged or not - can no longer be logged (`404 run_not_found`); a run evicted before logging
  is lost for the event log, although its simulated enforcement already happened. The batch limit
  may never exceed the outcome limit (checked at startup), so every processed run fits.
* **Event logging is always explicit.** Processing never writes to SQLite. Each logged batch is
  one transaction (all events or none); a failed write leaves the batch unlogged and retryable; a
  second attempt for the same batch/run is refused. Connections are short-lived.
* Logging never changes or undoes simulated enforcement.

## 5. Security controls (local academic tool)

* Streamlit listens on `localhost` only, limits uploads to 5 MB and never shows tracebacks in
  the browser (`.streamlit/config.toml`).
* Dashboard and API messages never contain raw exception text, file paths, database paths or
  submitted values; full details go to the terminal / server log.
* Model-loading failures (missing, unreadable, damaged or incompatible files) give a friendly
  message. `AttributeError` / `IndexError` count as a damaged artifact only when raised inside
  pickle/joblib; elsewhere they are treated as bugs and are not hidden.
* CSV downloads and every dashboard table neutralise spreadsheet formulas (text starting with
  `=`, `+`, `-`, `@`, also after leading spaces or control characters, gets a leading `'`).
  Stored data is never changed.
* SQL uses parameters only; the schema has CHECK constraints mirroring the event rules.
* Not provided: authentication, TLS, encryption, tamper-proof logs, real enforcement. Model files
  are pickles and must come from a trusted source.

## 6. Known limitations

* **Unseen attacks are not reliably identified.** The model knows only its 12 classes. In the
  Day 8 Friday demonstration, DDoS, PortScan and Bot (never trained on) were mostly mapped to
  BENIGN: 71% of those attack records were ALLOWED (PortScan 98.8%, Bot 98.0%). This is reported
  as a limitation, never as a detection result (`reports/day8_policy_evaluation.csv`).
* Rare classes are weak (balanced accuracy 0.856 on the internal hold-out).
* CIC-IDS2017 as used here has no source IPs; synthetic documentation addresses demonstrate the
  enforcement mechanism, not real per-host detection.
* Performance: one lock serialises API work; invalid-heavy 1,000-record batches took about 33 s
  to screen during development; validating a 5,000-row dashboard upload takes several seconds.
  Blocklists are not size-limited and API blocks are permanent by default.
