# AI-Powered Network Intrusion Prevention System (academic prototype)

A machine-learning intrusion **prevention** prototype built on the CIC-IDS2017 dataset. A saved
Random Forest classifies network-flow records into 12 classes, a policy turns each prediction into
ALLOW / BLOCK / REVIEW, a **simulated** IP blocklist applies the decision, and outcomes can be
written to a SQLite event log. A Streamlit dashboard and a FastAPI service expose the same pipeline.

> **Academic simulation - not a production security product.** "BLOCK" only changes an in-memory
> Python blocklist. No firewall, operating-system or network setting is ever changed, and no real
> traffic is captured or blocked. There is no authentication, no TLS and no tamper protection.

## Architecture in one picture

```text
CSV upload (dashboard)  /  JSON request (API)
  -> feature validation      src/ml/prediction_engine.py  (77 features, strict per-record schema)
  -> prediction              saved pipeline models/multiclass_rf_pipeline_v1.joblib (SHA-256 checked)
  -> threat assessment       src/security/threat_assessment.py  (ALLOW / BLOCK / REVIEW + reasons)
  -> simulated enforcement   src/security/ips_simulator.py + ip_blocklist.py (in-memory blocklist)
  -> explicit event logging  src/event_logging/events.py + src/database/event_store.py (SQLite)
  -> presentation            dashboard/ (Streamlit)   |   backend/app/ (FastAPI)
```

Details: [docs/architecture.md](docs/architecture.md).

## Setup (Windows, Python 3.12)

```text
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The model and its metadata are already in `models/`; nothing needs to be trained to run the
dashboard, the API or the tests. The CIC-IDS2017 files are only needed to re-run the notebooks
(they are not in Git, see `dataset/README.md`).

## Run the dashboard

```text
.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

* Listens on **localhost only**, uploads are limited to **5 MB** (and 5,000 records), and browser
  error pages never show tracebacks (`.streamlit/config.toml`; details go to the terminal).
* Each browser session has its **own** simulated blocklist, lost when the session ends.
* Upload rules: exactly the 77 model features (any order; optional `Label`, `source_ip`,
  `record_id` columns). Truncated rows, repeated header rows and non-numeric text (e.g. `NA`,
  `null`) reject the **whole file** before anything is processed. An empty cell or `NaN` is a
  missing value, `Infinity` is accepted; both are imputed as in training.
* Processing never writes the event log. Logging is a separate button, and a batch can be logged
  only once. Exports and tables neutralise spreadsheet formulas (`=`, `+`, `-`, `@` get a `'`).

## Run the API

```text
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

* **One worker only.** The shared blocklist and the processed-run cache live in the server
  process's memory; several workers would each have their own copy. Both are lost on restart.
* Endpoints: `GET /`, `/health`, `/model/info`, `/ips/blocklist`; `POST /predict`,
  `/predict/batch`, `/ips/process`, `/ips/process/batch`, `/events/log`. Interactive docs at
  `http://127.0.0.1:8000/docs`.
* Batches hold at most **1,000 records**. Any record with invalid features rejects the whole IPS
  request (HTTP 422); invalid or missing source IPs give REVIEW outcomes (never ALLOW).
* `/ips/process*` never writes the database. `POST /events/log` writes a processed run once
  (a repeat gets 409 with the original batch ID; a database failure gets 503 and can be retried).
* **Run cache:** at most **200 runs and 10,000 outcomes in total**
  (`AIIPS_RUN_CACHE_SIZE`, `AIIPS_RUN_CACHE_MAX_OUTCOMES`). The oldest runs are evicted first.
  **An evicted run can no longer be logged** (404) - including a run that was never logged; its
  simulated enforcement has already happened and is not undone.
* The API blocklist is shared by all clients, is read-only through the API (no unblock
  endpoint), and is separate from the dashboard's blocklists.
* Error responses never contain tracebacks, file paths or submitted feature values.

## Run the tests

```text
.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Tests use temporary folders and databases only; they never train a model and never write to
`logs/` or `models/`. `tests/test_integration.py` checks the complete flow across the engine,
policy, simulator, event store, dashboard services and API.

## Model and limitations (read before interpreting results)

* **Model:** multiclass Random Forest (`v1`), 77 flow features, 12 classes (BENIGN, four DoS
  classes, FTP- and SSH-Patator, three web attacks, Heartbleed, Infiltration). Internal grouped hold-out on
  CIC-IDS2017 (Monday-Thursday): accuracy 0.995, but balanced accuracy 0.856 and macro F1 0.856 -
  rare classes are weak. This is internal validation, not proof of real-world performance.
* **Scores are uncalibrated.** `malicious_probability` = 1 - score(BENIGN) is a ranking score,
  not a real-world probability. Thresholds (BLOCK >= 0.80, ALLOW < 0.20) are policy choices.
* **Unseen attacks are not reliably identified.** The model only knows its 12 classes. In the
  Day 8 Friday demonstration (DDoS, PortScan and Bot were never trained on) 71% of those attack
  records were ALLOWED - PortScan 98.8%, Bot 98.0%. This is a documented **limitation, not a
  detection result**. ALLOW means "no known attack pattern matched", never "safe".
* Rare classes (Heartbleed, Infiltration, SQL Injection) always go to REVIEW.
* The CIC-IDS2017 files used here contain **no source IPs**; the dashboard can assign synthetic
  documentation addresses (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24, 2001:db8::/32).
* The event log stores IP addresses as plain text and has no access control.
* Model files are Python pickles: load them only from a trusted source. The checksum guards
  against corruption or accidental replacement, not against a deliberately altered metadata file.

## Known performance and resource limits

* Loading the model takes a few seconds (measured 2-7 s on the development laptop).
* The API serialises all model, blocklist, cache and logging work behind one lock: a large request
  delays others. A 1,000-record batch in which every record has an invalid value took about 33 s
  to screen during development; batches mixing differently spelled feature names are slower.
* Dashboard: validating a 5,000-record upload takes several seconds (each cell is checked with
  the engine's own value rule); processing 5,000 records takes roughly 10-20 s.
* Blocklists are not size-limited, and API blocks are permanent by default (no expiry, no unblock
  endpoint). The API blocklist response is not paginated.
* `requirements.txt` is saved as UTF-16 (pip reads it; some tools show it as binary).

## Project structure

```text
AI-powered-IPS/
|-- src/ml/              prediction engine, sampling and model-building scripts
|-- src/security/        threat-assessment policy, simulated blocklist and IPS
|-- src/event_logging/   validated security-event model
|-- src/database/        SQLite event store
|-- dashboard/           Streamlit dashboard (app.py, services.py, pages/)
|-- backend/app/         FastAPI service
|-- models/              saved pipeline + metadata (v1)
|-- reports/             evaluation reports (Day 6-8)
|-- notebooks/, dataset/ data exploration and preprocessing (data not in Git)
|-- tests/               unit, dashboard, API and integration tests
|-- logs/                default location of the SQLite event log (not in Git)
|-- docs/architecture.md
```

## Dataset

CIC-IDS2017, Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/ids-2017.html
