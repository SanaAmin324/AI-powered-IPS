# AI-IPS demonstration guide

All files in `demo_assets/` were generated from `tests/fixtures/sample_flows.csv` and checked with the
project's own validation code, Pydantic request models and model. Every result quoted below was
measured with that code (fresh session / fresh API start). Run all commands from the project root
`D:\Projects\AI-powered-IPS`.

> **Simulation only.** BLOCK changes an in-memory Python blocklist. No firewall, operating-system or
> network setting is changed. All IP addresses in this demo are **synthetic documentation
> addresses** (RFC 5737: 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24) - not real sources; the
> CIC-IDS2017 files contain no source IPs.

| File | Use |
|---|---|
| `dashboard_demo.csv` | Dashboard upload: 50 records, 77 model features + `Label` (18.4 KB) |
| `api_predict_allow.json` | One BENIGN record from 203.0.113.10 -> policy ALLOW |
| `api_predict_attack.json` | One DoS Hulk record from 203.0.113.66 -> NEW_BLOCK, then existing block |
| `api_ips_process.json` | One Heartbleed record from 203.0.113.30 -> REVIEW (weak-class rule) |
| `api_predict_batch.json` | Four records: ALLOW, NEW_BLOCK, REVIEW, and a record from the just-blocked IP |
| `api_events_log.json` | Logging request template - the `run_id` must be pasted in (see below) |

The single-record files are valid for both `POST /predict` and `POST /ips/process`; the batch file is
valid for both `POST /predict/batch` and `POST /ips/process/batch`.

## Before the demo

* **Two terminals**, one per application. Close earlier instances (ports 8501 and 8000 must be free).
* **Swagger UI needs internet:** FastAPI loads its page assets from `cdn.jsdelivr.net`. Without
  internet `/docs` stays blank, but the API works - use the PowerShell commands below instead.
* **The event database is shared.** Both the dashboard and the API write to
  `logs\ips_events.db` (created by the first logging action). Events from rehearsals stay there and
  appear on the Overview and Security Event Logs pages. Decide beforehand whether you want an empty
  log (the file is git-ignored; removing it is a manual choice) or existing events.
* **The blocklists are NOT shared.** Each dashboard browser session has its own blocklist; the API
  has one blocklist for all API clients. A block made in one is invisible in the other. Restarting
  the API, or opening a new browser session, starts with an empty blocklist.
* Loading the model takes a few seconds in each application (shown as a spinner / startup delay).

## Launch commands

Dashboard (terminal 1; opens `http://localhost:8501`, reachable from this computer only):

```powershell
.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

API (terminal 2; exactly one worker; Swagger at `http://127.0.0.1:8000/docs`):

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

## Part 1 - Dashboard

1. **Overview.** System status (model `v1`, SHA-256 "verified when the model was loaded",
   12 classes), current session (empty),
   and the event-log status ("No event database exists yet" if you start clean).
2. **Traffic Analysis -> 1. Upload:** choose `demo_assets\dashboard_demo.csv`.
3. **2. Validate:** expect "Valid: **50 records** with the 77 model features" and that the `Label`
   column was removed from the model input (shown for comparison only).
   For **Source IP handling** choose **"Unique synthetic sources"** (addresses 192.0.2.1 ... 192.0.2.50).
4. **3. Process:** click **Process batch**. Verified result:
   * Policy and final actions: **8 ALLOW, 35 BLOCK, 7 REVIEW**.
   * Enforcement: 35 `NEW_BLOCK`, 8 `POLICY_ALLOW`, 7 `POLICY_REVIEW`.
   * Label comparison: **42 of 50** records match their supplied label. The 8 others are real model
     errors: web Brute Force and XSS confused with each other (3), Infiltration predicted BENIGN (2),
     and SQL Injection predicted as web Brute Force (2) or DoS GoldenEye (1) - the weak classes.
   * Point out: "Events have **not** been logged" - processing never writes the database.
5. **Threat Assessment** (explain decisions): use **Show** = "Final ALLOW", "Final BLOCK" and
   "Final REVIEW" and inspect one record of each. Each record shows three separate parts: the model
   prediction (class, uncalibrated scores), the policy decision (action, reason, flags) and the
   simulated enforcement (final action, enforcement code). Good REVIEW examples: Heartbleed /
   Infiltration / SQL Injection (`WEAK_CLASS_EVIDENCE` - rare classes always go to a human) and
   BENIGN records with a malicious score >= 0.20 (`BENIGN_BUT_SUSPICIOUS`).
6. **IP Blocklist:** 35 entries, one per blocked synthetic address, each with 1 trigger.
7. **Existing block (repeat offender)** - either option, both verified:
   * **Same file again:** back on Traffic Analysis, click **Process batch** again (same session,
     same "Unique" addresses). Result: 8 ALLOW, 35 BLOCK, 7 REVIEW again, but now all 35 blocks are
     `BLOCKED_BY_EXISTING_RULE` (the addresses were already blocked). The blocklist still has 35
     entries; each now shows 2 triggers and 1 record dropped.
   * **Single host - use a NEW browser tab** (a new tab is a new session with an empty blocklist),
     upload the same file and choose **"Single synthetic host (192.0.2.10)"**. Result: 4 ALLOW and
     46 BLOCK - the first 4 records are allowed, the record at position 4 (the 5th, a DoS Hulk flow)
     creates the one `NEW_BLOCK`, and the 45 later records are dropped by that existing rule,
     including ALLOW-policy records. Use "Policy differs from final" on Threat Assessment to show
     this. Do **not** run single-host mode in the same tab after the "Unique" runs: 192.0.2.10 is
     then already blocked (it was the 10th unique address), so all 50 records become
     `BLOCKED_BY_EXISTING_RULE` (verified). Single-host mode shows no REVIEW, so use "Unique" for
     the three-outcome demonstration.
8. **Explicit logging:** at the bottom of Traffic Analysis click **Log this batch to the event
   database**. Expect "50 events were logged ... (batch ID `...`)". The button is then disabled and
   the page says the batch "cannot be logged twice" - that is the duplicate-logging protection
   (each run can be logged once; a new **Process batch** creates a new run that can be logged).
9. **Security Event Logs:** the logged events with filters (final action, policy action, class,
   enforcement, source IP, logging date), pagination and per-event details. If you also logged the
   single-host run, filter **Final action = BLOCK** and **Policy action = ALLOW** to find records
   whose own policy allowed them but whose source was already blocked.

## Part 2 - API

### With Swagger UI (internet required)

Open `http://127.0.0.1:8000/docs`, choose an endpoint, **Try it out**, replace the request body with
the content of the matching JSON file, and **Execute**. Recommended order:

| # | Endpoint | Body file | Verified result (fresh API start) |
|---|---|---|---|
| 1 | `POST /predict` | `api_predict_allow.json` | BENIGN, malicious_probability 0.000 |
| 2 | `POST /predict` | `api_predict_attack.json` | DoS Hulk, malicious_probability 1.000 |
| 3 | `POST /predict/batch` | `api_predict_batch.json` | BENIGN, SSH-Patator, BENIGN, BENIGN |
| 4 | `POST /ips/process` | `api_predict_allow.json` | policy ALLOW -> final ALLOW / `POLICY_ALLOW` |
| 5 | `POST /ips/process` | `api_predict_attack.json` | policy BLOCK -> final BLOCK / `NEW_BLOCK` |
| 6 | `POST /ips/process` | `api_predict_attack.json` (again) | final BLOCK / `BLOCKED_BY_EXISTING_RULE` |
| 7 | `POST /ips/process` | `api_ips_process.json` | policy REVIEW (`WEAK_CLASS_EVIDENCE`) -> `POLICY_REVIEW` |
| 8 | `POST /ips/process/batch` | `api_predict_batch.json` | `POLICY_ALLOW`, `NEW_BLOCK`, `POLICY_REVIEW`, `BLOCKED_BY_EXISTING_RULE` |
| 9 | `GET /ips/blocklist` | - | 203.0.113.66 (2 triggers, 1 dropped), 203.0.113.21 (1 trigger, 1 dropped) |
| 10 | `POST /events/log` | `api_events_log.json` with the `run_id` from step 8 | 200, `events_written: 4` |
| 11 | `POST /events/log` | the same body again | 409 `already_logged`, same `batch_id` |

Notes: `/predict` returns the **model prediction only**; the ALLOW/BLOCK/REVIEW decision and the
simulated enforcement come from `/ips/process`. In step 8 the fourth record shows the difference
between policy and final action: its own policy decision is **ALLOW**, but its source
203.0.113.21 was blocked by the second record of the same batch, so the final action is **BLOCK**.
Steps 5-9 change the API's shared in-memory blocklist; restart the API to repeat them from scratch.

**Copying the run ID:** every `/ips/process` and `/ips/process/batch` response contains
`"run_id": "..."` (32 hexadecimal characters) and `"logged": false`. Copy that value into
`api_events_log.json` in place of `PASTE_THE_run_id_FROM_THE_PROCESS_RESPONSE`, keeping the quotes.
Sending the template unchanged gives **404 run_not_found** (verified) - it is a placeholder, not a run.
Runs are kept in memory only (at most 200 runs / 10,000 outcomes; lost on restart), so log a run
during the same API session.

### Offline fallback - PowerShell `Invoke-RestMethod`

Same sequence without Swagger (Windows PowerShell 5.1, in a third terminal at the project root):

```powershell
$base = "http://127.0.0.1:8000"
$post = @{ Method = "Post"; ContentType = "application/json" }
function Read-Body($name) { Get-Content -Raw -Path "demo_assets\$name" }

# 0. Health and model
Invoke-RestMethod -Uri "$base/health"

# 1-3. Predictions only (no decision, no blocking)
(Invoke-RestMethod @post -Uri "$base/predict" -Body (Read-Body "api_predict_allow.json")).prediction
(Invoke-RestMethod @post -Uri "$base/predict" -Body (Read-Body "api_predict_attack.json")).prediction
(Invoke-RestMethod @post -Uri "$base/predict/batch" -Body (Read-Body "api_predict_batch.json")).results |
    ForEach-Object { [pscustomobject]@{ record_id = $_.record_id; class = $_.prediction.predicted_class;
                                        malicious = $_.prediction.malicious_probability } }

# 4-7. Decision + simulated enforcement, one record at a time
foreach ($name in "api_predict_allow.json", "api_predict_attack.json", "api_predict_attack.json",
                  "api_ips_process.json") {
    $o = (Invoke-RestMethod @post -Uri "$base/ips/process" -Body (Read-Body $name)).outcome
    [pscustomobject]@{ file = $name; policy = $o.policy_decision.action;
                       reason = $o.policy_decision.primary_reason; final = $o.final_action;
                       enforcement = $o.enforcement }
}

# 8. Batch (in input order) - keep the response for logging
$batch = Invoke-RestMethod @post -Uri "$base/ips/process/batch" -Body (Read-Body "api_predict_batch.json")
$batch.outcomes | ForEach-Object { [pscustomobject]@{ record_id = $_.record_id; source_ip = $_.source_ip;
    policy = $_.policy_decision.action; final = $_.final_action; enforcement = $_.enforcement } }
$batch.run_id

# 9. Shared API blocklist (read-only)
(Invoke-RestMethod -Uri "$base/ips/blocklist").entries | Select-Object ip, trigger_count, dropped_count

# 10. Explicit logging: put the REAL run_id into the template
$logBody = (Read-Body "api_events_log.json") -replace "PASTE_THE_run_id_FROM_THE_PROCESS_RESPONSE", $batch.run_id
Invoke-RestMethod @post -Uri "$base/events/log" -Body $logBody

# 11. Duplicate logging is refused (HTTP 409 with the original batch_id)
try { Invoke-RestMethod @post -Uri "$base/events/log" -Body $logBody }
catch { "HTTP " + [int]$_.Exception.Response.StatusCode; $_.ErrorDetails.Message }
```

## Part 3 - Unseen attacks (explain, do not claim detection)

* The model knows only its **12 trained classes** (Monday-Thursday of CIC-IDS2017). DDoS, PortScan
  and Bot (Friday) were **never in training**; the model can only map such flows onto a known
  class - often BENIGN - so they can be **ALLOWED**.
* Show `reports\day8_policy_evaluation.csv`, section "Friday (unseen-attack limitation
  demonstration)". Its note says **"NOT A DETECTION RESULT"**. On a 10% Friday sample, **71.19%** of
  the unseen attack records were ALLOWED (PortScan 98.77%, Bot 98.0%, DDoS 36.39%); only 9.15% were
  blocked. ALLOW therefore means "no known attack pattern matched", never "this traffic is safe".
* The dashboard also states this limitation (Overview, Traffic Analysis "Limitations of this
  simulation", Threat Assessment), and if an uploaded CSV has labels outside the 12 classes the
  Traffic Analysis page warns that the model can never predict them.
* Related honest points: scores are **uncalibrated** (a malicious score of 0.9 is not a 90% chance);
  rare classes (Heartbleed, Infiltration, SQL Injection) have very few examples, which is why the
  policy always sends them to REVIEW; results are internal validation on CIC-IDS2017 only.

## If something goes wrong

* **Upload rejected:** use `dashboard_demo.csv` itself - the test fixture `tests\fixtures\sample_flows.csv`
  is rejected on purpose (it contains four `_expected_*` test columns), and raw CIC-IDS2017 files are
  far above the 5 MB upload limit.
* **`/docs` is blank:** no internet - use the PowerShell commands.
* **Different API results in steps 5-9:** the API blocklist already contains earlier blocks - restart
  the API.
* **`/events/log` answers 404:** the `run_id` placeholder was not replaced, the run came from another
  API session (restart), or it was evicted from the in-memory run cache.
