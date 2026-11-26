"""Regenerate reports/day8_policy_evaluation.csv (Day 8 policy evaluation).

ACADEMIC SIMULATION. This script only PREDICTS with the saved Day 7 model and
applies the Day 8 policy; it never trains, fits or rebuilds a model.

Usage (from the project root)
-----------------------------
    # Regenerate the report (refuses if the report already exists)
    python -m src.security.evaluate_policy

    # Compare a fresh run with the existing report, without writing anything
    python -m src.security.evaluate_policy --check

    # Replace an existing report deliberately
    python -m src.security.evaluate_policy --overwrite

    # Write somewhere else
    python -m src.security.evaluate_policy --output path/to/report.csv

A full run takes about 3 minutes and needs roughly 2 GB of free RAM.

Required local inputs (not stored in Git; paths relative to the project root)
----------------------------------------------------------------------------
* dataset/CIC-IDS2017/raw/processed/training_cleaned.csv
      the cleaned Monday-Thursday training file (used to rebuild the Day 6
      sample and grouped holdout split, exactly as in Day 7)
* dataset/CIC-IDS2017/raw/MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
* dataset/CIC-IDS2017/raw/MachineLearningCVE/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
* dataset/CIC-IDS2017/raw/MachineLearningCVE/Friday-WorkingHours-Morning.pcap_ISCX.csv
      the original Friday files (DDoS, PortScan and Bot were never trained on)
* models/multiclass_rf_pipeline_v1.joblib and models/model_metadata_v1.json
      the saved Day 7 model (its checksum is verified when it is loaded)

What the report contains
------------------------
1. Holdout (internal, previously used for Day 6): the Day 6 grouped holdout
   validation partition. It was already used for the Day 6 evaluation and to
   inform the Day 8 thresholds, so it is NOT an independent validation.
2. Friday (unseen-attack limitation demonstration): a 10% random sample of the
   Friday files. It shows that the model does NOT reliably recognise attack
   types it was never trained on; it is not a detection result.

Exact reproduction
------------------
The result is deterministic for the same input files and library versions
(scikit-learn, pandas and numpy as recorded in the model metadata): the Day 6
sample uses a fixed seed, the Friday sample uses a fixed numpy seed for every
100,000-row chunk, and the engine scores single-threaded. Use --check to
confirm that a fresh run matches the saved report. A different pandas or numpy
version can change random sampling, and then --check reports a difference
instead of silently replacing the report.
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml import sampling
from src.ml.prediction_engine import PredictionEngine
from src.security.threat_assessment import PolicyConfig, assess_records, decisions_to_frame

PROJECT_ROOT = sampling.PROJECT_ROOT
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "day8_policy_evaluation.csv"
FRIDAY_DIR = PROJECT_ROOT / "dataset" / "CIC-IDS2017" / "raw" / "MachineLearningCVE"
FRIDAY_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
]
FRIDAY_FRACTION = 0.1
FRIDAY_SEED = 0
FRIDAY_CHUNK_SIZE = 100_000
EXPECTED_HOLDOUT_RECORDS = 57_531   # Day 6 holdout validation partition

HOLDOUT_SECTION = "Holdout (internal, previously used for Day 6)"
FRIDAY_SECTION = "Friday (unseen-attack limitation demonstration)"
ACTION_ORDER = {"ALLOW": 0, "BLOCK": 1, "REVIEW": 2}


def policy_summary(config):
    return (f"policy {config.version}: BLOCK attack if malicious_score >= "
            f"{config.block_min_malicious_score}; ALLOW BENIGN if malicious_score < "
            f"{config.allow_max_malicious_score}; REVIEW otherwise; weak classes and > "
            f"{config.max_imputed_features} imputed features -> REVIEW")


def section_notes(config):
    """The disclaimers stored with every row of each section."""
    policy = policy_summary(config)
    holdout = ("INTERNAL - NOT INDEPENDENT. Day 6 grouped holdout validation partition (57,531 "
               "Monday-Thursday records, 12 seen classes). This partition was already used for "
               "the Day 6 evaluation and to inform these thresholds, so results are optimistic. "
               f"{policy}. Scores are uncalibrated.")
    friday = ("UNSEEN-ATTACK LIMITATION DEMONSTRATION - NOT A DETECTION RESULT. 10% random sample "
              "(per 100,000-row chunk, numpy seed 0) of the three Friday files. DDoS, PortScan and "
              "Bot were never in training; the model can only map them onto the 12 known classes. "
              "ALLOW for these rows means the model failed to recognise an attack. "
              f"{policy}. Scores are uncalibrated.")
    return holdout, friday


def required_inputs():
    """All local files a full run needs."""
    return [sampling.CLEANED_TRAIN_PATH] + [FRIDAY_DIR / name for name in FRIDAY_FILES]


def check_inputs(paths=None):
    """Stop with a clear message if any required input file is missing."""
    missing = [p for p in (paths or required_inputs()) if not Path(p).is_file()]
    if missing:
        listed = "\n  ".join(str(p) for p in missing)
        raise FileNotFoundError(f"Required local input file(s) not found:\n  {listed}")


# --------------------------------------------------------------------------
# Data loading (read only)
# --------------------------------------------------------------------------

def load_holdout():
    """Rebuild the Day 6 holdout validation partition (features, true labels)."""
    sample, _, _ = sampling.uniform_class_sample()
    X, y = sampling.prepare_features(sample)
    groups = sampling.fingerprint_groups(X)
    _, val_idx = sampling.day6_holdout_split(X, y, groups)
    if len(val_idx) != EXPECTED_HOLDOUT_RECORDS:
        raise RuntimeError(f"holdout has {len(val_idx)} records, expected "
                           f"{EXPECTED_HOLDOUT_RECORDS}; the inputs differ from Day 6")
    return X.iloc[val_idx], y.iloc[val_idx].to_numpy()


def load_friday_sample():
    """10% random sample of the Friday files (raw features, true labels)."""
    rng = np.random.default_rng(FRIDAY_SEED)
    parts = []
    for name in FRIDAY_FILES:
        for chunk in pd.read_csv(FRIDAY_DIR / name, chunksize=FRIDAY_CHUNK_SIZE):
            chunk.columns = chunk.columns.str.strip()
            parts.append(chunk.sample(frac=FRIDAY_FRACTION, random_state=int(rng.integers(1e6))))
    friday = pd.concat(parts, ignore_index=True)
    labels = friday.pop("Label").to_numpy()
    return friday, labels


# --------------------------------------------------------------------------
# Report building
# --------------------------------------------------------------------------

def summarise(section, note, true_labels, decisions, attack_group_name):
    """Count decisions per true label (and per BENIGN/attack group)."""
    frame = decisions_to_frame(decisions)
    frame["true_label"] = true_labels
    frame["review_priority"] = frame["priority"].fillna("")
    frame["true_group"] = np.where(frame["true_label"] == "BENIGN", "ALL BENIGN", attack_group_name)
    rows = []
    for label_column in ("true_group", "true_label"):
        totals = frame[label_column].value_counts()
        counts = frame.groupby([label_column, "action", "review_priority"]).size()
        for (label, action, priority), n in counts.items():
            rows.append({"section": section, "true_label": label, "action": action,
                         "review_priority": priority, "records": int(n),
                         "percent_of_true_label": round(100 * n / totals[label], 2),
                         "section_note": note})
    return pd.DataFrame(rows)


def build_report(engine, config, holdout, friday):
    """Apply the policy to both datasets and return the report table.

    holdout, friday : (features, true_labels) tuples
    """
    holdout_note, friday_note = section_notes(config)
    holdout_X, holdout_y = holdout
    friday_X, friday_y = friday
    parts = [
        summarise(HOLDOUT_SECTION, holdout_note, holdout_y,
                  assess_records(engine, holdout_X, config), "ALL ATTACKS (seen classes)"),
        summarise(FRIDAY_SECTION, friday_note, friday_y,
                  assess_records(engine, friday_X, config), "ALL UNSEEN ATTACKS"),
    ]
    report = pd.concat(parts, ignore_index=True)
    report = report.sort_values(
        ["section", "true_label", "action", "review_priority"],
        key=lambda column: column.map(ACTION_ORDER) if column.name == "action" else column,
        kind="stable",
    ).reset_index(drop=True)
    return report


def report_to_csv_text(report):
    buffer = io.StringIO()
    report.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue()


def write_report(report, path, overwrite=False):
    """Write the report; refuse to replace an existing file unless overwrite=True."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"      # 'x' fails if the file already exists
    with open(path, mode, encoding="utf-8", newline="\n") as handle:
        handle.write(report_to_csv_text(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Regenerate the Day 8 policy evaluation report.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="report path (default: reports/day8_policy_evaluation.csv)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--overwrite", action="store_true",
                       help="replace the output file if it already exists")
    group.add_argument("--check", action="store_true",
                       help="compare a fresh run with the existing report; write nothing")
    args = parser.parse_args(argv)

    # Decide about the output BEFORE doing any expensive work
    if args.check and not args.output.is_file():
        parser.error(f"--check needs an existing report at {args.output}")
    if not args.check and not args.overwrite and args.output.exists():
        parser.error(f"{args.output} already exists; use --overwrite to replace it "
                     "or --check to compare without writing")

    check_inputs()
    engine = PredictionEngine()          # verifies the model checksum
    config = PolicyConfig()
    report = build_report(engine, config, load_holdout(), load_friday_sample())

    if args.check:
        existing = args.output.read_text(encoding="utf-8")
        if existing == report_to_csv_text(report):
            print(f"MATCH: a fresh run reproduces {args.output} exactly ({len(report)} rows)")
            return 0
        print(f"DIFFERENT: a fresh run does not reproduce {args.output}. "
              "Check the input files and library versions (see the module docstring).")
        return 1

    write_report(report, args.output, overwrite=args.overwrite)
    print(f"Saved {args.output} ({len(report)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
