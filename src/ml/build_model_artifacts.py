"""Day 7: build, verify and save the multiclass Random Forest artifact.

Run from the project root:

    python -m src.ml.build_model_artifacts --check-only   # stage 1 only
    python -m src.ml.build_model_artifacts                # all stages

Stages (each must pass before the next starts; nothing is written to disk
until every check has passed):

1. Rebuild the Day 6 uniform sample and grouped holdout split, then verify the
   per-class train/validation record AND group counts against
   reports/multiclass_split_counts.csv (Holdout rows).
2. Fit the Day 6 Random Forest pipeline on the holdout TRAINING partition and
   verify that its holdout predictions reproduce the Day 6 results in
   reports/multiclass_per_class_metrics.csv (Random Forest, Holdout).
3. Save the pipeline (refusing to overwrite), reload it, verify checksum,
   fitted state and identical predictions.
4. Write metadata, a small test fixture and two Day 7 reports
   (all refusing to overwrite).

Existing files - the Day 4 legacy models, Day 6 notebook and reports and all
datasets - are only read, never modified.
"""

import argparse
import hashlib
import io
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.ml import sampling
from src.ml.prediction_engine import BENIGN_LABEL, MALICIOUS_LABEL, sha256_of_file

ROOT = sampling.PROJECT_ROOT

# New Day 7 outputs (none of these may exist yet)
MODEL_PATH = ROOT / "models" / "multiclass_rf_pipeline_v1.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata_v1.json"
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "sample_flows.csv"
REPRODUCTION_REPORT = ROOT / "reports" / "day7_holdout_reproduction.csv"
CONFUSION_REPORT = ROOT / "reports" / "day7_rf_holdout_confusion_matrix.csv"
NEW_OUTPUTS = [MODEL_PATH, METADATA_PATH, FIXTURE_PATH, REPRODUCTION_REPORT, CONFUSION_REPORT]

# Day 6 references (read only)
DAY6_SPLIT_CSV = ROOT / "reports" / "multiclass_split_counts.csv"
DAY6_METRICS_CSV = ROOT / "reports" / "multiclass_per_class_metrics.csv"

LEGACY_ARTIFACTS = [
    "models/random_forest_baseline.joblib",
    "models/decision_tree_baseline.joblib",
    "models/preprocessor_imputer.joblib",
    "models/feature_columns.joblib",
]

CLASS_ORDER = list(sampling.SAMPLE_TARGETS)  # largest to smallest, as in Day 6

# The validated Day 6 configuration (notebook section 6.4)
RF_PARAMS = dict(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=2,
)

FIXTURE_ROWS_PER_CLASS = 4
FIXTURE_SEED = 7


def make_rf_multi_pipeline():
    """Identical to make_rf_multi_pipeline() in the Day 6 notebook."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(**RF_PARAMS)),
    ])


def stage(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def check(condition, message):
    """Print PASS/FAIL; stop the whole build on the first failure."""
    print(("[PASS] " if condition else "[FAIL] ") + message)
    if not condition:
        sys.exit(f"Build stopped: {message}")


def per_class_report(y_true, y_pred, class_order=CLASS_ORDER):
    """Same counts and formulas as per_class_report() in Day 6 section 6.5."""
    cm = confusion_matrix(y_true, y_pred, labels=class_order)
    rows = []
    for i, label in enumerate(class_order):
        correct = int(cm[i, i])
        support = int(cm[i, :].sum())
        missed = support - correct
        false_alarms = int(cm[:, i].sum()) - correct
        precision = correct / (correct + false_alarms) if (correct + false_alarms) else np.nan
        recall = correct / support if support else np.nan
        if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
            f1 = 0.0 if support else np.nan
        else:
            f1 = 2 * precision * recall / (precision + recall)
        rows.append({"Class": label, "Support": support, "Correct": correct,
                     "Missed": missed, "False alarms": false_alarms,
                     "Precision": precision, "Recall": recall, "F1": f1})
    return pd.DataFrame(rows), cm


def write_new_text(path, text):
    """Create a new text file; fail if it already exists ('x' mode)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main(check_only=False):
    start = time.time()

    # ------------------------------------------------------------------
    stage("STAGE 0 - Safety checks")
    existing = [str(p.relative_to(ROOT)) for p in NEW_OUTPUTS if p.exists()]
    check(not existing, f"No Day 7 output already exists (found: {existing or 'none'})")
    legacy_hashes = {p: sha256_of_file(ROOT / p) for p in LEGACY_ARTIFACTS}
    day6_hashes = {p.name: sha256_of_file(p) for p in [DAY6_SPLIT_CSV, DAY6_METRICS_CSV]}
    print("Legacy artifacts found (will not be touched):", ", ".join(LEGACY_ARTIFACTS))

    # ------------------------------------------------------------------
    stage("STAGE 1 - Rebuild the Day 6 sample and grouped holdout split")
    sample, source_rows, available = sampling.uniform_class_sample()
    counts = sample[sampling.LABEL_COLUMN].value_counts()
    check(all(counts.get(c, 0) == n for c, n in sampling.SAMPLE_TARGETS.items()),
          "All 12 class counts equal the Day 6 targets")
    check(len(sample) == 287_650, f"Sample has {len(sample):,} records (expected 287,650)")

    X, y = sampling.prepare_features(sample)
    check(X.shape == (287_650, 77), f"Feature matrix shape {X.shape} == (287650, 77)")
    print(f"Missing values after inf -> NaN: {int(X.isna().sum().sum())} (Day 6 reported 740)")
    check(int(X.isna().sum().sum()) == 740, "Missing-value count equals Day 6 (740)")

    groups = sampling.fingerprint_groups(X)
    train_idx, val_idx = sampling.day6_holdout_split(X, y, groups)
    shared = np.intersect1d(np.unique(groups[train_idx]), np.unique(groups[val_idx]))
    check(len(shared) == 0, "0 fingerprints shared between training and validation")

    day6_split = pd.read_csv(DAY6_SPLIT_CSV)
    day6_split = day6_split[day6_split["Split"] == "Holdout"].set_index("Class")
    y_arr = y.to_numpy()
    split_rows = []
    for label in CLASS_ORDER:
        tr = y_arr[train_idx] == label
        va = y_arr[val_idx] == label
        split_rows.append({
            "Class": label,
            "Train records": int(tr.sum()),
            "Validation records": int(va.sum()),
            "Train groups": len(np.unique(groups[train_idx][tr])),
            "Validation groups": len(np.unique(groups[val_idx][va])),
        })
    split_table = pd.DataFrame(split_rows).set_index("Class")
    cols = ["Train records", "Validation records", "Train groups", "Validation groups"]
    comparison = split_table[cols].join(day6_split[cols].add_suffix(" (Day 6)"))
    print(comparison.to_string())
    check((split_table[cols] == day6_split.loc[CLASS_ORDER, cols]).all().all(),
          "Per-class train/validation records AND groups match Day 6 exactly")
    check(len(train_idx) == int(day6_split["Train records"].sum()) == 230_119,
          f"Training partition: {len(train_idx):,} records")
    check(len(val_idx) == int(day6_split["Validation records"].sum()) == 57_531,
          f"Validation partition: {len(val_idx):,} records")

    if check_only:
        print(f"\n--check-only: stopping after stage 1 ({(time.time() - start) / 60:.1f} min). "
              "Nothing was written.")
        return

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # ------------------------------------------------------------------
    stage("STAGE 2 - Fit on the training partition and reproduce Day 6 holdout")
    pipeline = make_rf_multi_pipeline()
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    print(f"Fitted in {(time.time() - t0) / 60:.2f} min on {len(X_train):,} records")

    y_pred = pipeline.predict(X_val)
    report, cm = per_class_report(y_val, y_pred)
    total_errors = int((y_val.to_numpy() != y_pred).sum())

    day6 = pd.read_csv(DAY6_METRICS_CSV)
    day6 = day6[(day6["Model"] == "Random Forest") & (day6["Evaluation"] == "Holdout")]
    day6 = day6.set_index("Class").loc[CLASS_ORDER]
    report = report.set_index("Class")

    reproduction = pd.DataFrame(index=CLASS_ORDER)
    for col in ["Support", "Correct", "Missed", "False alarms", "Precision", "Recall", "F1"]:
        reproduction[f"{col} (Day 6)"] = day6[col]
        reproduction[f"{col} (Day 7)"] = report[col]
    print(reproduction[[c for c in reproduction.columns if not c.startswith(("Precision", "Recall", "F1"))]].to_string())

    for col in ["Support", "Correct", "Missed", "False alarms"]:
        check((report[col] == day6[col]).all(), f"Per-class '{col}' identical to Day 6")
    for col in ["Precision", "Recall", "F1"]:
        check((report[col].isna() == day6[col].isna()).all(), f"Per-class {col} undefined in the same places")
        diff = float(np.nanmax(np.abs(report[col] - day6[col])))
        check(diff < 1e-12, f"Per-class {col} identical to Day 6 (max abs diff {diff:.1e})")
    check(total_errors == int(day6["Missed"].sum()) == 275,
          f"Holdout error count {total_errors} == Day 6 (275)")

    overall = {
        "accuracy": accuracy_score(y_val, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_val, y_pred),
        "macro_f1": f1_score(y_val, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_val, y_pred, labels=CLASS_ORDER, average="weighted", zero_division=0),
        "total_errors": total_errors,
        "validation_records": int(len(y_val)),
    }
    day6_overall = {"accuracy": 0.9952, "balanced_accuracy": 0.8558, "macro_f1": 0.8561, "weighted_f1": 0.9955}
    for key, value in day6_overall.items():
        check(round(overall[key], 4) == value,
              f"Overall {key} {overall[key]:.4f} == Day 6 printed value {value:.4f}")

    cm_frame = pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER)
    cm_frame.index.name = "Actual \\ Predicted"
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(cm_frame.to_string())

    # ------------------------------------------------------------------
    stage("STAGE 3 - Save the pipeline (no overwrite), reload and verify")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "xb") as handle:               # 'x' = fail if file exists
        joblib.dump(pipeline, handle)
    model_sha = sha256_of_file(MODEL_PATH)
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    print(f"SHA-256: {model_sha}")

    reloaded = joblib.load(MODEL_PATH)
    check(sha256_of_file(MODEL_PATH) == model_sha, "Checksum stable after reload")
    check_is_fitted(reloaded.named_steps["imputer"])
    check_is_fitted(reloaded.named_steps["classifier"])
    rf = reloaded.named_steps["classifier"]
    check(len(rf.estimators_) == 100, "Reloaded forest has 100 fitted trees")
    check(rf.n_features_in_ == 77, "Reloaded model expects 77 features")
    check(list(reloaded.feature_names_in_) == list(X.columns), "Feature names and order preserved")
    check(sorted(rf.classes_) == sorted(CLASS_ORDER), "All 12 classes present in the model")
    params = rf.get_params()
    check(all(params[k] == v for k, v in RF_PARAMS.items()), f"Saved parameters equal {RF_PARAMS}")
    check(reloaded.named_steps["imputer"].strategy == "median", "Imputer strategy is median")
    check(np.array_equal(reloaded.predict(X_val), y_pred), "Reloaded predicted classes identical")

    # With n_jobs=2 the forest sums tree scores in two threads in arbitrary
    # order, so scores can differ in the last bit (~2e-16) between calls.
    # n_jobs only sets the number of CPU threads - it does not change the
    # fitted trees - so we compare scores single-threaded on both copies.
    # (The saved file keeps n_jobs=2; these are in-memory settings only.)
    pipeline.named_steps["classifier"].n_jobs = 1
    rf.n_jobs = 1
    scores = reloaded.predict_proba(X_val)
    check(np.array_equal(pipeline.predict_proba(X_val), scores),
          "Reloaded scores bit-identical to the in-memory model (single-threaded)")
    check(np.array_equal(reloaded.predict_proba(X_val), scores),
          "Repeated single-threaded scoring is bit-identical")
    check(np.array_equal(np.asarray(rf.classes_)[scores.argmax(axis=1)], y_pred),
          "argmax of scores equals predict() for every validation record")

    # Derived binary result on the same holdout (internal validation only)
    classes = list(reloaded.classes_)
    benign_col = classes.index(BENIGN_LABEL)
    true_mal = y_val.to_numpy() != BENIGN_LABEL
    pred_mal = y_pred != BENIGN_LABEL                       # rule: class != BENIGN
    malicious_probability = 1.0 - scores[:, benign_col]
    thresh_mal = malicious_probability >= 0.5               # NOT used; shown for contrast
    tp = int((true_mal & pred_mal).sum()); tn = int((~true_mal & ~pred_mal).sum())
    fp = int((~true_mal & pred_mal).sum()); fn = int((true_mal & ~pred_mal).sum())
    binary = {
        "rule": "MALICIOUS if predicted class != BENIGN",
        "true_negatives": tn, "false_positives": fp,
        "false_negatives": fn, "true_positives": tp,
        "accuracy": (tp + tn) / len(y_val),
        "precision": tp / (tp + fp), "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "records_where_0.5_threshold_on_malicious_probability_disagrees_with_rule":
            int((thresh_mal != pred_mal).sum()),
    }
    print("\nDerived binary result (holdout):",
          {k: (round(v, 4) if isinstance(v, float) else v) for k, v in binary.items()})

    # ------------------------------------------------------------------
    stage("STAGE 4 - Metadata, test fixture and Day 7 reports")
    # Fixture: a few validation records per class, as RAW values (before any
    # preprocessing), plus the predictions the saved model gives them.
    rng = np.random.default_rng(FIXTURE_SEED)
    raw = sample.drop(columns=sampling.DUPLICATE_COLUMNS)
    chosen = []
    for label in CLASS_ORDER:
        candidates = val_idx[y_arr[val_idx] == label]
        chosen.extend(rng.choice(candidates, size=min(FIXTURE_ROWS_PER_CLASS, len(candidates)),
                                 replace=False))
    # Add validation records that contain missing / infinite raw values
    raw_features = raw.drop(columns=[sampling.LABEL_COLUMN])
    raw_numeric = raw_features.iloc[val_idx].apply(pd.to_numeric, errors="coerce")
    has_nan = val_idx[raw_numeric.isna().any(axis=1).to_numpy()]
    has_inf = val_idx[np.isinf(raw_numeric.to_numpy(dtype=float)).any(axis=1)]
    chosen.extend(rng.choice(has_nan, size=min(2, len(has_nan)), replace=False))
    chosen.extend(rng.choice(has_inf, size=min(2, len(has_inf)), replace=False))
    chosen = list(dict.fromkeys(int(i) for i in chosen))  # unique, keep order

    fixture = raw_features.iloc[chosen].reset_index(drop=True)
    fixture_scores = reloaded.predict_proba(X.iloc[chosen])
    fixture_classes = np.asarray(reloaded.classes_)[fixture_scores.argmax(axis=1)]
    fixture["_true_label"] = y_arr[chosen]
    fixture["_expected_class"] = fixture_classes
    fixture["_expected_malicious_probability"] = 1.0 - fixture_scores[:, benign_col]
    fixture["_expected_predicted_class_probability"] = fixture_scores.max(axis=1)
    buffer = io.StringIO()
    fixture.to_csv(buffer, index=False)
    fixture_numeric = raw_features.iloc[chosen].apply(pd.to_numeric, errors="coerce")
    n_missing_rows = int(fixture_numeric.isna().any(axis=1).sum())
    n_inf_rows = int(np.isinf(fixture_numeric.to_numpy(dtype=float)).any(axis=1).sum())
    print(f"Fixture: {len(fixture)} validation records, {fixture['_true_label'].nunique()} classes, "
          f"{n_missing_rows} with missing and {n_inf_rows} with infinite raw values")

    imputer = reloaded.named_steps["imputer"]
    metadata = {
        "model_name": "AI-IPS multiclass Random Forest pipeline",
        "version": "v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact": {
            "path": str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
            "sha256": model_sha,
            "size_bytes": MODEL_PATH.stat().st_size,
            "format": "joblib (Python pickle) - load only from a trusted source",
        },
        "pipeline": {
            "steps": ["imputer: SimpleImputer(strategy='median')",
                      "classifier: RandomForestClassifier"],
            "classifier_parameters": RF_PARAMS,
            "inference_note": ("The prediction engine scores with n_jobs=1 (one CPU thread) so "
                               "repeated scores are bit-identical; with n_jobs=2 tree scores are "
                               "summed in thread order and can differ by ~2e-16. n_jobs does not "
                               "change the fitted model."),
            "imputer_medians": {c: float(v) for c, v in zip(X.columns, imputer.statistics_)},
        },
        "features": {
            "count": int(X.shape[1]),
            "columns": list(X.columns),
            "excluded_columns": sampling.DUPLICATE_COLUMNS,
            "preprocessing": [
                "strip spaces around column names",
                "convert values to numbers (non-numeric input is rejected)",
                "cast to float32",
                "replace +inf / -inf with NaN",
                "median imputation inside the pipeline (medians fitted on the training partition only)",
            ],
        },
        "classes": {
            "labels": [str(c) for c in reloaded.classes_],
            "order_note": "Order of predict_proba columns (alphabetical, as stored by scikit-learn)",
            "benign_label": BENIGN_LABEL,
        },
        "outputs": {
            "predicted_class": "argmax of the class scores (same as pipeline.predict)",
            "binary_label": f"{BENIGN_LABEL} if predicted_class == {BENIGN_LABEL}, else {MALICIOUS_LABEL}",
            "malicious_probability": "1 - score(BENIGN); uncalibrated model score",
            "note": ("binary_label is derived from the predicted class, NOT from a 0.5 threshold "
                     "on malicious_probability; all scores are uncalibrated and are not "
                     "guaranteed real-world probabilities"),
        },
        "training_data": {
            "source": "dataset/CIC-IDS2017/raw/processed/training_cleaned.csv (Monday-Thursday)",
            "sampling": "uniform random-priority sampling, seed 42 (notebook cell 121)",
            "sample_records": int(len(sample)),
            "split": ("Day 6 grouped + stratified holdout: StratifiedGroupKFold(n_splits=5, "
                      "shuffle=True, random_state=42), fold 1 = validation, groups = feature fingerprints"),
            "training_records": int(len(train_idx)),
            "validation_records": int(len(val_idx)),
            "per_class": split_table.reset_index().to_dict(orient="records"),
        },
        "internal_validation": {
            "warning": ("Internal validation on held-out Monday-Thursday records only. "
                        "Not an independent external test and not evidence of real-world "
                        "generalization."),
            "holdout_overall": overall,
            "holdout_per_class": report.reset_index().to_dict(orient="records"),
            "holdout_derived_binary": binary,
            "day6_reproduction": "identical (records, groups, per-class counts, metrics, error count)",
            "pooled_5fold_reference": ("See reports/multiclass_per_class_metrics.csv "
                                       "(Random Forest, Pooled 5-fold OOF) for rare-class estimates"),
        },
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "legacy_artifacts_not_used": {
            "files": LEGACY_ARTIFACTS,
            "reason": ("Day 4 binary baselines: 78 features incl. the duplicate column, "
                       "classifier-only (no bundled preprocessing), random row split of all "
                       "five days without fingerprint grouping."),
        },
        "limitations": [
            "Only the 12 training classes are known; unseen attack types (e.g. DDoS, PortScan, "
            "Bot on Friday) are forced into one of them, often BENIGN.",
            "Rare classes (Heartbleed 9, SQL Injection 17, Infiltration 29 training records) "
            "have unreliable scores; Heartbleed comes from a single attack session.",
            "Destination Port is the most important feature; it partly encodes the lab setup "
            "(fixed service ports per attack) and may not transfer to other networks.",
            "Web Attack - Brute Force and Web Attack - XSS are frequently confused with each other.",
            "Scores are uncalibrated; malicious_probability is not a real-world probability.",
            "Evaluation is internal validation on CIC-IDS2017 Monday-Thursday only.",
        ],
    }

    # Final no-overwrite writes
    write_new_text(METADATA_PATH, json.dumps(metadata, indent=2) + "\n")
    write_new_text(FIXTURE_PATH, buffer.getvalue())
    write_new_text(REPRODUCTION_REPORT, reproduction.rename_axis("Class").to_csv())
    write_new_text(CONFUSION_REPORT, cm_frame.to_csv())
    for p in [METADATA_PATH, FIXTURE_PATH, REPRODUCTION_REPORT, CONFUSION_REPORT]:
        print("Saved", p.relative_to(ROOT))

    # ------------------------------------------------------------------
    stage("FINAL - Protected files unchanged")
    check(all(sha256_of_file(ROOT / p) == h for p, h in legacy_hashes.items()),
          "Legacy Day 4 artifacts unchanged")
    check(all(sha256_of_file(ROOT / "reports" / n) == h for n, h in day6_hashes.items()),
          "Day 6 CSV reports unchanged")
    print(f"\nBuild completed in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check-only", action="store_true",
                        help="only rebuild and verify the split (stage 1); write nothing")
    main(check_only=parser.parse_args().check_only)
