"""Reproducible Day 6 data preparation for building model artifacts.

This module reproduces, outside the notebook, exactly what
03_model_training.ipynb does in:

* cell 121 - uniform random-priority sampling of the cleaned training CSV
* cell 122 - feature preparation (drop duplicate column, float32, inf -> NaN)
* Day 6 section 6.3 - the grouped + stratified 80/20 holdout split

The notebook is the reference implementation; this file copies its logic so
that Day 7 can rebuild the identical training partition without re-running
the notebook. If you change anything here, the saved model will no longer
match the Day 6 evaluation.

Nothing in this module writes to disk. The cleaned CSV is only read.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# --------------------------------------------------------------------------
# Constants copied from the Day 6 notebook (cells 120-122 and section 6.3)
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLEANED_TRAIN_PATH = (
    PROJECT_ROOT / "dataset" / "CIC-IDS2017" / "raw" / "processed" / "training_cleaned.csv"
)

# Three labels were stored with a corrupted dash character in the source data.
LABEL_MAPPING = {
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � XSS": "Web Attack - XSS",
    "Web Attack � Sql Injection": "Web Attack - SQL Injection",
}

# Number of records per class in the Day 6 sample (largest to smallest).
SAMPLE_TARGETS = {
    "BENIGN": 150000,
    "DoS Hulk": 100000,
    "DoS GoldenEye": 10293,
    "FTP-Patator": 7938,
    "SSH-Patator": 5897,
    "DoS slowloris": 5796,
    "DoS Slowhttptest": 5499,
    "Web Attack - Brute Force": 1507,
    "Web Attack - XSS": 652,
    "Infiltration": 36,
    "Web Attack - SQL Injection": 21,
    "Heartbleed": 11,
}

# Only these classes are down-sampled; all records of other classes are kept.
DOWNSAMPLED_CLASSES = {"BENIGN", "DoS Hulk"}

SAMPLING_SEED = 42
SAMPLING_CHUNK_SIZE = 100_000

# Exact copy of "Fwd Header Length"; excluded from model inputs.
DUPLICATE_COLUMNS = ["Fwd Header Length.1"]

LABEL_COLUMN = "Label"
SPLIT_RANDOM_STATE = 42
SPLIT_N_FOLDS = 5  # the holdout is fold 1 of 5 -> 20% validation


def uniform_class_sample(path=CLEANED_TRAIN_PATH,
                         sample_targets=SAMPLE_TARGETS,
                         downsampled_classes=DOWNSAMPLED_CLASSES,
                         label_mapping=LABEL_MAPPING,
                         seed=SAMPLING_SEED,
                         chunksize=SAMPLING_CHUNK_SIZE):
    """Build the Day 6 class-wise sample by reading the CSV in chunks.

    Random-priority sampling: every record gets an independent random number
    (its "priority") from a seeded generator. For a down-sampled class with
    target k, the k records with the smallest priorities in the whole file are
    kept, so each record has the same chance k / N of being selected,
    regardless of its position in the file. All records of other classes are
    kept. (Identical logic to notebook cell 121.)

    Returns
    -------
    sample : DataFrame with the original CSV columns
    source_rows : ndarray of 0-based CSV row positions, aligned with `sample`
    available : dict with the number of records per class found in the file
    """
    rng = np.random.default_rng(seed)
    kept = {label: [] for label in sample_targets}
    available = {label: 0 for label in sample_targets}
    row_offset = 0

    for chunk in pd.read_csv(path, chunksize=chunksize):
        # Global row number in the file, kept in the index
        chunk.index = pd.RangeIndex(row_offset, row_offset + len(chunk))
        row_offset += len(chunk)

        chunk[LABEL_COLUMN] = chunk[LABEL_COLUMN].replace(label_mapping)

        unknown = set(chunk[LABEL_COLUMN].unique()) - set(sample_targets)
        if unknown:
            raise ValueError(f"Unexpected labels found (would be dropped): {unknown}")

        # One priority per record, for every record in the chunk
        priorities = rng.random(len(chunk))

        for label in sample_targets:
            mask = (chunk[LABEL_COLUMN] == label).to_numpy()
            n_rows = int(mask.sum())
            if n_rows == 0:
                continue
            available[label] += n_rows

            candidates = chunk.loc[mask].assign(_priority=priorities[mask])

            if label in downsampled_classes:
                target = sample_targets[label]
                combined = pd.concat(kept[label] + [candidates])
                # Keep only the `target` smallest priorities seen so far
                if len(combined) > target:
                    combined = combined.nsmallest(target, "_priority")
                kept[label] = [combined]
            else:
                kept[label].append(candidates)

    parts = [pd.concat(kept[label]) for label in sample_targets if kept[label]]
    sample = pd.concat(parts).drop(columns="_priority")

    # Shuffle with a fixed seed so classes are mixed, keeping source rows aligned
    order = np.random.default_rng(seed).permutation(len(sample))
    sample = sample.iloc[order]
    source_rows = sample.index.to_numpy()
    sample = sample.reset_index(drop=True)

    return sample, source_rows, available


def prepare_features(sample):
    """Turn the raw sample into model inputs (identical to notebook cell 122).

    * drop the duplicate column and the label
    * convert every feature to a number (unparseable text -> NaN)
    * store as float32
    * replace +inf / -inf with NaN, so the pipeline's imputer handles them

    Returns (X, y): a float32 feature DataFrame and the label Series.
    """
    sample = sample.drop(columns=DUPLICATE_COLUMNS, errors="ignore")
    X = sample.drop(columns=[LABEL_COLUMN])
    y = sample[LABEL_COLUMN].copy()

    X = X.apply(pd.to_numeric, errors="coerce").astype("float32")
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y


def fingerprint_groups(X):
    """One fingerprint (hash of all feature values) per record (Day 6 6.1)."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def day6_holdout_split(X, y, groups):
    """Grouped + stratified 80/20 holdout split (Day 6 section 6.3).

    StratifiedGroupKFold with 5 folds, shuffle=True, random_state=42; the
    first fold is the validation partition. Returns (train_idx, val_idx).
    """
    splitter = StratifiedGroupKFold(
        n_splits=SPLIT_N_FOLDS, shuffle=True, random_state=SPLIT_RANDOM_STATE
    )
    train_idx, val_idx = next(splitter.split(X, y, groups=groups))
    return train_idx, val_idx
