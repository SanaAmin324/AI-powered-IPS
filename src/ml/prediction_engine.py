"""Reusable prediction engine for the AI-IPS multiclass model (Day 7).

What it does
------------
1. Loads the saved scikit-learn Pipeline (median imputer + Random Forest) and
   its metadata JSON, and verifies the file's SHA-256 checksum before use.
2. Accepts one network-flow record or a batch of records.
3. Validates the input schema strictly (feature names, count, numeric values).
4. Applies the same preprocessing as training:
      text -> number, float32, +/-inf -> NaN, then the pipeline's fitted
      median imputer fills NaN values.
5. Returns, for every record:
      * the predicted attack class (multiclass)
      * a binary label derived from that class (BENIGN / MALICIOUS)
      * model scores, including malicious_probability = 1 - P(BENIGN)

The engine only ever calls predict_proba(); it never fits or modifies the model.

Important notes
---------------
* All "probabilities" are UNCALIBRATED model scores (the fraction of trees
  voting for each class, weighted). They are useful for ranking and
  thresholds, but they are NOT guaranteed real-world probabilities.
* The binary label comes from the predicted class, NOT from a 0.5 threshold on
  malicious_probability. These can disagree: e.g. scores BENIGN 0.40,
  DoS Hulk 0.35, DoS GoldenEye 0.25 give predicted class BENIGN (binary label
  BENIGN) but malicious_probability 0.60.
* The model only knows the 12 classes it was trained on. Traffic from an
  unseen attack type is still forced into one of these 12 classes.
* joblib files are Python pickles: only load model files from a trusted
  source. The checksum check guards against accidental corruption or
  replacement, not against a malicious metadata file.
"""

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "multiclass_rf_pipeline_v1.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata_v1.json"

BENIGN_LABEL = "BENIGN"
MALICIOUS_LABEL = "MALICIOUS"

# Raw CIC-IDS2017 flows contain this exact copy of "Fwd Header Length".
# It was removed before training; we accept it only if it is identical.
DUPLICATE_FEATURE = "Fwd Header Length.1"
DUPLICATE_OF = "Fwd Header Length"


class SchemaError(ValueError):
    """Input records do not match the schema the model was trained on.

    positions : the 0-based positions of the offending records, when the
                check is per record (otherwise None). The message is unchanged.
    """

    def __init__(self, message, positions=None):
        super().__init__(message)
        self.positions = None if positions is None else tuple(int(p) for p in positions)


class ModelIntegrityError(RuntimeError):
    """The model file or its metadata failed an integrity check."""


def numeric_values(values):
    """The engine's rule for the VALUES of one feature column, without raising.

    Returns (converted, invalid):
      converted : the values as numbers (NaN where missing or invalid)
      invalid   : True where a value was given but is not numeric

    Missing: None / NaN, and the text "NaN" (any case). Numeric: numbers and
    numeric text such as "80", " 1.5e3 ", "Infinity", "-inf" (surrounding
    spaces are stripped). Everything else is invalid - including empty text
    "" and markers such as "NA", "null" or "None", which are never guessed to
    mean "missing". Booleans are handled separately by the engine.

    The prediction engine uses this function itself, so callers that need a
    per-value result (e.g. the dashboard's upload screening) apply exactly
    the same rule.
    """
    values = values if isinstance(values, pd.Series) else pd.Series(values, dtype=object)
    if values.dtype == object:
        values = values.map(lambda v: v.strip() if isinstance(v, str) else v)
    converted = pd.to_numeric(values, errors="coerce")
    # A value was "given" if it is not None/NaN. Given values that could not
    # be converted are errors (the text "NaN" is an explicit missing value).
    explicit_nan_text = values.map(lambda v: isinstance(v, str) and v.lower() == "nan")
    invalid = values.notna() & converted.isna() & ~explicit_nan_text
    return converted, invalid


def sha256_of_file(path):
    """Return the SHA-256 hex digest of a file (read in 1 MB blocks)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PredictionEngine:
    """Load the saved pipeline once, then predict on records.

    Example
    -------
    >>> engine = PredictionEngine()
    >>> result = engine.predict_one({"Destination Port": 80, ...})  # all 77 features
    >>> result["predicted_class"], result["binary_label"], result["malicious_probability"]
    """

    def __init__(self, model_path=DEFAULT_MODEL_PATH, metadata_path=DEFAULT_METADATA_PATH):
        import joblib  # imported here so the module can be inspected without it
        import sklearn

        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        with open(self.metadata_path, encoding="utf-8") as handle:
            self.metadata = json.load(handle)

        # 1. Integrity: the file must be exactly the one described by the metadata
        expected_sha = self.metadata["artifact"]["sha256"]
        actual_sha = sha256_of_file(self.model_path)
        if actual_sha != expected_sha:
            raise ModelIntegrityError(
                f"Checksum mismatch for {self.model_path.name}: "
                f"expected {expected_sha}, found {actual_sha}"
            )

        # 2. Library version: a different scikit-learn may load but behave differently
        trained_version = self.metadata["environment"]["scikit-learn"]
        if sklearn.__version__ != trained_version:
            warnings.warn(
                f"Model was saved with scikit-learn {trained_version}, "
                f"but {sklearn.__version__} is installed. Predictions may differ.",
                RuntimeWarning,
            )

        self.pipeline = joblib.load(self.model_path)

        # 3. The loaded object must be the fitted pipeline the metadata describes
        self.feature_columns = list(self.metadata["features"]["columns"])
        self.classes = list(self.metadata["classes"]["labels"])
        self._check_loaded_pipeline()

        # Score with a single CPU thread. With n_jobs > 1 the forest adds the
        # trees' scores in whatever order the threads finish, so identical
        # inputs can give scores that differ in the last bit (~2e-16).
        # n_jobs only controls threading: it does not change the fitted trees,
        # and this in-memory setting is never written back to the model file.
        self.pipeline.named_steps["classifier"].n_jobs = 1

        self._benign_index = self.classes.index(BENIGN_LABEL)

    # ------------------------------------------------------------------
    # Loading checks
    # ------------------------------------------------------------------
    def _check_loaded_pipeline(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.utils.validation import check_is_fitted

        if not isinstance(self.pipeline, Pipeline):
            raise ModelIntegrityError("Model file does not contain a scikit-learn Pipeline")

        steps = dict(self.pipeline.named_steps)
        if not isinstance(steps.get("imputer"), SimpleImputer):
            raise ModelIntegrityError("Pipeline step 'imputer' is missing or not a SimpleImputer")
        if not isinstance(steps.get("classifier"), RandomForestClassifier):
            raise ModelIntegrityError("Pipeline step 'classifier' is missing or not a RandomForest")

        check_is_fitted(steps["imputer"])
        check_is_fitted(steps["classifier"])

        if list(self.pipeline.feature_names_in_) != self.feature_columns:
            raise ModelIntegrityError("Pipeline feature names differ from the metadata")
        if list(steps["classifier"].classes_) != self.classes:
            raise ModelIntegrityError("Pipeline classes differ from the metadata")
        if BENIGN_LABEL not in self.classes:
            raise ModelIntegrityError("Model has no BENIGN class")

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------
    @staticmethod
    def _to_dataframe(records):
        """Accept a dict, a pandas Series, a list of dicts or a DataFrame."""
        if isinstance(records, pd.DataFrame):
            frame = records.copy()
        elif isinstance(records, pd.Series):
            frame = records.to_frame().T
        elif isinstance(records, dict):
            frame = pd.DataFrame([records])
        elif isinstance(records, (list, tuple)) and all(isinstance(r, dict) for r in records):
            frame = pd.DataFrame(list(records))
        else:
            raise TypeError(
                "records must be a dict, a pandas Series, a list of dicts or a DataFrame; "
                f"got {type(records).__name__}"
            )
        if len(frame) == 0:
            raise SchemaError("No records were provided")
        return frame

    @staticmethod
    def _to_numeric_column(name, values):
        """Convert one column to numbers, rejecting anything that is not numeric.

        Accepted: ints, floats, None/NaN (missing), and numeric text such as
        "80", "1.5e3", "Infinity", "-inf", "NaN". Rejected: booleans and any
        other text. Nothing is silently replaced.
        """
        if pd.api.types.is_bool_dtype(values) or any(isinstance(v, (bool, np.bool_)) for v in values):
            raise SchemaError(f"Column '{name}' contains boolean values; numbers are required")

        # Empty strings are rejected rather than guessed to mean "missing".
        converted, invalid = numeric_values(values)
        if invalid.any():
            stripped = values.map(lambda v: v.strip() if isinstance(v, str) else v)
            examples = stripped[invalid].head(3).tolist()
            raise SchemaError(f"Column '{name}' contains non-numeric values, e.g. {examples}")
        return converted

    def _check_record_names(self, records):
        """Validate the feature NAMES of every record in a list/tuple of dicts.

        Each record must, on its own, have exactly the model's features after
        stripping spaces around names (the identical copy "Fwd Header
        Length.1" is optional). Without this check, pandas would build one
        table from the union of all records' names, and a feature missing from
        one record would be filled with NaN and imputed whenever another
        record had it - the record would be accepted instead of rejected.

        Returns the records with stripped names, plus a mask of the records
        that supplied the optional duplicate column. Raises SchemaError naming
        the record position(s); the message prefixes match the single-table
        checks in prepare_features.
        """
        expected = set(self.feature_columns)
        normalized, has_duplicate_copy = [], []
        problems = {"duplicated": {}, "missing": {}, "unexpected": {}}
        for position, record in enumerate(records):
            names = [str(key).strip() for key in record]
            clean = dict(zip(names, record.values()))
            if len(clean) != len(names):              # e.g. " Flow Duration" and "Flow Duration"
                problems["duplicated"][position] = sorted({n for n in names if names.count(n) > 1})
            missing = [c for c in self.feature_columns if c not in clean]
            if missing:
                problems["missing"][position] = missing
            unexpected = [n for n in clean if n not in expected and n != DUPLICATE_FEATURE]
            if unexpected:
                problems["unexpected"][position] = unexpected
            normalized.append(clean)
            has_duplicate_copy.append(DUPLICATE_FEATURE in clean)

        def names_and_positions(found):
            names = list(dict.fromkeys(n for listed in found.values() for n in listed))
            return names, sorted(found)

        if problems["duplicated"]:
            names, positions = names_and_positions(problems["duplicated"])
            raise SchemaError(f"Duplicated column names: {names} (record(s) at position {positions})",
                              positions)
        if problems["missing"]:
            names, positions = names_and_positions(problems["missing"])
            raise SchemaError(f"{len(names)} required feature(s) missing: {names} "
                              f"(record(s) at position {positions})", positions)
        if problems["unexpected"]:
            names, positions = names_and_positions(problems["unexpected"])
            raise SchemaError(f"Unexpected column(s) not used by the model: {names} "
                              f"(record(s) at position {positions})", positions)
        return normalized, np.asarray(has_duplicate_copy, dtype=bool)

    def prepare_features(self, records):
        """Validate records and return model-ready features.

        Steps (the same as training):
        1. strip spaces around column names (raw CIC-IDS2017 headers have them)
        2. check for missing, duplicated or unexpected columns - for a list of
           dicts, every record on its own (a feature missing from one record
           is never taken from another record and imputed)
        3. drop "Fwd Header Length.1" only if it equals "Fwd Header Length"
        4. convert to numbers, then float32, then +/-inf -> NaN
        5. put the columns in the training order

        Missing values are NOT filled here; the pipeline's fitted median
        imputer fills them during prediction, exactly as in training.

        Returns (features, missing_counts): a float32 DataFrame and the number of
        features per record that will be imputed.
        """
        has_duplicate_copy = None              # None: every row has the columns of the table
        if (isinstance(records, (list, tuple)) and records
                and all(isinstance(r, dict) for r in records)):
            # Each record's names are checked on its own BEFORE one table is built
            records, has_duplicate_copy = self._check_record_names(records)
        frame = self._to_dataframe(records)
        frame.columns = [str(column).strip() for column in frame.columns]

        duplicated = frame.columns[frame.columns.duplicated()].tolist()
        if duplicated:
            raise SchemaError(f"Duplicated column names: {duplicated}")

        expected = set(self.feature_columns)
        missing = [c for c in self.feature_columns if c not in frame.columns]
        if missing:
            raise SchemaError(f"{len(missing)} required feature(s) missing: {missing}")

        # Check for unexpected columns BEFORE converting values, so that an
        # extra text column (e.g. "Label" or "Source IP") is reported clearly.
        unexpected = [c for c in frame.columns if c not in expected and c != DUPLICATE_FEATURE]
        if unexpected:
            raise SchemaError(f"Unexpected column(s) not used by the model: {unexpected}")

        numeric = {c: self._to_numeric_column(c, frame[c]) for c in frame.columns}

        if DUPLICATE_FEATURE in frame.columns:
            a, b = numeric[DUPLICATE_FEATURE], numeric[DUPLICATE_OF]
            same = (a == b) | (a.isna() & b.isna())
            if has_duplicate_copy is not None:
                # Records that did not supply the optional copy have nothing to compare
                same = same | ~pd.Series(has_duplicate_copy, index=same.index)
            if not same.all():
                raise SchemaError(
                    f"'{DUPLICATE_FEATURE}' differs from '{DUPLICATE_OF}'; "
                    "the input does not look like CIC-IDS2017 flow features"
                )
            del numeric[DUPLICATE_FEATURE]

        features = pd.DataFrame(
            {c: numeric[c] for c in self.feature_columns}, index=frame.index
        )
        # Same order as training: float32 first, then infinities -> NaN.
        # Values too large for float32 (> ~3.4e38) overflow to inf and so also
        # become NaN, exactly as in training; numpy's overflow warning is muted.
        with np.errstate(over="ignore"):
            features = features.astype("float32")
        features = features.replace([np.inf, -np.inf], np.nan)

        missing_counts = features.isna().sum(axis=1).to_numpy()
        all_missing = np.flatnonzero(missing_counts == len(self.feature_columns))
        if len(all_missing):
            raise SchemaError(
                f"Record(s) at position {all_missing.tolist()} have no usable feature values",
                all_missing.tolist(),
            )
        return features, missing_counts

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    @staticmethod
    def build_results(class_scores, classes, missing_counts, include_class_scores=False):
        """Turn a score matrix into result rows (pure function, easy to test).

        class_scores : array of shape (n_records, n_classes), rows sum to 1
        classes      : class names in the same order as the score columns
        """
        class_scores = np.asarray(class_scores, dtype=float)
        classes = list(classes)
        benign_index = classes.index(BENIGN_LABEL)

        best = class_scores.argmax(axis=1)
        predicted = np.asarray(classes, dtype=object)[best]

        results = pd.DataFrame({
            "predicted_class": predicted,
            # Binary label from the predicted CLASS (not a 0.5 threshold)
            "binary_label": np.where(predicted == BENIGN_LABEL, BENIGN_LABEL, MALICIOUS_LABEL),
            "is_malicious": predicted != BENIGN_LABEL,
            # Uncalibrated score: 1 - P(BENIGN)
            "malicious_probability": 1.0 - class_scores[:, benign_index],
            # Uncalibrated score of the predicted class
            "predicted_class_probability": class_scores[np.arange(len(best)), best],
            "imputed_feature_count": np.asarray(missing_counts, dtype=int),
        })
        if include_class_scores:
            for i, label in enumerate(classes):
                results[f"probability_{label}"] = class_scores[:, i]
        return results

    def predict(self, records, include_class_scores=False):
        """Predict a batch (or a single record). Always returns a DataFrame.

        Columns: predicted_class, binary_label, is_malicious,
        malicious_probability, predicted_class_probability,
        imputed_feature_count (+ probability_<class> columns if requested).
        All probability columns are uncalibrated model scores.
        """
        features, missing_counts = self.prepare_features(records)
        class_scores = self.pipeline.predict_proba(features)  # never fit()
        results = self.build_results(
            class_scores, self.classes, missing_counts, include_class_scores
        )
        results.index = features.index
        return results

    def predict_one(self, record, include_class_scores=False):
        """Predict exactly one record and return a plain dict."""
        frame = self._to_dataframe(record)
        if len(frame) != 1:
            raise SchemaError(f"predict_one expects exactly 1 record, got {len(frame)}")
        row = self.predict(frame, include_class_scores).iloc[0]
        result = row.to_dict()
        result["is_malicious"] = bool(result["is_malicious"])
        result["imputed_feature_count"] = int(result["imputed_feature_count"])
        return result
