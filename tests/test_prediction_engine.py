"""Tests for src/ml/prediction_engine.py (Day 7).

Run from the project root:

    python -m unittest discover -s tests -t . -v

The fixture tests/fixtures/sample_flows.csv holds 50 raw records from the
Day 6 holdout VALIDATION partition (never seen in training) together with the
predictions the saved model gave them when it was built. These tests check
that the software behaves correctly and consistently. They do NOT measure
real-world accuracy or generalization.
"""

import hashlib
import json
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.ml import sampling
from src.ml.prediction_engine import (BENIGN_LABEL, DEFAULT_METADATA_PATH,
                                      DEFAULT_MODEL_PATH, MALICIOUS_LABEL,
                                      ModelIntegrityError, PredictionEngine,
                                      SchemaError, sha256_of_file)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_flows.csv"


def load_fixture():
    """Return (features, expected) from the fixture CSV."""
    frame = pd.read_csv(FIXTURE_PATH)
    expected_cols = [c for c in frame.columns if c.startswith("_")]
    return frame.drop(columns=expected_cols), frame[expected_cols]


class EngineTestCase(unittest.TestCase):
    """Loads the engine once for all tests in a class (loading takes ~1 s)."""

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        cls.features, cls.expected = load_fixture()

    def one_record(self, position=0):
        return self.features.iloc[position].to_dict()


class TestLoadingAndSchema(EngineTestCase):

    def test_model_loads_as_fitted_pipeline(self):
        pipeline = self.engine.pipeline
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIsInstance(pipeline.named_steps["imputer"], SimpleImputer)
        self.assertIsInstance(pipeline.named_steps["classifier"], RandomForestClassifier)
        self.assertEqual(len(pipeline.named_steps["classifier"].estimators_), 100)

    def test_checksum_matches_metadata(self):
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH),
                         self.engine.metadata["artifact"]["sha256"])

    def test_feature_columns_match_training_schema(self):
        self.assertEqual(len(self.engine.feature_columns), 77)
        self.assertEqual(self.engine.feature_columns,
                         list(self.engine.pipeline.feature_names_in_))
        self.assertNotIn("Fwd Header Length.1", self.engine.feature_columns)
        # The fixture (raw CSV columns) has exactly the training features, in order
        self.assertEqual(list(self.features.columns), self.engine.feature_columns)

    def test_classes_match_metadata(self):
        self.assertEqual(len(self.engine.classes), 12)
        self.assertIn(BENIGN_LABEL, self.engine.classes)
        self.assertEqual(sorted(self.engine.classes), sorted(sampling.SAMPLE_TARGETS))

    def test_tampered_checksum_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            metadata = json.loads(Path(DEFAULT_METADATA_PATH).read_text(encoding="utf-8"))
            metadata["artifact"]["sha256"] = "0" * 64
            bad_metadata = Path(tmp) / "metadata.json"
            bad_metadata.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ModelIntegrityError):
                PredictionEngine(DEFAULT_MODEL_PATH, bad_metadata)


class TestPredictions(EngineTestCase):

    def test_batch_prediction_shape_and_columns(self):
        results = self.engine.predict(self.features)
        self.assertEqual(len(results), len(self.features))
        self.assertEqual(list(results.columns), [
            "predicted_class", "binary_label", "is_malicious",
            "malicious_probability", "predicted_class_probability",
            "imputed_feature_count",
        ])

    def test_single_record_prediction(self):
        result = self.engine.predict_one(self.one_record())
        self.assertIsInstance(result, dict)
        self.assertIn(result["predicted_class"], self.engine.classes)
        self.assertIn(result["binary_label"], {BENIGN_LABEL, MALICIOUS_LABEL})
        self.assertIsInstance(result["is_malicious"], bool)
        self.assertIsInstance(result["imputed_feature_count"], int)
        self.assertTrue(0.0 <= result["malicious_probability"] <= 1.0)

    def test_all_input_forms_agree(self):
        """dict, Series, list of dicts and DataFrame give the same answer."""
        row = self.features.iloc[[3]]
        from_frame = self.engine.predict(row).reset_index(drop=True)
        for form in (row.iloc[0].to_dict(), row.iloc[0], [row.iloc[0].to_dict()]):
            assert_frame_equal(self.engine.predict(form).reset_index(drop=True), from_frame)

    def test_matches_predictions_recorded_at_build_time(self):
        results = self.engine.predict(self.features)
        self.assertEqual(results["predicted_class"].tolist(),
                         self.expected["_expected_class"].tolist())
        np.testing.assert_allclose(results["malicious_probability"],
                                   self.expected["_expected_malicious_probability"],
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(results["predicted_class_probability"],
                                   self.expected["_expected_predicted_class_probability"],
                                   rtol=0, atol=1e-12)

    def test_engine_preprocessing_equals_training_preprocessing(self):
        """Engine output == pipeline applied to the TRAINING preparation code."""
        raw = self.features.copy()
        raw["Label"] = BENIGN_LABEL  # placeholder; prepare_features needs a label column
        X_training_style, _ = sampling.prepare_features(raw)
        direct = self.engine.pipeline.predict_proba(X_training_style)
        results = self.engine.predict(self.features, include_class_scores=True)
        engine_scores = results[[f"probability_{c}" for c in self.engine.classes]].to_numpy()
        np.testing.assert_array_equal(engine_scores, direct)
        self.assertEqual(results["predicted_class"].tolist(),
                         self.engine.pipeline.predict(X_training_style).tolist())

    def test_outputs_are_internally_consistent(self):
        results = self.engine.predict(self.features, include_class_scores=True)
        scores = results[[f"probability_{c}" for c in self.engine.classes]]
        np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-9)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all().all())
        np.testing.assert_allclose(results["malicious_probability"],
                                   1.0 - results[f"probability_{BENIGN_LABEL}"], atol=1e-15)
        benign = results["predicted_class"] == BENIGN_LABEL
        self.assertTrue((results.loc[benign, "binary_label"] == BENIGN_LABEL).all())
        self.assertTrue((results.loc[~benign, "binary_label"] == MALICIOUS_LABEL).all())
        self.assertTrue((results["is_malicious"] == ~benign).all())

    def test_fixture_covers_benign_and_malicious(self):
        labels = set(self.engine.predict(self.features)["binary_label"])
        self.assertEqual(labels, {BENIGN_LABEL, MALICIOUS_LABEL})

    def test_repeated_predictions_are_identical(self):
        first = self.engine.predict(self.features, include_class_scores=True)
        for _ in range(3):
            assert_frame_equal(self.engine.predict(self.features, include_class_scores=True),
                               first, check_exact=True)

    def test_batch_equals_one_by_one(self):
        batch = self.engine.predict(self.features.iloc[:10]).reset_index(drop=True)
        single = pd.DataFrame([self.engine.predict_one(self.one_record(i)) for i in range(10)])
        self.assertEqual(batch["predicted_class"].tolist(), single["predicted_class"].tolist())
        np.testing.assert_array_equal(batch["malicious_probability"],
                                      single["malicious_probability"])


class TestBinaryRule(unittest.TestCase):
    """The binary label comes from the predicted class, not a 0.5 threshold."""

    def test_benign_class_with_high_malicious_score_stays_benign(self):
        classes = [BENIGN_LABEL, "DoS Hulk", "DoS GoldenEye"]
        scores = [[0.40, 0.35, 0.25]]  # BENIGN is the single most likely class
        result = PredictionEngine.build_results(scores, classes, [0]).iloc[0]
        self.assertEqual(result["predicted_class"], BENIGN_LABEL)
        self.assertEqual(result["binary_label"], BENIGN_LABEL)
        self.assertAlmostEqual(result["malicious_probability"], 0.60)  # > 0.5, still BENIGN

    def test_attack_class_with_low_malicious_score_is_malicious(self):
        classes = [BENIGN_LABEL, "DoS Hulk"]
        result = PredictionEngine.build_results([[0.45, 0.55]], classes, [0]).iloc[0]
        self.assertEqual(result["predicted_class"], "DoS Hulk")
        self.assertEqual(result["binary_label"], MALICIOUS_LABEL)
        self.assertTrue(result["is_malicious"])
        self.assertAlmostEqual(result["malicious_probability"], 0.55)


class TestPreprocessing(EngineTestCase):

    def setUp(self):
        self.record = self.one_record(0)
        self.feature = "Flow Bytes/s"
        self.median = self.engine.metadata["pipeline"]["imputer_medians"][self.feature]

    def predict_with(self, value):
        record = dict(self.record, **{self.feature: value})
        return self.engine.predict_one(record, include_class_scores=True)

    def test_missing_value_is_imputed_with_training_median(self):
        with_nan = self.predict_with(np.nan)
        with_median = self.predict_with(self.median)
        self.assertEqual(with_nan["imputed_feature_count"],
                         with_median["imputed_feature_count"] + 1)
        for key in with_nan:
            if key.startswith("probability_") or key == "predicted_class":
                self.assertEqual(with_nan[key], with_median[key], key)

    def test_none_is_treated_as_missing(self):
        self.assertEqual(self.predict_with(None), self.predict_with(np.nan))

    def test_infinity_is_handled_like_missing(self):
        reference = self.predict_with(np.nan)
        for value in (np.inf, -np.inf, "Infinity", "inf", "-Infinity"):
            self.assertEqual(self.predict_with(value), reference, repr(value))

    def test_float32_overflow_becomes_missing(self):
        # Training cast to float32, where 1e40 becomes inf, then NaN.
        self.assertEqual(self.predict_with(1e40), self.predict_with(np.nan))

    def test_numeric_text_is_accepted(self):
        port = self.record["Destination Port"]
        as_text = dict(self.record, **{"Destination Port": f" {int(port)} "})
        self.assertEqual(self.engine.predict_one(as_text), self.engine.predict_one(self.record))

    def test_column_order_does_not_matter(self):
        shuffled = self.features[list(reversed(self.features.columns))]
        assert_frame_equal(self.engine.predict(shuffled), self.engine.predict(self.features))

    def test_spaces_around_column_names_are_accepted(self):
        # Raw CIC-IDS2017 CSV headers have leading spaces, e.g. " Flow Duration"
        spaced = self.features.rename(columns=lambda c: f" {c} ")
        assert_frame_equal(self.engine.predict(spaced), self.engine.predict(self.features))

    def test_identical_duplicate_header_column_is_accepted(self):
        with_duplicate = self.features.copy()
        with_duplicate["Fwd Header Length.1"] = with_duplicate["Fwd Header Length"]
        assert_frame_equal(self.engine.predict(with_duplicate), self.engine.predict(self.features))


class TestInvalidInput(EngineTestCase):

    def test_missing_feature_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "missing"):
            self.engine.predict(self.features.drop(columns=["Destination Port"]))

    def test_extra_feature_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "Unexpected"):
            self.engine.predict(self.features.assign(**{"Source IP": 1}))

    def test_label_column_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "Unexpected"):
            self.engine.predict(self.features.assign(Label=BENIGN_LABEL))

    def test_mismatched_duplicate_header_column_is_rejected(self):
        bad = self.features.copy()
        bad["Fwd Header Length.1"] = bad["Fwd Header Length"] + 1
        with self.assertRaisesRegex(SchemaError, "differs"):
            self.engine.predict(bad)

    def test_duplicated_column_names_are_rejected(self):
        bad = self.features.rename(columns={"Flow Duration": "Destination Port "})
        with self.assertRaisesRegex(SchemaError, "Duplicated"):
            self.engine.predict(bad)

    def test_non_numeric_value_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "non-numeric"):
            self.engine.predict_one(dict(self.one_record(), **{"Flow Duration": "fast"}))

    def test_empty_string_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "non-numeric"):
            self.engine.predict_one(dict(self.one_record(), **{"Flow Duration": ""}))

    def test_boolean_value_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "boolean"):
            self.engine.predict_one(dict(self.one_record(), **{"Flow Duration": True}))

    def test_record_without_any_values_is_rejected(self):
        empty_record = {c: np.nan for c in self.engine.feature_columns}
        with self.assertRaisesRegex(SchemaError, "no usable"):
            self.engine.predict_one(empty_record)

    def test_empty_inputs_are_rejected(self):
        with self.assertRaises(SchemaError):
            self.engine.predict(self.features.iloc[0:0])
        with self.assertRaises(SchemaError):
            self.engine.predict([])

    def test_unsupported_input_types_are_rejected(self):
        for bad in (42, "Destination Port=80", np.zeros(77), [1, 2, 3]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                self.engine.predict(bad)

    def test_predict_one_rejects_multiple_records(self):
        with self.assertRaises(SchemaError):
            self.engine.predict_one(self.features.iloc[:2])


class TestNoRetraining(EngineTestCase):

    def test_prediction_never_calls_fit(self):
        refuse = mock.Mock(side_effect=AssertionError("fit() must not be called"))
        with mock.patch.object(Pipeline, "fit", refuse), \
             mock.patch.object(Pipeline, "fit_transform", refuse), \
             mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse), \
             mock.patch.object(DecisionTreeClassifier, "fit", refuse):
            self.engine.predict(self.features)
            self.engine.predict_one(self.one_record())
        refuse.assert_not_called()

    def test_fitted_state_and_model_file_unchanged_by_prediction(self):
        state_before = hashlib.sha256(pickle.dumps(self.engine.pipeline)).hexdigest()
        file_before = sha256_of_file(DEFAULT_MODEL_PATH)
        for _ in range(3):
            self.engine.predict(self.features)
        self.assertEqual(hashlib.sha256(pickle.dumps(self.engine.pipeline)).hexdigest(),
                         state_before)
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), file_before)
        self.assertEqual(file_before, self.engine.metadata["artifact"]["sha256"])


# --------------------------------------------------------------------------
# Stage 13.2 - every record in a list of dicts is checked on its own
# --------------------------------------------------------------------------

class TestPerRecordSchema(EngineTestCase):
    """A feature missing from one record must never be supplied by another record.

    Before Stage 13.2, pandas built one table from the union of all records'
    names, so a record missing a feature was accepted (and could be ALLOWED)
    whenever another record in the batch had that feature.
    """

    def records(self, *positions):
        return [self.one_record(p) for p in positions]

    def without(self, record, name):
        return {k: v for k, v in record.items() if k != name}

    def test_one_and_two_complete_records(self):
        one = self.engine.predict(self.records(0))
        self.assertEqual(len(one), 1)
        two = self.engine.predict(self.records(0, 30))
        self.assertEqual(len(two), 2)
        assert_frame_equal(two.reset_index(drop=True),
                           self.engine.predict(self.features.iloc[[0, 30]]).reset_index(drop=True))

    def test_missing_key_record_alone_is_rejected(self):
        with self.assertRaisesRegex(SchemaError, "required feature.*missing") as caught:
            self.engine.predict([self.without(self.one_record(0), "Flow Duration")])
        self.assertEqual(caught.exception.positions, (0,))

    def test_missing_key_record_mixed_with_a_complete_record_is_rejected(self):
        short = self.without(self.one_record(1), "Flow Duration")
        for batch, position in (([self.one_record(0), short], 1), ([short, self.one_record(0)], 0)):
            with self.subTest(position=position):
                with self.assertRaisesRegex(
                        SchemaError, r"1 required feature\(s\) missing: \['Flow Duration'\] "
                                     rf"\(record\(s\) at position \[{position}\]\)") as caught:
                    self.engine.predict(batch)
                self.assertEqual(caught.exception.positions, (position,))
                with self.assertRaises(SchemaError):
                    self.engine.prepare_features(batch)

    def test_several_records_missing_different_keys_are_all_named(self):
        batch = [self.one_record(0), self.without(self.one_record(1), "Flow Duration"),
                 self.one_record(2), self.without(self.one_record(3), "Idle Min")]
        with self.assertRaisesRegex(SchemaError, r"\['Flow Duration', 'Idle Min'\].*\[1, 3\]") as caught:
            self.engine.predict(batch)
        self.assertEqual(caught.exception.positions, (1, 3))

    def test_extra_key_record_mixed_with_a_complete_record_is_rejected(self):
        for extra in ({"Label": "BENIGN"}, {"Source IP": "192.0.2.1"}, {"Flow Durationn": 1}):
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(SchemaError, r"^Unexpected column\(s\).*position \[1\]"):
                    self.engine.predict([self.one_record(0), {**self.one_record(1), **extra}])

    def test_duplicate_names_after_stripping_are_rejected(self):
        record = {**self.one_record(1), " Flow Duration ": 5}
        with self.assertRaisesRegex(SchemaError, r"^Duplicated column names: \['Flow Duration'\].*\[1\]"):
            self.engine.predict([self.one_record(0), record])

    def test_names_are_normalised_per_record(self):
        """Records spelling names with different spaces are each valid, so the batch is too."""
        spaced = {f"  {k} ": v for k, v in self.one_record(1).items()}
        result = self.engine.predict([self.one_record(0), spaced])
        assert_frame_equal(result.reset_index(drop=True),
                           self.engine.predict(self.features.iloc[[0, 1]]).reset_index(drop=True))

    def test_optional_duplicate_copy_is_checked_per_record(self):
        first = self.one_record(0)
        with_copy = {**self.one_record(1), "Fwd Header Length.1": self.one_record(1)["Fwd Header Length"]}
        result = self.engine.predict([first, with_copy])           # only one record supplies the copy
        assert_frame_equal(result.reset_index(drop=True),
                           self.engine.predict(self.features.iloc[[0, 1]]).reset_index(drop=True))
        wrong = {**with_copy, "Fwd Header Length.1": with_copy["Fwd Header Length"] + 1}
        with self.assertRaisesRegex(SchemaError, "differs"):
            self.engine.predict([first, wrong])

    def test_valid_records_with_supported_missing_values(self):
        records = self.records(0, 1, 2, 3)
        records[0]["Flow Duration"] = None
        records[1]["Flow Duration"] = float("nan")
        records[2]["Flow Duration"] = "NaN"
        records[3]["Flow Bytes/s"] = "Infinity"
        batch = self.engine.predict(records)
        self.assertEqual(batch["imputed_feature_count"].tolist()[:3], [1, 1, 1])
        singles = pd.concat([self.engine.predict([r]) for r in records], ignore_index=True)
        assert_frame_equal(batch.reset_index(drop=True), singles)

    def test_output_order_is_kept(self):
        order = [7, 0, 42, 13, 0]
        result = self.engine.predict(self.records(*order))
        expected = self.expected.iloc[order]["_expected_class"].tolist()
        self.assertEqual(result["predicted_class"].tolist(), expected)

    def test_other_input_forms_are_unchanged(self):
        record = self.one_record(5)
        reference = self.engine.predict(self.features.iloc[[5]]).reset_index(drop=True)
        for form in (record, pd.Series(record), (record,), [record], self.features.iloc[[5]]):
            with self.subTest(form=type(form).__name__):
                assert_frame_equal(self.engine.predict(form).reset_index(drop=True), reference)
        with self.assertRaises(SchemaError):
            self.engine.predict([])
        with self.assertRaises(TypeError):
            self.engine.predict([record, "not a dict"])

    def test_masked_record_can_no_longer_be_allowed(self):
        """The audit's confirmed case, through the (unchanged) Day 8 and Day 9 code."""
        from src.security.ips_simulator import Enforcement, SimulatedIPS
        from src.security.threat_assessment import Action, assess_records
        benign = next(self.one_record(i) for i, c in enumerate(self.expected["_expected_class"])
                      if c == BENIGN_LABEL)
        short = self.without(benign, "Flow Duration")
        decisions = assess_records(self.engine, [benign, short])
        self.assertEqual(decisions[0].action, Action.ALLOW)
        self.assertEqual(decisions[1].primary_reason, "INVALID_INPUT")
        self.assertNotEqual(decisions[1].action, Action.ALLOW)
        outcomes = SimulatedIPS(self.engine).process([benign, short], ["192.0.2.1", "192.0.2.2"])
        self.assertEqual(outcomes[1].final_action, Action.REVIEW)
        self.assertEqual(outcomes[1].enforcement, Enforcement.POLICY_REVIEW)


class TestNumericValueRule(unittest.TestCase):
    """numeric_values() is the single value rule shared by the engine and the dashboard."""

    def test_rule(self):
        from src.ml.prediction_engine import numeric_values
        values = [80, 1.5, None, float("nan"), " 80 ", "1e3", "NaN", "nan", "Infinity", "-inf",
                  "", "  ", "NA", "null", "None", "abc"]
        converted, invalid = numeric_values(values)
        self.assertEqual(invalid.tolist(), [False] * 10 + [True] * 6)
        self.assertEqual(converted.iloc[4], 80)
        self.assertEqual(converted.iloc[8], float("inf"))

    def test_engine_messages_are_unchanged(self):
        engine = PredictionEngine.__new__(PredictionEngine)        # the column check needs no model
        with self.assertRaisesRegex(SchemaError, r"^Column 'x' contains non-numeric values, e.g. \['NA', 'y'\]$"):
            engine._to_numeric_column("x", pd.Series([1, " NA ", "y"], dtype=object))
        with self.assertRaisesRegex(SchemaError, "boolean"):
            engine._to_numeric_column("x", pd.Series([1, True], dtype=object))


if __name__ == "__main__":
    unittest.main()
