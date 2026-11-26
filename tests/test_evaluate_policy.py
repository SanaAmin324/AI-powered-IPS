"""Tests for src/security/evaluate_policy.py and the saved Day 8 report.

These tests are fast: they never run the full 3-minute regeneration. They use
the Day 7 fixture as small stand-in data. A full reproduction can be checked
manually with:  python -m src.security.evaluate_policy --check
"""

import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.ml.prediction_engine import PredictionEngine
from src.security import evaluate_policy as ep
from src.security.threat_assessment import PolicyConfig

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "day8_policy_evaluation.csv"
FIXTURE = Path(__file__).parent / "fixtures" / "sample_flows.csv"
COLUMNS = ["section", "true_label", "action", "review_priority", "records",
           "percent_of_true_label", "section_note"]


class TestSavedReport(unittest.TestCase):
    """The committed report keeps its structure, totals and disclaimers."""

    @classmethod
    def setUpClass(cls):
        cls.report = pd.read_csv(REPORT, keep_default_na=False)

    def test_structure(self):
        self.assertEqual(list(self.report.columns), COLUMNS)
        self.assertEqual(len(self.report), 56)
        self.assertEqual(set(self.report["section"]), {ep.HOLDOUT_SECTION, ep.FRIDAY_SECTION})

    def test_totals(self):
        labels = self.report[~self.report["true_label"].str.startswith("ALL ")]
        totals = labels.groupby("section")["records"].sum()
        self.assertEqual(totals[ep.HOLDOUT_SECTION], 57_531)
        self.assertEqual(totals[ep.FRIDAY_SECTION], 70_324)

    def test_percentages_recompute(self):
        totals = self.report.groupby(["section", "true_label"])["records"].transform("sum")
        recomputed = (100 * self.report["records"] / totals).round(2)
        self.assertTrue(np.allclose(recomputed, self.report["percent_of_true_label"], atol=0))

    def test_disclaimers(self):
        notes = self.report.groupby("section")["section_note"].unique()
        holdout, friday = notes[ep.HOLDOUT_SECTION], notes[ep.FRIDAY_SECTION]
        self.assertEqual((len(holdout), len(friday)), (1, 1))
        self.assertTrue(holdout[0].startswith("INTERNAL - NOT INDEPENDENT."))
        self.assertIn("already used for the Day 6 evaluation", holdout[0])
        self.assertTrue(friday[0].startswith(
            "UNSEEN-ATTACK LIMITATION DEMONSTRATION - NOT A DETECTION RESULT."))
        self.assertIn("ALLOW for these rows means the model failed to recognise an attack", friday[0])
        for note in (holdout[0], friday[0]):
            self.assertTrue(note.endswith("Scores are uncalibrated."))

    def test_notes_match_the_generator(self):
        holdout, friday = ep.section_notes(PolicyConfig())
        notes = self.report.groupby("section")["section_note"].first()
        self.assertEqual(notes[ep.HOLDOUT_SECTION], holdout)
        self.assertEqual(notes[ep.FRIDAY_SECTION], friday)


class TestOverwriteProtection(unittest.TestCase):

    def test_write_report_refuses_existing_file_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            path.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ep.write_report(pd.DataFrame({"a": [1]}), path)
            self.assertEqual(path.read_text(encoding="utf-8"), "existing")
            ep.write_report(pd.DataFrame({"a": [1]}), path, overwrite=True)
            self.assertEqual(path.read_text(encoding="utf-8"), "a\n1\n")

    def test_main_refuses_before_loading_any_data(self):
        refuse = mock.Mock(side_effect=AssertionError("must not load data"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.csv"
            path.write_text("existing", encoding="utf-8")
            with mock.patch.object(ep, "check_inputs", refuse), \
                 mock.patch.object(ep, "load_holdout", refuse), \
                 mock.patch.object(ep, "load_friday_sample", refuse), \
                 mock.patch.object(ep, "PredictionEngine", refuse), \
                 mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    ep.main(["--output", str(path)])
            refuse.assert_not_called()
            self.assertEqual(path.read_text(encoding="utf-8"), "existing")

    def test_check_requires_an_existing_report(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                ep.main(["--check", "--output", str(Path(tmp) / "missing.csv")])

    def test_overwrite_and_check_cannot_be_combined(self):
        with mock.patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                ep.main(["--overwrite", "--check"])


class TestInputsAndPaths(unittest.TestCase):

    def test_missing_inputs_are_listed(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = [Path(tmp) / "training_cleaned.csv", Path(tmp) / "Friday.csv"]
            with self.assertRaisesRegex(FileNotFoundError, "training_cleaned.csv"):
                ep.check_inputs(missing)

    def test_required_inputs_are_documented_and_project_relative(self):
        doc = ep.__doc__
        for path in ep.required_inputs():
            relative = path.relative_to(ROOT).as_posix()   # raises if outside the project
            self.assertIn(relative, doc)
        self.assertIn("python -m src.security.evaluate_policy", doc)
        self.assertIn("--overwrite", doc)

    def test_no_personal_absolute_paths_in_day8_sources(self):
        # A drive letter not preceded by another word character (so "found:\n"
        # is not mistaken for "d:\"), or a user home directory.
        pattern = re.compile(r"(?<!\w)[A-Za-z]:[\\/]\w|\\Users\\|/Users/|/home/")
        for name in ("evaluate_policy.py", "threat_assessment.py"):
            source = (ROOT / "src" / "security" / name).read_text(encoding="utf-8")
            self.assertIsNone(pattern.search(source), name)


class TestReportBuildingWithoutTraining(unittest.TestCase):
    """build_report() on small stand-in data, with all fitting forbidden."""

    def test_build_report_never_fits_and_labels_sections(self):
        frame = pd.read_csv(FIXTURE)
        labels = frame["_true_label"].to_numpy()
        features = frame.drop(columns=[c for c in frame.columns if c.startswith("_")])
        engine = PredictionEngine()
        refuse = mock.Mock(side_effect=AssertionError("fit() must not be called"))
        with mock.patch.object(Pipeline, "fit", refuse), \
             mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse):
            report = ep.build_report(engine, PolicyConfig(), (features, labels), (features, labels))
        refuse.assert_not_called()
        self.assertEqual(list(report.columns), COLUMNS)
        for section in (ep.HOLDOUT_SECTION, ep.FRIDAY_SECTION):
            part = report[report["section"] == section]
            per_label = part[~part["true_label"].str.startswith("ALL ")]
            self.assertEqual(per_label["records"].sum(), len(features))
        self.assertTrue(set(report["action"]) <= {"ALLOW", "BLOCK", "REVIEW"})


if __name__ == "__main__":
    unittest.main()
