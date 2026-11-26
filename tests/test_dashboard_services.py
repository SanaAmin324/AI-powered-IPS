"""Tests for dashboard/services.py (Day 11). No Streamlit is needed.

CSV uploads are built in memory from the Day 7 fixture; every database test
uses a temporary folder, so nothing is written to logs/.
"""

import ast
import hashlib
import io
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from dashboard import services as sv
from dashboard.services import CSVValidationError
from src.ml.prediction_engine import DEFAULT_MODEL_PATH, PredictionEngine, sha256_of_file
from src.security.ips_simulator import Enforcement
from tests.test_ip_blocklist import START, FakeClock

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "sample_flows.csv"


def fixture_frames():
    frame = pd.read_csv(FIXTURE)
    expected = [c for c in frame.columns if c.startswith("_")]
    return frame.drop(columns=expected), frame


def to_csv_bytes(frame, line_end="\n"):
    return frame.to_csv(index=False, lineterminator=line_end).encode("utf-8")


class ServicesTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        cls.features, cls.full = fixture_frames()
        cls.columns = cls.engine.feature_columns

    def validate(self, frame_or_bytes, **kwargs):
        data = frame_or_bytes if isinstance(frame_or_bytes, bytes) else to_csv_bytes(frame_or_bytes)
        return sv.validate_csv(data, self.columns, **kwargs)


class TestMetadata(unittest.TestCase):

    def test_metadata_summary_and_feature_list(self):
        summary = sv.metadata_summary()
        self.assertEqual(summary["version"], "v1")
        self.assertEqual(summary["feature_count"], 77)
        self.assertEqual(len(summary["classes"]), 12)
        self.assertEqual(summary["sha256"], sha256_of_file(DEFAULT_MODEL_PATH))
        self.assertTrue(summary["limitations"])
        self.assertIn("Internal validation", summary["validation_warning"])
        self.assertEqual(sv.feature_columns_from_metadata(), PredictionEngine().feature_columns)


class TestCsvValidation(ServicesTestCase):

    def test_valid_fixture(self):
        batch = self.validate(self.features)
        self.assertEqual(batch.features.shape, (50, 77))
        self.assertEqual(list(batch.features.columns), list(self.features.columns))  # order kept
        self.assertEqual(batch.source_ips, (None,) * 50)
        self.assertIsNone(batch.record_ids)
        self.assertIsNone(batch.labels)
        self.assertEqual(batch.ip_mode, sv.IP_MODE_MISSING)
        self.assertEqual(batch.removed_columns, ())

    def test_file_like_inputs(self):
        data = to_csv_bytes(self.features)
        for source in (io.BytesIO(data), bytearray(data)):
            self.assertEqual(sv.validate_csv(source, self.columns).record_count, 50)

        class Uploaded:              # behaves like Streamlit's UploadedFile
            def getvalue(self):
                return data
        self.assertEqual(sv.validate_csv(Uploaded(), self.columns).record_count, 50)
        with self.assertRaises(TypeError):
            sv.validate_csv("not bytes", self.columns)

    def test_missing_feature(self):
        with self.assertRaisesRegex(CSVValidationError, "missing model feature.*Destination Port"):
            self.validate(self.features.drop(columns=["Destination Port"]))

    def test_unexpected_feature(self):
        with self.assertRaisesRegex(CSVValidationError, "unexpected column.*Protocol"):
            self.validate(self.features.assign(Protocol=6))
        with self.assertRaisesRegex(CSVValidationError, "Fwd Header Length.1"):
            self.validate(self.features.assign(**{"Fwd Header Length.1": self.features["Fwd Header Length"]}))

    def test_duplicate_column_names(self):
        text = to_csv_bytes(self.features).decode()
        header, rest = text.split("\n", 1)
        duplicated = header + ",Flow Duration\n" + "\n".join(line + ",1" for line in rest.splitlines())
        with self.assertRaisesRegex(CSVValidationError, "Duplicate column names.*Flow Duration"):
            self.validate(duplicated.encode())
        spaced = header + ", Flow Duration \n" + "\n".join(line + ",1" for line in rest.splitlines())
        with self.assertRaisesRegex(CSVValidationError, "Duplicate"):
            self.validate(spaced.encode())

    def test_windows_line_endings_and_bom(self):
        crlf = to_csv_bytes(self.features, line_end="\r\n")
        self.assertEqual(sv.validate_csv(crlf, self.columns).record_count, 50)
        bom = b"\xef\xbb\xbf" + to_csv_bytes(self.features)
        self.assertEqual(list(sv.validate_csv(bom, self.columns).features.columns),
                         list(self.features.columns))

    def test_whitespace_in_column_names(self):
        spaced = self.features.rename(columns=lambda c: f"  {c} ")
        batch = self.validate(spaced)
        self.assertEqual(list(batch.features.columns), list(self.features.columns))

    def test_label_is_removed_and_kept_for_display(self):
        frame = self.features.assign(**{" Label": self.full["_true_label"]})
        batch = self.validate(frame)
        self.assertNotIn("Label", batch.features.columns)
        self.assertEqual(batch.labels, tuple(self.full["_true_label"]))
        self.assertIn("Label", batch.removed_columns)

    def test_source_ip_and_record_id_extraction(self):
        ips = ["203.0.113.7", "", "not-an-ip", " 2001:DB8::5 "] + ["198.51.100.1"] * 46
        ids = ["5", "flow-2", "", "007"] + [f"r{i}" for i in range(46)]
        frame = self.features.assign(source_ip=ips, record_id=ids)
        batch = self.validate(frame)
        self.assertEqual(batch.features.shape, (50, 77))
        self.assertEqual(batch.source_ips[:4], ("203.0.113.7", None, "not-an-ip", "2001:DB8::5"))
        self.assertEqual(batch.record_ids[:4], ("5", "flow-2", None, "007"))   # text, no number guessing
        self.assertEqual((batch.missing_source_ip_count, batch.invalid_source_ip_count), (1, 1))
        self.assertEqual(batch.ip_mode, sv.IP_MODE_CSV)
        self.assertEqual(set(batch.removed_columns), {"source_ip", "record_id"})

    def test_documentation_ip_simulation(self):
        batch = self.validate(self.features, simulate_documentation_ips=True)
        self.assertEqual(batch.source_ips, (sv.DOCUMENTATION_IP,) * 50)
        self.assertEqual(sv.DOCUMENTATION_IP, "192.0.2.10")
        self.assertEqual(batch.ip_mode, sv.IP_MODE_SIMULATED)
        self.assertTrue(any("SYNTHETIC" in note for note in batch.notes))

    def test_csv_ips_win_over_simulation(self):
        frame = self.features.assign(source_ip=["203.0.113.9"] * 50)
        batch = self.validate(frame, simulate_documentation_ips=True)
        self.assertEqual(batch.ip_mode, sv.IP_MODE_CSV)
        self.assertEqual(batch.source_ips, ("203.0.113.9",) * 50)

    def test_empty_inputs(self):
        for data in (b"", b"\n", ",".join(self.columns).encode() + b"\n"):
            with self.assertRaises(CSVValidationError, msg=repr(data[:20])):
                self.validate(data)

    def test_size_and_record_limits(self):
        with self.assertRaisesRegex(CSVValidationError, "limit is 5,242,880 bytes"):
            self.validate(b"x" * (sv.MAX_UPLOAD_BYTES + 1))
        many = pd.concat([self.features] * 101, ignore_index=True).iloc[:5001]
        with self.assertRaisesRegex(CSVValidationError, "5,001 records; the limit is 5,000"):
            self.validate(many)
        exactly = pd.concat([self.features] * 100, ignore_index=True)          # 5,000 rows
        self.assertEqual(self.validate(exactly).record_count, 5000)

    def test_unreadable_files(self):
        with self.assertRaisesRegex(CSVValidationError, "UTF-8"):
            self.validate(b"\xff\xfe\x00bad")
        with self.assertRaisesRegex(CSVValidationError, "empty column name"):
            self.validate(b"a,,b\n1,2,3\n")


def with_raw_duplicate(features, copy_values=None, spaced=False):
    """CSV bytes with 'Fwd Header Length' appearing twice, as in raw CIC-IDS2017 files."""
    frame = features.copy()
    values = frame["Fwd Header Length"] if copy_values is None else copy_values
    frame.insert(len(frame.columns), "Fwd Header Length", values, allow_duplicates=True)
    if spaced:
        frame.columns = [f" {c}" for c in frame.columns]
    return to_csv_bytes(frame)


class TestKnownDuplicateColumn(ServicesTestCase):

    def test_identical_copies_are_reduced_to_one(self):
        for spaced in (False, True):
            batch = self.validate(with_raw_duplicate(self.features, spaced=spaced))
            self.assertEqual(batch.features.shape, (50, 77))
            self.assertEqual(list(batch.features.columns).count("Fwd Header Length"), 1)
            self.assertTrue(any("reduced to one copy" in note for note in batch.notes))
            pd.testing.assert_series_equal(batch.features["Fwd Header Length"],
                                           self.features["Fwd Header Length"], check_names=False)

    def test_differing_copies_are_rejected(self):
        different = self.features["Fwd Header Length"].copy()
        different.iloc[7] += 1
        with self.assertRaisesRegex(CSVValidationError, "differ.*data row 8"):
            self.validate(with_raw_duplicate(self.features, copy_values=different))

    def test_matching_missing_values_are_accepted(self):
        features = self.features.copy()
        features["Fwd Header Length"] = features["Fwd Header Length"].astype(float)
        features.loc[[2, 5], "Fwd Header Length"] = float("nan")
        batch = self.validate(with_raw_duplicate(features))
        self.assertEqual(int(batch.features["Fwd Header Length"].isna().sum()), 2)

    def test_missing_value_against_a_number_is_rejected(self):
        features = self.features.copy().astype({"Fwd Header Length": float})
        copy = features["Fwd Header Length"].copy()
        copy.iloc[4] = float("nan")
        with self.assertRaisesRegex(CSVValidationError, "differ"):
            self.validate(with_raw_duplicate(features, copy_values=copy))

    def test_three_copies_and_other_duplicates_are_rejected(self):
        frame = self.features.copy()
        original = self.features["Fwd Header Length"]
        for _ in range(2):                                  # three identical copies in total
            frame.insert(len(frame.columns), "Fwd Header Length", original, allow_duplicates=True)
        with self.assertRaisesRegex(CSVValidationError, "Duplicate column names.*Fwd Header Length"):
            self.validate(to_csv_bytes(frame))
        other = self.features.copy()
        other.insert(len(other.columns), "Flow Duration", other["Flow Duration"], allow_duplicates=True)
        with self.assertRaisesRegex(CSVValidationError, "Duplicate column names.*Flow Duration"):
            self.validate(to_csv_bytes(other))

    def test_raw_duplicate_works_end_to_end(self):
        ips = sv.create_session_ips(self.engine, clock=FakeClock())
        processed = sv.process_batch(ips, self.validate(with_raw_duplicate(self.features),
                                                        synthetic_ip_mode="unique"))
        reference = sv.process_batch(sv.create_session_ips(self.engine, clock=FakeClock()),
                                     self.validate(self.features, synthetic_ip_mode="unique"))
        self.assertEqual([o.to_dict() for o in processed.outcomes],
                         [o.to_dict() for o in reference.outcomes])


class TestSyntheticIps(ServicesTestCase):

    def test_single_host_mode(self):
        batch = self.validate(self.features, synthetic_ip_mode="single")
        self.assertEqual(batch.source_ips, ("192.0.2.10",) * 50)
        self.assertEqual(batch.ip_mode, sv.IP_MODE_SINGLE)
        self.assertTrue(batch.synthetic_ips)
        self.assertTrue(any("ONE host" in note for note in batch.notes))

    def test_single_host_shows_repeat_offender_blocking(self):
        ips = sv.create_session_ips(self.engine, clock=FakeClock())
        processed = sv.process_batch(ips, self.validate(self.features, synthetic_ip_mode="single"))
        codes = [o.enforcement for o in processed.outcomes]
        self.assertEqual(codes.count(Enforcement.NEW_BLOCK), 1)
        first_block = codes.index(Enforcement.NEW_BLOCK)
        self.assertTrue(all(c == Enforcement.BLOCKED_BY_EXISTING_RULE for c in codes[first_block + 1:]))
        self.assertEqual(len(ips.blocklist), 1)

    def test_unique_mode_is_unique_deterministic_and_documentation_only(self):
        first = self.validate(self.features, synthetic_ip_mode="unique")
        again = self.validate(self.features, synthetic_ip_mode="unique")
        self.assertEqual(first.source_ips, again.source_ips)
        self.assertEqual(len(set(first.source_ips)), 50)
        self.assertEqual(first.source_ips[:3], ("192.0.2.1", "192.0.2.2", "192.0.2.3"))
        self.assertEqual(first.ip_mode, sv.IP_MODE_UNIQUE)
        self.assertTrue(all(sv.is_documentation_ip(ip) for ip in first.source_ips))

    def test_unique_generator_spills_into_ipv6_documentation_range(self):
        addresses = sv.unique_documentation_ips(sv.MAX_RECORDS)
        self.assertEqual(len(set(addresses)), sv.MAX_RECORDS)
        self.assertEqual(addresses[253:256], ("192.0.2.254", "198.51.100.1", "198.51.100.2"))
        self.assertEqual(addresses[761:763], ("203.0.113.254", "2001:db8::1"))
        self.assertTrue(all(sv.is_documentation_ip(ip) for ip in addresses))
        self.assertFalse(any(ip.endswith((".0", ".255")) for ip in addresses[:762]))
        self.assertEqual(sv.unique_documentation_ips(0), ())
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                sv.unique_documentation_ips(bad)

    def test_every_unique_address_is_accepted_by_the_day9_validator(self):
        from src.security.ip_blocklist import canonical_ip
        for ip in sv.unique_documentation_ips(800):
            self.assertEqual(canonical_ip(ip), ip)

    def test_unique_mode_avoids_repeat_offender_effects(self):
        ips = sv.create_session_ips(self.engine, clock=FakeClock())
        processed = sv.process_batch(ips, self.validate(self.features, synthetic_ip_mode="unique"))
        codes = [o.enforcement for o in processed.outcomes]
        self.assertNotIn(Enforcement.BLOCKED_BY_EXISTING_RULE, codes)
        self.assertEqual(len(ips.blocklist), codes.count(Enforcement.NEW_BLOCK))

    def test_csv_ips_take_priority_over_both_modes(self):
        frame = self.features.assign(source_ip=["203.0.113.9"] * 50)
        for mode in ("single", "unique"):
            batch = self.validate(frame, synthetic_ip_mode=mode)
            self.assertEqual(batch.ip_mode, sv.IP_MODE_CSV)
            self.assertEqual(batch.source_ips, ("203.0.113.9",) * 50)
            self.assertFalse(batch.synthetic_ips)

    def test_missing_ips_without_synthetic_mode(self):
        batch = self.validate(self.features, synthetic_ip_mode=None)
        self.assertEqual(batch.source_ips, (None,) * 50)
        self.assertEqual(batch.ip_mode, sv.IP_MODE_MISSING)

    def test_mode_arguments_are_validated(self):
        with self.assertRaises(ValueError):
            self.validate(self.features, synthetic_ip_mode="random")
        with self.assertRaises(ValueError):
            self.validate(self.features, simulate_documentation_ips=True, synthetic_ip_mode="unique")
        legacy = self.validate(self.features, simulate_documentation_ips=True)
        self.assertEqual(legacy.ip_mode, sv.IP_MODE_SINGLE)

    def test_synthetic_origin_is_labelled_in_results(self):
        ips = sv.create_session_ips(self.engine, clock=FakeClock())
        table = sv.outcomes_table(sv.process_batch(ips, self.validate(self.features, synthetic_ip_mode="unique")))
        self.assertEqual(set(table["source_ip_origin"]), {"SYNTHETIC - unique documentation address"})
        csv_table = sv.outcomes_table(sv.process_batch(
            ips, self.validate(self.features.assign(source_ip=[None] + ["203.0.113.5"] * 49))))
        self.assertEqual(csv_table["source_ip_origin"].tolist()[:2], ["missing", "from CSV"])

    def test_ip_labels(self):
        self.assertTrue(sv.is_documentation_ip("2001:db8::5"))
        self.assertTrue(sv.is_documentation_ip("198.51.100.7"))
        self.assertFalse(sv.is_documentation_ip("10.0.0.1"))
        self.assertFalse(sv.is_documentation_ip("not-an-ip"))
        self.assertEqual(sv.label_ip("192.0.2.10"), "192.0.2.10 (documentation / synthetic)")
        self.assertEqual(sv.label_ip("10.0.0.1"), "10.0.0.1")
        self.assertEqual(sv.label_ip(None), "missing")


class TestOverviewHelpers(ServicesTestCase):

    def test_session_summary_empty_and_populated(self):
        empty = sv.session_summary([], None, None)
        self.assertFalse(empty["has_data"])
        self.assertEqual((empty["records_processed"], empty["blocked_ips"], empty["events_logged"]), (0, 0, 0))
        ips = sv.create_session_ips(self.engine, clock=FakeClock())
        tracker = sv.LoggingTracker()
        logged = sv.process_batch(ips, self.validate(self.features, synthetic_ip_mode="single"))
        unlogged = sv.process_batch(ips, self.validate(self.features))
        tracker.logged[logged.run_id] = "batch-1"
        summary = sv.session_summary([logged, unlogged], ips.blocklist, tracker)
        self.assertTrue(summary["has_data"])
        self.assertEqual(summary["records_processed"], 100)
        self.assertEqual(sum(summary["final_actions"].values()), 100)
        expected_final = {a: sum(o.final_action.value == a for o in logged.outcomes + unlogged.outcomes)
                          for a in ("ALLOW", "BLOCK", "REVIEW")}
        self.assertEqual(summary["final_actions"], expected_final)
        self.assertGreaterEqual(summary["final_actions"]["REVIEW"], 50)    # the IP-less batch
        self.assertEqual((summary["batches_logged"], summary["events_logged"]), (1, 50))
        self.assertEqual(summary["blocked_ips"], 1)
        self.assertEqual(summary["synthetic_ip_batches"], 1)

    def test_database_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "e.db"
            self.assertFalse(sv.database_exists(db))
            ips = sv.create_session_ips(self.engine, clock=FakeClock())
            processed = sv.process_batch(ips, self.validate(self.features, synthetic_ip_mode="unique"))
            sv.log_processed_batch(processed, sv.LoggingTracker(), db)
            self.assertTrue(sv.database_exists(db))
            recent = sv.recent_events(db, limit=5)
            self.assertEqual([r["position"] for r in recent], [49, 48, 47, 46, 45])
            activity = sv.activity_over_time(db, buckets=6)
            self.assertEqual(int(activity["total_events"].sum()), 50)
            self.assertEqual(len(activity), 6)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "empty.db"
            from src.database.event_store import SQLiteEventStore
            SQLiteEventStore(db).close()
            self.assertIsNone(sv.activity_over_time(db))

    def test_parse_logged_at(self):
        self.assertEqual(sv.parse_logged_at("2026-01-01T12:00:00.000000Z"), START)


class TestTrafficHelpers(ServicesTestCase):

    def setUp(self):
        self.ips = sv.create_session_ips(self.engine, clock=FakeClock())

    def processed(self, frame=None, **kwargs):
        return sv.process_batch(self.ips, self.validate(self.features if frame is None else frame, **kwargs))

    def test_csv_header_columns(self):
        self.assertEqual(sv.csv_header_columns(to_csv_bytes(self.features.assign(source_ip="x"))),
                         list(self.features.columns) + ["source_ip"])
        self.assertEqual(sv.csv_header_columns(b" a , b \n1,2\n"), ["a", "b"])
        for bad in (b"", b"\xff\xfe", b"x" * (sv.MAX_UPLOAD_BYTES + 1)):
            with self.assertRaises(CSVValidationError):
                sv.csv_header_columns(bad)

    def test_batch_summary_matches_outcomes(self):
        processed = self.processed(synthetic_ip_mode="single")
        summary = sv.batch_summary(processed)
        outcomes = processed.outcomes
        for action in sv.ACTION_NAMES:
            self.assertEqual(summary["policy_actions"][action],
                             sum(o.policy_decision.action.value == action for o in outcomes))
            self.assertEqual(summary["final_actions"][action], sum(o.final_action.value == action for o in outcomes))
        self.assertEqual(summary["records"], 50)
        self.assertEqual(summary["newly_blocked_ips"], 1)
        self.assertEqual(summary["blocked_by_existing_rule"],
                         sum(o.enforcement == Enforcement.BLOCKED_BY_EXISTING_RULE for o in outcomes))
        self.assertEqual(summary["policy_differs_from_final"],
                         sum(o.policy_decision.action != o.final_action for o in outcomes))
        self.assertGreater(summary["policy_differs_from_final"], 0)     # existing rule overrides ALLOW
        no_ip = sv.batch_summary(self.processed())
        self.assertEqual(no_ip["without_valid_source_ip"], 50)
        self.assertEqual(no_ip["final_actions"]["REVIEW"], 50)
        self.assertEqual(no_ip["block_not_enforced_invalid_ip"], no_ip["policy_actions"]["BLOCK"])

    def test_distributions(self):
        bad = self.features.astype(object)
        bad.loc[0, "Flow Duration"] = "oops"
        processed = self.processed(bad, synthetic_ip_mode="unique")
        counts = sv.predicted_class_counts(processed)
        self.assertEqual(sum(counts.values()), 50)
        self.assertEqual(counts[sv.INVALID_CLASS_LABEL], 1)
        frame = sv.action_comparison_frame(processed)
        self.assertEqual(len(frame), 6)
        self.assertEqual(frame.groupby("stage")["records"].sum().tolist(), [50, 50])

    def test_label_comparison(self):
        self.assertIsNone(sv.label_comparison(self.processed(), self.engine.classes))
        labels = list(self.full["_true_label"])
        labels[0], labels[1] = "Web Attack � Brute Force", "PortScan"
        processed = self.processed(self.features.assign(Label=labels))
        result = sv.label_comparison(processed, self.engine.classes)
        self.assertEqual(result["records"], 50)
        self.assertEqual(result["labels_outside_model_classes"], ["PortScan"])
        self.assertIn("Web Attack - Brute Force", result["crosstab"].index)   # spelling fixed
        self.assertEqual(result["comparable_records"], 49)
        expected = sum(normal == o.policy_decision.predicted_class for normal, o in
                       zip([sv.normalize_label(l) for l in labels], processed.outcomes)
                       if normal in self.engine.classes)
        self.assertEqual(result["matching_records"], expected)
        self.assertEqual(int(result["crosstab"].to_numpy().sum()), 50)

    def test_session_history_table(self):
        self.assertTrue(sv.session_history_table([]).empty)
        first = self.processed(synthetic_ip_mode="single")
        second = self.processed(synthetic_ip_mode="unique")
        table = sv.session_history_table([first, second])
        self.assertEqual(table["run_id"].tolist(), [first.run_id, second.run_id])
        self.assertEqual(table["records"].tolist(), [50, 50])
        self.assertEqual(table["source_ips"].tolist(), ["SYNTHETIC - single documentation host",
                                                        "SYNTHETIC - unique documentation address"])
        for action in sv.ACTION_NAMES:
            self.assertIn(f"policy_{action}", table.columns)
            self.assertIn(f"final_{action}", table.columns)


class TestThreatHelpers(ServicesTestCase):

    def setUp(self):
        self.ips = sv.create_session_ips(self.engine, clock=FakeClock())

    def processed(self, frame=None, **kwargs):
        return sv.process_batch(self.ips, self.validate(self.features if frame is None else frame, **kwargs))

    def test_threat_summary_matches_outcomes(self):
        processed = self.processed(synthetic_ip_mode="single")
        summary = sv.threat_summary(processed)
        outcomes = processed.outcomes
        reviews = [o for o in outcomes if o.policy_decision.action.value == "REVIEW"]
        self.assertEqual(sum(summary["review_priorities"].values()), len(reviews))
        self.assertEqual(summary["review_priorities"]["HIGH"],
                         sum(o.policy_decision.priority == "HIGH" for o in reviews))
        expected_flags = {}
        for o in outcomes:
            for flag in o.policy_decision.warning_flags:
                expected_flags[flag] = expected_flags.get(flag, 0) + 1
        self.assertEqual(summary["warning_flags"], expected_flags)
        self.assertEqual(summary["records_with_warnings"], sum(bool(o.policy_decision.warning_flags) for o in outcomes))
        self.assertEqual(sum(summary["reasons"].values()), 50)
        self.assertEqual(summary["reasons"]["ATTACK_HIGH_MALICIOUS_SCORE"],
                         sum(o.policy_decision.primary_reason == "ATTACK_HIGH_MALICIOUS_SCORE" for o in outcomes))
        self.assertEqual(sum(summary["review_classes"].values()), len(reviews))
        counts = list(summary["reasons"].values())
        self.assertEqual(counts, sorted(counts, reverse=True))         # most frequent first

    def test_ip_status_uses_the_actual_result(self):
        ips = [None, "not-an-ip"] + ["203.0.113.60"] * 48
        processed = self.processed(self.features.assign(source_ip=ips))
        self.assertEqual(sv.record_ip_status(processed, processed.outcomes[0]),
                         "unavailable (no source IP supplied)")
        self.assertEqual(sv.record_ip_status(processed, processed.outcomes[1]), "invalid source IP")
        statuses = {sv.record_ip_status(processed, o) for o in processed.outcomes[2:]}
        self.assertIn("newly blocked by this record", statuses)
        self.assertIn("already blocked (existing rule)", statuses)
        self.assertEqual(sv.record_ip_origin(processed, processed.outcomes[0]), "missing")
        self.assertEqual(sv.record_ip_origin(processed, processed.outcomes[5]), "from CSV")

    def test_protected_ip_status(self):
        from src.security.ip_blocklist import BlocklistConfig
        ips = sv.create_session_ips(self.engine, blocklist_config=BlocklistConfig(
            protected_networks=("192.0.2.10/32",)), clock=FakeClock())
        processed = sv.process_batch(ips, self.validate(self.features, synthetic_ip_mode="single"))
        protected = [o for o in processed.outcomes if o.enforcement == Enforcement.BLOCK_SUPPRESSED_PROTECTED_IP]
        self.assertTrue(protected)
        self.assertEqual(sv.record_ip_status(processed, protected[0]), "protected network (block suppressed)")

    def test_record_explanation_uses_existing_fields(self):
        processed = self.processed(self.features.assign(Label=self.full["_true_label"]),
                                   synthetic_ip_mode="single")
        for position in (0, 10, 49):
            outcome = processed.outcomes[position]
            details = sv.record_explanation(processed, position)
            self.assertEqual(details["policy"]["explanation"], outcome.policy_decision.explanation)
            self.assertEqual(details["policy"]["warning_flags"], outcome.policy_decision.warning_flags)
            self.assertEqual(details["policy"]["primary_reason"], outcome.policy_decision.primary_reason)
            self.assertEqual(details["model"]["malicious_score"], outcome.policy_decision.malicious_score)
            self.assertEqual(details["enforcement"]["enforcement"], outcome.enforcement)
            self.assertEqual(details["enforcement"]["description"], sv.ENFORCEMENT_DESCRIPTIONS[outcome.enforcement])
            self.assertEqual(details["true_label"], self.full["_true_label"][position])
        new_block = next(o.position for o in processed.outcomes if o.enforcement == Enforcement.NEW_BLOCK)
        self.assertEqual(sv.record_explanation(processed, new_block)["enforcement"]["block_trigger_count"], 1)

    def test_every_enforcement_code_has_a_description(self):
        codes = {v for k, v in vars(Enforcement).items() if not k.startswith("_")}
        self.assertEqual(set(sv.ENFORCEMENT_DESCRIPTIONS), codes)

    def test_example_records_are_real_and_categorised(self):
        processed = self.processed(synthetic_ip_mode="single")
        examples = sv.example_records(processed)
        outcomes = processed.outcomes
        allow, _ = examples["ALLOW"]
        self.assertEqual(outcomes[allow].final_action.value, "ALLOW")
        block, why = examples["BLOCK"]
        self.assertEqual(outcomes[block].enforcement, Enforcement.NEW_BLOCK)
        self.assertIn("created a new simulated block", why)
        differs, _ = examples["DIFFERS"]
        self.assertNotEqual(outcomes[differs].policy_decision.action, outcomes[differs].final_action)
        self.assertIsNone(examples["REVIEW"][0])           # single host: no final REVIEW in this batch
        no_ip = sv.example_records(self.processed())
        self.assertIsNone(no_ip["ALLOW"][0])
        self.assertIsNone(no_ip["BLOCK"][0])

    def test_decision_table(self):
        processed = self.processed(synthetic_ip_mode="single")
        table = sv.decision_table(processed)
        self.assertEqual(len(table), 50)
        self.assertEqual(table["position"].tolist(), list(range(50)))
        self.assertEqual(int(table["policy_differs_from_final"].sum()),
                         sv.batch_summary(processed)["policy_differs_from_final"])


class TestProcessing(ServicesTestCase):

    def setUp(self):
        self.ips = sv.create_session_ips(self.engine, clock=FakeClock())

    def test_order_and_fields_are_preserved(self):
        frame = self.features.assign(source_ip=["203.0.113.7"] * 50,
                                     record_id=[f"flow-{i}" for i in range(50)])
        processed = sv.process_batch(self.ips, self.validate(frame))
        self.assertEqual(len(processed.outcomes), 50)
        self.assertEqual([o.position for o in processed.outcomes], list(range(50)))
        self.assertEqual([o.record_id for o in processed.outcomes], [f"flow-{i}" for i in range(50)])
        table = sv.outcomes_table(processed)
        for column in ("final_action", "enforcement", "policy_action", "policy_primary_reason",
                       "policy_wanted_block", "predicted_class", "malicious_score", "priority",
                       "policy_warning_flags", "policy_explanation", "binary_label",
                       "predicted_class_score", "source_ip_error"):
            self.assertIn(column, table.columns)
        self.assertEqual(table["final_action"].tolist(), [o.final_action.value for o in processed.outcomes])

    def test_results_match_the_existing_ips_directly(self):
        processed = sv.process_batch(self.ips, self.validate(self.features, simulate_documentation_ips=True))
        direct = sv.create_session_ips(self.engine, clock=FakeClock()).process(
            self.features, [sv.DOCUMENTATION_IP] * 50)
        self.assertEqual([o.to_dict() for o in processed.outcomes], [o.to_dict() for o in direct])

    def test_missing_and_invalid_ips_give_review(self):
        ips = [None, "not-an-ip"] + ["203.0.113.7"] * 48
        processed = sv.process_batch(self.ips, self.validate(self.features.assign(source_ip=ips)))
        for outcome in processed.outcomes[:2]:
            self.assertEqual(outcome.final_action.value, "REVIEW")
            self.assertIn(outcome.enforcement, (Enforcement.NO_VALID_SOURCE_IP,
                                                Enforcement.BLOCK_NOT_ENFORCED_INVALID_IP))
        no_ips = sv.process_batch(self.ips, self.validate(self.features))
        self.assertTrue(all(o.final_action.value == "REVIEW" for o in no_ips.outcomes))

    def test_non_numeric_values_are_rejected_by_the_engine(self):
        frame = self.features.astype(object)
        frame.loc[3, "Flow Duration"] = "fast"
        processed = sv.process_batch(self.ips, self.validate(frame, simulate_documentation_ips=True))
        bad = processed.outcomes[3].policy_decision
        self.assertEqual(bad.primary_reason, "INVALID_INPUT")
        self.assertIn("non-numeric", bad.error)
        self.assertIsNone(bad.predicted_class)
        self.assertNotEqual(processed.outcomes[0].policy_decision.primary_reason, "INVALID_INPUT")

    def test_each_session_has_its_own_blocklist(self):
        other = sv.create_session_ips(self.engine)
        self.assertIsNot(other.blocklist, self.ips.blocklist)
        sv.process_batch(self.ips, self.validate(self.features, simulate_documentation_ips=True))
        self.assertGreater(len(self.ips.blocklist), 0)
        self.assertEqual(len(other.blocklist), 0)

    def test_process_batch_requires_a_prepared_batch(self):
        with self.assertRaises(TypeError):
            sv.process_batch(self.ips, self.features)


class TestLoggingAndQueries(ServicesTestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "events.db"
        self.ips = sv.create_session_ips(self.engine, clock=FakeClock())
        self.processed = sv.process_batch(
            self.ips, self.validate(self.features, simulate_documentation_ips=True))

    def tearDown(self):
        self.tmp.cleanup()

    def test_log_and_retrieve(self):
        tracker = sv.LoggingTracker()
        batch_id = sv.log_processed_batch(self.processed, tracker, self.db)
        self.assertEqual(tracker.batch_id_for(self.processed.run_id), batch_id)
        self.assertEqual(sv.count_events(self.db), 50)
        self.assertEqual(sv.count_events(self.db, batch_id=batch_id), 50)
        rows = sv.query_events(self.db, batch_id=batch_id, limit=10)
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["position"] for r in rows], list(range(10)))
        stats = sv.get_statistics(self.db)
        self.assertEqual(stats["total_events"], 50)
        self.assertEqual(sum(stats["by_final_action"].values()), 50)

    def test_duplicate_logging_is_refused(self):
        tracker = sv.LoggingTracker()
        first = sv.log_processed_batch(self.processed, tracker, self.db)
        with self.assertRaisesRegex(sv.DuplicateLoggingError, first):
            sv.log_processed_batch(self.processed, tracker, self.db)
        self.assertEqual(sv.count_events(self.db), 50)

    def test_database_errors_propagate_and_nothing_is_recorded(self):
        from src.database.event_store import EventStoreError
        tracker = sv.LoggingTracker()
        with self.assertRaises(EventStoreError):
            sv.log_processed_batch(self.processed, tracker, Path(self.tmp.name) / "missing" / "e.db")
        self.assertIsNone(tracker.batch_id_for(self.processed.run_id))
        with mock.patch("src.database.event_store.SQLiteEventStore.log_outcomes",
                        side_effect=EventStoreError("disk full")):
            with self.assertRaises(EventStoreError):
                sv.log_processed_batch(self.processed, tracker, self.db)
        self.assertEqual(tracker.logged, {})

    def test_logging_argument_types(self):
        with self.assertRaises(TypeError):
            sv.log_processed_batch(list(self.processed.outcomes), sv.LoggingTracker(), self.db)
        with self.assertRaises(TypeError):
            sv.log_processed_batch(self.processed, {}, self.db)

    def test_counts_over_time_use_bounded_queries(self):
        sv.log_processed_batch(self.processed, sv.LoggingTracker(), self.db)
        start = self.processed.processed_at - timedelta(hours=1)
        end = self.processed.processed_at + timedelta(hours=1)
        with mock.patch("src.database.event_store.SQLiteEventStore.query_events") as full_read:
            frame = sv.event_counts_over_time(self.db, start, end, buckets=12)
        full_read.assert_not_called()
        self.assertEqual(len(frame), 12)
        self.assertEqual(frame["total_events"].sum(), 50)
        for bad in (0, 97, True, 2.5):
            with self.assertRaises(ValueError):
                sv.event_counts_over_time(self.db, start, end, buckets=bad)
        with self.assertRaises(ValueError):
            sv.event_counts_over_time(self.db, end, start)


class TestSafety(ServicesTestCase):

    def test_no_model_fitting_and_unchanged_checksum(self):
        before = sha256_of_file(DEFAULT_MODEL_PATH)
        refuse = mock.Mock(side_effect=AssertionError("fit() must not be called"))
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(Pipeline, "fit", refuse), \
             mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse):
            ips = sv.create_session_ips(self.engine, clock=FakeClock())
            processed = sv.process_batch(ips, self.validate(self.features, simulate_documentation_ips=True))
            sv.log_processed_batch(processed, sv.LoggingTracker(), Path(tmp) / "e.db")
        refuse.assert_not_called()
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), before)

    def test_services_module_does_not_import_streamlit_or_network_tools(self):
        tree = ast.parse(Path(sv.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & {"streamlit", "socket", "subprocess", "requests", "urllib",
                                     "http", "os", "winreg"}, set())

    def test_no_database_file_left_in_logs(self):
        self.assertFalse(any((ROOT / "logs").glob("*.db*")))


if __name__ == "__main__":
    unittest.main()
