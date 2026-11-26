"""Tests for src/security/threat_assessment.py (Day 8).

Run from the project root:

    python -m unittest discover -s tests -t . -v

Unit tests use hand-made prediction rows (no model). Integration tests use the
real Day 7 PredictionEngine and the Day 7 fixture. These tests check that the
policy is applied correctly; they say nothing about real-world detection
quality, and in particular nothing about unseen attack types.
"""

import ast
import copy
import dataclasses
import json
import math
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.ml.prediction_engine import (DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH,
                                      ModelIntegrityError, PredictionEngine,
                                      sha256_of_file)
from src.security import threat_assessment as ta
from src.security.threat_assessment import (Action, PolicyConfig, Priority, Reason,
                                            assess_records, decide, decisions_to_frame)

MODULE_PATH = Path(ta.__file__)
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_flows.csv"


def row(predicted_class="BENIGN", malicious=0.05, class_score=None, imputed=0):
    """Build a prediction row shaped like Day 7 PredictionEngine output."""
    is_attack = predicted_class != "BENIGN"
    if class_score is None:
        class_score = malicious if is_attack else 1.0 - malicious
    return {
        "predicted_class": predicted_class,
        "binary_label": "MALICIOUS" if is_attack else "BENIGN",
        "is_malicious": is_attack,
        "malicious_probability": malicious,
        "predicted_class_probability": class_score,
        "imputed_feature_count": imputed,
    }


# --------------------------------------------------------------------------
# Unit tests: every decision path
# --------------------------------------------------------------------------

class TestDecisionPaths(unittest.TestCase):

    def test_benign_low_score_is_allowed_with_unseen_attack_caveat(self):
        d = decide(row("BENIGN", 0.03))
        self.assertEqual(d.action, Action.ALLOW)
        self.assertEqual(d.primary_reason, Reason.BENIGN_LOW_MALICIOUS_SCORE)
        self.assertIsNone(d.priority)
        self.assertIn("cannot be ruled out", d.explanation)

    def test_benign_with_suspicious_score_goes_to_review(self):
        d = decide(row("BENIGN", 0.35))
        self.assertEqual(d.action, Action.REVIEW)
        self.assertEqual(d.primary_reason, Reason.BENIGN_BUT_SUSPICIOUS)
        self.assertEqual(d.priority, Priority.LOW)

    def test_allow_boundary_exactly_0_20_is_review(self):
        self.assertEqual(decide(row("BENIGN", 0.20)).action, Action.REVIEW)
        self.assertEqual(decide(row("BENIGN", 0.19999)).action, Action.ALLOW)

    def test_common_attack_with_high_score_is_blocked(self):
        d = decide(row("DoS Hulk", 0.97))
        self.assertEqual(d.action, Action.BLOCK)
        self.assertEqual(d.primary_reason, Reason.ATTACK_HIGH_MALICIOUS_SCORE)
        self.assertIsNone(d.priority)
        self.assertEqual(d.warning_flags, ())
        self.assertIn("simulated", d.explanation)

    def test_block_boundary_exactly_0_80_is_block(self):
        self.assertEqual(decide(row("DoS Hulk", 0.80)).action, Action.BLOCK)
        self.assertEqual(decide(row("DoS Hulk", 0.79999)).action, Action.REVIEW)

    def test_attack_below_block_threshold_goes_to_review(self):
        d = decide(row("FTP-Patator", 0.65))
        self.assertEqual(d.action, Action.REVIEW)
        self.assertEqual(d.primary_reason, Reason.ATTACK_BELOW_BLOCK_THRESHOLD)
        self.assertEqual(d.priority, Priority.HIGH)  # 0.65 >= 0.50

    def test_weak_classes_always_review_high_priority(self):
        for weak in ("Heartbleed", "Infiltration", "Web Attack - SQL Injection"):
            for score in (0.99, 0.55, 0.30):
                d = decide(row(weak, score))
                self.assertEqual(d.action, Action.REVIEW, weak)
                self.assertEqual(d.primary_reason, Reason.WEAK_CLASS_EVIDENCE, weak)
                self.assertEqual(d.priority, Priority.HIGH, weak)

    def test_web_attacks_blocked_with_subtype_warning(self):
        for web in ("Web Attack - Brute Force", "Web Attack - XSS"):
            d = decide(row(web, 0.95))
            self.assertEqual(d.action, Action.BLOCK)
            self.assertIn(Reason.WEB_ATTACK_SUBTYPE_UNCERTAIN, d.warning_flags)
            self.assertIn("often confused", d.explanation)

    def test_low_class_score_with_high_malicious_score_still_blocks(self):
        # e.g. DoS Hulk 0.45, DoS GoldenEye 0.40, BENIGN 0.15
        d = decide(row("DoS Hulk", 0.85, class_score=0.45))
        self.assertEqual(d.action, Action.BLOCK)
        self.assertIn(Reason.SUBTYPE_UNCERTAIN, d.warning_flags)

    def test_subtype_boundary_exactly_0_70_is_not_flagged(self):
        self.assertNotIn(Reason.SUBTYPE_UNCERTAIN,
                         decide(row("DoS Hulk", 0.90, class_score=0.70)).warning_flags)

    def test_too_many_imputed_features_goes_to_review(self):
        for predicted, score in (("BENIGN", 0.01), ("DoS Hulk", 0.99)):
            d = decide(row(predicted, score, imputed=3))
            self.assertEqual(d.action, Action.REVIEW)
            self.assertEqual(d.primary_reason, Reason.DATA_QUALITY)

    def test_two_imputed_features_are_accepted(self):
        self.assertEqual(decide(row("BENIGN", 0.01, imputed=2)).action, Action.ALLOW)
        self.assertEqual(decide(row("DoS Hulk", 0.99, imputed=2)).action, Action.BLOCK)


class TestPriority(unittest.TestCase):

    def test_priority_bands(self):
        self.assertEqual(decide(row("BENIGN", 0.49)).priority, Priority.LOW)
        self.assertEqual(decide(row("BENIGN", 0.50, class_score=0.50)).priority, Priority.HIGH)
        self.assertEqual(decide(row("DoS slowloris", 0.79)).priority, Priority.HIGH)
        self.assertEqual(decide(row("BENIGN", 0.01, imputed=5)).priority, Priority.LOW)
        self.assertEqual(decide(row("DoS Hulk", 0.99, imputed=5)).priority, Priority.HIGH)

    def test_only_review_decisions_have_priority(self):
        self.assertIsNone(decide(row("BENIGN", 0.01)).priority)
        self.assertIsNone(decide(row("DoS Hulk", 0.99)).priority)

    def test_invalid_input_has_low_priority(self):
        d = ta.invalid_input_decision("bad record")
        self.assertEqual((d.action, d.primary_reason, d.priority),
                         (Action.REVIEW, Reason.INVALID_INPUT, Priority.LOW))
        self.assertIsNone(d.predicted_class)
        self.assertIsNone(d.malicious_score)
        self.assertEqual(d.error, "bad record")


class TestMultipleWarnings(unittest.TestCase):

    def test_weak_class_warning_kept_when_data_quality_rule_wins(self):
        d = decide(row("Heartbleed", 0.99, imputed=4))
        self.assertEqual(d.primary_reason, Reason.DATA_QUALITY)
        self.assertIn(Reason.WEAK_CLASS_EVIDENCE, d.warning_flags)
        self.assertEqual(d.priority, Priority.HIGH)  # weak class -> HIGH
        self.assertIn("very few training examples", d.explanation)

    def test_data_quality_and_low_class_score_together(self):
        d = decide(row("DoS Hulk", 0.60, class_score=0.40, imputed=3))
        self.assertEqual(d.primary_reason, Reason.DATA_QUALITY)
        self.assertIn(Reason.SUBTYPE_UNCERTAIN, d.warning_flags)

    def test_web_attack_with_low_score_and_data_quality(self):
        d = decide(row("Web Attack - XSS", 0.60, class_score=0.40, imputed=3))
        self.assertEqual(d.primary_reason, Reason.DATA_QUALITY)
        self.assertEqual(set(d.warning_flags),
                         {Reason.WEB_ATTACK_SUBTYPE_UNCERTAIN, Reason.SUBTYPE_UNCERTAIN})

    def test_primary_reason_never_repeated_in_flags(self):
        for d in (decide(row("Heartbleed", 0.99)), decide(row("BENIGN", 0.1, imputed=9))):
            self.assertNotIn(d.primary_reason, d.warning_flags)


class TestMalformedPredictions(unittest.TestCase):

    def assertRejected(self, prediction, **kwargs):
        with self.assertRaises(ValueError):
            decide(prediction, **kwargs)

    def test_missing_field(self):
        bad = row(); del bad["malicious_probability"]
        self.assertRejected(bad)

    def test_bad_scores(self):
        for value in (math.nan, math.inf, -0.1, 1.1, "0.5", None, True):
            self.assertRejected(dict(row(), malicious_probability=value))
            self.assertRejected(dict(row("DoS Hulk", 0.9), predicted_class_probability=value))

    def test_inconsistent_scores(self):
        self.assertRejected(dict(row("BENIGN", 0.10), predicted_class_probability=0.50))
        self.assertRejected(dict(row("DoS Hulk", 0.60), predicted_class_probability=0.90))

    def test_contradicting_labels(self):
        self.assertRejected(dict(row("BENIGN", 0.1), binary_label="MALICIOUS"))
        self.assertRejected(dict(row("DoS Hulk", 0.9), binary_label="BENIGN"))
        self.assertRejected(dict(row("DoS Hulk", 0.9), is_malicious=False))
        self.assertRejected(dict(row("DoS Hulk", 0.9), is_malicious="yes"))

    def test_bad_class_and_imputed_count(self):
        self.assertRejected(dict(row(), predicted_class=""))
        self.assertRejected(dict(row(), predicted_class=None))
        self.assertRejected(row("PortScan", 0.9))  # not one of the 12 model classes
        for value in (-1, 1.5, "2", None, True):
            self.assertRejected(dict(row(), imputed_feature_count=value))

    def test_not_a_mapping(self):
        self.assertRejected(["BENIGN", 0.1])

    def test_numpy_types_from_the_engine_are_accepted(self):
        d = decide(dict(row("DoS Hulk", 0.9), is_malicious=np.True_,
                        malicious_probability=np.float64(0.9),
                        predicted_class_probability=np.float64(0.9),
                        imputed_feature_count=np.int64(0)))
        self.assertEqual(d.action, Action.BLOCK)


class TestPolicyConfig(unittest.TestCase):

    def test_defaults(self):
        c = PolicyConfig()
        self.assertEqual((c.block_min_malicious_score, c.allow_max_malicious_score,
                          c.max_imputed_features), (0.80, 0.20, 2))

    def test_config_is_read_only(self):
        with self.assertRaises(Exception):
            PolicyConfig().block_min_malicious_score = 0.1

    def test_invalid_configurations_are_rejected(self):
        bad_settings = [
            dict(block_min_malicious_score=math.nan),
            dict(block_min_malicious_score=math.inf),
            dict(block_min_malicious_score=0.0),
            dict(block_min_malicious_score=1.5),
            dict(block_min_malicious_score="0.8"),
            dict(block_min_malicious_score=True),
            dict(allow_max_malicious_score=0.0),
            dict(allow_max_malicious_score=-0.2),
            dict(allow_max_malicious_score=0.9, block_min_malicious_score=0.8),  # wrong order
            dict(high_priority_min_malicious_score=1.01),
            dict(subtype_uncertain_below=-0.1),
            dict(max_imputed_features=-1),
            dict(max_imputed_features=2.5),
            dict(max_imputed_features=True),
            dict(review_only_classes={"Heartbleed"}),           # not a frozenset
            dict(review_only_classes=frozenset({""})),
            dict(review_only_classes=frozenset({"BENIGN"})),
            dict(version=""),
        ]
        for settings in bad_settings:
            with self.assertRaises(ValueError, msg=str(settings)):
                PolicyConfig(**settings)

    def test_custom_config_changes_decisions(self):
        strict = PolicyConfig(block_min_malicious_score=0.95, allow_max_malicious_score=0.05)
        self.assertEqual(decide(row("DoS Hulk", 0.90), strict).action, Action.REVIEW)
        self.assertEqual(decide(row("BENIGN", 0.10), strict).action, Action.REVIEW)
        relaxed = PolicyConfig(review_only_classes=frozenset())
        self.assertEqual(decide(row("Heartbleed", 0.99), relaxed).action, Action.BLOCK)
        self.assertEqual(decide(row("BENIGN", 0.1), PolicyConfig(version="v2")).policy_version, "v2")

    def test_decide_requires_a_policy_config(self):
        with self.assertRaises(TypeError):
            decide(row(), config={"block_min_malicious_score": 0.8})


class TestOutputsAndSafety(unittest.TestCase):

    def test_scores_are_never_presented_as_probabilities(self):
        decisions = [decide(row("BENIGN", 0.03)), decide(row("DoS Hulk", 0.97)),
                     decide(row("Heartbleed", 0.99, imputed=4)), ta.invalid_input_decision("x")]
        for d in decisions:
            for name in d.to_dict():
                self.assertNotIn("probab", name)
            self.assertNotIn("probab", d.explanation.lower())
            self.assertNotIn("%", d.explanation)
            self.assertIn("uncalibrated", d.score_note)

    def test_decisions_are_deterministic_and_input_unchanged(self):
        prediction = row("Web Attack - XSS", 0.85, class_score=0.5)
        original = copy.deepcopy(prediction)
        self.assertEqual(decide(prediction), decide(prediction))
        self.assertEqual(prediction, original)

    def test_context_passes_through_unchanged_and_does_not_affect_decision(self):
        context = {"flow_id": "f-1", "source_ip": "192.0.2.10"}
        original = dict(context)
        with_context = decide(row("DoS Hulk", 0.9), context=context)
        self.assertEqual(with_context.context, original)
        self.assertEqual(context, original)
        without = decide(row("DoS Hulk", 0.9))
        self.assertEqual(with_context.action, without.action)
        self.assertEqual(with_context.explanation, without.explanation)
        with self.assertRaises(TypeError):
            decide(row(), context="192.0.2.10")

    def test_decision_is_read_only(self):
        with self.assertRaises(Exception):
            decide(row()).action = Action.BLOCK

    def test_frame_conversion(self):
        frame = decisions_to_frame([decide(row("Web Attack - XSS", 0.9)), decide(row())])
        self.assertEqual(frame["action"].tolist(), ["BLOCK", "ALLOW"])
        self.assertEqual(frame["warning_flags"].iloc[0], Reason.WEB_ATTACK_SUBTYPE_UNCERTAIN)

    def test_module_performs_no_network_or_system_actions(self):
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = {"socket", "subprocess", "os", "requests", "urllib", "http", "shutil", "ctypes"}
        self.assertEqual(imported & forbidden, set())


class TestUnknownClasses(unittest.TestCase):
    """Fix C: decide() validates against the saved model's 12 classes."""

    def test_supported_classes_come_from_model_metadata(self):
        metadata = json.loads(Path(DEFAULT_METADATA_PATH).read_text(encoding="utf-8"))
        self.assertEqual(ta.supported_classes(), frozenset(metadata["classes"]["labels"]))
        self.assertEqual(len(ta.supported_classes()), 12)

    def test_unknown_class_cannot_be_blocked_or_allowed_by_decide(self):
        for unknown in ("PortScan", "DDoS", "Bot", "dos hulk"):
            with self.assertRaisesRegex(ValueError, "unknown predicted_class"):
                decide(row(unknown, 0.99))

    def test_all_twelve_classes_are_accepted(self):
        for name in ta.supported_classes():
            score = 0.05 if name == "BENIGN" else 0.95
            self.assertIn(decide(row(name, score)).action, set(Action))

    def test_explicit_known_classes_must_be_sensible(self):
        with self.assertRaisesRegex(ValueError, "BENIGN"):
            decide(row("DoS Hulk", 0.9), known_classes={"DoS Hulk"})
        with self.assertRaisesRegex(ValueError, "review_only_classes"):
            decide(row("DoS Hulk", 0.9), known_classes={"BENIGN", "DoS Hulk"})

    def test_unknown_class_from_engine_is_rejected_by_assess_records(self):
        engine = PredictionEngine()
        fake = PredictionEngine.build_results([[0.05, 0.95]], ["BENIGN", "PortScan"], [0])
        records = pd.read_csv(FIXTURE_PATH).iloc[[0], :77]
        with mock.patch.object(engine, "predict", return_value=fake):
            with self.assertRaisesRegex(ValueError, "unknown predicted_class"):
                assess_records(engine, records)


class TestExplicitKnownClasses(unittest.TestCase):
    """Explicit known_classes may narrow, but never widen, the model's classes."""

    SUBSET = {"BENIGN", "DoS Hulk", "Heartbleed", "Infiltration", "Web Attack - SQL Injection"}

    def test_valid_subset_is_accepted(self):
        self.assertEqual(decide(row("DoS Hulk", 0.9), known_classes=self.SUBSET).action, Action.BLOCK)
        self.assertEqual(decide(row("BENIGN", 0.05), known_classes=self.SUBSET).action, Action.ALLOW)

    def test_supported_class_outside_the_subset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown predicted_class"):
            decide(row("FTP-Patator", 0.9), known_classes=self.SUBSET)

    def test_adding_unsupported_classes_is_rejected(self):
        for extra in ("PortScan", "DDoS", "Bot"):
            widened = set(ta.supported_classes()) | {extra}
            with self.assertRaisesRegex(ValueError, "not supported by the model"):
                decide(row("DoS Hulk", 0.9), known_classes=widened)

    def test_unsupported_class_can_never_be_allowed_or_blocked(self):
        for extra, score in (("PortScan", 0.95), ("Bot", 0.05)):
            widened = set(ta.supported_classes()) | {extra}
            with self.assertRaises(ValueError):
                decide(row(extra, score), known_classes=widened)
            with self.assertRaises(ValueError):
                decide(row(extra, score), known_classes=self.SUBSET | {extra})

    def test_malformed_known_classes_are_rejected(self):
        for bad in ("BENIGN", {"BENIGN", 5}, {"BENIGN", None}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                decide(row(), known_classes=bad)

    def test_default_behaviour_unchanged(self):
        self.assertEqual(decide(row("DoS Hulk", 0.9)).action, Action.BLOCK)
        self.assertEqual(decide(row("DoS Hulk", 0.9), known_classes=ta.supported_classes()),
                         decide(row("DoS Hulk", 0.9)))


class TestContextKeys(unittest.TestCase):
    """Context dictionary keys are validated at every level, never stringified."""

    class Key:  # hashable but arbitrary (and mutable) object
        pass

    def test_unsupported_top_level_key_is_rejected(self):
        with self.assertRaises(TypeError):
            decide(row(), context={self.Key(): "x"})
        with self.assertRaises(TypeError):
            ta.invalid_input_decision("bad", context={self.Key(): "x"})

    def test_unsupported_nested_keys_are_rejected(self):
        for bad in ({"meta": {self.Key(): 1}},
                    {"a": {"b": {"c": {self.Key(): 1}}}},
                    {"flows": [{"id": 1}, {self.Key(): 2}]},
                    {("ok", self.Key()): 1}):
            with self.assertRaises(TypeError, msg=repr(bad)):
                decide(row(), context=bad)

    def test_unsupported_key_through_assess_records(self):
        engine = PredictionEngine()
        records = pd.read_csv(FIXTURE_PATH).iloc[[0], :77]
        with mock.patch.object(engine, "predict", wraps=engine.predict) as spy:
            with self.assertRaises(TypeError):
                assess_records(engine, records, contexts=[{"meta": {self.Key(): 1}}])
        self.assertEqual(spy.call_count, 0)

    def test_valid_keys_are_kept_unchanged(self):
        import ipaddress
        ip = ipaddress.ip_address("192.0.2.10")
        context = {"flow": 1, 7: "seven", (1, "a"): "tuple", ip: "ip", None: "none",
                   frozenset({"x", 2}): "frozenset", "nested": {2.5: {"deep": True}}}
        d = decide(row(), context=context)
        self.assertEqual(set(d.context), set(context))      # same keys, same types
        self.assertIs(type(next(k for k in d.context if k == ip)), type(ip))
        self.assertEqual(d.context[(1, "a")], "tuple")
        self.assertEqual(d.context["nested"][2.5]["deep"], True)
        self.assertNotIn("7", d.context)                    # not converted to text


class TestContextImmutability(unittest.TestCase):
    """Fix D: a decision's context cannot be changed after creation."""

    def setUp(self):
        self.context = {"flow_id": "f-1", "source_ip": "192.0.2.10",
                        "meta": {"sensor": "s1", "tags": ["lab", "day8"]},
                        "ports": [80, 443], "seen": {"a", "b"}}
        self.decision = decide(row("DoS Hulk", 0.9), context=self.context)

    def test_top_level_context_cannot_be_changed(self):
        with self.assertRaises(TypeError):
            self.decision.context["source_ip"] = "203.0.113.5"
        with self.assertRaises(TypeError):
            del self.decision.context["flow_id"]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.decision.context = {}

    def test_nested_context_cannot_be_changed(self):
        with self.assertRaises(TypeError):
            self.decision.context["meta"]["sensor"] = "other"
        with self.assertRaises(AttributeError):
            self.decision.context["meta"]["tags"].append("x")
        with self.assertRaises(AttributeError):
            self.decision.context["ports"].append(22)
        with self.assertRaises(AttributeError):
            self.decision.context["seen"].add("c")

    def test_later_changes_to_the_callers_context_do_not_leak_in(self):
        self.context["source_ip"] = "changed"
        self.context["meta"]["tags"].append("changed")
        self.context["ports"].append(22)
        self.assertEqual(self.decision.context["source_ip"], "192.0.2.10")
        self.assertEqual(self.decision.context["meta"]["tags"], ("lab", "day8"))
        self.assertEqual(self.decision.context["ports"], (80, 443))

    def test_context_information_is_preserved(self):
        plain = self.decision.to_dict()["context"]
        self.assertEqual(plain, {"flow_id": "f-1", "source_ip": "192.0.2.10",
                                 "meta": {"sensor": "s1", "tags": ["lab", "day8"]},
                                 "ports": [80, 443], "seen": frozenset({"a", "b"})})
        plain["meta"]["sensor"] = "edited copy"      # to_dict returns an independent copy
        self.assertEqual(self.decision.context["meta"]["sensor"], "s1")

    def test_context_does_not_influence_the_decision(self):
        without = decide(row("DoS Hulk", 0.9))
        for name in ("action", "primary_reason", "warning_flags", "priority", "explanation"):
            self.assertEqual(getattr(self.decision, name), getattr(without, name))

    def test_mutable_objects_inside_context_are_rejected(self):
        class Note:  # arbitrary mutable object
            pass
        for bad in (bytearray(b"x"), Note(), {"inner": bytearray(b"x")}, [Note()]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                decide(row(), context={"value": bad})

    def test_direct_construction_also_freezes_context(self):
        d = ta.ThreatDecision(action=Action.ALLOW, primary_reason="X", warning_flags=(),
                              priority=None, explanation="", predicted_class="BENIGN",
                              binary_label="BENIGN", malicious_score=0.0,
                              predicted_class_score=1.0, imputed_feature_count=0,
                              policy_version="v1", context={"k": ["v"]})
        with self.assertRaises(TypeError):
            d.context["k"] = "x"
        self.assertEqual(d.context["k"], ("v",))

    def test_invalid_input_decision_context_is_frozen(self):
        d = ta.invalid_input_decision("bad", context={"flow": {"id": 1}})
        with self.assertRaises(TypeError):
            d.context["flow"]["id"] = 2


class TestContextErrorConsistency(unittest.TestCase):
    """Fix G: invalid contexts raise TypeError in every decision path."""

    BAD_CONTEXTS = ("192.0.2.10", 42, ["flow", 1], ("k", "v"), {"x": bytearray(b"1")})

    def test_decide_raises_type_error(self):
        for bad in self.BAD_CONTEXTS:
            with self.assertRaises(TypeError, msg=repr(bad)):
                decide(row(), context=bad)

    def test_invalid_input_decision_raises_type_error(self):
        for bad in self.BAD_CONTEXTS:
            with self.assertRaises(TypeError, msg=repr(bad)):
                ta.invalid_input_decision("bad record", context=bad)

    def test_invalid_input_decision_requires_policy_config(self):
        with self.assertRaises(TypeError):
            ta.invalid_input_decision("bad", config={"version": "v1"})


class TestValidationBeforePrediction(unittest.TestCase):
    """Fix H: the request is validated before the engine is called."""

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        frame = pd.read_csv(FIXTURE_PATH)
        cls.features = frame.drop(columns=[c for c in frame.columns if c.startswith("_")])

    def assertEngineNotCalled(self, exception, records, **kwargs):
        with mock.patch.object(self.engine, "predict", wraps=self.engine.predict) as spy:
            with self.assertRaises(exception):
                assess_records(self.engine, records, **kwargs)
        self.assertEqual(spy.call_count, 0)

    def test_wrong_context_count_stops_before_prediction(self):
        self.assertEngineNotCalled(ValueError, self.features.iloc[:3], contexts=[{}, {}])
        self.assertEngineNotCalled(ValueError, self.features.iloc[:3], contexts=[{}] * 4)
        self.assertEngineNotCalled(ValueError, self.features.iloc[0].to_dict(), contexts=[])

    def test_invalid_context_type_stops_before_prediction(self):
        self.assertEngineNotCalled(TypeError, self.features.iloc[:2], contexts=[{}, "bad"])

    def test_unsupported_records_type_stops_before_prediction(self):
        self.assertEngineNotCalled(TypeError, np.zeros((2, 77)))

    def test_matching_context_count_calls_engine_once(self):
        with mock.patch.object(self.engine, "predict", wraps=self.engine.predict) as spy:
            decisions = assess_records(self.engine, self.features.iloc[:3],
                                       contexts=[{"i": 0}, {"i": 1}, {"i": 2}])
        self.assertEqual(spy.call_count, 1)
        self.assertEqual([d.context["i"] for d in decisions], [0, 1, 2])


# --------------------------------------------------------------------------
# Integration tests with the real Day 7 engine
# --------------------------------------------------------------------------

class TestIntegrationWithDay7(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        frame = pd.read_csv(FIXTURE_PATH)
        cls.features = frame.drop(columns=[c for c in frame.columns if c.startswith("_")])

    def test_fixture_decisions_match_decide_on_engine_output(self):
        decisions = assess_records(self.engine, self.features)
        self.assertEqual(len(decisions), len(self.features))
        predictions = self.engine.predict(self.features)
        for d, (_, prediction) in zip(decisions, predictions.iterrows()):
            self.assertEqual(d, decide(prediction.to_dict(), known_classes=self.engine.classes))
            self.assertIn(d.action, set(Action))
        self.assertTrue({Action.ALLOW, Action.BLOCK} <= {d.action for d in decisions})

    def test_single_record_forms(self):
        first = self.features.iloc[0]
        for form in (first.to_dict(), first, self.features.iloc[[0]], [first.to_dict()]):
            decisions = assess_records(self.engine, form)
            self.assertEqual(len(decisions), 1)
            self.assertEqual(decisions[0], assess_records(self.engine, self.features)[0])

    def test_invalid_record_is_isolated_and_order_preserved(self):
        records = [self.features.iloc[i].to_dict() for i in range(5)]
        records[2] = dict(records[2], **{"Flow Duration": "not a number"})
        contexts = [{"flow_id": i} for i in range(5)]
        decisions = assess_records(self.engine, records, contexts=contexts)
        self.assertEqual([d.context["flow_id"] for d in decisions], list(range(5)))
        self.assertEqual(decisions[2].primary_reason, Reason.INVALID_INPUT)
        self.assertEqual(decisions[2].priority, Priority.LOW)
        self.assertIn("non-numeric", decisions[2].error)
        # The valid records get exactly the decision they would get on their own
        for i in (0, 1, 3, 4):
            expected = decide(self.engine.predict(records[i]).iloc[0].to_dict(),
                              context={"flow_id": i}, known_classes=self.engine.classes)
            self.assertEqual(decisions[i], expected)

    def test_invalid_rows_in_a_dataframe_are_isolated(self):
        batch = self.features.iloc[:4].copy().astype(object)
        batch.iloc[1, 0] = True  # boolean value -> SchemaError for that row only
        decisions = assess_records(self.engine, batch)
        self.assertEqual([d.primary_reason == Reason.INVALID_INPUT for d in decisions],
                         [False, True, False, False])

    def test_schema_problem_affecting_all_rows(self):
        decisions = assess_records(self.engine, self.features.iloc[:3].drop(columns=["Destination Port"]))
        self.assertTrue(all(d.primary_reason == Reason.INVALID_INPUT for d in decisions))

    def test_empty_batch_raises_instead_of_returning_nothing(self):
        from src.ml.prediction_engine import SchemaError
        with self.assertRaises(SchemaError):
            assess_records(self.engine, [])

    def test_wrong_input_types_stop_assessment(self):
        for bad in (42, "records", np.zeros(77), [self.features.iloc[0].to_dict(), 5]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                assess_records(self.engine, bad)

    def test_unexpected_errors_are_not_swallowed(self):
        with mock.patch.object(self.engine, "predict", side_effect=RuntimeError("bug")):
            with self.assertRaises(RuntimeError):
                assess_records(self.engine, self.features.iloc[:2])

    def test_context_count_must_match(self):
        with self.assertRaises(ValueError):
            assess_records(self.engine, self.features.iloc[:3], contexts=[{}, {}])

    def test_review_only_classes_must_be_known_to_model(self):
        with self.assertRaises(ValueError):
            assess_records(self.engine, self.features.iloc[:1],
                           config=PolicyConfig(review_only_classes=frozenset({"PortScan"})))

    def test_model_integrity_failure_stops_assessment(self):
        import json, tempfile
        metadata = json.loads(Path(DEFAULT_METADATA_PATH).read_text(encoding="utf-8"))
        metadata["artifact"]["sha256"] = "f" * 64
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "metadata.json"
            bad.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ModelIntegrityError):
                assess_records(PredictionEngine(DEFAULT_MODEL_PATH, bad), self.features.iloc[:1])
        with mock.patch.object(self.engine, "predict",
                               side_effect=ModelIntegrityError("integrity")):
            with self.assertRaises(ModelIntegrityError):
                assess_records(self.engine, self.features.iloc[:1])

    def test_assessment_never_trains_or_changes_day7_artifacts(self):
        model_sha = sha256_of_file(DEFAULT_MODEL_PATH)
        metadata_sha = sha256_of_file(DEFAULT_METADATA_PATH)
        refuse = mock.Mock(side_effect=AssertionError("fit() must not be called"))
        with mock.patch.object(Pipeline, "fit", refuse), \
             mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse):
            assess_records(self.engine, self.features)
        refuse.assert_not_called()
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), model_sha)
        self.assertEqual(sha256_of_file(DEFAULT_METADATA_PATH), metadata_sha)
        self.assertEqual(model_sha, self.engine.metadata["artifact"]["sha256"])


if __name__ == "__main__":
    unittest.main()
