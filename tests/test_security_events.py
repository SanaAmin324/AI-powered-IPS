"""Tests for src/event_logging/events.py (Day 10).

Real outcomes come from the Day 7 engine + Day 8 policy + Day 9 simulator
using the Day 7 fixture and documentation IP addresses.
"""

import ast
import dataclasses
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.event_logging import events as ev
from src.event_logging.events import (EventValidationError, SecurityEvent, event_from_outcome,
                                      events_from_outcomes, format_utc, serialize_record_id)
from src.ml.prediction_engine import PredictionEngine
from src.security.ip_blocklist import BlocklistConfig, SimulatedBlocklist
from src.security.ips_simulator import Enforcement, SimulatedIPS
from src.security.threat_assessment import Action, assess_records
from tests.test_ip_blocklist import START, FakeClock

FIXTURE = Path(__file__).parent / "fixtures" / "sample_flows.csv"
ATTACKER, HOST, HOST_V6, GATEWAY = "203.0.113.7", "198.51.100.20", "2001:DB8::25", "192.0.2.1"


def build_outcomes():
    """One real IPSOutcome for every Day 9 enforcement path (+ Day 8 invalid input)."""
    engine = PredictionEngine()
    frame = pd.read_csv(FIXTURE)
    features = frame.drop(columns=[c for c in frame.columns if c.startswith("_")])
    decisions = assess_records(engine, features)
    first = {a: next(i for i, d in enumerate(decisions) if d.action is a) for a in Action}
    attack, benign, review = first[Action.BLOCK], first[Action.ALLOW], first[Action.REVIEW]

    blocklist = SimulatedBlocklist(
        BlocklistConfig(block_duration_seconds=600, protected_networks=(f"{GATEWAY}/32",)),
        clock=FakeClock())
    ips = SimulatedIPS(engine, blocklist=blocklist)
    bad_record = dict(features.iloc[benign].to_dict(), **{"Flow Duration": "oops"})
    records = [features.iloc[i].to_dict() for i in (attack, benign, benign, review, attack, attack, benign)]
    records.append(bad_record)
    outcomes = ips.process(
        records,
        [ATTACKER, ATTACKER, HOST, HOST, GATEWAY, None, "not-an-ip", HOST_V6],
        record_ids=["flow-1", 2, ("flow", 3), None, "flow-5", "flow-6", "flow-7", "flow-8"])
    by_code = {o.enforcement: o for o in outcomes}
    return outcomes, by_code


class EventTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.outcomes, cls.by_code = build_outcomes()
        cls.events = events_from_outcomes(cls.outcomes)
        cls.event_by_code = {e.enforcement: e for e in cls.events}

    def event(self, code):
        return self.event_by_code[code]


class TestConversion(EventTestCase):

    def test_all_seven_enforcement_paths_are_covered(self):
        self.assertEqual(set(self.by_code), set(ev.ENFORCEMENT_CODES))

    def test_fields_match_the_outcome(self):
        for outcome, event in zip(self.outcomes, self.events):
            decision = outcome.policy_decision
            self.assertEqual(event.position, outcome.position)
            self.assertEqual(event.final_action, outcome.final_action.value)
            self.assertEqual(event.enforcement, outcome.enforcement)
            self.assertEqual(event.policy_action, decision.action.value)
            self.assertEqual(event.policy_primary_reason, decision.primary_reason)
            self.assertEqual(event.policy_warning_flags, decision.warning_flags)
            self.assertEqual(event.policy_priority, decision.priority)
            self.assertEqual(event.policy_explanation, decision.explanation)
            self.assertEqual(event.predicted_class, decision.predicted_class)
            self.assertEqual(event.malicious_score, decision.malicious_score)
            self.assertEqual(event.policy_wanted_block, outcome.policy_wanted_block)
            self.assertTrue(event.simulated)

    def test_block_details_only_for_block_paths(self):
        new = self.event("NEW_BLOCK")
        self.assertEqual((new.block_trigger_count, new.block_dropped_count), (1, 0))
        self.assertEqual(new.block_blocked_at, START)
        self.assertEqual(new.block_expires_at, START + timedelta(seconds=600))
        existing = self.event("BLOCKED_BY_EXISTING_RULE")
        self.assertEqual((existing.block_trigger_count, existing.block_dropped_count), (1, 1))
        for code in set(ev.ENFORCEMENT_CODES) - ev.CODES_WITH_BLOCK_ENTRY:
            e = self.event(code)
            self.assertIsNone(e.block_trigger_count, code)
            self.assertIsNone(e.block_blocked_at, code)

    def test_invalid_ip_paths(self):
        for code in ("BLOCK_NOT_ENFORCED_INVALID_IP", "NO_VALID_SOURCE_IP"):
            e = self.event(code)
            self.assertIsNone(e.source_ip)
            self.assertIsNone(e.source_ip_version)
            self.assertEqual(e.final_action, "REVIEW")
        self.assertTrue(self.event("NO_VALID_SOURCE_IP").source_ip_error)

    def test_day8_invalid_input(self):
        e = self.events[7]
        self.assertEqual(e.policy_primary_reason, "INVALID_INPUT")
        for value in (e.predicted_class, e.binary_label, e.malicious_score,
                      e.predicted_class_score, e.imputed_feature_count):
            self.assertIsNone(value)
        self.assertIn("non-numeric", e.policy_error)

    def test_ipv4_and_ipv6(self):
        self.assertEqual((self.events[0].source_ip, self.events[0].source_ip_version), (ATTACKER, 4))
        self.assertEqual((self.events[7].source_ip, self.events[7].source_ip_version), ("2001:db8::25", 6))

    def test_record_ids_keep_their_type(self):
        self.assertEqual([e.record_id for e in self.events[:4]], ["flow-1", 2, ("flow", 3), None])
        self.assertEqual([serialize_record_id(e.record_id) for e in self.events[:4]],
                         ['"flow-1"', "2", '["flow",3]', None])

    def test_replace_does_not_double_encode(self):
        again = dataclasses.replace(dataclasses.replace(self.events[0]))
        self.assertEqual(again.record_id, "flow-1")

    def test_events_are_read_only(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.events[0].final_action = "ALLOW"
        self.assertIsInstance(self.events[0].policy_warning_flags, tuple)

    def test_events_from_outcomes_requires_a_sequence(self):
        for bad in (None, "x", self.outcomes[0], set()):
            with self.assertRaises(TypeError):
                events_from_outcomes(bad)

    def test_incomplete_outcome_is_rejected(self):
        partial = types.SimpleNamespace(**{k: getattr(self.outcomes[0], k) for k in
                                           ("position", "record_id", "policy_decision", "block_entry")})
        with self.assertRaisesRegex(EventValidationError, "missing attribute"):
            event_from_outcome(partial)
        broken = dataclasses.replace(self.outcomes[0], policy_decision=types.SimpleNamespace(action="BLOCK"))
        with self.assertRaisesRegex(EventValidationError, "policy_decision is missing"):
            event_from_outcome(broken)


class TestRecordIds(unittest.TestCase):

    def test_supported_values(self):
        cases = {None: None, "flow-1": '"flow-1"', "": '""', 7: "7", -3: "-3",
                 ("flow", 3): '["flow",3]', (("a", 1), 2, None): '[["a",1],2,null]',
                 ("ü",): '["ü"]', (): "[]", "null": '"null"', 'say "hi"': '"say \\"hi\\""'}
        for value, expected in cases.items():
            self.assertEqual(serialize_record_id(value), expected, repr(value))

    def test_audit_collision_pairs_are_now_distinct(self):
        pairs = [(5, "5"), (("flow", 3), '["flow",3]'), ((), "[]"), ((None,), "[null]"),
                 ((-1,), "[-1]"), (None, "null"), ((("a",),), '[["a"]]')]
        for a, b in pairs:
            self.assertNotEqual(serialize_record_id(a), serialize_record_id(b), f"{a!r} vs {b!r}")

    def test_round_trip_preserves_type_and_nesting(self):
        for value in (None, "flow-1", "", "5", 5, -1, ("flow", 3), (), (None,), ("[1]",),
                      (("a", (1, (2,))), None, "x"), "null", "ü-ß"):
            text = serialize_record_id(value)
            self.assertEqual(ev.deserialize_record_id(text), value, repr(value))
            self.assertEqual(type(ev.deserialize_record_id(text)), type(value), repr(value))

    def test_serialization_is_deterministic_and_compact(self):
        self.assertEqual(serialize_record_id(("x", (1, 2))), serialize_record_id(("x", (1, 2))))
        self.assertNotIn(" ", serialize_record_id(("a", 1, ("b", 2))))

    def test_unsupported_values_are_rejected(self):
        for bad in (True, False, 1.5, b"id", ["flow"], {"id": 1}, ("flow", True), ("flow", 1.0),
                    ("a", ["b"]), object()):
            with self.assertRaises(EventValidationError, msg=repr(bad)):
                serialize_record_id(bad)


class TestEventValidation(EventTestCase):

    def assertInvalid(self, code, **changes):
        with self.assertRaises(EventValidationError, msg=str(changes)):
            dataclasses.replace(self.event(code), **changes)

    def test_individual_field_rules(self):
        self.assertInvalid("NEW_BLOCK", malicious_score=1.5)
        self.assertInvalid("NEW_BLOCK", malicious_score=float("nan"))
        self.assertInvalid("NEW_BLOCK", predicted_class_score=True)
        self.assertInvalid("NEW_BLOCK", position=-1)
        self.assertInvalid("NEW_BLOCK", position=True)
        self.assertInvalid("NEW_BLOCK", imputed_feature_count=-1)
        self.assertInvalid("NEW_BLOCK", policy_action="DROP")
        self.assertInvalid("NEW_BLOCK", enforcement="UNKNOWN_CODE")
        self.assertInvalid("NEW_BLOCK", policy_warning_flags="FLAG")
        self.assertInvalid("NEW_BLOCK", policy_warning_flags=("",))
        self.assertInvalid("NEW_BLOCK", policy_explanation="")
        self.assertInvalid("NEW_BLOCK", policy_wanted_block=1)
        self.assertInvalid("NEW_BLOCK", simulated=False)
        self.assertInvalid("NEW_BLOCK", record_id=1.5)

    def test_source_ip_rules(self):
        e = dataclasses.replace(self.event("NEW_BLOCK"), source_ip="::ffff:203.0.113.7", source_ip_version=None)
        self.assertEqual((e.source_ip, e.source_ip_version), ("203.0.113.7", 4))
        self.assertInvalid("NEW_BLOCK", source_ip="203.0.113.7", source_ip_version=6)
        for bad in ("abc", "10.0.0.0/8", "1.2.3.4:80", "fe80::1%eth0", "0.0.0.0", "224.0.0.1",
                    "255.255.255.255", 42):
            self.assertInvalid("NEW_BLOCK", source_ip=bad, source_ip_version=None)
        self.assertInvalid("POLICY_ALLOW", source_ip_error="also an error")

    def test_cross_field_rules(self):
        self.assertInvalid("NEW_BLOCK", final_action="ALLOW")
        self.assertInvalid("POLICY_ALLOW", policy_action="REVIEW", policy_priority="LOW")
        self.assertInvalid("NEW_BLOCK", policy_wanted_block=False)
        self.assertInvalid("POLICY_ALLOW", policy_priority="LOW")
        self.assertInvalid("POLICY_REVIEW", policy_priority=None)
        self.assertInvalid("NEW_BLOCK", binary_label="BENIGN")
        self.assertInvalid("POLICY_ALLOW", predicted_class=None)
        self.assertInvalid("NO_VALID_SOURCE_IP", source_ip=HOST, source_ip_error=None)
        self.assertInvalid("POLICY_ALLOW", source_ip=None, source_ip_version=None)

    def test_block_detail_rules(self):
        self.assertInvalid("NEW_BLOCK", block_trigger_count=None)
        self.assertInvalid("NEW_BLOCK", block_blocked_at=None)
        self.assertInvalid("NEW_BLOCK", block_trigger_count=0)
        self.assertInvalid("NEW_BLOCK", block_blocked_at=datetime(2026, 1, 1))          # naive
        self.assertInvalid("NEW_BLOCK", block_expires_at=START)                         # not after
        self.assertInvalid("POLICY_ALLOW", block_trigger_count=1, block_dropped_count=0,
                           block_blocked_at=START)

    def test_invalid_input_rules(self):
        invalid = self.events[7]
        with self.assertRaises(EventValidationError):
            dataclasses.replace(invalid, predicted_class="BENIGN")
        with self.assertRaises(EventValidationError):
            dataclasses.replace(invalid, policy_error=None)

    # -- audit finding M2: impossible combinations are now rejected ----------
    def test_missing_ip_requires_an_error(self):
        self.assertInvalid("NO_VALID_SOURCE_IP", source_ip_error=None)
        self.assertInvalid("BLOCK_NOT_ENFORCED_INVALID_IP", source_ip_error=None)

    def test_new_block_counts(self):
        self.assertInvalid("NEW_BLOCK", block_trigger_count=3)
        self.assertInvalid("NEW_BLOCK", block_dropped_count=5)

    def test_existing_rule_needs_a_drop(self):
        self.assertInvalid("BLOCKED_BY_EXISTING_RULE", block_dropped_count=0)

    def test_score_consistency(self):
        allow = self.event("POLICY_ALLOW")
        self.assertInvalid("POLICY_ALLOW", predicted_class_score=0.3)
        within_tolerance = dataclasses.replace(       # 5e-10 below the exact value: accepted
            allow, predicted_class_score=1.0 - allow.malicious_score - 5e-10)
        self.assertEqual(within_tolerance.predicted_class, "BENIGN")
        self.assertInvalid("NEW_BLOCK", malicious_score=0.81, predicted_class_score=0.99)

    def test_unknown_predicted_class(self):
        for unknown in ("PortScan", "DDoS", "Bot", "dos hulk"):
            self.assertInvalid("NEW_BLOCK", predicted_class=unknown)

    def test_invalid_input_has_low_priority(self):
        with self.assertRaises(EventValidationError):
            dataclasses.replace(self.events[7], policy_priority="HIGH")

    def test_all_real_day9_paths_still_convert(self):
        self.assertEqual({e.enforcement for e in events_from_outcomes(self.outcomes)},
                         set(ev.ENFORCEMENT_CODES))

    def test_block_times_are_stored_in_utc(self):
        plus_two = timezone(timedelta(hours=2))
        e = dataclasses.replace(self.event("NEW_BLOCK"),
                                block_blocked_at=START.astimezone(plus_two),
                                block_expires_at=(START + timedelta(seconds=600)).astimezone(plus_two))
        self.assertEqual(e.block_blocked_at.utcoffset(), timedelta(0))
        self.assertEqual(e.block_blocked_at, START)


class TestHelpers(unittest.TestCase):

    def test_format_utc(self):
        self.assertEqual(format_utc(START), "2026-01-01T12:00:00.000000Z")
        offset = datetime(2026, 1, 1, 14, 0, 0, 5, tzinfo=timezone(timedelta(hours=2)))
        self.assertEqual(format_utc(offset), "2026-01-01T12:00:00.000005Z")
        for bad in (datetime(2026, 1, 1), "2026-01-01", None):
            with self.assertRaises(EventValidationError):
                format_utc(bad)

    def test_supported_classes_match_day8_and_metadata(self):
        import json
        from src.security.threat_assessment import supported_classes as day8_classes
        self.assertEqual(ev.supported_classes(), day8_classes())
        labels = json.loads(ev.MODEL_METADATA_PATH.read_text(encoding="utf-8"))["classes"]["labels"]
        self.assertEqual(ev.supported_classes(), frozenset(labels))
        self.assertEqual(len(ev.supported_classes()), 12)

    def test_missing_metadata_gives_a_clear_error(self):
        with self.assertRaisesRegex(EventValidationError, "cannot read the supported class list"):
            ev.supported_classes(Path("does/not/exist.json"))

    def test_enforcement_codes_match_day9(self):
        day9 = {v for k, v in vars(Enforcement).items() if not k.startswith("_")}
        self.assertEqual(set(ev.ENFORCEMENT_CODES), day9)
        self.assertEqual(set(ev.ENFORCEMENT_POLICY_ACTION), day9)

    def test_events_module_is_decoupled(self):
        tree = ast.parse(Path(ev.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        forbidden = [m for m in imported if m.startswith(("src", "sklearn", "joblib", "numpy", "pandas"))]
        self.assertEqual(forbidden, [])


if __name__ == "__main__":
    unittest.main()
