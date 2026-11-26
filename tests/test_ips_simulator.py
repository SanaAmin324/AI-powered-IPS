"""Tests for src/security/ips_simulator.py and the Day 9 demo.

Uses the real Day 7 PredictionEngine, the Day 8 policy and the Day 7 fixture.
Source IPs are documentation addresses (192.0.2.0/24, 198.51.100.0/24,
203.0.113.0/24, 2001:db8::/32): the project's CIC-IDS2017 files contain no
source IPs, so these tests check the enforcement mechanism only.
"""

import ast
import contextlib
import hashlib
import io
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.ml.prediction_engine import ModelIntegrityError, PredictionEngine
from src.security import demo_ip_blocking, ips_simulator
from src.security.ip_blocklist import BlocklistConfig, SimulatedBlocklist
from src.security.ips_simulator import Enforcement, SimulatedIPS, outcomes_to_frame
from src.security.threat_assessment import Action, Reason, assess_records
from tests.test_ip_blocklist import START, FakeClock

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "sample_flows.csv"

ATTACKER = "203.0.113.7"
ATTACKER_2 = "203.0.113.8"
HOST = "198.51.100.20"
HOST_V6 = "2001:db8::25"


class SimulatorTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()
        frame = pd.read_csv(FIXTURE)
        cls.features = frame.drop(columns=[c for c in frame.columns if c.startswith("_")])
        decisions = assess_records(cls.engine, cls.features)
        by_action = {}
        for i, decision in enumerate(decisions):
            by_action.setdefault(decision.action, []).append(i)
        cls.block_rows = by_action[Action.BLOCK]
        cls.allow_rows = by_action[Action.ALLOW]
        cls.review_rows = by_action[Action.REVIEW]

    def setUp(self):
        self.clock = FakeClock()
        self.blocklist = SimulatedBlocklist(clock=self.clock)
        self.ips = SimulatedIPS(self.engine, blocklist=self.blocklist)

    def rows(self, *positions):
        return self.features.iloc[list(positions)]

    @property
    def attack(self):
        return self.block_rows[0]

    @property
    def benign(self):
        return self.allow_rows[0]

    @property
    def review(self):
        return self.review_rows[0]


class TestBasicEnforcement(SimulatorTestCase):

    def test_fixture_covers_all_three_policy_decisions(self):
        self.assertTrue(self.block_rows and self.allow_rows and self.review_rows)

    def test_benign_traffic_is_allowed_and_nothing_is_blocked(self):
        [out] = self.ips.process(self.rows(self.benign), [HOST])
        self.assertEqual((out.final_action, out.enforcement), (Action.ALLOW, Enforcement.POLICY_ALLOW))
        self.assertEqual(out.policy_decision.action, Action.ALLOW)
        self.assertFalse(out.policy_wanted_block)
        self.assertEqual(len(self.blocklist), 0)
        self.assertTrue(out.simulated)

    def test_policy_block_creates_a_new_block(self):
        [out] = self.ips.process(self.rows(self.attack), [ATTACKER], record_ids=["flow-1"])
        self.assertEqual((out.final_action, out.enforcement), (Action.BLOCK, Enforcement.NEW_BLOCK))
        self.assertTrue(out.policy_wanted_block)
        entry = self.blocklist.get(ATTACKER)
        self.assertEqual(entry, out.block_entry)
        self.assertEqual((entry.trigger_count, entry.dropped_count, entry.blocked_at), (1, 0, START))
        self.assertEqual(entry.first_trigger["predicted_class"], out.policy_decision.predicted_class)
        self.assertEqual(entry.first_trigger["record_id"], "flow-1")

    def test_policy_review_never_blocks(self):
        for position in self.review_rows:
            [out] = self.ips.process(self.rows(position), [HOST])
            self.assertEqual((out.final_action, out.enforcement),
                             (Action.REVIEW, Enforcement.POLICY_REVIEW))
        self.assertEqual(len(self.blocklist), 0)


class TestRepeatedTraffic(SimulatorTestCase):

    def test_repeated_records_within_one_batch(self):
        first, second = self.ips.process(self.rows(self.attack, self.benign), [ATTACKER, ATTACKER])
        self.assertEqual(first.enforcement, Enforcement.NEW_BLOCK)
        self.assertEqual((second.final_action, second.enforcement),
                         (Action.BLOCK, Enforcement.BLOCKED_BY_EXISTING_RULE))
        self.assertEqual(second.policy_decision.action, Action.ALLOW)   # evidence kept
        self.assertFalse(second.policy_wanted_block)
        self.assertEqual((second.block_entry.trigger_count, second.block_entry.dropped_count), (1, 1))

    def test_repeated_records_across_batches(self):
        self.ips.process(self.rows(self.attack), [ATTACKER])
        self.clock.advance(3600)
        outcomes = self.ips.process(self.rows(self.benign, self.review), [ATTACKER, ATTACKER])
        self.assertEqual([o.enforcement for o in outcomes], [Enforcement.BLOCKED_BY_EXISTING_RULE] * 2)
        self.assertEqual([o.final_action for o in outcomes], [Action.BLOCK] * 2)
        self.assertEqual([o.policy_decision.action for o in outcomes], [Action.ALLOW, Action.REVIEW])
        self.assertEqual(self.blocklist.get(ATTACKER).dropped_count, 2)

    def test_multiple_triggers_give_one_entry(self):
        a, b = self.block_rows[0], self.block_rows[1]
        first, second = self.ips.process(self.rows(a, b), [ATTACKER, ATTACKER])
        self.assertEqual(second.enforcement, Enforcement.BLOCKED_BY_EXISTING_RULE)
        self.assertTrue(second.policy_wanted_block)
        self.assertEqual(len(self.blocklist), 1)
        entry = self.blocklist.get(ATTACKER)
        self.assertEqual((entry.trigger_count, entry.dropped_count), (2, 1))

    def test_repeated_triggers_do_not_extend_expiry(self):
        blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=600), clock=self.clock)
        ips = SimulatedIPS(self.engine, blocklist=blocklist)
        ips.process(self.rows(self.attack), [ATTACKER])
        self.clock.advance(500)
        ips.process(self.rows(self.block_rows[1]), [ATTACKER])
        entry = blocklist.get(ATTACKER)
        self.assertEqual(entry.trigger_count, 2)
        self.assertEqual(entry.expires_at, START + timedelta(seconds=600))
        self.clock.advance(100)                                         # t = 600
        [out] = ips.process(self.rows(self.benign), [ATTACKER])
        self.assertEqual(out.enforcement, Enforcement.POLICY_ALLOW)

    def test_expiry_returns_to_normal_policy_handling(self):
        blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=60), clock=self.clock)
        ips = SimulatedIPS(self.engine, blocklist=blocklist)
        ips.process(self.rows(self.attack), [ATTACKER])
        self.clock.advance(59)
        [still] = ips.process(self.rows(self.benign), [ATTACKER])
        self.assertEqual(still.enforcement, Enforcement.BLOCKED_BY_EXISTING_RULE)
        self.clock.advance(1)
        [after] = ips.process(self.rows(self.benign), [ATTACKER])
        self.assertEqual((after.final_action, after.enforcement), (Action.ALLOW, Enforcement.POLICY_ALLOW))

    def test_different_ips_are_independent(self):
        outcomes = self.ips.process(self.rows(self.attack, self.benign, self.benign),
                                    [ATTACKER, ATTACKER_2, HOST_V6])
        self.assertEqual([o.enforcement for o in outcomes],
                         [Enforcement.NEW_BLOCK, Enforcement.POLICY_ALLOW, Enforcement.POLICY_ALLOW])
        self.assertEqual([e.ip for e in self.blocklist.entries()], [ATTACKER])


class TestAddresses(SimulatorTestCase):

    def test_invalid_or_missing_ip_always_gives_review(self):
        bad_ips = [None, "abc", "", "0.0.0.0", "10.0.0.0/8", "1.2.3.4:80", "fe80::1%eth0",
                   "255.255.255.255", 3232235777]
        for position, expected in ((self.attack, Enforcement.BLOCK_NOT_ENFORCED_INVALID_IP),
                                   (self.benign, Enforcement.NO_VALID_SOURCE_IP),
                                   (self.review, Enforcement.NO_VALID_SOURCE_IP)):
            outcomes = self.ips.process(self.rows(*[position] * len(bad_ips)), bad_ips)
            for out, bad in zip(outcomes, bad_ips):
                self.assertEqual((out.final_action, out.enforcement), (Action.REVIEW, expected), repr(bad))
                self.assertIsNone(out.source_ip)
                self.assertTrue(out.source_ip_error)
                self.assertIsNone(out.block_entry)
        self.assertEqual(len(self.blocklist), 0)

    def test_invalid_ip_never_allows_even_benign_traffic(self):
        [out] = self.ips.process(self.rows(self.benign), [None])
        self.assertEqual(out.policy_decision.action, Action.ALLOW)
        self.assertEqual(out.final_action, Action.REVIEW)

    def test_protected_ip_is_never_blocked(self):
        blocklist = SimulatedBlocklist(BlocklistConfig(protected_networks=("192.0.2.1/32",)),
                                       clock=self.clock)
        ips = SimulatedIPS(self.engine, blocklist=blocklist)
        outcomes = ips.process(self.rows(self.attack, self.attack), ["192.0.2.1", "::ffff:192.0.2.1"])
        for out in outcomes:
            self.assertEqual((out.final_action, out.enforcement),
                             (Action.REVIEW, Enforcement.BLOCK_SUPPRESSED_PROTECTED_IP))
            self.assertTrue(out.policy_wanted_block)
        self.assertEqual(len(blocklist), 0)

    def test_protected_ip_with_benign_traffic_is_allowed(self):
        blocklist = SimulatedBlocklist(BlocklistConfig(protected_networks=("192.0.2.1/32",)),
                                       clock=self.clock)
        [out] = SimulatedIPS(self.engine, blocklist=blocklist).process(self.rows(self.benign), ["192.0.2.1"])
        self.assertEqual(out.enforcement, Enforcement.POLICY_ALLOW)

    def test_ipv4_and_ipv6_mixed_and_equivalent_spellings(self):
        outcomes = self.ips.process(
            self.rows(self.attack, self.benign, self.attack, self.benign),
            ["2001:DB8::25", "2001:db8:0:0::25", "192.0.2.50", "::ffff:192.0.2.50"])
        self.assertEqual([o.source_ip for o in outcomes],
                         ["2001:db8::25", "2001:db8::25", "192.0.2.50", "192.0.2.50"])
        self.assertEqual([o.enforcement for o in outcomes],
                         [Enforcement.NEW_BLOCK, Enforcement.BLOCKED_BY_EXISTING_RULE] * 2)
        self.assertEqual(len(self.blocklist), 2)

    def test_invalid_record_from_blocked_and_unblocked_ip(self):
        bad_record = dict(self.features.iloc[self.benign].to_dict(), **{"Flow Duration": "oops"})
        good = self.features.iloc[self.attack].to_dict()
        outcomes = self.ips.process([good, bad_record, bad_record], [ATTACKER, ATTACKER, HOST])
        self.assertEqual(outcomes[1].policy_decision.primary_reason, Reason.INVALID_INPUT)
        self.assertEqual(outcomes[1].enforcement, Enforcement.BLOCKED_BY_EXISTING_RULE)
        self.assertEqual((outcomes[2].final_action, outcomes[2].enforcement),
                         (Action.REVIEW, Enforcement.POLICY_REVIEW))


class TestModelInputSeparation(SimulatorTestCase):

    def test_engine_receives_exactly_the_77_features_and_no_ip(self):
        records = self.rows(self.attack, self.benign)
        with mock.patch.object(self.engine, "predict", wraps=self.engine.predict) as spy:
            self.ips.process(records, [ATTACKER, HOST_V6])
        self.assertEqual(spy.call_count, 1)
        passed = spy.call_args.args[0]
        self.assertEqual(list(passed.columns), self.engine.feature_columns)
        self.assertEqual(passed.shape[1], 77)
        text = passed.astype(str).to_numpy().ravel().tolist()
        self.assertFalse(any(ip in value for value in text for ip in (ATTACKER, HOST_V6)))
        self.assertEqual(spy.call_args.kwargs, {})

    def test_ip_column_inside_records_is_rejected_by_the_engine(self):
        records = self.rows(self.attack).assign(**{"Source IP": ATTACKER})
        [out] = self.ips.process(records, [ATTACKER])
        self.assertEqual(out.policy_decision.primary_reason, Reason.INVALID_INPUT)
        self.assertIn("Source IP", out.policy_decision.error)
        self.assertEqual(out.enforcement, Enforcement.POLICY_REVIEW)
        self.assertEqual(len(self.blocklist), 0)

    def test_ip_is_kept_in_policy_context_only(self):
        [out] = self.ips.process(self.rows(self.benign), ["2001:DB8::25"], record_ids=["r-9"])
        self.assertEqual(dict(out.policy_decision.context),
                         {"position": 0, "record_id": "r-9", "source_ip": "2001:db8::25"})


class TestRequestValidation(SimulatorTestCase):

    def assertRejectedBeforeInference(self, exception, records, source_ips, **kwargs):
        with mock.patch.object(self.engine, "predict", wraps=self.engine.predict) as spy:
            with self.assertRaises(exception):
                self.ips.process(records, source_ips, **kwargs)
        self.assertEqual(spy.call_count, 0)
        self.assertEqual(len(self.blocklist), 0)

    def test_wrong_ip_count(self):
        self.assertRejectedBeforeInference(ValueError, self.rows(self.attack, self.benign), [ATTACKER])
        self.assertRejectedBeforeInference(ValueError, self.rows(self.attack), [ATTACKER, HOST])
        self.assertRejectedBeforeInference(ValueError, self.features.iloc[self.attack].to_dict(), [])

    def test_wrong_argument_types(self):
        records = self.rows(self.attack)
        for bad in (ATTACKER, None, {ATTACKER}, b"203.0.113.7", 5):
            self.assertRejectedBeforeInference(TypeError, records, bad)
        self.assertRejectedBeforeInference(TypeError, "not records", [ATTACKER])

    def test_record_id_validation(self):
        records = self.rows(self.attack, self.benign)
        self.assertRejectedBeforeInference(ValueError, records, [ATTACKER, HOST], record_ids=["a"])
        self.assertRejectedBeforeInference(TypeError, records, [ATTACKER, HOST], record_ids="ab")
        self.assertRejectedBeforeInference(TypeError, records, [ATTACKER, HOST],
                                           record_ids=["a", bytearray(b"b")])

    def test_constructor_validation(self):
        with self.assertRaises(TypeError):
            SimulatedIPS(self.engine, policy_config={"block": 0.8})
        with self.assertRaises(TypeError):
            SimulatedIPS(self.engine, blocklist=set())

    def test_engine_failure_leaves_blocklist_unchanged(self):
        for error in (ModelIntegrityError("integrity"), TypeError("type"), RuntimeError("bug")):
            with mock.patch.object(self.engine, "predict", side_effect=error):
                with self.assertRaises(type(error)):
                    self.ips.process(self.rows(self.attack), [ATTACKER])
        self.assertEqual(len(self.blocklist), 0)


class TestOrderDeterminismAndSafety(SimulatorTestCase):

    def test_order_and_record_ids_are_preserved(self):
        positions = [self.benign, self.attack, self.review, self.benign]
        ids = ["r-4", 17, ("flow", 3), None]
        ips_list = [HOST, ATTACKER, HOST_V6, "198.51.100.99"]
        outcomes = self.ips.process(self.rows(*positions), ips_list, record_ids=ids)
        self.assertEqual([o.position for o in outcomes], [0, 1, 2, 3])
        self.assertEqual([o.record_id for o in outcomes], ids)
        self.assertEqual([o.source_ip for o in outcomes], ips_list)
        self.assertEqual([o.policy_decision.context["record_id"] for o in outcomes], ids)

    def test_same_inputs_give_identical_outcomes(self):
        def run():
            ips = SimulatedIPS(self.engine, blocklist=SimulatedBlocklist(clock=FakeClock()))
            return [o.to_dict() for o in ips.process(
                self.rows(self.attack, self.benign, self.review), [ATTACKER, ATTACKER, None])]
        self.assertEqual(run(), run())

    def test_outcomes_are_read_only_and_convert_to_a_frame(self):
        [out] = self.ips.process(self.rows(self.attack), [ATTACKER])
        with self.assertRaises(Exception):
            out.final_action = Action.ALLOW
        frame = outcomes_to_frame([out])
        self.assertEqual(frame.loc[0, "enforcement"], Enforcement.NEW_BLOCK)
        self.assertEqual(frame.loc[0, "policy_action"], "BLOCK")
        self.assertTrue(frame.loc[0, "simulated"])

    def test_no_model_fitting_and_no_artifact_changes(self):
        protected = [ROOT / p for p in (
            "models/multiclass_rf_pipeline_v1.joblib", "models/model_metadata_v1.json",
            "src/ml/prediction_engine.py", "src/security/threat_assessment.py",
            "src/security/evaluate_policy.py")]
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
        refuse = mock.Mock(side_effect=AssertionError("fit() must not be called"))
        with mock.patch.object(Pipeline, "fit", refuse), \
             mock.patch.object(SimpleImputer, "fit", refuse), \
             mock.patch.object(RandomForestClassifier, "fit", refuse):
            self.ips.process(self.features, [HOST] * len(self.features))
        refuse.assert_not_called()
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected})

    def test_simulator_and_demo_make_no_system_or_network_calls(self):
        forbidden = {"socket", "subprocess", "os", "winreg", "ctypes", "requests",
                     "urllib", "http", "shutil", "sqlite3", "multiprocessing"}
        for module in (ips_simulator, demo_ip_blocking):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertEqual(imported & forbidden, set(), module.__name__)


class TickingClock(FakeClock):
    """Moves forward one second EVERY time it is read (worst case for races)."""

    def __init__(self, start=START):
        super().__init__(start)
        self.reads = 0

    def __call__(self):
        self.reads += 1
        current = self.current
        self.current += timedelta(seconds=1)
        return current


class FailingClock(FakeClock):
    """Raises on the n-th read, to simulate an unexpected enforcement error."""

    def __init__(self, fail_on_read):
        super().__init__()
        self.reads = 0
        self.fail_on_read = fail_on_read

    def __call__(self):
        self.reads += 1
        if self.reads == self.fail_on_read:
            raise RuntimeError("unexpected failure during enforcement")
        return self.current


class TestEnforcementReliability(SimulatorTestCase):
    """Fixes for the Day 9 audit: one timestamp per record, all-or-nothing batches."""

    def test_expiry_race_no_longer_aborts_the_batch(self):
        # Previously: block expired between is_blocked() and record_drop() -> LookupError
        clock = TickingClock()
        blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=2), clock=clock)
        outcomes = SimulatedIPS(self.engine, blocklist=blocklist).process(
            self.rows(self.attack, self.benign, self.benign), [ATTACKER] * 3)
        # one clock read per record: t=0 block (expires t=2), t=1 dropped, t=2 expired
        self.assertEqual([o.enforcement for o in outcomes],
                         [Enforcement.NEW_BLOCK, Enforcement.BLOCKED_BY_EXISTING_RULE,
                          Enforcement.POLICY_ALLOW])
        self.assertEqual(clock.reads, 3)

    def test_one_clock_read_per_record_with_a_valid_ip(self):
        clock = TickingClock()
        ips = SimulatedIPS(self.engine, blocklist=SimulatedBlocklist(clock=clock))
        ips.process(self.rows(self.attack, self.benign, self.review, self.attack),
                    [ATTACKER, ATTACKER, None, HOST])
        self.assertEqual(clock.reads, 3)        # the record without a valid IP needs no clock

    def test_block_expiring_exactly_at_the_record_time(self):
        blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=60), clock=self.clock)
        ips = SimulatedIPS(self.engine, blocklist=blocklist)
        ips.process(self.rows(self.attack), [ATTACKER])
        self.clock.advance(60)                                   # exactly expires_at
        benign, attack = ips.process(self.rows(self.benign, self.attack), [ATTACKER, ATTACKER])
        self.assertEqual(benign.enforcement, Enforcement.POLICY_ALLOW)
        self.assertEqual(attack.enforcement, Enforcement.NEW_BLOCK)
        self.assertEqual(attack.block_entry.blocked_at, START + timedelta(seconds=60))

    def test_failure_during_enforcement_leaves_the_blocklist_unchanged(self):
        # Clock read 1 = pre-existing block; 2 = record 1 (new block in the working
        # copy); 3 = record 2 (drop in the working copy); 4 = record 3 fails.
        clock = FailingClock(fail_on_read=4)
        blocklist = SimulatedBlocklist(clock=clock)
        blocklist.block(ATTACKER_2, trigger={"n": 0})
        before = blocklist._entries.copy()
        ips = SimulatedIPS(self.engine, blocklist=blocklist)
        with self.assertRaises(RuntimeError):
            ips.process(self.rows(self.attack, self.benign, self.benign),
                        [ATTACKER, ATTACKER_2, HOST])
        self.assertEqual(clock.reads, 4)
        self.assertEqual(blocklist._entries, before)                  # nothing published
        clock.fail_on_read = None
        self.assertFalse(blocklist.is_blocked(ATTACKER))
        self.assertEqual(blocklist.get(ATTACKER_2).dropped_count, 0)

    def test_failure_in_a_later_record_after_temporary_changes(self):
        blocklist = SimulatedBlocklist(clock=self.clock)
        ips = SimulatedIPS(self.engine, blocklist=blocklist)
        real_apply = SimulatedBlocklist.apply_record
        calls = {"n": 0}

        def flaky(self_, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("boom")
            return real_apply(self_, *args, **kwargs)

        with mock.patch.object(SimulatedBlocklist, "apply_record", flaky):
            with self.assertRaises(RuntimeError):
                ips.process(self.rows(self.attack, self.attack, self.benign),
                            [ATTACKER, HOST_V6, HOST])
        self.assertEqual(len(blocklist), 0)

    def test_successful_batch_publishes_everything_in_order(self):
        blocklist_object = self.blocklist
        outcomes = self.ips.process(
            self.rows(self.attack, self.benign, self.attack, self.block_rows[1]),
            [ATTACKER, ATTACKER, HOST_V6, ATTACKER])
        self.assertIs(self.ips.blocklist, blocklist_object)          # same object, updated
        self.assertEqual([o.enforcement for o in outcomes],
                         [Enforcement.NEW_BLOCK, Enforcement.BLOCKED_BY_EXISTING_RULE,
                          Enforcement.NEW_BLOCK, Enforcement.BLOCKED_BY_EXISTING_RULE])
        self.assertEqual({e.ip for e in self.blocklist.entries()}, {ATTACKER, HOST_V6})
        entry = self.blocklist.get(ATTACKER)
        self.assertEqual((entry.trigger_count, entry.dropped_count), (2, 2))

    def test_repeat_trigger_uses_one_time_and_never_extends_expiry(self):
        blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=600), clock=self.clock)
        ips = SimulatedIPS(self.engine, blocklist=blocklist)
        ips.process(self.rows(self.attack), [ATTACKER])
        self.clock.advance(250)
        [out] = ips.process(self.rows(self.block_rows[1]), [ATTACKER])
        entry = out.block_entry
        self.assertEqual(out.enforcement, Enforcement.BLOCKED_BY_EXISTING_RULE)
        self.assertEqual((entry.trigger_count, entry.dropped_count), (2, 1))
        self.assertEqual(entry.last_triggered_at, START + timedelta(seconds=250))
        self.assertEqual(entry.last_dropped_at, entry.last_triggered_at)       # same instant
        self.assertEqual(entry.blocked_at, START)
        self.assertEqual(entry.expires_at, START + timedelta(seconds=600))


class TestDemo(unittest.TestCase):

    def test_demo_runs_and_explains_the_simulation(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            demo_ip_blocking.main()
        text = output.getvalue()
        for expected in ("SIMULATION", "NEW_BLOCK", "BLOCKED_BY_EXISTING_RULE", "POLICY_ALLOW",
                         "NO_VALID_SOURCE_IP", "BLOCK_SUPPRESSED_PROTECTED_IP", "203.0.113.7",
                         "no source IP addresses"):
            self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
