"""Tests for src/security/ip_blocklist.py (Day 9). No model is needed.

All addresses are documentation addresses (192.0.2.0/24, 198.51.100.0/24,
203.0.113.0/24, 2001:db8::/32) or standard special addresses.
"""

import ast
import dataclasses
import ipaddress
import math
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.security import ip_blocklist as ib
from src.security.ip_blocklist import (BlocklistConfig, BlockEntry, InvalidIPError,
                                       ProtectedIPError, SimulatedBlocklist,
                                       canonical_ip, normalize_ip)

START = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class FakeClock:
    """A clock the test moves forward by hand (no sleeping)."""

    def __init__(self, start=START):
        self.current = start

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += timedelta(seconds=seconds)


class TestNormalizeIP(unittest.TestCase):

    def test_ipv4_is_accepted(self):
        self.assertEqual(canonical_ip("192.0.2.10"), "192.0.2.10")
        self.assertEqual(canonical_ip("  203.0.113.7 \n"), "203.0.113.7")
        self.assertIsInstance(normalize_ip("198.51.100.1"), ipaddress.IPv4Address)

    def test_ipv6_is_accepted_and_shortened(self):
        for spelling in ("2001:DB8::5", "2001:db8:0:0:0:0:0:5", "2001:0db8::0005", "2001:db8::0:5"):
            self.assertEqual(canonical_ip(spelling), "2001:db8::5", spelling)

    def test_ipv4_written_as_ipv6_becomes_ipv4(self):
        self.assertEqual(canonical_ip("::ffff:192.0.2.1"), "192.0.2.1")
        self.assertEqual(canonical_ip(ipaddress.ip_address("::ffff:c000:201")), "192.0.2.1")

    def test_address_objects_are_accepted(self):
        self.assertEqual(canonical_ip(ipaddress.IPv4Address("192.0.2.9")), "192.0.2.9")
        self.assertEqual(canonical_ip(ipaddress.IPv6Address("2001:db8::9")), "2001:db8::9")

    def test_private_and_loopback_are_allowed(self):
        for address in ("10.0.0.1", "192.168.10.50", "172.16.0.1", "127.0.0.1", "::1", "fd00::1"):
            self.assertEqual(canonical_ip(address), str(ipaddress.ip_address(address)))

    def test_malformed_addresses_are_rejected(self):
        for bad in ("999.1.1.1", "abc", "1.2.3", "1.2.3.4.5", "192.0.2.", "2001:db8:::1",
                    "2001:db8::g", "", "   ", "010.0.0.1", "[2001:db8::1]"):
            with self.assertRaises(InvalidIPError, msg=repr(bad)):
                normalize_ip(bad)

    def test_ranges_ports_and_zones_are_rejected(self):
        for bad in ("10.0.0.0/8", "192.0.2.10/32", "2001:db8::/32", "1.2.3.4:80",
                    "[2001:db8::1]:443", "fe80::1%eth0", "fe80::1%12"):
            with self.assertRaises(InvalidIPError, msg=repr(bad)):
                normalize_ip(bad)
        with self.assertRaises(InvalidIPError):
            normalize_ip(ipaddress.IPv6Address("fe80::1%eth0"))

    def test_non_sender_addresses_are_rejected(self):
        for bad in ("0.0.0.0", "::", "224.0.0.1", "239.255.255.250", "ff02::1",
                    "255.255.255.255", "::ffff:0.0.0.0"):
            with self.assertRaises(InvalidIPError, msg=repr(bad)):
                normalize_ip(bad)

    def test_unsupported_types_are_rejected(self):
        for bad in (None, 3232235777, 1.5, True, b"192.0.2.1", ["192.0.2.1"],
                    ipaddress.ip_network("192.0.2.0/24")):
            with self.assertRaises(InvalidIPError, msg=repr(bad)):
                normalize_ip(bad)

    def test_invalid_ip_error_is_a_value_error(self):
        self.assertTrue(issubclass(InvalidIPError, ValueError))


class TestBlocklistConfig(unittest.TestCase):

    def test_defaults(self):
        config = BlocklistConfig()
        self.assertIsNone(config.block_duration_seconds)
        self.assertEqual(config.protected_networks, ())

    def test_protected_networks_are_parsed(self):
        config = BlocklistConfig(protected_networks=["192.0.2.0/28", "2001:db8:ffff::/48", "198.51.100.1"])
        self.assertEqual(config.protected_networks, (
            ipaddress.ip_network("192.0.2.0/28"), ipaddress.ip_network("2001:db8:ffff::/48"),
            ipaddress.ip_network("198.51.100.1/32")))
        self.assertTrue(config.is_protected(normalize_ip("192.0.2.5")))
        self.assertTrue(config.is_protected(normalize_ip("2001:db8:ffff::9")))
        self.assertFalse(config.is_protected(normalize_ip("192.0.2.200")))

    def test_invalid_configurations_are_rejected(self):
        bad_settings = [
            dict(block_duration_seconds=0), dict(block_duration_seconds=-5),
            dict(block_duration_seconds=math.nan), dict(block_duration_seconds=math.inf),
            dict(block_duration_seconds="60"), dict(block_duration_seconds=True),
            dict(protected_networks="192.0.2.0/24"),            # a single string
            dict(protected_networks=["192.0.2.5/24"]),          # host bits set
            dict(protected_networks=["not a network"]),
            dict(protected_networks=[""]), dict(protected_networks=[42]),
            dict(protected_networks=None),
        ]
        for settings in bad_settings:
            with self.assertRaises(ValueError, msg=str(settings)):
                BlocklistConfig(**settings)

    def test_config_is_read_only(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            BlocklistConfig().block_duration_seconds = 10


class TestPermanentBlocks(unittest.TestCase):

    def setUp(self):
        self.clock = FakeClock()
        self.blocklist = SimulatedBlocklist(clock=self.clock)

    def test_new_block(self):
        self.assertFalse(self.blocklist.is_blocked("203.0.113.7"))
        result = self.blocklist.block("203.0.113.7", trigger={"predicted_class": "DoS Hulk"})
        self.assertTrue(result.created)
        entry = result.entry
        self.assertEqual((entry.ip, entry.blocked_at, entry.expires_at, entry.trigger_count),
                         ("203.0.113.7", START, None, 1))
        self.assertEqual(entry.first_trigger["predicted_class"], "DoS Hulk")
        self.assertTrue(self.blocklist.is_blocked("203.0.113.7"))
        self.assertIn("203.0.113.7", self.blocklist)
        self.assertEqual(len(self.blocklist), 1)

    def test_permanent_block_never_expires(self):
        self.blocklist.block("203.0.113.7")
        self.clock.advance(10 * 365 * 24 * 3600)
        self.assertTrue(self.blocklist.is_blocked("203.0.113.7"))

    def test_duplicate_and_equivalent_spellings_give_one_entry(self):
        self.blocklist.block("2001:db8::5", trigger={"n": 1})
        self.clock.advance(30)
        result = self.blocklist.block("2001:DB8:0:0::5", trigger={"n": 2})
        self.assertFalse(result.created)
        self.assertEqual(len(self.blocklist), 1)
        entry = self.blocklist.get("2001:0db8::0005")
        self.assertEqual((entry.trigger_count, entry.blocked_at), (2, START))
        self.assertEqual(entry.last_triggered_at, START + timedelta(seconds=30))
        self.assertEqual(entry.first_trigger["n"], 1)       # first trigger kept

    def test_ipv4_mapped_spelling_matches_ipv4(self):
        self.blocklist.block("192.0.2.1")
        self.assertTrue(self.blocklist.is_blocked("::ffff:192.0.2.1"))

    def test_different_ips_are_independent(self):
        self.blocklist.block("203.0.113.7")
        for other in ("203.0.113.8", "198.51.100.7", "2001:db8::7"):
            self.assertFalse(self.blocklist.is_blocked(other), other)

    def test_invalid_ip_is_never_added(self):
        for bad in ("abc", None, "0.0.0.0", "10.0.0.0/8"):
            with self.assertRaises(InvalidIPError):
                self.blocklist.block(bad)
        self.assertEqual(len(self.blocklist), 0)
        self.assertNotIn("abc", self.blocklist)

    def test_record_drop_counts_dropped_records(self):
        self.blocklist.block("203.0.113.7")
        self.clock.advance(5)
        self.blocklist.record_drop("203.0.113.7")
        entry = self.blocklist.record_drop("203.0.113.7")
        self.assertEqual((entry.dropped_count, entry.trigger_count), (2, 1))
        self.assertEqual(entry.last_dropped_at, START + timedelta(seconds=5))
        with self.assertRaises(LookupError):
            self.blocklist.record_drop("198.51.100.1")


class TestUnblock(unittest.TestCase):

    def test_manual_unblock(self):
        blocklist = SimulatedBlocklist(clock=FakeClock())
        blocklist.block("203.0.113.7")
        self.assertTrue(blocklist.unblock("203.0.113.7"))
        self.assertFalse(blocklist.is_blocked("203.0.113.7"))
        self.assertEqual(len(blocklist), 0)

    def test_unblocking_an_unlisted_ip_is_reported(self):
        blocklist = SimulatedBlocklist(clock=FakeClock())
        self.assertFalse(blocklist.unblock("203.0.113.7"))
        with self.assertRaises(InvalidIPError):
            blocklist.unblock("not an ip")

    def test_block_after_unblock_starts_fresh(self):
        clock = FakeClock()
        blocklist = SimulatedBlocklist(clock=clock)
        blocklist.block("203.0.113.7")
        blocklist.block("203.0.113.7")
        blocklist.unblock("203.0.113.7")
        clock.advance(60)
        result = blocklist.block("203.0.113.7")
        self.assertTrue(result.created)
        self.assertEqual((result.entry.trigger_count, result.entry.blocked_at),
                         (1, START + timedelta(seconds=60)))


class TestExpiry(unittest.TestCase):

    def setUp(self):
        self.clock = FakeClock()
        self.blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=300),
                                            clock=self.clock)
        self.blocklist.block("198.51.100.20")

    def test_expiry_time_is_set(self):
        self.assertEqual(self.blocklist.get("198.51.100.20").expires_at,
                         START + timedelta(seconds=300))

    def test_expiry_boundaries(self):
        self.clock.advance(299.999)
        self.assertTrue(self.blocklist.is_blocked("198.51.100.20"))    # just before
        self.clock.advance(0.001)
        self.assertFalse(self.blocklist.is_blocked("198.51.100.20"))   # exactly at expiry
        self.assertEqual(len(self.blocklist), 0)

    def test_repeated_block_does_not_extend_expiry(self):
        self.clock.advance(200)
        result = self.blocklist.block("198.51.100.20")
        self.assertFalse(result.created)
        self.assertEqual(result.entry.trigger_count, 2)
        self.assertEqual(result.entry.expires_at, START + timedelta(seconds=300))
        self.clock.advance(100)                                       # t = 300
        self.assertFalse(self.blocklist.is_blocked("198.51.100.20"))

    def test_block_after_expiry_creates_a_new_entry(self):
        self.clock.advance(400)
        result = self.blocklist.block("198.51.100.20")
        self.assertTrue(result.created)
        self.assertEqual(result.entry.trigger_count, 1)
        self.assertEqual(result.entry.expires_at, START + timedelta(seconds=700))

    def test_record_drop_after_expiry_fails(self):
        self.clock.advance(300)
        with self.assertRaises(LookupError):
            self.blocklist.record_drop("198.51.100.20")


class TestProtectedNetworks(unittest.TestCase):

    def test_protected_ip_cannot_be_blocked(self):
        blocklist = SimulatedBlocklist(
            BlocklistConfig(protected_networks=("192.0.2.1/32", "2001:db8:ffff::/48")),
            clock=FakeClock())
        for protected in ("192.0.2.1", "::ffff:192.0.2.1", "2001:db8:ffff::abcd"):
            self.assertTrue(blocklist.is_protected(protected))
            with self.assertRaises(ProtectedIPError, msg=protected):
                blocklist.block(protected)
        self.assertEqual(len(blocklist), 0)
        self.assertTrue(blocklist.block("192.0.2.2").created)      # neighbour is not protected

    def test_empty_by_default(self):
        blocklist = SimulatedBlocklist(clock=FakeClock())
        self.assertFalse(blocklist.is_protected("192.0.2.1"))


class TestFrozenEntries(unittest.TestCase):

    def test_entries_cannot_be_changed_from_outside(self):
        blocklist = SimulatedBlocklist(clock=FakeClock())
        blocklist.block("203.0.113.7", trigger={"predicted_class": "DoS Hulk", "details": {"k": [1]}})
        entry = blocklist.entries()[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.trigger_count = 99
        with self.assertRaises(TypeError):
            entry.first_trigger["predicted_class"] = "BENIGN"
        with self.assertRaises(AttributeError):
            entry.first_trigger["details"]["k"].append(2)
        self.assertEqual(blocklist.get("203.0.113.7").trigger_count, 1)

    def test_trigger_details_must_be_immutable_values(self):
        blocklist = SimulatedBlocklist(clock=FakeClock())
        with self.assertRaises(TypeError):
            blocklist.block("203.0.113.7", trigger={"bad": bytearray(b"x")})
        self.assertEqual(len(blocklist), 0)

    def test_entries_are_sorted_oldest_first(self):
        clock = FakeClock()
        blocklist = SimulatedBlocklist(clock=clock)
        blocklist.block("203.0.113.9")
        clock.advance(1)
        blocklist.block("198.51.100.1")
        self.assertEqual([e.ip for e in blocklist.entries()], ["203.0.113.9", "198.51.100.1"])

    def test_to_dict(self):
        blocklist = SimulatedBlocklist(clock=FakeClock())
        entry = blocklist.block("203.0.113.7", trigger={"predicted_class": "DoS Hulk"}).entry
        self.assertEqual(entry.to_dict()["first_trigger"], {"predicted_class": "DoS Hulk"})
        self.assertIsInstance(entry, BlockEntry)


class TestClockAndTypes(unittest.TestCase):

    def test_clock_must_return_aware_datetime(self):
        naive = SimulatedBlocklist(clock=lambda: datetime(2026, 1, 1))
        with self.assertRaises(ValueError):
            naive.is_blocked("192.0.2.1")
        with self.assertRaises(TypeError):
            SimulatedBlocklist(clock="not callable")
        with self.assertRaises(TypeError):
            SimulatedBlocklist(config={"block_duration_seconds": 5})

    def test_default_clock_is_utc(self):
        blocklist = SimulatedBlocklist()
        entry = blocklist.block("192.0.2.77").entry
        self.assertEqual(entry.blocked_at.utcoffset(), timedelta(0))


class CountingClock(FakeClock):
    """Fake clock that also counts how often it is read."""

    def __init__(self, start=START):
        super().__init__(start)
        self.reads = 0

    def __call__(self):
        self.reads += 1
        return self.current


class TestApplyRecord(unittest.TestCase):
    """One record's blocklist work, done atomically at a single time."""

    def setUp(self):
        self.clock = CountingClock()
        self.blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=100,
                                                            protected_networks=("192.0.2.1/32",)),
                                            clock=self.clock)

    def test_all_four_statuses(self):
        r = self.blocklist.apply_record("203.0.113.7", wants_block=False)
        self.assertEqual((r.status, r.entry), (ib.RecordStatus.NOT_BLOCKED, None))
        r = self.blocklist.apply_record("192.0.2.1", wants_block=True)
        self.assertEqual((r.status, r.entry), (ib.RecordStatus.PROTECTED, None))
        r = self.blocklist.apply_record("203.0.113.7", wants_block=True, trigger={"n": 1})
        self.assertEqual(r.status, ib.RecordStatus.NEW_BLOCK)
        self.assertEqual((r.entry.trigger_count, r.entry.dropped_count), (1, 0))
        r = self.blocklist.apply_record("203.0.113.7", wants_block=False)
        self.assertEqual(r.status, ib.RecordStatus.ALREADY_BLOCKED)
        self.assertEqual((r.entry.trigger_count, r.entry.dropped_count), (1, 1))
        self.assertEqual(len(self.blocklist), 1)

    def test_reads_the_clock_exactly_once_or_not_at_all(self):
        self.blocklist.apply_record("203.0.113.7", wants_block=True)
        self.assertEqual(self.clock.reads, 1)
        self.blocklist.apply_record("203.0.113.7", wants_block=True, now=START)
        self.assertEqual(self.clock.reads, 1)               # explicit `now`: no clock read

    def test_repeat_block_counts_trigger_and_drop_at_the_same_time(self):
        self.blocklist.apply_record("203.0.113.7", wants_block=True, now=START)
        later = START + timedelta(seconds=40)
        entry = self.blocklist.apply_record("203.0.113.7", wants_block=True, now=later).entry
        self.assertEqual((entry.trigger_count, entry.dropped_count), (2, 1))
        self.assertEqual(entry.last_triggered_at, later)
        self.assertEqual(entry.last_dropped_at, later)
        self.assertEqual(entry.blocked_at, START)                              # unchanged
        self.assertEqual(entry.expires_at, START + timedelta(seconds=100))      # not extended

    def test_expiry_boundary_uses_the_given_time(self):
        self.blocklist.apply_record("203.0.113.7", wants_block=True, now=START)
        before = START + timedelta(seconds=100) - timedelta(microseconds=1)
        self.assertEqual(self.blocklist.apply_record("203.0.113.7", False, now=before).status,
                         ib.RecordStatus.ALREADY_BLOCKED)
        at = START + timedelta(seconds=100)
        self.assertEqual(self.blocklist.apply_record("203.0.113.7", False, now=at).status,
                         ib.RecordStatus.NOT_BLOCKED)
        result = self.blocklist.apply_record("203.0.113.7", True, now=at)
        self.assertEqual((result.status, result.entry.blocked_at), (ib.RecordStatus.NEW_BLOCK, at))

    def test_invalid_inputs_leave_the_blocklist_unchanged(self):
        with self.assertRaises(InvalidIPError):
            self.blocklist.apply_record("not an ip", wants_block=True)
        with self.assertRaises(TypeError):
            self.blocklist.apply_record("203.0.113.7", wants_block="yes")
        with self.assertRaises(ValueError):
            self.blocklist.apply_record("203.0.113.7", True, now=datetime(2026, 1, 1))  # naive
        self.assertEqual(len(self.blocklist), 0)

    def test_explicit_now_on_query_methods(self):
        self.blocklist.block("203.0.113.7", now=START)
        expired = START + timedelta(seconds=100)
        self.assertTrue(self.blocklist.is_blocked("203.0.113.7", now=START))
        self.assertIsNone(self.blocklist.get("203.0.113.7", now=expired))
        self.assertEqual(self.blocklist.entries(now=expired), ())
        with self.assertRaises(ValueError):
            self.blocklist.is_blocked("203.0.113.7", now="2026-01-01")


class TestTransaction(unittest.TestCase):
    """All-or-nothing changes: published only when the block succeeds."""

    def setUp(self):
        self.clock = FakeClock()
        self.blocklist = SimulatedBlocklist(clock=self.clock)
        self.blocklist.block("198.51.100.1", trigger={"n": 0})
        self.before = self.blocklist.entries()

    def test_successful_transaction_publishes_all_changes(self):
        with self.blocklist.transaction() as working:
            working.block("203.0.113.7")
            working.apply_record("198.51.100.1", wants_block=True)
            self.assertFalse(self.blocklist.is_blocked("203.0.113.7"))   # not visible yet
            self.assertTrue(working.is_blocked("203.0.113.7"))           # visible inside
        self.assertTrue(self.blocklist.is_blocked("203.0.113.7"))
        entry = self.blocklist.get("198.51.100.1")
        self.assertEqual((entry.trigger_count, entry.dropped_count), (2, 1))

    def test_failed_transaction_leaves_the_blocklist_unchanged(self):
        with self.assertRaises(RuntimeError):
            with self.blocklist.transaction() as working:
                working.block("203.0.113.7")
                working.apply_record("198.51.100.1", wants_block=True)
                working.unblock("198.51.100.1")
                raise RuntimeError("failure after several changes")
        self.assertEqual(self.blocklist.entries(), self.before)
        self.assertFalse(self.blocklist.is_blocked("203.0.113.7"))

    def test_working_copy_shares_config_and_clock(self):
        blocklist = SimulatedBlocklist(BlocklistConfig(block_duration_seconds=30), clock=self.clock)
        with blocklist.transaction() as working:
            self.assertIs(working.config, blocklist.config)
            entry = working.block("203.0.113.9").entry
        self.assertEqual(entry.expires_at, START + timedelta(seconds=30))


class TestNoRealBlocking(unittest.TestCase):

    def test_module_makes_no_system_or_network_calls(self):
        tree = ast.parse(Path(ib.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = {"socket", "subprocess", "os", "winreg", "ctypes", "requests",
                     "urllib", "http", "shutil", "sqlite3", "multiprocessing"}
        self.assertEqual(imported & forbidden, set())


if __name__ == "__main__":
    unittest.main()
