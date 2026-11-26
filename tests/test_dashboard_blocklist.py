"""Streamlit AppTest tests for the IP Blocklist page (Day 11, stage 4).

Blocklists are prepared with the existing Day 9 API before the page runs.
While the page runs, prediction, IPS processing, model fitting and all
OS/network entry points are patched to fail.
"""

import hashlib
import socket
import subprocess
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from dashboard import services as sv
from src.ml.prediction_engine import DEFAULT_MODEL_PATH, PredictionEngine, sha256_of_file
from src.security.ip_blocklist import BlocklistConfig
from src.security.ips_simulator import Enforcement, SimulatedIPS
from tests.test_ip_blocklist import START, FakeClock

ROOT = Path(__file__).resolve().parents[1]
_FRAME = pd.read_csv(ROOT / "tests" / "fixtures" / "sample_flows.csv")
FEATURES = _FRAME.drop(columns=[c for c in _FRAME.columns if c.startswith("_")])
TRIGGER = {"predicted_class": "DoS Hulk", "malicious_score": 0.97, "primary_reason": "ATTACK_HIGH_MALICIOUS_SCORE",
           "policy_version": "v1", "position": 3, "record_id": "flow-3"}


def csv_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def blocklist_page():
    from dashboard.app import get_engine, init_session_state
    from dashboard.pages import ip_blocklist
    init_session_state(get_engine())
    ip_blocklist.render()


def traffic_page():
    from dashboard.app import get_engine, init_session_state
    from dashboard.pages import traffic_analysis
    init_session_state(get_engine())
    traffic_analysis.render()


class BlocklistPageTestCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = PredictionEngine()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "events.db"
        self.clock = FakeClock()
        self.ips = sv.create_session_ips(self.engine, clock=self.clock)
        self.refuse = mock.Mock(side_effect=AssertionError("must not be called by the blocklist page"))

    def tearDown(self):
        self.tmp.cleanup()

    def guarded(self):
        """Patches that make any prediction, processing, fitting, process launch or outbound
        network call fail. (socket.socket itself is not patched: Streamlit's AppTest event
        loop creates a local in-process socketpair on Windows. Outbound connections and DNS
        go through create_connection / getaddrinfo, which are patched.)"""
        return [mock.patch.object(SimulatedIPS, "process", self.refuse),
                mock.patch.object(PredictionEngine, "predict", self.refuse),
                mock.patch.object(Pipeline, "fit", self.refuse),
                mock.patch.object(SimpleImputer, "fit", self.refuse),
                mock.patch.object(RandomForestClassifier, "fit", self.refuse),
                mock.patch.object(subprocess, "Popen", self.refuse),
                mock.patch.object(socket, "create_connection", self.refuse),
                mock.patch.object(socket, "getaddrinfo", self.refuse),
                mock.patch("os.system", self.refuse)]

    def start_page(self, ips=None):
        self.app = AppTest.from_function(blocklist_page, default_timeout=60)
        self.app.session_state["db_path"] = str(self.db)
        self.app.session_state["ips"] = ips or self.ips
        self.rerun()
        return self.app

    def rerun(self, element=None):
        patches = self.guarded()
        for patch in patches:
            patch.start()
        try:
            (element or self.app).run()
        finally:
            for patch in patches:
                patch.stop()
        self.refuse.assert_not_called()
        self.assertEqual(len(self.app.exception), 0, [e.value for e in self.app.exception])

    def metrics(self):
        return {m.label: m.value for m in self.app.metric}

    def text(self, kind):
        return " ".join(element.value for element in getattr(self.app, kind))

    def table(self):
        return next(d.value for d in self.app.dataframe if "IP address" in d.value.columns)

    def populate(self):
        self.ips.blocklist.block("203.0.113.7", trigger=TRIGGER)
        self.ips.blocklist.block("203.0.113.7", trigger=TRIGGER)          # second trigger
        self.ips.blocklist.record_drop("203.0.113.7")
        self.clock.advance(5)
        self.ips.blocklist.block("198.51.100.20", trigger=dict(TRIGGER, primary_reason="OTHER_REASON"))
        self.clock.advance(5)
        self.ips.blocklist.block("2001:db8::bad", trigger=TRIGGER)


class TestRendering(BlocklistPageTestCase):

    def test_empty_blocklist(self):
        self.start_page()
        self.assertEqual(self.app.title[0].value, "IP Blocklist")
        self.assertIn("Session-only **simulated** IP blocklist", self.text("caption"))
        self.assertIn("No real network traffic is blocked", self.text("warning"))
        self.assertIn("No IPs are currently blocked", self.text("info"))
        self.assertEqual(self.metrics()["Active blocked IPs"], "0")
        self.assertEqual(len(self.app.button), 0)
        self.assertIn("There is nothing to unblock.", self.text("caption"))

    def test_populated_ipv4_and_ipv6_entries_and_metrics(self):
        self.populate()
        self.start_page()
        values = self.metrics()
        self.assertEqual(values["Active blocked IPs"], "3")
        self.assertEqual((values["IPv4 entries"], values["IPv6 entries"]), ("2", "1"))
        self.assertEqual(values["Block triggers (total)"], "4")
        self.assertEqual(values["Records dropped by rules"], "1")
        self.assertEqual((values["Permanent entries"], values["Expiring entries"]), ("3", "0"))
        table = self.table()
        self.assertEqual(table["IP address"].tolist(), ["203.0.113.7 (documentation / synthetic)",
                                                        "198.51.100.20 (documentation / synthetic)",
                                                        "2001:db8::bad (documentation / synthetic)"])
        self.assertEqual(table["Version"].tolist(), ["IPv4", "IPv4", "IPv6"])
        self.assertEqual(table["First blocked"].tolist()[0], "2026-01-01 12:00:00 UTC")
        self.assertEqual(set(table["Expires"]), {"never (until unblocked)"})
        self.assertEqual(table["Triggers"].tolist(), [2, 1, 1])
        self.assertTrue(table["Active"].all())

    def test_entries_from_real_processing(self):
        processed = sv.process_batch(self.ips, sv.validate_csv(csv_bytes(FEATURES), self.engine.feature_columns,
                                                               synthetic_ip_mode="single"))
        self.start_page()
        entry = self.ips.blocklist.get("192.0.2.10")
        self.assertEqual(self.metrics()["Block triggers (total)"], str(entry.trigger_count))
        self.assertEqual(self.metrics()["Records dropped by rules"], str(entry.dropped_count))
        first = next(o for o in processed.outcomes if o.enforcement == Enforcement.NEW_BLOCK)
        self.assertEqual(self.table()["Block reason (first trigger)"].tolist(),
                         [first.policy_decision.primary_reason])


class TestFilteringAndDetails(BlocklistPageTestCase):

    def setUp(self):
        super().setUp()
        self.populate()
        self.start_page()

    def test_search_filter(self):
        self.rerun(self.app.text_input(key="bl_search").input("198.51"))
        self.assertEqual(len(self.table()), 1)
        self.assertIn("1 of 3 shown", self.text("markdown"))
        self.rerun(self.app.text_input(key="bl_search").input("10.0.0"))
        self.assertIn("No blocklist entries match", self.text("info"))
        self.assertEqual(len(self.ips.blocklist), 3)                       # display only

    def test_version_filter(self):
        self.rerun(self.app.selectbox(key="bl_version").set_value("IPv6"))
        self.assertEqual(self.table()["Version"].tolist(), ["IPv6"])
        self.rerun(self.app.selectbox(key="bl_version").set_value("IPv4"))
        self.assertEqual(len(self.table()), 2)

    def test_reason_filter(self):
        self.rerun(self.app.selectbox(key="bl_reason").set_value("OTHER_REASON"))
        self.assertEqual(self.table()["IP address"].tolist(), ["198.51.100.20 (documentation / synthetic)"])

    def test_lifetime_filter(self):
        self.rerun(self.app.selectbox(key="bl_lifetime").set_value("temporary"))
        self.assertIn("No blocklist entries match", self.text("info"))
        self.rerun(self.app.selectbox(key="bl_lifetime").set_value("permanent"))
        self.assertEqual(len(self.table()), 3)

    def test_entry_details(self):
        self.rerun(self.app.selectbox(key="bl_detail_ip").set_value("203.0.113.7"))
        markdown = self.text("markdown")
        self.assertIn("IP address (normalised): **203.0.113.7**", markdown)
        self.assertIn("Version: **IPv4**", markdown)
        self.assertIn("Block reason (first trigger): `ATTACK_HIGH_MALICIOUS_SCORE`", markdown)
        self.assertIn("First trigger class: **DoS Hulk**", markdown)
        self.assertIn("Triggers: **2**", markdown)
        self.assertIn("Records dropped by this rule: **1**", markdown)
        self.assertIn("(ID `flow-3`)", markdown)
        captions = self.text("caption")
        self.assertIn("not necessarily distinct attacks", captions)
        self.assertIn("not proof that the address belongs to an attacker", captions)
        self.assertIn("documentation address used for synthetic demos", captions)


class TestExpiry(BlocklistPageTestCase):

    def test_temporary_entries_and_expiry(self):
        ips = sv.create_session_ips(self.engine, blocklist_config=BlocklistConfig(block_duration_seconds=60),
                                    clock=self.clock)
        ips.blocklist.block("203.0.113.50", trigger=TRIGGER)
        self.start_page(ips)
        values = self.metrics()
        self.assertEqual((values["Expiring entries"], values["Permanent entries"]), ("1", "0"))
        self.assertEqual(self.table()["Expires"].tolist(), ["2026-01-01 12:01:00 UTC"])
        self.assertIn("expire after **60 seconds**", self.text("markdown"))
        self.clock.advance(60)                                              # exactly at expiry
        self.rerun()
        self.assertEqual(self.metrics()["Active blocked IPs"], "0")
        self.assertIn("No IPs are currently blocked", self.text("info"))
        self.assertIn("Expired entries are removed automatically", self.text("markdown"))


class TestUnblock(BlocklistPageTestCase):

    def setUp(self):
        super().setUp()
        self.populate()
        self.start_page()

    def select(self, ip):
        self.rerun(self.app.selectbox(key="bl_unblock_ip").set_value(ip))

    def test_confirmation_is_required(self):
        self.select("203.0.113.7")
        button = self.app.button(key="bl_unblock_button")
        self.assertTrue(button.disabled)
        self.assertIn("203.0.113.7", self.app.checkbox(key="bl_confirm_203.0.113.7").label)
        from streamlit.testing.v1.errors import AppTestError
        with self.assertRaisesRegex(AppTestError, "disabled"):            # like a browser user,
            button.click()                                                # the test cannot click it
        self.assertTrue(self.ips.blocklist.is_blocked("203.0.113.7"))
        self.assertEqual(self.text("success"), "")

    def test_cancelling_leaves_the_entry_unchanged(self):
        self.select("203.0.113.7")
        self.rerun(self.app.checkbox(key="bl_confirm_203.0.113.7").check())
        self.assertFalse(self.app.button(key="bl_unblock_button").disabled)
        self.rerun(self.app.checkbox(key="bl_confirm_203.0.113.7").uncheck())
        self.assertTrue(self.app.button(key="bl_unblock_button").disabled)
        entry = self.ips.blocklist.get("203.0.113.7")
        self.assertEqual((entry.trigger_count, entry.dropped_count), (2, 1))
        self.assertEqual(len(self.ips.blocklist), 3)

    def test_successful_unblock(self):
        blocklist = self.ips.blocklist
        self.select("198.51.100.20")
        self.rerun(self.app.checkbox(key="bl_confirm_198.51.100.20").check())
        self.rerun(self.app.button(key="bl_unblock_button").click())
        self.assertIn("198.51.100.20 was removed from the simulated session blocklist", self.text("success"))
        self.assertFalse(blocklist.is_blocked("198.51.100.20"))
        self.assertEqual(len(blocklist), 2)
        self.assertIs(self.app.session_state["ips"].blocklist, blocklist)     # same object
        self.assertEqual(self.metrics()["Active blocked IPs"], "2")
        options = self.app.selectbox(key="bl_unblock_ip").options               # display labels
        self.assertEqual(len(options), 2)
        self.assertFalse(any("198.51.100.20" in option for option in options))

    def test_entry_that_expires_or_disappears_before_confirmation(self):
        self.select("2001:db8::bad")
        self.rerun(self.app.checkbox(key="bl_confirm_2001:db8::bad").check())
        self.ips.blocklist.unblock("2001:db8::bad")                         # disappears meanwhile
        self.rerun(self.app.button(key="bl_unblock_button").click())
        self.assertIn("is not currently blocked", self.text("warning"))
        self.assertEqual(self.text("success"), "")
        self.assertEqual(len(self.ips.blocklist), 2)

    def test_unblock_does_not_touch_logged_events(self):
        processed = sv.process_batch(self.ips, sv.validate_csv(csv_bytes(FEATURES), self.engine.feature_columns,
                                                               synthetic_ip_mode="unique"))
        sv.log_processed_batch(processed, sv.LoggingTracker(), self.db)
        before = hashlib.sha256(self.db.read_bytes()).hexdigest()
        events_before = sv.query_events(self.db, limit=100)
        self.rerun()
        target = self.ips.blocklist.entries()[0].ip          # selectbox .options are display labels
        self.select(target)
        self.rerun(self.app.checkbox(key=f"bl_confirm_{target}").check())
        self.rerun(self.app.button(key="bl_unblock_button").click())
        self.assertIn("was removed", self.text("success"))
        self.assertEqual(hashlib.sha256(self.db.read_bytes()).hexdigest(), before)
        self.assertEqual(sv.query_events(self.db, limit=100), events_before)


class TestSharedWithTrafficAnalysis(BlocklistPageTestCase):

    def test_traffic_analysis_sees_the_manual_unblock(self):
        sv.process_batch(self.ips, sv.validate_csv(csv_bytes(FEATURES), self.engine.feature_columns,
                                                   synthetic_ip_mode="single"))
        self.assertTrue(self.ips.blocklist.is_blocked("192.0.2.10"))
        self.start_page()
        self.rerun(self.app.checkbox(key="bl_confirm_192.0.2.10").check())
        self.rerun(self.app.button(key="bl_unblock_button").click())
        self.assertFalse(self.ips.blocklist.is_blocked("192.0.2.10"))

        traffic = AppTest.from_function(traffic_page, default_timeout=60)
        traffic.session_state["db_path"] = str(self.db)
        traffic.session_state["ips"] = self.ips                              # the same session objects
        traffic.run()
        traffic.get("file_uploader")[0].upload("flows.csv", csv_bytes(FEATURES), "text/csv").run()
        traffic.radio(key="traffic_ip_mode").set_value("single").run()
        traffic.button(key="traffic_process").click().run()
        self.assertEqual(len(traffic.exception), 0)
        codes = [o.enforcement for o in traffic.session_state["last_batch"].outcomes]
        self.assertIn(Enforcement.NEW_BLOCK, codes)           # judged by the policy again, not the old rule
        self.assertEqual(codes[0], Enforcement.POLICY_ALLOW)
        self.assertIs(traffic.session_state["ips"].blocklist, self.ips.blocklist)


class TestSafety(BlocklistPageTestCase):

    def test_model_checksum_unchanged(self):
        before = sha256_of_file(DEFAULT_MODEL_PATH)
        self.populate()
        self.start_page()
        self.assertEqual(sha256_of_file(DEFAULT_MODEL_PATH), before)
        self.assertEqual(before, "e582c3f0476bfeaa0dca8cf78430265503bfdffbe11facb1ff8a63899c03a143")

    def test_page_source_has_no_os_or_network_operations(self):
        import ast
        for path in (ROOT / "dashboard" / "pages" / "ip_blocklist.py", ROOT / "dashboard" / "services.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertEqual(imported & {"subprocess", "socket", "os", "winreg", "ctypes", "requests",
                                         "urllib", "http", "sqlite3", "shutil"}, set(), path.name)


class TestServiceHelpers(BlocklistPageTestCase):

    def test_rows_metrics_and_filters(self):
        self.populate()
        rows = sv.blocklist_rows(self.ips.blocklist)
        self.assertEqual([r["ip"] for r in rows], ["203.0.113.7", "198.51.100.20", "2001:db8::bad"])
        self.assertEqual(sv.blocklist_metrics(rows), {"active": 3, "ipv4": 2, "ipv6": 1, "total_triggers": 4,
                                                      "total_dropped": 1, "temporary": 0, "permanent": 3})
        self.assertEqual(len(sv.filter_blocklist_rows(rows, search=" 203.0 ")), 1)
        self.assertEqual(len(sv.filter_blocklist_rows(rows, ip_version="IPv6")), 1)
        self.assertEqual(len(sv.filter_blocklist_rows(rows, block_reason="OTHER_REASON")), 1)
        self.assertEqual(len(sv.filter_blocklist_rows(rows, lifetime="temporary")), 0)
        self.assertEqual(len(self.ips.blocklist), 3)

    def test_unblock_ip_results(self):
        self.populate()
        self.assertEqual(sv.unblock_ip(self.ips.blocklist, "2001:DB8::BAD")[0], sv.UNBLOCKED)   # normalised
        self.assertEqual(sv.unblock_ip(self.ips.blocklist, "2001:db8::bad")[0], sv.NOT_BLOCKED)
        self.assertEqual(sv.unblock_ip(self.ips.blocklist, "not-an-ip")[0], sv.INVALID_IP)
        expiring = sv.create_session_ips(self.engine, blocklist_config=BlocklistConfig(block_duration_seconds=10),
                                         clock=self.clock)
        expiring.blocklist.block("203.0.113.99", trigger=TRIGGER)
        self.clock.advance(10)
        status, message = sv.unblock_ip(expiring.blocklist, "203.0.113.99")
        self.assertEqual(status, sv.NOT_BLOCKED)
        self.assertIn("may have expired", message)


if __name__ == "__main__":
    unittest.main()
