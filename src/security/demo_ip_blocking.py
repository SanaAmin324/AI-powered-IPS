"""Day 9 demonstration: simulated IP blocking.

Run from the project root:

    python -m src.security.demo_ip_blocking

ACADEMIC SIMULATION. Nothing is blocked for real: no firewall, operating-system
or network change is made, and no file is written. The CIC-IDS2017 files used
by this project contain no source IP addresses, so the demo attaches invented
documentation addresses (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24,
2001:db8::/32) to records from the Day 7 test fixture. It shows how
enforcement works, not real per-IP attack detection.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.ml.prediction_engine import PredictionEngine
from src.security.ip_blocklist import BlocklistConfig, SimulatedBlocklist
from src.security.ips_simulator import SimulatedIPS, outcomes_to_frame
from src.security.threat_assessment import Action, assess_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "sample_flows.csv"

ATTACKER = "203.0.113.7"          # documentation address
ATTACKER_V6 = "2001:db8::bad"
NORMAL_HOST = "198.51.100.20"
GATEWAY = "192.0.2.1"             # protected: never auto-blocked

COLUMNS = ["record_id", "source_ip", "policy_action", "predicted_class",
           "malicious_score", "final_action", "enforcement"]


class DemoClock:
    """A fixed clock so the demo prints the same times on every run."""

    def __init__(self):
        self.current = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.current

    def advance(self, minutes):
        self.current += timedelta(minutes=minutes)


def load_fixture_features():
    frame = pd.read_csv(FIXTURE)
    return frame.drop(columns=[c for c in frame.columns if c.startswith("_")])


def first_row_with(engine, features, action):
    """Index of the first fixture record whose Day 8 decision is `action`."""
    for i, decision in enumerate(assess_records(engine, features)):
        if decision.action is action:
            return i
    raise RuntimeError(f"fixture has no record with policy decision {action.value}")


def show(title, outcomes):
    print(f"\n{title}")
    frame = outcomes_to_frame(outcomes)[COLUMNS]
    frame["source_ip"] = frame["source_ip"].fillna("(invalid/missing)")
    frame["malicious_score"] = frame["malicious_score"].map("{:.2f}".format)
    print(frame.to_string(index=False))


def main():
    print("=" * 78)
    print("AI-IPS DAY 9 - SIMULATED IP BLOCKING (ACADEMIC SIMULATION, NOTHING IS REALLY BLOCKED)")
    print("=" * 78)
    print("The CIC-IDS2017 files used here contain no source IP addresses, so invented\n"
          "documentation addresses are attached to fixture records. Scores are uncalibrated.")

    engine = PredictionEngine()
    features = load_fixture_features()
    attack = first_row_with(engine, features, Action.BLOCK)
    benign = first_row_with(engine, features, Action.ALLOW)

    clock = DemoClock()
    blocklist = SimulatedBlocklist(BlocklistConfig(protected_networks=(f"{GATEWAY}/32",)), clock=clock)
    ips = SimulatedIPS(engine, blocklist=blocklist)

    batch_1 = features.iloc[[attack, benign, benign, attack, attack, benign]]
    outcomes = ips.process(
        batch_1,
        source_ips=[ATTACKER, ATTACKER, NORMAL_HOST, ATTACKER_V6, GATEWAY, None],
        record_ids=["flow-1", "flow-2", "flow-3", "flow-4", "flow-5", "flow-6"],
    )
    show("Batch 1 (09:00) - records are enforced in order:", outcomes)

    clock.advance(10)
    outcomes = ips.process(features.iloc[[benign, attack]],
                           source_ips=[ATTACKER, ATTACKER],
                           record_ids=["flow-7", "flow-8"])
    show("Batch 2 (09:10) - the attacker is still on the simulated blocklist:", outcomes)

    print("\nSimulated blocklist:")
    for entry in blocklist.entries():
        expires = entry.expires_at or "never (until manually unblocked)"
        print(f"  {entry.ip:<15} blocked {entry.blocked_at:%H:%M}  triggers={entry.trigger_count}  "
              f"dropped={entry.dropped_count}  expires={expires}")

    print("\nHow to read this:")
    print("  NEW_BLOCK                     policy said BLOCK; the IP was added to the blocklist")
    print("  BLOCKED_BY_EXISTING_RULE      the IP was already blocked, whatever the policy said")
    print("  POLICY_ALLOW                  policy said ALLOW and the IP is not blocked")
    print("  NO_VALID_SOURCE_IP            no usable IP: never allowed automatically -> REVIEW")
    print("  BLOCK_SUPPRESSED_PROTECTED_IP the IP is protected, so the BLOCK became REVIEW")
    print("\nNothing was blocked for real; the blocklist exists only in memory.")
    return 0


if __name__ == "__main__":
    main()
