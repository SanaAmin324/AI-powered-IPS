"""Day 10 demonstration: logging simulated IPS outcomes to SQLite.

Run from the project root:

    python -m src.event_logging.demo_event_logging

LOCAL ACADEMIC SIMULATION. The demo uses a TEMPORARY database that is deleted
when it finishes, so no file is left behind (the real default database is
logs/ips_events.db). It replays the Day 9 demo scenario - fixture records with
invented documentation IP addresses - logs each batch, closes and reopens the
database to show that events persist, then runs a few queries and statistics.
Nothing is blocked for real and the 77 model features are not stored.
"""

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.database.event_store import SQLiteEventStore
from src.ml.prediction_engine import PredictionEngine
from src.security.demo_ip_blocking import (ATTACKER, ATTACKER_V6, GATEWAY, NORMAL_HOST,
                                           first_row_with, load_fixture_features)
from src.security.ip_blocklist import BlocklistConfig, SimulatedBlocklist
from src.security.ips_simulator import SimulatedIPS
from src.security.threat_assessment import Action

SHOW = ["logged_at", "record_id", "source_ip", "predicted_class", "policy_action",
        "final_action", "enforcement"]


class DemoClock:
    """Fixed clock so the demo output is the same on every run."""

    def __init__(self):
        self.current = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.current

    def advance(self, minutes):
        self.current += timedelta(minutes=minutes)


def print_rows(title, rows):
    print(f"\n{title} ({len(rows)} event{'s' if len(rows) != 1 else ''})")
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) if rows else len(c) for c in SHOW}
    print(("  " + "  ".join(c.ljust(widths[c]) for c in SHOW)).rstrip())
    for row in rows:
        print(("  " + "  ".join(str(row[c]).ljust(widths[c]) for c in SHOW)).rstrip())


def main():
    print("=" * 78)
    print("AI-IPS DAY 10 - SQLITE SECURITY EVENT LOGGING (LOCAL ACADEMIC SIMULATION)")
    print("=" * 78)
    print("A temporary database is used and deleted at the end. Source IPs are invented\n"
          "documentation addresses; scores are uncalibrated; model features are not stored.")

    engine = PredictionEngine()
    features = load_fixture_features()
    attack = first_row_with(engine, features, Action.BLOCK)
    benign = first_row_with(engine, features, Action.ALLOW)

    clock = DemoClock()
    blocklist = SimulatedBlocklist(BlocklistConfig(protected_networks=(f"{GATEWAY}/32",)), clock=clock)
    ips = SimulatedIPS(engine, blocklist=blocklist)

    with tempfile.TemporaryDirectory() as folder:
        db_path = Path(folder) / "ips_events.db"

        with SQLiteEventStore(db_path, clock=clock) as store:
            outcomes = ips.process(
                features.iloc[[attack, benign, benign, attack, attack, benign]],
                source_ips=[ATTACKER, ATTACKER, NORMAL_HOST, ATTACKER_V6, GATEWAY, None],
                record_ids=["flow-1", "flow-2", "flow-3", "flow-4", "flow-5", "flow-6"])
            store.log_outcomes(outcomes)
            print(f"\nBatch 1 logged at {clock.current:%H:%M} UTC: {len(outcomes)} events")

            clock.advance(10)
            outcomes = ips.process(features.iloc[[benign, attack]],
                                   source_ips=[ATTACKER, ATTACKER], record_ids=["flow-7", "flow-8"])
            store.log_outcomes(outcomes)
            print(f"Batch 2 logged at {clock.current:%H:%M} UTC: {len(outcomes)} events")
        print("Database closed.")

        # Reopen: the events are still there (persistence across restarts)
        with SQLiteEventStore(db_path, clock=clock) as store:
            print(f"Database reopened: {store.count_events()} events found.")

            print_rows("Query: final_action = BLOCK", store.query_events(final_action="BLOCK"))
            print_rows(f"Query: source_ip = {ATTACKER}", store.query_events(source_ip=ATTACKER))
            print_rows("Query: final_action = REVIEW (newest first)",
                       store.query_events(final_action="REVIEW", order="desc"))
            second_batch_start = datetime(2026, 1, 1, 9, 5, tzinfo=timezone.utc)
            print_rows("Query: logged from 09:05 UTC onwards",
                       store.query_events(start=second_batch_start))

            stats = store.statistics()
            print("\nStatistics:")
            print(f"  total events                  {stats['total_events']}")
            print(f"  by final action               {stats['by_final_action']}")
            print(f"  by policy action              {stats['by_policy_action']}")
            print(f"  by predicted class            {stats['by_predicted_class']}")
            used = {k: v for k, v in stats['by_enforcement'].items() if v}
            print(f"  by enforcement (non-zero)     {used}")
            print(f"  events without valid IP       {stats['events_without_valid_source_ip']}")
            print(f"  distinct source IPs           {stats['distinct_source_ips']}")
            print(f"  first / last logged           {stats['first_logged_at']} / {stats['last_logged_at']}")

    print(f"\nTemporary database deleted: {not db_path.exists()}")
    print("Nothing was blocked for real; no persistent file was written.")
    return 0


if __name__ == "__main__":
    main()
