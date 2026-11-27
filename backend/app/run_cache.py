"""Bounded in-memory cache of processed IPS runs (Day 12, stage 12.3).

A run is created by POST /ips/process or /ips/process/batch and can later be
written to the event database, once, by POST /events/log.

* Stores the original Day 9 IPSOutcome objects (what the event store needs),
  not response dictionaries.
* Holds at most ``capacity`` runs (default 200). Eviction is deterministic:
  when a new run is added to a full cache, the OLDEST run (by creation order)
  is removed - whether or not it was logged. Reading or logging a run does not
  change its place in the order.
* A run is marked logged only after the event store has committed it; the
  real event batch ID is kept so a duplicate attempt can report it.
* Process-local and lost on restart (run with one Uvicorn worker).

Not thread-safe: callers hold the application lock.
"""

import uuid
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class CachedRun:
    run_id: str
    kind: str                     # "single" or "batch"
    created_at: object            # timezone-aware datetime
    outcomes: tuple               # Day 9 IPSOutcome objects, input order
    batch_id: str | None = None   # event batch ID once logged

    @property
    def logged(self):
        return self.batch_id is not None


class RunCache:
    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self._runs = OrderedDict()

    def add(self, kind, outcomes, created_at):
        """Store a new run (evicting the oldest if full) and return it."""
        if kind not in ("single", "batch"):
            raise ValueError("kind must be 'single' or 'batch'")
        outcomes = tuple(outcomes)
        if not outcomes:
            raise ValueError("a run must contain at least one outcome")
        run = CachedRun(run_id=uuid.uuid4().hex, kind=kind, created_at=created_at, outcomes=outcomes)
        while len(self._runs) >= self.capacity:
            self._runs.popitem(last=False)          # oldest first
        self._runs[run.run_id] = run
        return run

    def get(self, run_id):
        return self._runs.get(run_id)

    def mark_logged(self, run_id, batch_id):
        run = self._runs[run_id]
        if run.logged:
            raise RuntimeError("run is already logged")
        run.batch_id = batch_id

    def run_ids(self):
        """Run IDs, oldest first."""
        return list(self._runs)

    def __len__(self):
        return len(self._runs)

    def __contains__(self, run_id):
        return run_id in self._runs
