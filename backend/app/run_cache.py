"""Bounded in-memory cache of processed IPS runs (Day 12, stage 12.3).

A run is created by POST /ips/process or /ips/process/batch and can later be
written to the event database, once, by POST /events/log.

* Stores the original Day 9 IPSOutcome objects (what the event store needs),
  not response dictionaries.
* Two limits bound memory (Stage 13.4): at most ``capacity`` runs (default
  200) AND at most ``max_outcomes`` outcomes in total over all cached runs
  (default 10,000; one 1,000-outcome run holds roughly 1.4 MB, so the cache
  stays around 15 MB instead of ~280 MB for 200 full runs).
* Eviction is deterministic FIFO: before a new run is stored, the OLDEST runs
  (by creation order) are removed - whether or not they were logged - until
  the new run fits both limits. Reading or logging a run does not change its
  place in the order. An evicted run can no longer be logged: POST
  /events/log answers 404 run_not_found. In particular, a run that was
  evicted BEFORE it was logged is lost for logging (its simulated
  enforcement already happened and is not undone).
* A single run larger than ``max_outcomes`` is refused (OversizedRunError)
  and nothing is evicted for it. The API cannot produce one: its settings
  require max_batch_size <= the outcome limit (checked at startup).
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


DEFAULT_MAX_OUTCOMES = 10_000


class OversizedRunError(ValueError):
    """A single run has more outcomes than the cache may hold in total."""


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class RunCache:
    def __init__(self, capacity, max_outcomes=DEFAULT_MAX_OUTCOMES):
        self.capacity = _positive_int("capacity", capacity)
        self.max_outcomes = _positive_int("max_outcomes", max_outcomes)
        self._runs = OrderedDict()
        self._outcome_count = 0                     # total outcomes over all cached runs

    def add(self, kind, outcomes, created_at):
        """Store a new run, evicting the oldest runs (FIFO) until it fits both limits."""
        if kind not in ("single", "batch"):
            raise ValueError("kind must be 'single' or 'batch'")
        outcomes = tuple(outcomes)
        if not outcomes:
            raise ValueError("a run must contain at least one outcome")
        if len(outcomes) > self.max_outcomes:       # checked BEFORE anything is evicted
            raise OversizedRunError(f"a run of {len(outcomes)} outcomes exceeds the cache limit of "
                                    f"{self.max_outcomes} outcomes; it was not stored")
        run = CachedRun(run_id=uuid.uuid4().hex, kind=kind, created_at=created_at, outcomes=outcomes)
        while self._runs and (len(self._runs) >= self.capacity
                              or self._outcome_count + len(outcomes) > self.max_outcomes):
            _, oldest = self._runs.popitem(last=False)          # oldest first
            self._outcome_count -= len(oldest.outcomes)
        self._runs[run.run_id] = run
        self._outcome_count += len(outcomes)
        return run

    @property
    def outcome_count(self):
        """Total number of outcomes held by all cached runs."""
        return self._outcome_count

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
