"""Simulated IPS: prediction + policy + simulated IP blocking (Day 9).

ACADEMIC SIMULATION ONLY. No firewall, operating-system or network change is
ever made; BLOCK only updates the in-memory SimulatedBlocklist.

Data note: the CIC-IDS2017 files used by this project contain no source IP
addresses. Callers supply one source IP per record separately (tests and the
demo use documentation addresses). This shows the enforcement mechanism, not
real per-IP attack detection.

Processing flow for SimulatedIPS.process(records, source_ips, record_ids)
------------------------------------------------------------------------
1. Check the request BEFORE any model work: one source IP (and optional record
   ID) per record, correct argument types. Each IP is normalised; an invalid
   or missing IP is remembered as "no valid source IP" for that record.
2. Day 8 assess_records() runs the Day 7 model and the policy on the 77 flow
   features only. The source IP travels in the Day 8 context, which is never
   given to the model.
3. Enforcement, record by record in input order (as if the records arrived
   as a stream):

   source IP              policy decision   final   enforcement
   ---------------------  ----------------  ------  ------------------------------
   invalid / missing      BLOCK             REVIEW  BLOCK_NOT_ENFORCED_INVALID_IP
   invalid / missing      ALLOW or REVIEW   REVIEW  NO_VALID_SOURCE_IP
   already blocked        any               BLOCK   BLOCKED_BY_EXISTING_RULE
   protected network      BLOCK             REVIEW  BLOCK_SUPPRESSED_PROTECTED_IP
   valid, not blocked     BLOCK             BLOCK   NEW_BLOCK
   valid, not blocked     ALLOW             ALLOW   POLICY_ALLOW
   valid, not blocked     REVIEW            REVIEW  POLICY_REVIEW

   * An invalid or missing IP never results in ALLOW and is never blocked.
   * Records from an already-blocked IP are still assessed; their policy
     decision is kept as evidence, but the final action is BLOCK. If the
     policy also says BLOCK, the entry's trigger count grows (no duplicate
     entry, no change to the original expiry).
   * Only a policy BLOCK can create a block; REVIEW never does.

   Reliability guarantees
   * One timestamp per record: the clock is read once per record and the
     blocklist's apply_record() does the check, trigger and drop count at that
     single time, so a block cannot expire halfway through handling a record.
   * All-or-nothing batches: enforcement runs inside blocklist.transaction().
     Changes are published only after every record succeeds; if anything
     fails, the blocklist is left exactly as it was before the batch.

Every outcome keeps three things separate: the Day 8 policy_decision (what the
model and policy concluded about this record's features), the final_action
(what the simulated IPS does) and the enforcement reason (why).
"""

from dataclasses import dataclass

import pandas as pd

from src.security.ip_blocklist import (InvalidIPError, RecordStatus, SimulatedBlocklist,
                                       canonical_ip)
from src.security.threat_assessment import (Action, PolicyConfig, ThreatDecision,
                                            assess_records, freeze_context)


class Enforcement:
    """Why the simulated IPS chose the final action."""
    NEW_BLOCK = "NEW_BLOCK"
    BLOCKED_BY_EXISTING_RULE = "BLOCKED_BY_EXISTING_RULE"
    POLICY_ALLOW = "POLICY_ALLOW"
    POLICY_REVIEW = "POLICY_REVIEW"
    BLOCK_SUPPRESSED_PROTECTED_IP = "BLOCK_SUPPRESSED_PROTECTED_IP"
    BLOCK_NOT_ENFORCED_INVALID_IP = "BLOCK_NOT_ENFORCED_INVALID_IP"
    NO_VALID_SOURCE_IP = "NO_VALID_SOURCE_IP"


@dataclass(frozen=True)
class IPSOutcome:
    """The result for one record.

    position           : index of the record in the input batch
    record_id          : optional caller-supplied ID, passed through unchanged
    source_ip          : standard form of the source IP, or None if invalid/missing
    source_ip_error    : why the IP was rejected (None if it was valid)
    policy_decision    : the unchanged Day 8 ThreatDecision (evidence)
    final_action       : ALLOW / BLOCK / REVIEW taken by the simulated IPS
    enforcement        : reason code from Enforcement
    policy_wanted_block: True if the Day 8 policy decision was BLOCK
    block_entry        : snapshot of the IP's BlockEntry after this record, if blocked
    simulated          : always True - nothing real was blocked
    """
    position: int
    record_id: object
    source_ip: str | None
    source_ip_error: str | None
    policy_decision: ThreatDecision
    final_action: Action
    enforcement: str
    policy_wanted_block: bool
    block_entry: object = None
    simulated: bool = True

    def to_dict(self):
        decision = self.policy_decision
        return {
            "position": self.position,
            "record_id": self.record_id,
            "source_ip": self.source_ip,
            "source_ip_error": self.source_ip_error,
            "final_action": self.final_action.value,
            "enforcement": self.enforcement,
            "policy_action": decision.action.value,
            "policy_primary_reason": decision.primary_reason,
            "policy_wanted_block": self.policy_wanted_block,
            "predicted_class": decision.predicted_class,
            "malicious_score": decision.malicious_score,
            "priority": decision.priority,
            "block_trigger_count": self.block_entry.trigger_count if self.block_entry else None,
            "block_dropped_count": self.block_entry.dropped_count if self.block_entry else None,
            "simulated": self.simulated,
        }


def _count_records(records):
    """Number of records, using the same input forms as the Day 7 engine."""
    if isinstance(records, pd.DataFrame):
        return len(records)
    if isinstance(records, (dict, pd.Series)):
        return 1
    if isinstance(records, (list, tuple)):
        return len(records)
    raise TypeError(f"unsupported records type {type(records).__name__}")


def _check_sequence(name, values, n_records):
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple with one value per record, "
                        f"got {type(values).__name__}")
    if len(values) != n_records:
        raise ValueError(f"got {len(values)} {name} for {n_records} records")
    return list(values)


class SimulatedIPS:
    """Connects the Day 7 engine, the Day 8 policy and the Day 9 blocklist."""

    def __init__(self, engine, policy_config=PolicyConfig(), blocklist=None):
        if not isinstance(policy_config, PolicyConfig):
            raise TypeError("policy_config must be a PolicyConfig")
        if blocklist is not None and not isinstance(blocklist, SimulatedBlocklist):
            raise TypeError("blocklist must be a SimulatedBlocklist")
        self.engine = engine
        self.policy_config = policy_config
        self.blocklist = blocklist if blocklist is not None else SimulatedBlocklist()

    def process(self, records, source_ips, record_ids=None):
        """Assess and (simulated) enforce a batch. Returns one IPSOutcome per record."""
        # 1. Validate the request before any model inference
        n_records = _count_records(records)
        source_ips = _check_sequence("source_ips", source_ips, n_records)
        record_ids = ([None] * n_records if record_ids is None
                      else _check_sequence("record_ids", record_ids, n_records))
        for record_id in record_ids:
            freeze_context({"record_id": record_id})   # TypeError if not an immutable value

        checked_ips = []                               # (canonical text or None, error)
        for value in source_ips:
            try:
                checked_ips.append((canonical_ip(value), None))
            except InvalidIPError as error:
                checked_ips.append((None, str(error)))

        contexts = [{"position": i, "record_id": record_ids[i], "source_ip": ip}
                    for i, (ip, _) in enumerate(checked_ips)]

        # 2. Day 7 model + Day 8 policy on the 77 features only
        decisions = assess_records(self.engine, records, self.policy_config, contexts)

        # 3. Sequential, simulated enforcement on an isolated working copy.
        #    The real blocklist is updated only if every record succeeds.
        with self.blocklist.transaction() as working:
            outcomes = [self._enforce(working, i, decision, record_ids[i], *checked_ips[i])
                        for i, decision in enumerate(decisions)]
        return outcomes

    def _enforce(self, blocklist, position, decision, record_id, source_ip, ip_error):
        wants_block = decision.action is Action.BLOCK

        def outcome(final_action, enforcement, entry=None):
            return IPSOutcome(position=position, record_id=record_id, source_ip=source_ip,
                              source_ip_error=ip_error, policy_decision=decision,
                              final_action=final_action, enforcement=enforcement,
                              policy_wanted_block=wants_block, block_entry=entry)

        # No usable IP: never ALLOW, never block
        if source_ip is None:
            reason = (Enforcement.BLOCK_NOT_ENFORCED_INVALID_IP if wants_block
                      else Enforcement.NO_VALID_SOURCE_IP)
            return outcome(Action.REVIEW, reason)

        # One clock reading for everything this record does to the blocklist
        now = blocklist.now()
        trigger = self._trigger(decision, position, record_id) if wants_block else None
        result = blocklist.apply_record(source_ip, wants_block, trigger, now=now)

        # IP already blocked: dropped, whatever the policy says (decision kept as evidence)
        if result.status == RecordStatus.ALREADY_BLOCKED:
            return outcome(Action.BLOCK, Enforcement.BLOCKED_BY_EXISTING_RULE, result.entry)
        if result.status == RecordStatus.NEW_BLOCK:
            return outcome(Action.BLOCK, Enforcement.NEW_BLOCK, result.entry)
        if result.status == RecordStatus.PROTECTED:
            return outcome(Action.REVIEW, Enforcement.BLOCK_SUPPRESSED_PROTECTED_IP)
        if decision.action is Action.ALLOW:
            return outcome(Action.ALLOW, Enforcement.POLICY_ALLOW)
        return outcome(Action.REVIEW, Enforcement.POLICY_REVIEW)

    @staticmethod
    def _trigger(decision, position, record_id):
        """Read-only summary of the decision that (re)triggered a block."""
        return {
            "predicted_class": decision.predicted_class,
            "malicious_score": decision.malicious_score,
            "primary_reason": decision.primary_reason,
            "policy_version": decision.policy_version,
            "position": position,
            "record_id": record_id,
        }


def outcomes_to_frame(outcomes):
    """Convert outcomes to a DataFrame (one row per record)."""
    return pd.DataFrame([outcome.to_dict() for outcome in outcomes])
