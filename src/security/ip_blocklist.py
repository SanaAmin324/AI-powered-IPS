"""Simulated IP blocklist for the AI-IPS (Day 9).

ACADEMIC SIMULATION ONLY. "Blocking" here means adding an address to an
in-memory Python dictionary. Nothing touches the Windows firewall, the
operating system's network settings or any real traffic, and this module
makes no network or system calls.

Data note: the CIC-IDS2017 files used by this project (MachineLearningCVE)
contain NO source IP addresses. Day 9 therefore demonstrates the enforcement
MECHANISM with invented documentation addresses (192.0.2.0/24,
198.51.100.0/24, 203.0.113.0/24 and 2001:db8::/32). It does not show real
per-IP attack detection.

What this module provides
-------------------------
* normalize_ip()       - validate an address and return one standard form
* BlocklistConfig      - optional expiry time and protected networks
* BlockEntry           - a read-only record of one blocked address
* SimulatedBlocklist   - the in-memory blocklist itself, including
    - apply_record()   one record's check / trigger / drop at ONE point in time
    - transaction()    all-or-nothing batch changes (published only on success)

Address rules
-------------
Accepted: IPv4 / IPv6 addresses as text (surrounding spaces are stripped) or
as ipaddress objects. Private and loopback addresses are allowed for lab use.
Standard form: IPv6 is lower-case and shortened (2001:DB8:0::5 -> 2001:db8::5);
IPv4 written as IPv6 (::ffff:192.0.2.1) becomes plain IPv4 (192.0.2.1), so one
host cannot be listed twice under two spellings.
Rejected (InvalidIPError): malformed text, empty values, non-text types such as
None, integers or bytes, address ranges (10.0.0.0/8), ports (1.2.3.4:80),
IPv6 zone suffixes (fe80::1%eth0), leading zeros (010.0.0.1), and addresses
that cannot be a real sender: unspecified (0.0.0.0, ::), multicast, and the
IPv4 limited broadcast 255.255.255.255. (Subnet broadcast addresses such as
192.0.2.255 cannot be recognised without knowing the subnet, so they are
accepted.)

Block lifetime
--------------
By default a block is permanent until unblock() is called. With
block_duration_seconds set, a block expires at blocked_at + duration: the
address counts as blocked while now < expires_at and is free again from
expires_at onwards. A repeated block of an already-blocked address only adds a
trigger; it never resets or extends the original expiry.
"""

import contextlib
import ipaddress
import math
import numbers
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Mapping

from src.security.threat_assessment import freeze_context

LIMITED_BROADCAST = ipaddress.IPv4Address("255.255.255.255")


class InvalidIPError(ValueError):
    """The value is not a usable source IP address."""


class ProtectedIPError(ValueError):
    """The address is in a protected network and must never be auto-blocked."""


# --------------------------------------------------------------------------
# Address validation
# --------------------------------------------------------------------------

def normalize_ip(value):
    """Validate one source IP and return it as an ipaddress object.

    Raises InvalidIPError for every unusable value (see the module docstring).
    """
    if isinstance(value, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        address = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise InvalidIPError("empty IP address")
        if "/" in text:
            raise InvalidIPError(f"{value!r} is an address range, not a single address")
        if "%" in text:
            raise InvalidIPError(f"{value!r} has an IPv6 zone suffix")
        try:
            address = ipaddress.ip_address(text)
        except ValueError:
            # also catches ports ("1.2.3.4:80", "[2001:db8::1]:80") and leading zeros
            raise InvalidIPError(f"{value!r} is not a valid IPv4 or IPv6 address") from None
    else:
        raise InvalidIPError(f"IP address must be text or an ipaddress object, "
                             f"got {type(value).__name__}")

    if isinstance(address, ipaddress.IPv6Address):
        if address.scope_id is not None:
            raise InvalidIPError(f"{address} has an IPv6 zone suffix")
        if address.ipv4_mapped is not None:          # ::ffff:192.0.2.1 -> 192.0.2.1
            address = address.ipv4_mapped

    if address.is_unspecified:
        raise InvalidIPError(f"{address} is the unspecified address, not a real sender")
    if address.is_multicast:
        raise InvalidIPError(f"{address} is a multicast address, not a single sender")
    if address == LIMITED_BROADCAST:
        raise InvalidIPError(f"{address} is the broadcast address, not a single sender")
    return address


def canonical_ip(value):
    """The standard text form of a valid IP, e.g. '2001:db8::5'."""
    return str(normalize_ip(value))


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

def _to_network(entry):
    if isinstance(entry, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
        return entry
    if isinstance(entry, str) and entry.strip():
        try:
            return ipaddress.ip_network(entry.strip(), strict=True)
        except ValueError:
            raise ValueError(f"invalid protected network {entry!r}") from None
    raise ValueError(f"protected networks must be network text or ipaddress network "
                     f"objects, got {entry!r}")


@dataclass(frozen=True)
class BlocklistConfig:
    """Read-only blocklist settings; invalid settings raise ValueError.

    block_duration_seconds : None (permanent until unblocked) or a positive,
                             finite number of seconds
    protected_networks     : addresses that must never be automatically
                             blocked, e.g. ("192.0.2.1/32", "2001:db8:ffff::/48").
                             Empty by default. A single address may be given
                             without a prefix.
    """
    block_duration_seconds: float | None = None
    protected_networks: tuple = ()

    def __post_init__(self):
        duration = self.block_duration_seconds
        if duration is not None:
            if isinstance(duration, bool) or not isinstance(duration, numbers.Real):
                raise ValueError(f"block_duration_seconds must be a number or None, got {duration!r}")
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"block_duration_seconds must be positive and finite, got {duration!r}")

        networks = self.protected_networks
        if isinstance(networks, (str, bytes)) or not isinstance(networks, (tuple, list, frozenset, set)):
            raise ValueError("protected_networks must be a tuple/list of networks, not a single value")
        # Store as a tuple of ipaddress network objects (frozen dataclass)
        object.__setattr__(self, "protected_networks", tuple(_to_network(n) for n in networks))

    def is_protected(self, address):
        """True if a (normalized) address lies in a protected network."""
        return any(address.version == net.version and address in net
                   for net in self.protected_networks)


# --------------------------------------------------------------------------
# Block entries
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockEntry:
    """Read-only snapshot of one blocked address.

    trigger_count   : policy BLOCK decisions for this address (1 when created)
    dropped_count   : later records dropped because the address was already blocked
    first_trigger   : read-only details of the decision that created the block
    """
    ip: str
    blocked_at: datetime
    expires_at: datetime | None
    trigger_count: int
    last_triggered_at: datetime
    dropped_count: int = 0
    last_dropped_at: datetime | None = None
    first_trigger: Mapping = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self):
        object.__setattr__(self, "first_trigger", freeze_context(self.first_trigger))

    def is_active(self, now):
        return self.expires_at is None or now < self.expires_at

    def to_dict(self):
        result = {name: getattr(self, name) for name in self.__dataclass_fields__}
        result["first_trigger"] = dict(self.first_trigger)
        return result


@dataclass(frozen=True)
class BlockResult:
    """What block() did: created a new entry, or added a trigger to an existing one."""
    entry: BlockEntry
    created: bool


# --------------------------------------------------------------------------
# The blocklist
# --------------------------------------------------------------------------

def _utc_now():
    return datetime.now(timezone.utc)


class RecordStatus:
    """Result of SimulatedBlocklist.apply_record() for one record."""
    ALREADY_BLOCKED = "ALREADY_BLOCKED"   # address was blocked when the record arrived
    NEW_BLOCK = "NEW_BLOCK"               # policy wanted a block; a new entry was created
    PROTECTED = "PROTECTED"               # policy wanted a block, but the address is protected
    NOT_BLOCKED = "NOT_BLOCKED"           # address not blocked and no block requested


@dataclass(frozen=True)
class RecordResult:
    status: str
    entry: BlockEntry | None = None


class SimulatedBlocklist:
    """In-memory, simulated blocklist (no real blocking, no persistence).

    clock : optional function returning the current time as a timezone-aware
            datetime. Tests pass a fake clock so expiry is deterministic.

    Every public method accepts an optional `now` (a timezone-aware datetime).
    When omitted, the clock is read once for that call. Passing the same `now`
    to several calls makes them happen at the same logical time.

    Not thread-safe: use from one thread at a time.
    """

    def __init__(self, config=BlocklistConfig(), clock=None):
        if not isinstance(config, BlocklistConfig):
            raise TypeError("config must be a BlocklistConfig")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be a callable returning a datetime")
        self.config = config
        self._clock = clock or _utc_now
        self._entries = {}          # canonical IP text -> BlockEntry (all entries are frozen)

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _check_time(value):
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("times must be timezone-aware datetimes")
        return value

    def now(self):
        """Read the clock once."""
        return self._check_time(self._clock())

    def _resolve_now(self, now):
        return self.now() if now is None else self._check_time(now)

    def _active_entry(self, key, now):
        """Return the active entry for a canonical IP; forget it if expired."""
        entry = self._entries.get(key)
        if entry is not None and not entry.is_active(now):
            del self._entries[key]       # expired -> no longer blocked
            entry = None
        return entry

    def _new_entry(self, key, now, trigger):
        duration = self.config.block_duration_seconds
        return BlockEntry(
            ip=key,
            blocked_at=now,
            expires_at=None if duration is None else now + timedelta(seconds=duration),
            trigger_count=1,
            last_triggered_at=now,
            first_trigger=trigger or {},
        )

    def is_protected(self, ip):
        return self.config.is_protected(normalize_ip(ip))

    # -- queries -----------------------------------------------------------
    def is_blocked(self, ip, now=None):
        """True if the address is currently blocked (InvalidIPError if invalid)."""
        key = canonical_ip(ip)
        return self._active_entry(key, self._resolve_now(now)) is not None

    def get(self, ip, now=None):
        """The current BlockEntry for an address, or None if not blocked."""
        key = canonical_ip(ip)
        return self._active_entry(key, self._resolve_now(now))

    def entries(self, now=None):
        """All currently active entries, oldest first (read-only snapshots)."""
        now = self._resolve_now(now)
        for key in list(self._entries):
            self._active_entry(key, now)
        return tuple(sorted(self._entries.values(), key=lambda e: (e.blocked_at, e.ip)))

    def __len__(self):
        return len(self.entries())

    def __contains__(self, ip):
        try:
            return self.is_blocked(ip)
        except InvalidIPError:
            return False

    # -- changes -----------------------------------------------------------
    def apply_record(self, ip, wants_block, trigger=None, now=None):
        """Handle one record's blocklist work atomically, at ONE point in time.

        This is what the simulator uses, so a block cannot expire between
        "is it blocked?" and "count the drop".

        * Already blocked at `now`: the record is dropped (dropped_count + 1).
          If the policy also wanted a block, trigger_count + 1 as well. Both
          use the same `now`; blocked_at and expires_at never change.
        * Not blocked, block wanted, protected address: nothing changes.
        * Not blocked, block wanted: a new entry is created at `now`.
        * Not blocked, no block wanted: nothing changes.

        Invalid addresses raise InvalidIPError; the blocklist is unchanged.
        """
        if not isinstance(wants_block, bool):
            raise TypeError("wants_block must be True or False")
        address = normalize_ip(ip)
        key = str(address)
        now = self._resolve_now(now)

        existing = self._active_entry(key, now)
        if existing is not None:
            changes = {"dropped_count": existing.dropped_count + 1, "last_dropped_at": now}
            if wants_block:
                changes.update(trigger_count=existing.trigger_count + 1, last_triggered_at=now)
            updated = replace(existing, **changes)
            self._entries[key] = updated
            return RecordResult(RecordStatus.ALREADY_BLOCKED, updated)

        if not wants_block:
            return RecordResult(RecordStatus.NOT_BLOCKED)
        if self.config.is_protected(address):
            return RecordResult(RecordStatus.PROTECTED)

        entry = self._new_entry(key, now, trigger)
        self._entries[key] = entry
        return RecordResult(RecordStatus.NEW_BLOCK, entry)

    def block(self, ip, trigger=None, now=None):
        """Block an address because of a policy BLOCK decision (simulated).

        * Invalid addresses raise InvalidIPError and are never added.
        * Protected addresses raise ProtectedIPError and are never added.
        * New address: a BlockEntry is created (expiry set if configured).
        * Already blocked: one more trigger is recorded; blocked_at and
          expires_at are NOT changed, so the original expiry is not extended.
        """
        address = normalize_ip(ip)
        if self.config.is_protected(address):
            raise ProtectedIPError(f"{address} is in a protected network and cannot be blocked")
        key = str(address)
        now = self._resolve_now(now)

        existing = self._active_entry(key, now)
        if existing is not None:
            updated = replace(existing, trigger_count=existing.trigger_count + 1,
                              last_triggered_at=now)
            self._entries[key] = updated
            return BlockResult(entry=updated, created=False)

        entry = self._new_entry(key, now, trigger)
        self._entries[key] = entry
        return BlockResult(entry=entry, created=True)

    def record_drop(self, ip, now=None):
        """Count a record dropped because its address is already blocked."""
        key = canonical_ip(ip)
        now = self._resolve_now(now)
        existing = self._active_entry(key, now)
        if existing is None:
            raise LookupError(f"{key} is not currently blocked")
        updated = replace(existing, dropped_count=existing.dropped_count + 1, last_dropped_at=now)
        self._entries[key] = updated
        return updated

    def unblock(self, ip, now=None):
        """Manually release a block (simulated).

        Returns True if an active block was removed, False if the address was
        not blocked - so a mistaken unblock is reported, not silently ignored.
        """
        key = canonical_ip(ip)
        if self._active_entry(key, self._resolve_now(now)) is None:
            return False
        del self._entries[key]
        return True

    # -- all-or-nothing batches ----------------------------------------------
    @contextlib.contextmanager
    def transaction(self):
        """Work on an isolated copy; publish it only if the block succeeds.

            with blocklist.transaction() as working:
                ...  # changes go to `working`
            # success -> `blocklist` now holds working's entries
            # any exception -> `blocklist` is exactly as before

        Entries are frozen, so copying the dictionary fully isolates the copy.
        Changes made earlier inside the block are visible to later calls on
        `working`, so sequential processing works as usual.
        """
        working = SimulatedBlocklist(self.config, clock=self._clock)
        working._entries = dict(self._entries)
        yield working                      # an exception here skips the publish below
        self._entries = working._entries
