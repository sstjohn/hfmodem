# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded reachable link waveforms, prepared while the link waits for input.

Source inspection never lends or commits bytes. The announced long takes
priority while waiting for its word.
"""
from . import p4breakintx, p4chirp, p4longrates, p4longtx, p4shorttx, p4robustlongtx, p4robusttx, spec
from .p4host import packet_form, prefix
from .p4observation import Kind
from .p4turn import (LONG_BYTES, SHORT_BYTES, STEP_DOWN, State, announced, announcing,
                     recut_status, short_counter)


class Waveforms(dict):
    """`arq` is the link's, whose payload cipher the fields go through."""

    def __init__(self, word_render, arq=None):
        super().__init__()
        self.word_render, self.arq = word_render, arq
        self.sealed = set()

    def bind(self, arq):
        """Take the link's fields from here on. What was rendered ahead of an
        encrypted link holds fields its cipher has not seen."""
        self.arq = arq
        self.sealed.clear()
        if getattr(arq, 'cipher', None) is not None:
            for key in [key for key in self if carries_field(key)]:
                del self[key]


def carries_field(key):
    return key[0] not in (Kind.WORD, Kind.SHORT)


def cache_key(kind, word=None, value=None, header='A', payload=b'', status=0,
              repeat=False, chirp_slot=0, level=None):
    key = kind, word, value, header, payload, status
    if kind == Kind.LONG:
        return key+(level, repeat)
    if kind == Kind.NORMAL and level is not None:
        return key+(level,)
    return key+(repeat, chirp_slot % 2) if kind == Kind.CHIRP else key


def reachable_keys(machine):
    kinds = {Kind.BODY}
    ladder = {*machine.ladder, *machine.idle_shorts()}
    if machine.breakin == 'stock' and machine.offers_turn():
        kinds.update((Kind.NORMAL, machine._payload_kind))
        ladder.update(machine._payload_ladder)
    if machine.breakin == 'stock':
        ladder.update(machine._entry_ladder())
    if machine.data_kind in (Kind.BODY, Kind.NORMAL):
        kinds.add(Kind.NORMAL)
    if machine.data_kind in (Kind.CHIRP, Kind.LONG):
        kinds.add(machine.data_kind)
    if (machine._first_data and machine._data_packet is not None
            and machine._data_packet.kind == Kind.BODY):
        kinds.add(Kind.NORMAL)
    # Rows 7/11 / audit 5: both current-form copies of a keyed
    # successor are reachable while its predecessor's form remains held.
    ahead = machine._data_ahead
    packets = [p for p in (machine._next, machine._data_packet,
                           ahead.keyed if ahead is not None else None) if p is not None]
    kinds.update(p.kind for p in packets if p.kind in (Kind.BODY, Kind.NORMAL, Kind.CHIRP, Kind.LONG))
    inflight = machine.outbox.inflight
    queued = bytes(machine.outbox.arq._outbuf)
    keys = set()
    for kind in kinds:
        level = (machine.long_level if kind == Kind.LONG else
                 machine.normal_level if kind == Kind.NORMAL and machine.normal_level > 5 else None)
        size = (LONG_BYTES[level] if kind == Kind.LONG else SHORT_BYTES[level or 5]
                if kind == Kind.NORMAL else
                {Kind.BODY: 31, Kind.NORMAL: 40, Kind.CHIRP: 22}[kind])
        recut = prefix(inflight+queued, size)
        fields = {prefix(inflight, size), prefix(queued, size), recut}
        if not inflight:
            fields.add(prefix(queued[len(recut):], size))
        fields.update(p.payload for p in packets if p.kind == kind and p.level == level)
        for field in fields-{b''}:
            statuses = (*range(4), *range(0x40, 0x44), *range(0x60, 0x64)) if kind == Kind.LONG else (
                (*range(0x60, 0x64), *(range(0x40, 0x44) if len(inflight+queued) <= 2*size else ()))
                if kind == Kind.CHIRP else (
                (*range(4), 0x40) if kind == Kind.BODY else (*range(4), *range(0x40, 0x44))))
            variants = ((False, 0), (False, 1), (True, 0), (True, 1)) if kind == Kind.CHIRP else (
                ((False, 0), (True, 0)) if kind == Kind.LONG else ((False, 0),))
            headers = ("A", "B") if kind == Kind.NORMAL else ("A",)
            for status in statuses:
                for repeat, slot in variants:
                    for header in headers:
                        keys.add(cache_key(kind, header=header, payload=field, status=status,
                                           repeat=repeat, chirp_slot=slot, level=level))
    if machine.breakin == 'stock':
        # Fill offering the turn, once our last long or chirp has drawn a plain word.
        for status in range(0x40, 0x44):
            if Kind.LONG in kinds:
                for repeat in (False, True):
                    keys.add(cache_key(Kind.LONG, status=status, repeat=repeat,
                                       level=machine.long_level))
            if Kind.CHIRP in kinds:
                for repeat, slot in ((False, 0), (False, 1), (True, 0), (True, 1)):
                    keys.add(cache_key(Kind.CHIRP, status=status, repeat=repeat, chirp_slot=slot))
        if machine._turn_body is not None and not machine._bytes_waiting():
            # An idle turn ends in the offering short, at whichever rung it leaves.
            for status in range(0x40, 0x44):
                for header in ('A', 'B'):
                    keys.add(cache_key(Kind.NORMAL, header=header, status=status))
    for p in packets:
        if p.payload or p.purpose == 'fill':
            # Row 2 / S2 5.610 -> 6.840: an untaken empty normal
            # still owes B, including while new source waits behind it.
            for header in ('A', 'B') if p.kind == Kind.NORMAL else (p.header,):
                for repeat in (False, True) if p.kind == Kind.LONG else (p.repeat,):
                    keys.add(cache_key(p.kind, p.word, p.value, header, p.payload,
                                       p.status, repeat, p.chirp_slot, p.level))
            if p.kind == Kind.CHIRP:
                for repeat in (False, True):
                    for slot in (0, 1):
                        keys.add(cache_key(Kind.CHIRP, payload=p.payload, status=p.status,
                                           repeat=repeat, chirp_slot=slot))
    recut = machine._ladder_recut
    if recut is not None and machine._turn_body is recut:
        # S1's normal-refusal ladder retains protocol 0, using its
        # announcing counter; the larger SF8 cut may include queued source.
        kind = machine.data_kind
        level = machine.long_level if kind == Kind.LONG else None
        field = (prefix(inflight+queued, LONG_BYTES[level] if level is not None else 22)
                 if recut.payload else b'')
        counter = machine.counter
        if machine.ladder:
            counter = short_counter(machine.ladder[-1])
        status = recut_status(recut, field) & ~3 | counter
        if len(inflight+queued) > len(field) and status & 0x60 == 0x40:
            status &= ~0x40
        for repeat, slot in (((False, 0), (False, 1), (True, 0), (True, 1))
                             if kind == Kind.CHIRP else ((False, 0),)):
            keys.add(cache_key(kind, payload=field, status=status,
                               level=level, repeat=repeat, chirp_slot=slot))
    # A refusal read at the end of a slot is answered in the next one, so the
    # form below is rendered before it is asked for.
    shorts, below = machine.stepping_down()
    ladder.update(shorts)
    # FAILDOWN / audit 5, rows 7/11: an expired successor's lower
    # waveform uses its prefix; the predecessor still owns inflight.
    ahead = machine._data_ahead
    successor = ahead.keyed if ahead is not None and ahead.expired else None
    held = successor or machine._data_packet
    recut_source = successor.payload if successor is not None else inflight or queued
    remaining = queued if successor is not None else inflight+queued
    if below is not None:
        form, counter = below
        fill = held is not None and held.purpose == 'fill'
        if form == Kind.CHIRP:
            # Row 11: a refused fill retains its offer below (S2 78.712 ->
            # 82.470 recuts data; no stock empty case). The offering
            # chirp can inherit an earlier lane phase and repeat marker.
            variants = ((False, 0), (False, 1), (True, 0), (True, 1))
            field = b'' if fill else prefix(recut_source, 22)
            status = (0x40 if fill or len(remaining) <= len(field) else 0x60) | counter
            for repeat, slot in variants:
                keys.add(cache_key(Kind.CHIRP, payload=field, status=status,
                                   repeat=repeat, chirp_slot=slot))
                if held is not None:
                    keys.add(cache_key(Kind.CHIRP, payload=field, status=recut_status(held, field),
                                       repeat=repeat, chirp_slot=slot))
        else:
            field = b'' if fill else prefix(recut_source, LONG_BYTES[form])
            keys.add(cache_key(Kind.LONG, payload=field, level=form,
                               status=0x40 | counter if fill else
                               machine.long_status(counter, len(remaining) > len(field))))
            if held is not None:
                keys.add(cache_key(Kind.LONG, payload=field, level=form, status=recut_status(held, field)))
    if machine._empty_offer(held):
        # Rows 18/20: Z27 to an empty offer is answered by the turn-back short.
        for header in ('A', 'B'):
            keys.add(cache_key(Kind.NORMAL, header=header, status=0x40 | held.status & 3))
    packet = held
    if packet is not None and packet.kind == Kind.LONG:
        # Row 10: W27 takes S2 37.460; 41.220 has next bytes, counter +1,
        # in the lower form. Its cache entry differs from row 11's recut.
        below = STEP_DOWN[packet.level]
        kind = Kind.CHIRP if below == Kind.CHIRP else Kind.LONG
        field, more = machine.outbox.ahead(22 if kind == Kind.CHIRP else LONG_BYTES[below])
        counter = (packet.status + 1) % 4
        status = (counter | (0x60 if more else 0x40) if kind == Kind.CHIRP else
                  machine.long_status(counter, more))
        # Rule 1 / cache gate: a returning chirp can inherit
        # either lane phase of its earlier run; row 10 changes its bytes.
        variants = ((False, 0), (False, 1), (True, 0), (True, 1)) if kind == Kind.CHIRP else ((False, 0),)
        for repeat, slot in variants:
            keys.add(cache_key(kind, payload=field, status=status, repeat=repeat,
                               chirp_slot=slot, level=below if kind == Kind.LONG else None))
    if packet is not None and packet.kind in (Kind.BODY, Kind.NORMAL):
        kind, level = machine.normal_short_after_t27(packet)
        if kind == Kind.SHORT:
            ladder.add(announcing(level, (packet.status + 1) % 4))
        else:
            field, more = machine.outbox.ahead(SHORT_BYTES[level] if kind == Kind.NORMAL else LONG_BYTES[level])
            counter = (packet.status + 1) % 4
            status = (counter | (0x40 if not more and machine.breakin == 'stock' else 0)
                      if kind == Kind.NORMAL else machine.long_status(counter, more))
            # Row 17's untaped policy keeps the cache gate:
            # the selected form and its repeat are ready before T27.
            for header in ('A', 'B') if kind == Kind.NORMAL else ('A',):
                for repeat in (False, True) if kind == Kind.LONG else (False,):
                    keys.add(cache_key(kind, header=header, payload=field, status=status,
                        level=level if kind == Kind.LONG or level > 5 else None, repeat=repeat))
    if packet is not None and machine.step_up(packet) is not None:
        # Row 9/rule 4: T27 can ask the next bytes one form up at the
        # imminent slot (S2 86.210 -> 89.962); normal-long use has no tape.
        level = machine.step_up(packet)
        field, more = machine.outbox.ahead(LONG_BYTES[level])
        counter = (packet.status + 1) % 4
        for repeat in ((False, True) if level >= 5 else (False,)):
            keys.add(cache_key(Kind.LONG, payload=field, level=level, repeat=repeat,
                               status=machine.long_status(counter, more)))
    for value in ladder:
        for header in ("A", "B"):
            keys.add(cache_key(Kind.SHORT, value=value, header=header))
    # Rule 1 / cache gate: downshift and current-form preparation
    # must also avoid construction during a link; no stock negotiation tape.
    return {key for key in keys if key[0] != Kind.LONG or key[6] <= 5
            or p4longrates.available(key[6])}


# Cheapest first: what the next slot can key is a short-class packet far more
# often than a long, and a long costs four times a short to render.
_ORDER = {Kind.WORD: 0, Kind.SHORT: 0, Kind.NORMAL: 1, Kind.BODY: 1, Kind.CHIRP: 2, Kind.LONG: 2}


def announced_key(machine):
    last = machine.last
    if (machine.state != State.ISS_LADDER or machine._opening or last is None
            or last.kind != Kind.SHORT or announced(last.value) is None
            or machine.index != len(machine.ladder)-1):
        return None
    # Preview the actual cut, including any requeued prefix, without lending it.
    from .p4slot import SlotDecision
    view, _ = SlotDecision.fork(machine)
    view._take_rung(view._own_slot(), 'U27')
    p = view._next
    if p is not None and p.kind in (Kind.CHIRP, Kind.LONG):
        return cache_key(p.kind, p.word, p.value, p.header, p.payload, p.status,
                         p.repeat, p.chirp_slot, p.level)


def _chirp_successors(machine):
    # WS8EOC 12-30 45.059 and 56.309: the next chirp and the T27
    # step to SL2 have only a word's tail to spare after the answer.
    packet = machine._data_packet
    if packet is None or packet.kind != Kind.CHIRP:
        return ()
    counter = (packet.status + 1) % 4
    slot = machine._chirp_slot(machine._own_slot())
    chirp, more = machine.outbox.ahead(22)
    status = counter | (0x60 if more or machine.app_done else 0x40)
    level = machine.step_up(packet)
    field, more = machine.outbox.ahead(LONG_BYTES[level])
    return (cache_key(Kind.CHIRP, payload=chirp, status=status, chirp_slot=slot),
            cache_key(Kind.LONG, payload=field, status=machine.long_status(counter, more), level=level),
            cache_key(Kind.CHIRP, payload=packet.payload, status=packet.status,
                      chirp_slot=slot, repeat=True))


def unprepared(cache, machine, *, keep=None):
    """Prune what the machine can no longer reach; the reachable keys still
    to render, imminent chirp replies first, then cheapest first."""
    keys = reachable_keys(machine)
    for key in list(cache):
        if key[4] and key != keep and key not in keys:
            del cache[key]
    first = [key for key in _chirp_successors(machine) if key in keys and key not in cache]
    return first + sorted((key for key in keys if key not in cache and key not in first),
                          key=lambda key: (_ORDER[key[0]], repr(key)))


def sealed(cipher, kind, field, status, level):
    """The whole field as it goes out, or None when it must not."""
    size = (LONG_BYTES[level] if kind == Kind.LONG else SHORT_BYTES[level or 5]
            if kind == Kind.NORMAL else {Kind.BODY: 31, Kind.CHIRP: 22}[kind])
    return cipher.seal(field.ljust(size, bytes([spec.IDLE])),
                       packet_form(kind, size, status, not field))


def render(cache, key, fs, word_render=None):
    word_render = word_render or getattr(cache, 'word_render', 'off')
    kind, _, value, header, field, status, *variant = key
    cipher = getattr(getattr(cache, 'arq', None), 'cipher', None)
    if cipher is not None and carries_field(key):
        field = sealed(cipher, kind, field, status, variant[0] if kind in (Kind.LONG, Kind.NORMAL)
                       and variant else None)
        if field is None:
            return None
        cache.sealed.add(key)
    if kind == Kind.CHIRP:
        repeat, slot = variant
        cache[key] = p4chirp.entry_packet(field, status, repeat=repeat, rank0_upper=bool(slot))
    elif kind == Kind.LONG:
        level, repeat = variant
        # Rule 1 / cache gate: a direct render cannot build a missing
        # permutation in an answer slot; no stock tape for this local limit.
        if level > 5 and not p4longrates.available(level):
            return None
        cache[key] = (p4longtx.long_packet(field, status, repeat=repeat, fs=fs, speedlevel=level) if level >= 5 else
                      p4robustlongtx.robust_long(field, status, level, repeat=repeat, fs=fs))
    elif kind == Kind.SHORT:
        cache[key] = p4robusttx.robust_short(value, header, fs=fs)
    elif kind == Kind.BODY:
        cache[key] = p4breakintx.changeover_packet(field, status, word_render=word_render)
    elif kind == Kind.NORMAL:
        cache[key] = p4shorttx.short_packet(field, status, header=header,
                                          speedlevel=variant[0] if variant else 5)
    return cache.get(key)


def audio_for(cache, key, fs, host, word_render=None):
    """The audio to key, or None: the packet cannot be rendered now, or its field
    has not been through the link's cipher."""
    audio = cache.get(key)
    if audio is None:
        audio = render(cache, key, fs, word_render)
    cipher = getattr(cache.arq, 'cipher', None)
    if not carries_field(key) or audio is None and (cipher is None or cipher.error is None):
        return audio
    withheld = getattr(host, 'withheld', None)
    if withheld is not None and withheld(audio is not None and key in cache.sealed):
        return None
    return audio


def prepare(cache, machine, *, word_render=None):
    """Fill/prune the exact reachable matrix. The render is the cache's own
    unless one is named."""
    word_render = word_render or getattr(cache, 'word_render', 'off')
    if getattr(cache, 'word_render', word_render) != word_render:
        raise ValueError('P4 waveform cache render mode mismatch')
    for key in unprepared(cache, machine):
        render(cache, key, machine.fs, word_render)
