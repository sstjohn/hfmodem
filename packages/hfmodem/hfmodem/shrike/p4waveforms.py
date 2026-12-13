# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded reachable link waveforms, prepared while the link waits for input.

Source inspection never lends or commits bytes. A key the waits left
unrendered is rendered alone when a decision asks for it.
"""
from . import p4breakintx, p4chirp, p4shorttx, p4robustlongtx, p4robusttx
from .p4host import prefix
from .p4observation import Kind
from .p4turn import LONG_BYTES, State


class Waveforms(dict):
    def __init__(self, word_render):
        super().__init__()
        self.word_render = word_render


def cache_key(kind, word=None, value=None, header='A', payload=b'', status=0,
              repeat=False, chirp_slot=0, level=None):
    key = kind, word, value, header, payload, status
    if kind == Kind.LONG:
        return key+(level, repeat)
    return key+(repeat, chirp_slot % 2) if kind == Kind.CHIRP else key


def reachable_keys(machine):
    kinds = {Kind.BODY}
    ladder = set(machine.ladder)
    if machine.breakin == 'stock' and machine.offers_turn():
        kinds.update((Kind.NORMAL, machine._payload_kind))
        ladder.update(machine._payload_ladder)
    if machine.data_kind in (Kind.BODY, Kind.NORMAL):
        kinds.add(Kind.NORMAL)
    if machine.data_kind in (Kind.CHIRP, Kind.LONG):
        kinds.add(machine.data_kind)
    if (machine.state == State.ISS_DATA_ACK and machine._first_data
            and machine._data_packet is not None
            and machine._data_packet.kind == Kind.BODY):
        kinds.add(Kind.NORMAL)
    packets = [p for p in (machine._next, machine._data_packet) if p is not None]
    kinds.update(p.kind for p in packets if p.kind in (Kind.BODY, Kind.NORMAL, Kind.CHIRP, Kind.LONG))
    inflight = machine.outbox.inflight
    queued = bytes(machine.outbox.arq._outbuf)
    keys = set()
    for kind in kinds:
        level = machine.long_level if kind == Kind.LONG else None
        size = (LONG_BYTES[level] if level is not None else
                {Kind.BODY: 31, Kind.NORMAL: 40, Kind.CHIRP: 22}[kind])
        recut = prefix(inflight+queued, size)
        fields = {prefix(inflight, size), prefix(queued, size), recut}
        if not inflight:
            fields.add(prefix(queued[len(recut):], size))
        fields.update(p.payload for p in packets if p.kind == kind and p.level == level)
        for field in fields-{b''}:
            statuses = (*range(4), *range(0x40, 0x44), *range(0x60, 0x64)) if kind == Kind.LONG else (
                range(0x60, 0x64) if kind == Kind.CHIRP else (
                (*range(4), 0x40) if kind == Kind.BODY else (*range(4), *range(0x40, 0x44))))
            variants = ((False, 0), (False, 1), (True, 0), (True, 1)) if kind == Kind.CHIRP else (
                ((False, 0), (True, 0)) if kind == Kind.LONG else ((False, 0),))
            headers = ("A", "B") if kind == Kind.NORMAL else ("A",)
            for status in statuses:
                for repeat, slot in variants:
                    for header in headers:
                        keys.add(cache_key(kind, header=header, payload=field, status=status,
                                           repeat=repeat, chirp_slot=slot, level=level))
    if Kind.LONG in kinds and machine.breakin == 'stock':
        # Fill offering the turn, once our last long has drawn a plain word.
        for status in range(0x40, 0x44):
            for repeat in (False, True):
                keys.add(cache_key(Kind.LONG, status=status, repeat=repeat,
                                   level=machine.long_level))
    for p in packets:
        if p.payload or p.purpose == 'fill':
            keys.add(cache_key(p.kind, p.word, p.value, p.header, p.payload,
                               p.status, p.repeat, p.chirp_slot, p.level))
    # A refusal read at the end of a slot is answered in the next one, so the
    # form below is rendered before it is asked for.
    shorts, below = machine.stepping_down()
    ladder.update(shorts)
    if below is not None:
        form, counter = below
        if form == Kind.CHIRP:
            keys.add(cache_key(Kind.CHIRP, payload=prefix(inflight+queued, 22), status=0x60 | counter))
        else:
            field = prefix(inflight+queued, LONG_BYTES[form])
            keys.add(cache_key(Kind.LONG, payload=field, level=form,
                               status=machine.long_status(counter, len(inflight+queued) > len(field))))
    for value in ladder:
        for header in ("A", "B"):
            keys.add(cache_key(Kind.SHORT, value=value, header=header))
    return keys


# Cheapest first: what the next slot can key is a short-class packet far more
# often than a long, and a long costs four times a short to render.
_ORDER = {Kind.WORD: 0, Kind.SHORT: 0, Kind.NORMAL: 1, Kind.BODY: 1, Kind.CHIRP: 2, Kind.LONG: 2}


def unprepared(cache, machine):
    """Prune what the machine can no longer reach; the reachable keys still
    to render, cheapest first."""
    keys = reachable_keys(machine)
    for key in list(cache):
        if key[4] and key not in keys:
            del cache[key]
    return sorted((key for key in keys if key not in cache),
                  key=lambda key: (_ORDER[key[0]], repr(key)))


def render(cache, key, fs, word_render=None):
    word_render = word_render or getattr(cache, 'word_render', 'off')
    kind, _, value, header, field, status, *variant = key
    if kind == Kind.CHIRP:
        repeat, slot = variant
        cache[key] = p4chirp.entry_packet(field, status, repeat=repeat, rank0_upper=bool(slot))
    elif kind == Kind.LONG:
        level, repeat = variant
        cache[key] = p4robustlongtx.robust_long(field, status, level, repeat=repeat, fs=fs)
    elif kind == Kind.SHORT:
        cache[key] = p4robusttx.robust_short(value, header, fs=fs)
    elif kind == Kind.BODY:
        cache[key] = p4breakintx.changeover_packet(field, status, word_render=word_render)
    elif kind == Kind.NORMAL:
        cache[key] = p4shorttx.short_packet(field, status, header=header)
    return cache.get(key)


def prepare(cache, machine, *, word_render=None):
    """Fill/prune the exact reachable matrix. The render is the cache's own
    unless one is named."""
    word_render = word_render or getattr(cache, 'word_render', 'off')
    if getattr(cache, 'word_render', word_render) != word_render:
        raise ValueError('P4 waveform cache render mode mismatch')
    for key in unprepared(cache, machine):
        render(cache, key, machine.fs, word_render)
