# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import dataclass

from hfmodem.shrike import compress
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Registered


@dataclass(frozen=True)
class Packet:
    at: int
    form: Kind
    status: int = 0
    payload: bytes = b''
    repeat: bool = False
    epoch: int = 0
    value: int | None = None

    @property
    def counter(self):
        return self.status & 3

    @classmethod
    def proposal(cls, p, epoch=0):
        return cls(p.stream_sample, p.kind, p.status, p.payload, p.repeat, epoch, p.value)

    @classmethod
    def observation(cls, o, epoch=0):
        return cls(o.stream_sample, o.kind,
                   o.frame.status.byte if o.frame else 0,
                   source_payload(o.frame.status, o.frame.data) if o.frame else b'',
                   o.header in ('B', 'rq'), epoch, o.value)


@dataclass(frozen=True)
class Word:
    at: int
    word: str
    answers: int | None
    epoch: int = 0


class Divergence(AssertionError):
    pass


def equal(expected, got, packets=(), *, direction, partial=False):
    limit = min(len(expected), len(got))
    offset = next((i for i in range(limit) if expected[i] != got[i]), limit)
    if offset == limit and (len(got) <= len(expected) if partial else len(got) == len(expected)):
        return
    packet = next((p for end, p in packets if end > offset), packets[-1][1] if packets else None)
    want = f'{expected[offset]:02x}' if offset < len(expected) else 'EOF'
    have = f'{got[offset]:02x}' if offset < len(got) else 'EOF'
    raise Divergence(f'{direction}: offset {offset}, expected {want}, got {have}; '
                     f'packet={packet}; lengths expected={len(expected)} got={len(got)}')


def committed(packets, words, *, previous=None):
    keys = {p.at: p for p in packets}
    episodes, last, serial = {}, None, 0
    for p in sorted(packets, key=lambda p: p.at):
        if p.form in (Kind.BODY, Kind.NORMAL, Kind.LONG, Kind.CHIRP):
            identity = p.epoch, p.counter, p.payload
            if identity != last:
                serial += 1
                last = identity
            episodes[p.at] = serial
    out, boundaries, taken = bytearray(), [], set()
    epoch = None
    for w in sorted(words, key=lambda w: w.at):
        if epoch != w.epoch:
            epoch, prior = w.epoch, previous
            plain = previous if previous in ('X27', 'V27') else 'V27'
            trial = None
        changed = w.word != prior
        prior = w.word
        p = keys.get(w.answers)
        # Class B, S2 63-86: the old unconditional changed-plain take
        # counted the rejected 203-byte trial as delivered. Keep this
        # independent reference's saved plain word and next-counter ownership.
        # First-body T trials are inference; W27 opens none (S2 37.460-44.960).
        answers_trial = (trial is not None and p is not None
                         and p.epoch == w.epoch and p.counter == trial[1] and p.at > trial[2])
        rejected = answers_trial and w.word in ('X27', 'V27') and w.word != trial[0]
        if answers_trial and w.word in ('X27', 'V27', 'Z27', 'Y27'):
            trial = None
        if w.word in ('X27', 'V27'):
            plain = w.word
        # Rule 3 / rows 8,14: Z27 and held words take no bytes; first-body
        # V27 leaves its source for the announced packet, as does chirp U27.
        if (p is None or rejected or not changed
                or w.word not in ('X27', 'V27', 'T27', 'W27', 'Y27')
                or p.form == Kind.BODY and w.word == 'V27'):
            continue
        episode = episodes.get(p.at)
        if episode is None or episode in taken:
            continue
        taken.add(episode)
        if w.word == 'T27':
            trial = ('V27' if p.form == Kind.BODY else plain, (p.counter + 1) % 4, w.at)
        out.extend(p.payload)
        boundaries.append((len(out), p))
    return bytes(out), boundaries


def received(packets):
    out, boundaries = bytearray(), []
    last, body, announcing, epoch = None, None, False, None
    covered, counter, width = b'', None, 0
    for p in sorted(packets, key=lambda p: p.at):
        if epoch != p.epoch:
            epoch, last, body, announcing = p.epoch, None, None, False
            covered, counter, width = b'', None, 0
        if p.form == Kind.SHORT:
            # Rule 7: any short after a body (WS8EOC-80 12-11 v5, chirp c1).
            announcing |= p.value is not None
            continue
        if p.form not in (Kind.BODY, Kind.NORMAL, Kind.LONG, Kind.CHIRP):
            continue
        identity = p.counter, p.payload
        if identity == last:
            continue
        field = p.payload
        skip = 0
        # Rows 13–14 / rule 7: only the negotiated body prefix is replayed;
        # equal text at a new normal counter remains new source.
        if p.form == Kind.BODY:
            body, announcing = field, False
            covered, counter, width = b'', None, 0
        elif p.form == Kind.NORMAL:
            body, announcing = None, False
        elif body and announcing and field.startswith(body):
            skip, body, announcing = len(body), None, False
        elif body and announcing and p.form == Kind.CHIRP:
            take = min(len(body), len(field))
            if field[:take] == body[:take]:
                skip, body = take, body[take:]
        if p.form in (Kind.NORMAL, Kind.LONG, Kind.CHIRP):
            # Rule 4: a smaller same-counter field can cover only part of a
            # prior long; its next counter still replays that long's tail.
            if counter is not None and p.counter == (counter + 1) % 4:
                covered = covered[width:]
            elif counter != p.counter:
                covered = b''
            overlap = min(len(covered), len(field))
            if field[:overlap] == covered[:overlap]:
                skip = max(skip, overlap)
                covered += field[overlap:]
            else:
                covered = field
            counter, width = p.counter, len(field)
        field = field[skip:]
        last = identity
        out.extend(field)
        boundaries.append((len(out), p))
    return bytes(out), boundaries


def observed(turn):
    # Rule 7: our acquiring the turn does not prove that the peer retired
    # its unresolved BODY source (WS8EOC 12-11 06:02Z, 12.261/67.862).
    return [Packet.observation(r.observation)
            for r in turn.events
            if (r.observation.frame is not None or r.observation.kind == Kind.SHORT)
            and not r.observation.provisional and not r.observation.weak
            and not r.observation.unexpected and r.outcome != Registered.EXPIRED]


def check(*, source, emissions, words, peer_packets=(), delivered=b'',
          peer_source=None, previous=None, name='P4'):
    sent, tx_packets = committed(emissions, words, previous=previous)
    equal(source, sent, tx_packets, direction=name + ' TX', partial=True)
    wire, rx_packets = received(peer_packets)
    supervisor, host, host_packets, start = compress.Supervisor(), bytearray(), [], 0
    for end, packet in rx_packets:
        host.extend(supervisor.feed(wire[start:end]))
        host_packets.append((len(host), packet))
        start = end
    host = bytes(host)
    equal(host, delivered, host_packets, direction=name + ' RX')
    if peer_source is not None:
        equal(peer_source, delivered, host_packets, direction=name + ' peer source', partial=True)
    return sent, host


def check_pair(pair):
    for src, dst in ((0, 1), (1, 0)):
        sender, receiver = pair.stations[src].p4, pair.stations[dst].p4
        if sender is None or receiver is None:
            continue
        packets = [Packet.proposal(p) for p in sender._emissions.values()]
        words = []
        for p in receiver._emissions.values():
            if p.word is None:
                continue
            candidates = [(abs(p.stream_sample - q.at - round(
                (3.425 if q.form in (Kind.CHIRP, Kind.LONG) else .925) * pair.stations[src].p4.fs)
                - pair.delay), q.at) for q in packets if q.at < p.stream_sample]
            if candidates and min(candidates)[0] <= round(.15 * sender.fs):
                words.append(Word(p.stream_sample, p.word, min(candidates)[1]))
        peer = observed(receiver)
        check(source=compress.transparent(bytes(pair.sources[src])), emissions=packets,
              words=words, peer_packets=peer, delivered=bytes(pair.received[dst]),
              peer_source=bytes(pair.sources[src]), name='AB'[src] + '->' + 'AB'[dst])
