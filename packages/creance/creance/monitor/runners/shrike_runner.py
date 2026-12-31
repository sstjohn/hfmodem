# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""shrike monitor runner: live s16le on stdin -> normalised detection JSON out.

This is the whole shrike adapter. It drives the *real* decode path —
``hfmodem.shrike.rxfront.decode_events``, the same front end the live modem
receiver uses — so nothing here reimplements a decoder. What it adds is where
each event sits: the PACTOR-1 pair fit (also the corpus collector's, which
imports it from here) and the PACTOR-2 marker's carrier pair.

rxfront decodes a whole buffer at once, so the stream is carried as a run of
consecutive blocks: each stretch of fresh audio is decoded exactly once (with a
short lookback so a burst on a block boundary still resolves), events deduped
across that lookback. This avoids the redundant re-decode a sliding window would
do — which matters because the front end runs an expensive header/CS scan at
every hop a pilot is present, so on a *continuously busy* channel it decodes
slower than real time. When the live source outruns it, the runner skips the
oldest un-decoded audio to stay current: a monitor answering "what is on now"
would rather be current than complete. (This front end is being unified with
shrike's softmodem receiver; a faster entry point drops straight in here, and
the block loop stays as is.)

``--centre HZ`` makes this a track's instance: the audio is cut to ``--bw`` around
that centre and moved to 1500 Hz, offsets are reported from where the track
sits, the P3 envelope pass is off as every stream caller has it, and
``--shape`` names the families the track's width can hold (see ``SHAPES``).

A ``modes`` record narrows what it decodes from the next audio on: ``p1``,
``p2``, ``p3`` and ``robust`` (RUP beacons, under ``--unproto``), named as
:mod:`creance.monitor.switches` names them. PACTOR-1 connect frames share
rxfront's hop loop with the PACTOR-3 header search, so with ``p3`` on and
``p1`` off that loop still runs and only its PACTOR-1 events are dropped.

``normalize`` is pure and carries the confidence policy: a PACTOR-3 header or a
control signal or a PACTOR-1 callsign decoded to certainty is CONFIRMED; a shape
that was measured but not decoded is TENTATIVE, and carries shrike's own wording
for what it did and did not establish rather than a summary of it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from hfmodem.monitor import CALLSIGN, FS

BLOCK_S = 6.0                   # decode this much fresh audio at a time
LOOKBACK_S = 1.5               # re-cover the prior boundary so a straddling burst decodes
HOP_S = 0.5                     # rxfront detection hop; matches the offline monitor
                                # (finer catches the link-setup callsign, which is
                                # the point of a monitor — at higher per-block cost)
MAX_LAG_S = 30.0                # un-decoded backlog past this is skipped to stay current
COMPENSATE_HZ = 15.0            # a heard PACTOR-3 link this far off is moved home first
DEDUP_S = 0.8                   # same kind within this of an emitted event -> dup
#: Where an offline pass also looks for PACTOR-3 headers, moved home first: the
#: header search gives out 30 Hz off, and a track's instance is centred to a
#: 100 Hz grid on a centroid that is not the link's tuning.
SWEEP_HZ = (-50.0, -25.0, 25.0, 50.0)
READ_BYTES = 9600               # ~0.1 s of s16le

CONFIRMED, TENTATIVE = "confirmed", "tentative"
#: Everything this runner can decode; the flags it was started with narrow it.
MODES = frozenset(("p1", "p2", "p3", "robust"))

# `detect` is absent on purpose. Its only emitter is shrike's PACTOR-2 carrier
# pair, which this table used to grade PACTOR-3 -- a fallback default reading as a
# confident wrong answer on every line. rxfront now sets `Event.protocol` there and
# the decoder's own answer wins below; anything that reaches this table without one
# lands as UNKNOWN, which is what a kind with no protocol behind it means.
_PROTO = {"packet": "PACTOR-3", "cs": "PACTOR-3",
          "connect": "PACTOR-1", "fsk": "PACTOR-1", "p1reply": "PACTOR-1"}
_GRADE = {"packet": CONFIRMED, "cs": CONFIRMED, "connect": CONFIRMED,
          "detect": TENTATIVE, "fsk": TENTATIVE, "p1reply": TENTATIVE}
# P1-BURST and P2-PAIR, not P1-REPLY and DETECT: neither test establishes a reply
# or a mode, and the tag is the part an operator reads. See `rxfront.EVENT_KINDS`.
_TAG = {"packet": "HEADER", "detect": "P2-PAIR", "cs": "CS",
        "connect": "CONNECT", "fsk": "P1-FSK", "p1reply": "P1-BURST"}

#: Both PACTOR-1 tones and both PACTOR-2 carriers sit either side of this.
CENTRE_HZ = 1500.0
#: PACTOR-3's widest level, tones 480-2520 Hz, and the skirts: a link that opens
#: in PACTOR-1 may be here a few cycles later.
BW_HZ = 2800.0
#: How much audio the FSK pair is fitted over: one control signal, or a second of
#: anything longer.
FSK_SPAN_S = {"cs": 0.18, "unassigned": 0.18}
#: A P2 marker's bin names its carrier pair: centre = 1200 + 25 * bin Hz.
P2_BIN_HZ, P2_BIN0_HZ = 25.0, 1200.0

#: What a track's instance searches, by the width the tracker measured (the
#: aggregator names the shape). The PACTOR-3 header and control signals ride
#: tones 5 and 12, 840 Hz apart, so a PACTOR-1 or PACTOR-2 wide track cannot
#: hold them; a wide one holds no PACTOR-1 control signal or PACTOR-2 marker. A
#: link that upgrades widens its track, and the aggregator then starts the wide
#: instance beside the narrow one, fed from before the track began. Measured
#: over `watch_pactor3_maryland.wav`, the P1 control-signal search, the P3 packet
#: pass and the P3 header search are 45 %, 39 % and 6 % of what an instance
#: spends with the P3 envelope pass off; that pass alone was 89 % of the
#: whole-band runner's 68 s over the tape's 25 s, and found nothing there or on
#: any labelled PACTOR fixture that the other passes did not.
SHAPES = {"pair": dict(p3_packets=False, p3_headers=False),
          "wide": dict(p1_controls=False, p2_markers=False)}


def protocol_of(kind: str, text: str, protocol: str | None = None) -> str:
    """The protocol an event reads as.

    A control signal is not evidence of PACTOR-3. Both protocols have one and
    they are different waveforms — PACTOR-1's is four 12-bit codewords in FSK,
    PACTOR-3's is six 20-bit codewords in DBPSK on tones 5 and 12 — so mapping
    the KIND to a protocol reported "PACTOR-3 active (link decoded)" for an
    exchange that never left PACTOR-1.

    The decoder's own answer wins. `Event.protocol` carries it for the kinds
    where the kind alone cannot; the text sniff behind it is a fallback for an
    older shrike that predates the field, and is the reason this was ever
    readable at all -- it was the only place the truth appeared."""
    proto = protocol or _PROTO.get(kind, "UNKNOWN")
    if protocol is None and kind == "cs" and "PACTOR-1" in text:
        proto = "PACTOR-1"
    return proto


def normalize(t: float, kind: str, text: str, station: str = "",
              protocol: str | None = None,
              offset_hz: float | None = None, cs: int | None = None,
              grade: str | None = None) -> dict:
    """A shrike rxfront event -> a normalised detection dict.

    An unrecognised kind is reported, not fatal. The modems gain event kinds as
    their receivers grow (``p1reply`` arrived this way), and a KeyError here used
    to kill the whole runner mid-capture — losing every later detection, including
    the ones that prompted the new kind in the first place. An unknown event is
    surfaced as TENTATIVE with its own name so it is visible rather than silently
    dropped.

    A PACTOR-1 connect frame carries no CRC; the structural lock behind it
    accepts 1,080 times ungated over the corpus, so it is CONFIRMED only when
    what it names is a callsign. A track's instance read ``KO`` off a VARA
    session."""
    grade = grade or _GRADE.get(kind, TENTATIVE)
    if kind == "connect" and not _callsign(station):
        grade = TENTATIVE
    proto = protocol_of(kind, text, protocol)
    tag = (f"CS{cs + 1}" if kind == "cs" and proto == "PACTOR-3" and cs is not None
           else _TAG.get(kind, kind.upper()))
    return {"t": round(t, 3), "modem": "shrike",
            "protocol": proto,
            "kind": tag,
            "grade": grade,
            "station": station, "detail": text, "offset_hz": offset_hz}


def _callsign(station: str) -> bool:
    return len(station) >= 3 and CALLSIGN.fullmatch(station) is not None


def sent(ev) -> dict:
    """What is known of the transmission an event read, or nothing where it names a sighting."""
    if ev.kind == "packet" and ev.packet:
        level, status, payload, ok = ev.packet
        return {"sent": {"kind": "PACKET", "check": bool(ok), "payload_hex": payload.hex() if ok else None,
                         "detail": {"level": level, "status": status}}}
    if ev.kind == "connect" and ev.connect:
        named = _callsign(ev.connect.callsign)
        return {"sent": {"target": ev.connect.callsign if named else None}}
    if ev.kind == "cs":
        return {"sent": {} if ev.cs is None else {"kind": f"CS{ev.cs + 1}"}}
    return {"sent": {}} if ev.kind == "unassigned" else {}


def fsk_offset(audio) -> float | None:
    """Where a PACTOR-1 pair sits against 1400/1600 Hz, fitted on both tones, not
    the centroid, which unequal mark/space duty biases. A coarse +/-400 Hz search
    tells an adjacent FSK station from one on the channel. None means no credible
    paired peak, never 'zero offset'."""
    import numpy as np
    from scipy.signal import welch

    if len(audio) < FS // 20:
        return None
    f, power = welch(audio, FS, nperseg=min(4096, len(audio)))
    offsets = np.arange(-400., 401., 5.)
    paired = np.minimum(np.interp(CENTRE_HZ - 100 + offsets, f, power),
                        np.interp(CENTRE_HZ + 100 + offsets, f, power))
    k = int(np.argmax(paired))
    floor = np.median(power[(f > 800) & (f < 2200)])
    if paired[k] < max(floor * 6.3, 1e-18):
        return None
    return float(offsets[k])


def p2_offset(audio) -> float | None:
    """The strongest armed PACTOR-2 marker's carrier pair against 1500 Hz."""
    from hfmodem.shrike import p2rx

    armed = [(score, b) for _, b, _, _, score, _ in p2rx.find_markers(audio, FS, 0.90)
             if score >= p2rx.MARKER_ARM]
    return P2_BIN0_HZ + P2_BIN_HZ * max(armed)[1] - CENTRE_HZ if armed else None


def offset_of(audio, at: int, kind: str, protocol: str) -> float | None:
    """The event's tuning error, read off the audio at sample ``at``. PACTOR-3 has
    no search for one and reports None."""
    if protocol == "PACTOR-1":
        return fsk_offset(audio[at:at + int(FSK_SPAN_S.get(kind, 1.0) * FS)])
    if protocol == "PACTOR-2":
        return p2_offset(audio[max(0, at - FS):at + FS])
    return None


class P3Controls:
    """PACTOR-3 control signals acquired blind, and graded by the cycle they keep.

    rxfront reads a control signal only where the header pilot points, which on
    a monitor is almost never: over `data/evidence/d4fc86f524245ec4e3ef07d6d809922948928cedd1ffdccebc2c63994f6df6ee`, a VE3KPG link in
    PACTOR-3 both ways with 54 control signals in the arm's log, it named one.
    `p3acquire.control_signal` is the arm's own entry-time search -- every
    codeword over +/-75 Hz, two adjacent timings agreeing, the burst's own
    extent -- and over the same audio it names 101 at 5 % of real time.

    A bare codeword has no CRC, and VARA PSK can spell one: two VARA fixtures
    gave nine at +31 and +52 Hz, where a 600 s stretch of a busy 40 m band read
    at ten centres gave none. What they lack is PACTOR-3's shape and its
    cycle. `rxfront.p3_comb_db` over the codeword reads VARA at -2.1..+3.2 dB
    and real control signals at +6.8..+38 on a link heard here, but only
    -1.3..+11.5 on KB5LZK heard 726 miles off, whose codewords keep one
    1.25 s cycle to 30 ms thirty times running. So a codeword is said when its
    comb stands over `COMB_DB`, or when two earlier ones at its frequency sit
    whole cycles before it; that second test, or a CRC-valid changeover body,
    is what confirms one. The nine VARA detections made one such pair each and no three.
    """

    WIN_S, HOP_S = 2.0, 1.0      # windows the search is given; it refuses > 4 s
    CYCLE_S = 1.25               # a long cycle is three of these
    RASTER_S = 0.03
    SAME_HZ = 3.0
    CHAIN_S = 15.0
    COMB_DB = 5.0
    #: Two codewords this far apart on the cycle are two answer instants.
    PHASES_S = 0.06
    SESSION_EVERY_S = 60.0

    def __init__(self) -> None:
        self.heard: list[tuple[float, float]] = []      # (t, hz), every acquisition
        self.chained: list[tuple[float, float]] = []    # the ones that kept a cycle
        self.paired_at = -1e9

    def _on_cycle(self, dt: float) -> bool:
        return abs((dt + self.CYCLE_S / 2) % self.CYCLE_S - self.CYCLE_S / 2) <= self.RASTER_S

    def _earlier(self, t: float, hz: float) -> int:
        return sum(1 for pt, phz in self.heard
                   if 0.3 < t - pt <= self.CHAIN_S and abs(hz - phz) <= self.SAME_HZ
                   and self._on_cycle(t - pt))

    def read(self, audio, t0: float) -> list[tuple[float, object, float, str, str]]:
        """``(t, event, hz, grade, note)`` for each codeword said in ``audio``,
        which starts at stream second ``t0``."""
        from hfmodem.shrike import p3acquire, rxfront

        win, hop = int(self.WIN_S * FS), int(self.HOP_S * FS)
        out = []
        for lo in range(0, max(1, len(audio) - win + hop), hop):
            got = p3acquire.control_signal(audio[lo:lo + win])
            if got is None:
                continue
            at = lo + got.event.start
            t = t0 + at / FS
            if any(abs(t - pt) < 0.3 for pt, _ in self.heard):
                continue
            hz = got.offset_hz
            earlier = self._earlier(t, hz)
            self.heard.append((t, hz))
            comb = rxfront.p3_comb_db(audio[at:at + int(0.2 * FS)], FS, hz)
            body = got.event.packet is not None
            if not (body or earlier >= 2 or comb >= self.COMB_DB):
                continue
            if earlier:
                self.chained.append((t, hz))
            grade = CONFIRMED if body or earlier >= 2 else TENTATIVE
            note = (f"  comb {comb:+.1f} dB, {earlier} earlier on its "
                    f"{self.CYCLE_S:g} s cycle")
            out.append((t, got.event, hz, grade, note))
        self.heard = [(t, hz) for t, hz in self.heard if t > t0 - self.CHAIN_S]
        return out

    def offset_hz(self, t: float) -> float | None:
        """Where the chained codewords put this link, for the header search."""
        hz = sorted(h for pt, h in self.chained if t - pt <= self.CHAIN_S)
        return hz[len(hz) // 2] if hz else None

    def session(self, t: float) -> dict | None:
        """Two answer instants on one cycle inside `CHAIN_S`: the two stations
        of a session, heard as one. Said once a minute at most."""
        recent = [(pt, hz) for pt, hz in self.chained if t - pt <= self.CHAIN_S]
        self.chained = recent
        if t - self.paired_at < self.SESSION_EVERY_S:
            return None
        phase = lambda pt: pt % self.CYCLE_S
        for i, (ta, ha) in enumerate(recent):
            for tb, hb in recent[i + 1:]:
                gap = (phase(tb) - phase(ta)) % self.CYCLE_S
                gap = min(gap, self.CYCLE_S - gap)
                if gap > self.PHASES_S or abs(ha - hb) > 2 * self.SAME_HZ:
                    self.paired_at = t
                    return normalize(t, "session",
                                     f"two answer instants {gap * 1e3:.0f} ms apart "
                                     f"on one {self.CYCLE_S:g} s cycle, at {ha:+.1f} "
                                     f"and {hb:+.1f} Hz: both ends of one link",
                                     protocol="PACTOR-3", grade=TENTATIVE)
        return None


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def event_record(ev, text, shift=lambda hz: hz):
    from dataclasses import asdict

    lines = text.lines(ev)
    meta = ev.monitor
    offset = shift(1200 + 25 * meta.bin_pair - 1500) if meta and ev.kind != 'gap' else None
    obj = normalize(ev.t, ev.kind, ev.text, protocol=ev.protocol, offset_hz=offset)
    if meta:
        obj['monitor'] = asdict(meta)
        obj['monitor']['field'] = meta.field.hex()
    if ev.packet:
        sl, status, payload, ok = ev.packet
        obj['packet'] = [sl, status, payload.hex(), ok]
        obj['text_lines'] = lines
    return obj | sent(ev)


class UnprotoDelivery:
    """Separate passive subscriber; never delivers to the contact state machine."""

    def __init__(self, source="band", offset=None):
        from hfmodem.shrike import rup, pchat_lead, pchat_unproto, unproto
        self.collector = unproto.Collector(source=source)
        self.rup = rup.Collector(source=source, fs=FS)
        self.leads = rup.Collector(source=source, fs=FS, observe=pchat_lead.observe)
        self.parser = pchat_unproto.Parser()
        self.offset = offset or (lambda hz: hz)

    def rup_observations(self, observations):
        for obs in observations:
            record = normalize(obs.end_sample / FS, 'rup-beacon', obs.render(),
                               obs.call or '', 'RUP', offset_hz=self.offset(obs.frequency_offset),
                               grade=CONFIRMED)
            record['t_start'] = obs.first_sample / FS
            record['monitor'] = dict(unproto=True, event='rup', raw=obs.raw.hex(),
                                     source=obs.source, epoch=obs.epoch, fs=FS,
                                     first_sample=obs.first_sample, end_sample=obs.end_sample,
                                     frequency_offset=obs.frequency_offset, snr_db=obs.snr_db)
            _emit(record)

    def gateways(self, observations):
        from hfmodem.shrike.pchat_unproto import parse
        for obs in observations:
            if obs.envelope and obs.envelope.startswith(b'<5|'):
                message = parse(obs.envelope, obs.first_sample / FS, obs.end_sample / FS, obs.source, epoch=obs.epoch)
                if message and message.check_status == 'valid':
                    self.messages([message], form='robust lead', snr_db=obs.snr_db)

    def messages(self, messages, **details):
        from hfmodem.shrike.pchat_unproto import Envelope, safe_text
        for message in messages:
            complete = isinstance(message, Envelope)
            meta = dict(unproto=True, event='envelope' if complete else 'fragment',
                        raw=message.raw.hex(), source=message.source,
                        epoch=message.epoch, first_heard=message.first_heard,
                        last_heard=message.last_heard, **details)
            if complete:
                meta.update(fields=[f.hex() for f in message.fields], check_status=message.check_status)
            else:
                meta['reason'] = message.reason
            record = normalize(message.last_heard, 'pchat' if complete else 'fragment',
                               message.render() if complete else f'{message.reason}: {safe_text(message.raw)}',
                               safe_text(message.sender) if complete else '', 'PACTOR-1', grade=TENTATIVE)
            record['monitor'] = meta
            _emit(record)

    def deliver(self, events):
        from hfmodem.shrike.pchat_unproto import safe_text
        for event in events:
            now = event.sample / FS
            meta = dict(unproto=True, event=event.kind, sample=event.sample,
                        source=event.source, epoch=event.epoch, copies=event.copies)
            if event.observation:
                obs = event.observation
                meta.update(first_sample=obs.first_sample, end_sample=obs.end_sample,
                            baud=obs.baud, inverted=obs.inverted, header=obs.header,
                            field=obs.field.hex(), status=obs.status, crc=obs.crc.hex(),
                            payload=obs.payload.hex(), validation=obs.validation)
            if event.kind == 'text':
                meta.update(data=event.data.hex(), blocks=[(c, b.hex()) for c, b in event.blocks])
                detail = safe_text(event.data)
            else:
                detail = event.reason or f'P1 RF copy {event.copies}'
            if event.kind == 'gap':
                meta.update(reason=event.reason, lost_samples=event.lost_samples)
            record = normalize(now, 'unproto-' + event.kind, detail, protocol='PACTOR-1',
                               grade=CONFIRMED if event.kind != 'gap' else TENTATIVE)
            record['monitor'] = meta
            _emit(record)
            if event.kind == 'gap':
                self.messages(self.parser.gap(event.reason, now))
            elif event.kind == 'text':
                self.messages(self.parser.feed(event.data, now, source=event.source, epoch=event.epoch))
            else:
                self.messages(self.parser.advance(now))

    def push(self, samples, first_sample, epoch, modes=MODES):
        if "p1" in modes:
            self.deliver(self.collector.push(samples, first_sample, epoch))
            self.messages(self.parser.advance(self.collector.decoded_sample / FS))
        if "robust" in modes:
            self.rup_observations(self.rup.push(samples, first_sample, epoch))
            self.gateways(self.leads.push(samples, first_sample, epoch))

    def gap(self, reason, sample, lost_samples=0, epoch=None):
        self.rup_observations(self.rup.gap())
        self.gateways(self.leads.gap())
        self.deliver(self.collector.gap(reason, sample=sample, lost_samples=lost_samples, epoch=epoch))

    def flush(self):
        self.deliver(self.collector.flush())
        self.rup_observations(self.rup.flush())
        self.gateways(self.leads.flush())
        self.messages(self.parser.gap('eof'))


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indexed-v1", action="store_true")
    ap.add_argument("--unproto", action="store_true",
                    help="also deliver passive P1 envelopes and RUP beacons")
    ap.add_argument("--unproto-only", action="store_true",
                    help="receive-only P1 bytes, PACTOR chat envelopes and RUP beacons")
    ap.add_argument("--centre", type=float)
    ap.add_argument("--bw", type=float, default=BW_HZ)
    ap.add_argument("--shape", choices=sorted(SHAPES))
    ap.add_argument("--recording", action="store_true",
                    help="read every PACTOR-2 slot to its end, whatever time it takes")
    ap.add_argument("--exhaustive", action="store_true",
                    help="for a recording: half the header hop, twice the lookback, the "
                         "PACTOR-3 header search either side, and no PACTOR-2 slot deadline")
    return ap


def main(argv: list[str] | None = None) -> int:
    import numpy as np
    from hfmodem.shrike import monitor, p2stream, p3acquire, rxfront
    from creance.monitor.transport import raw_records, read_records

    from hfmodem.monitor.channel import tuned

    ap = build_parser()
    args = ap.parse_args(argv)
    if args.unproto_only and args.shape == "wide":
        ap.error("passive P1 requires a pair or whole-band input")
    chan = tuned(args.centre, args.bw)
    shift = chan.offset if chan else (lambda hz: hz)
    prune = dict(SHAPES.get(args.shape, {}), p3_envelope=False) if chan else {}
    hop_s, lookback_s = (HOP_S / 2, LOOKBACK_S * 2) if args.exhaustive else (HOP_S, LOOKBACK_S)
    p3 = P3Controls() if not args.unproto_only and prune.get("p3_headers", True) else None
    p2 = p2stream.P2Stream(channel=str(args.centre or 'band'), budget=not (args.recording or args.exhaustive))
    passive = (UnprotoDelivery(str(args.centre or 'band'), shift)
               if (args.unproto or args.unproto_only) and args.shape != 'wide' else None)
    text = monitor._Text()
    said_text = monitor._Text()     # PACTOR-1 and -3 fields; PACTOR-2's run in `text`
    text_epoch = None
    source_end = channel_end = None
    source_epoch = 0
    queue_age = 0.0
    dispatch_costs = []
    pending_cost = 0.0
    buf = np.zeros(0, dtype=float)
    base = 0                       # global sample index of buf[0]
    done = 0                       # samples from base already decoded
    emitted: list[tuple[float, tuple[str, str]]] = []
    block, lookback = int(BLOCK_S * FS), int(lookback_s * FS)
    on = MODES

    def decode(lo: int, hi: int) -> None:
        nonlocal emitted
        started = time.monotonic()
        if args.unproto_only or hi - lo < FS // 2:
            return
        t0 = (base + lo) / FS

        def said(t: float, kind: str, proto: str) -> bool:
            if any(k == (kind, proto) and abs(t - pt) < DEDUP_S for pt, k in emitted):
                return True
            emitted.append((t, (kind, proto)))
            return False

        audio = buf[lo:hi]
        heard_hz = session = None
        found = []
        p1_on, p3_on = "p1" in on, "p3" in on
        if p3 and p3_on:
            for t, ev, hz, grade, note in p3.read(audio, t0):
                if not said(t, ev.kind, "PACTOR-3"):
                    found.append((ev, normalize(t, ev.kind, ev.text + note, protocol="PACTOR-3",
                                                offset_hz=shift(hz), cs=ev.cs, grade=grade)))
            session = p3.session((base + hi) / FS)
            heard_hz = p3.offset_hz((base + hi) / FS)
        # A track's channel is centred to a 100 Hz grid on a centroid, and the
        # header search gives out 30 Hz off: measured over the VE3KPG link, 16
        # headers at -15..+15 Hz, 14 at +30, 7 at +45.
        home = heard_hz if chan and heard_hz is not None and abs(heard_hz) >= COMPENSATE_HZ else 0.0
        if home:
            audio = p3acquire.compensate(audio, home)
        options = dict(prune, p2_markers=False, p1_marker_veto=True,
                       monitor_p2_frames=p2.frames(t0, (base + hi) / FS))
        if not p1_on:
            options["p1_controls"] = False
        if not p3_on:
            options.update(p3_headers=False, p3_packets=False)
        for ev in rxfront.decode_events(audio, hop_s=hop_s, **options) if p1_on or p3_on else ():
            t = t0 + ev.t
            proto = protocol_of(ev.kind, ev.text, getattr(ev, "protocol", None))
            if (proto == "PACTOR-1" and not p1_on or proto == "PACTOR-3" and not p3_on
                    or said(t, ev.kind, proto)):
                continue
            station = getattr(ev.connect, "callsign", "") if ev.connect else ""
            offset = shift(offset_of(buf, lo + max(0, int(ev.t * FS)), ev.kind, proto))
            found.append((ev, normalize(t, ev.kind, ev.text, station, proto, offset, cs=ev.cs)))
        if args.exhaustive and p3_on and prune.get("p3_headers", True):
            for hz in SWEEP_HZ:
                moved = p3acquire.compensate(buf[lo:hi], home + hz)
                for ev in rxfront.decode_events(moved, hop_s=hop_s, p3_envelope=False,
                                                p1_controls=False, p2_markers=False):
                    proto = protocol_of(ev.kind, ev.text, getattr(ev, "protocol", None))
                    if proto == "PACTOR-3" and not said(t0 + ev.t, ev.kind, proto):
                        found.append((ev, normalize(t0 + ev.t, ev.kind, ev.text, protocol=proto,
                                                    offset_hz=shift(home + hz), cs=ev.cs)))
        # In the order they were sent: the compressed stream runs across fields.
        for ev, obj in sorted(found, key=lambda f: f[1]["t"]):
            if ev.packet:
                sl, status, payload, ok = ev.packet
                obj.update(packet=[sl, status, payload.hex(), ok], text_lines=said_text.lines(ev))
            _emit(obj | sent(ev))
        if session:
            _emit(session)
        _emit({"heard": round(min((base + hi) / FS - lookback_s,
                                  p2.decoded_s if "p2" in on else float("inf")), 3)})
        cutoff = (base + hi) / FS - (BLOCK_S + lookback_s)
        emitted = [(t, k) for t, k in emitted if t > cutoff]
        dispatch_costs.append(time.monotonic() - started)
        del dispatch_costs[:-4096]

    def compact() -> None:
        nonlocal buf, base, done
        keep = max(0, done - lookback)
        if keep:
            buf = buf[keep:]
            base += keep
            done -= keep

    def emit_p2(events):
        nonlocal text, text_epoch
        for ev in events:
            if (ev.kind == 'packet' and ev.monitor and text_epoch is not None
                    and ev.monitor.epoch != text_epoch):
                text = monitor._Text()
            if ev.kind == 'packet' and ev.monitor:
                text_epoch = ev.monitor.epoch
            _emit(event_record(ev, text, shift))
            if ev.kind == 'gap':
                text = monitor._Text()
                text_epoch = None

    def reset(t0, count, reason, epoch, resume=None):
        nonlocal buf, base, done, chan, p3, source_end, channel_end, source_epoch, emitted, text, said_text, pending_cost
        if passive:
            passive.gap(reason, t0, count, epoch)
        if not args.unproto_only:
            emit_p2(p2.gap(t0, count, reason=reason, epoch=epoch, resume=resume))
        buf = np.empty(0)
        pending_cost = 0.0
        base, done = t0 + count if resume is None else resume, 0
        source_end = channel_end = base
        source_epoch = epoch
        chan = tuned(args.centre, args.bw)
        p3 = P3Controls() if not args.unproto_only and prune.get('p3_headers', True) else None
        emitted.clear()
        text, said_text = monitor._Text(), monitor._Text()

    def accept(x):
        nonlocal buf, done, channel_end, pending_cost
        if args.unproto_only:
            started = time.monotonic()
            passive.push(x, channel_end, source_epoch, on)
            channel_end += len(x)
            dispatch_costs.append(time.monotonic() - started)
            del dispatch_costs[:-4096]
            return
        while len(x):
            n = min(len(x), block - (len(buf) - done))
            part, x = x[:n], x[n:]
            started = time.monotonic()
            if passive:
                passive.push(part, channel_end, source_epoch, on)
            if "p2" in on:
                emit_p2(p2.push(part, channel_end, epoch=source_epoch))
            pending_cost += time.monotonic() - started
            channel_end += n
            buf = np.concatenate((buf, part))
            if len(buf) - done >= block:
                decode(max(0, done - lookback), done + block)
                dispatch_costs[-1] += pending_cost
                pending_cost = 0.0
                done += block
                compact()

    if not (chan or args.unproto_only):
        # Before any block, so a console ordering every runner's detections
        # never says another's ahead of this one's first block.
        _emit({"heard": 0.0})
    records = read_records(sys.stdin.buffer) if args.indexed_v1 else raw_records(sys.stdin.buffer, READ_BYTES)
    try:
        for record in records:
            if record.kind == 'modes':
                on = frozenset(record.pcm.decode().split(',')) - {''}
                continue
            if record.queued_at:
                queue_age = max(queue_age, time.time() - record.queued_at)
            if record.kind == 'gap':
                reset(record.t0, record.count, 'transport', record.epoch)
                continue
            if source_end is None:
                source_end = channel_end = base = record.t0
                source_epoch = record.epoch
            elif record.epoch != source_epoch or record.t0 != source_end:
                restart = record.epoch != source_epoch
                reset(record.t0 if restart else min(record.t0, source_end),
                      0 if restart else abs(record.t0-source_end),
                      'restart' if restart else 'range', record.epoch, resume=record.t0)
                source_end = channel_end = base = record.t0
            if record.kind == 'eof':
                break
            x = np.frombuffer(record.pcm, '<i2').astype(float) / 32768.0
            if len(buf) - done + len(x) > MAX_LAG_S * FS:
                start = base + done
                skipped = record.t0 + record.count - block - start
                reset(start, skipped, 'lag', record.epoch)
                x = x[-block:]
            source_end = record.t0 + record.count
            started = time.monotonic()
            fresh = chan.push(x) if chan else x
            pending_cost += time.monotonic() - started
            accept(fresh)
    except ValueError:
        reset(source_end or 0, 0, 'transport-error', source_epoch)
        raise
    if chan:
        accept(chan.flush())
    started = time.monotonic()
    if passive:
        passive.flush()
    if not args.unproto_only:
        emit_p2(p2.flush())
    pending_cost += time.monotonic() - started
    if len(buf) > done:
        count = len(dispatch_costs)
        decode(max(0, done - lookback), len(buf))
        if len(dispatch_costs) > count:
            dispatch_costs[-1] += pending_cost
    if not args.unproto_only:
        emit_p2(p2.eof())
    if args.indexed_v1 or chan:
        from dataclasses import asdict
        _emit({'heard': (source_end or 0) / FS,
           'unproto_stats': asdict(passive.collector.stats) if passive else None,
           'rup_stats': asdict(passive.rup.stats) if passive else None,
           'p2_stats': {'gaps': p2.stats.gaps, 'lost_samples': p2.stats.lost_samples,
                        'overloads': p2.stats.overloads, 'trials': p2.stats.trials,
                        'acquisition_seconds': p2.stats.acquisition_seconds,
                        'slot_seconds': [s.seconds for s in p2.stats.slots],
                        'dispatch_seconds': dispatch_costs, 'queue_age_seconds': queue_age}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
