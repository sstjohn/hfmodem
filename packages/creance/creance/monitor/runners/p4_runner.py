# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""PACTOR-4 monitor runner: live s16le on stdin -> normalised detection JSON out.

This is the whole PACTOR-4 adapter. It needs the source tree beside it, and the
startup probe says so where it is not. Three readers share the stream:

- The entry chirp is acquired blind by ``corpuslib.detector.chirp_events``: a
  dual-lane header search whose timing and carrier offset must agree, then the
  chirp's own CRC reader. A chirp can sit anywhere in the passband, so each
  window's spectrogram is fitted to its carrier pair first, and the header
  search runs again wherever a pair stands clear off the nominal centre.
- Every other packet is found and decoded by ``pchat_watch.p4stream.Reader``, at
  any carrier within 1300 Hz of the centre and at any time. Each is a
  ``P4-FRAME`` with its form, level and text, CONFIRMED on its CRC. A packet
  sent again is marked as a repeat and its text is not printed twice. A packet
  found but not read is TENTATIVE, under its form's name.
- Bursts that carry no CRC are named by ``p4oracle``, while a link is followed
  or where the SF-16 spreading statistic says there is one: ``P4-WORD`` for a
  word of the bank, CONFIRMED on its match, and ``P4-ROBUST-SHORT``,
  ``P4-ROBUST-CS``, ``P4-ROBUST+BLOCK`` or ``P4-HEADER`` by length, TENTATIVE.
  ``P4-SPREAD`` marks a stretch where the statistic is all there is.

The stream is read in 2 s steps. Where the readers fall behind live audio, naming
bursts is given up first, then the search for packets outside the link's own
slots; no audio is skipped.

``--centre HZ`` makes this a track's instance: the audio is cut to ``--bw`` around
that centre and moved to 1500 Hz, packets are read within 400 Hz of it, and the
offset is reported from where the track sits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from hfmodem.monitor import FS

#: The chirp's sweep and its skirts, when no width is asked for.
BW_HZ = 2800.0
READ_BYTES = 9600               # ~0.1 s of s16le
STEP_S = 2.0
LOOKBACK_S = 5.0
#: How long after its start a burst is named. A packet it may be a piece of has
#: ended and been read by then, so the pieces a fade leaves are not named apart.
SETTLED_S = 4.6
#: No detection still to come starts earlier than this before what was read.
HEARD_S = 5.0
MAX_OFFSET_HZ = 60.0            # the header search either side of its centre
#: A track's centroid is not the chirp's centre until the chirp has run: over the
#: four recorded Dragon chirps the first track report sat 180-218 Hz off it, and
#: the channel has already cut every other signal away, so the search widens.
TRACK_OFFSET_HZ = 320.0
#: How far from a track's centre a packet's carrier may be. Farther out it is
#: another track's, or the whole band's, heard through this one's skirts.
TRACK_SPAN_HZ = 400.0
#: The least a channel must hold either side of its centre to pass a packet.
PACKET_HALF_HZ = 900.0
SPREAD_WIN_S = 0.5              # the window `p4sig.SPREAD_KNEE` was measured on
SPREAD_HOP_S = 0.25
DEDUP_S = 0.75
#: How far behind the stream burst naming stops, and the search for packets.
SHED_NAMES_S, SHED_SEARCH_S = 1.5, 3.0

CONFIRMED, TENTATIVE = "confirmed", "tentative"
#: What each form is called where it was found and not read.
UNREAD = {"robust-long": "P4-ROBUST-LONG", "robust-long/SL4": "P4-ROBUST-LONG",
          "normal-long": "P4-NORMAL-LONG", "normal-short": "P4-NORMAL",
          "break-in": "P4-BREAKIN"}


def normalize(t: float, kind: str, detail: str = "",
              offset_hz: float | None = None, grade: str | None = None) -> dict:
    """A PACTOR-4 sighting -> a normalised detection dict."""
    return {"t": round(t, 3), "modem": "p4", "protocol": "PACTOR-4",
            "kind": kind,
            "grade": grade or (CONFIRMED if kind == "P4-CHIRP-CRC" else TENTATIVE),
            "station": "", "detail": detail,
            "offset_hz": None if offset_hz is None else round(offset_hz, 1)}


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def packet(t: float, kind: str, form: str, level: str | None, status: int, data: bytes,
           text: bytes, offset_hz: float | None, *, repeat: bool = False, note: str = "") -> dict:
    """A CRC-valid packet and the text it adds."""
    from hfmodem.shrike import pchat_unproto

    det = normalize(t, kind, f"{f'SL{level} ' if level else ''}{form} {len(data)}B "
                    f"status=0x{status:02x}  [CRC valid]"
                    + ("; repeat" if repeat else "") + (f"; {note}" if note else ""),
                    offset_hz, grade=CONFIRMED)
    det.update(packet=[level, status, data.hex(), True],
               text_lines=[pchat_unproto.safe_text(line) for line in text.splitlines() if line],
               sent=dict(check=True, payload_hex=data.hex(), detail=dict(level=level, status=status)))
    return det


def spreads(audio, t0: float) -> list[tuple[float, float]]:
    """(time, score) of each SF-16 window in ``audio`` over the knee."""
    from hfmodem.shrike import p4sig

    win, hop = int(SPREAD_WIN_S * FS), int(SPREAD_HOP_S * FS)
    scores = ((t0 + i / FS, p4sig.spread_score(audio[i:i + win]))
              for i in range(0, len(audio) - win + 1, hop))
    return [(t, score) for t, score in scores if score >= p4sig.SPREAD_KNEE]


def bursts(audio, t0: float, after: float, upto: float, read) -> tuple[list[dict], list[str]]:
    """Each robust burst that starts in ``after`` to ``upto`` named by `p4oracle`,
    and the classes of the rest. ``read(start, end)`` tells which a packet
    accounts for. No offset: the spread's carrier does not place a burst."""
    from hfmodem.shrike import p4oracle, p4words

    def skip(start: float, end: float) -> bool:
        return not after < start <= upto or read(start, end)

    rows = []
    near = max(0, int((after - t0 - .5) * FS))
    hits = [(hit.first_chip / FS, hit) for hit in p4oracle.word_scan(
        audio[near:int((upto - t0 + 1) * FS)], FS, origin=near)]
    for onset, duration in p4oracle.bursts(audio, FS):
        if (skip(t0 + onset, t0 + onset + duration)
                or any(onset < at + hit.duration_s and at < onset + duration for at, hit in hits)):
            continue
        row = p4oracle.read_burst(audio, onset, duration, FS, headers=False)
        if row["despread_fraction"] >= p4oracle.ROBUST_FRACTION_KNEE:
            piece = audio[int(onset * FS):int((onset + duration) * FS)]
            word, score = p4words.match(p4oracle.despread_word(piece, FS))
            row.update(word=word, word_score=round(score, 4))
        row["reply_class"] = p4oracle._classify(row, duration)
        rows.append(row)
    for onset, hit in hits:
        if not skip(t0 + onset, t0 + onset + hit.duration_s):
            rows.append(dict(p4oracle.read_burst(audio, onset, hit.duration_s, FS, headers=False),
                             word=hit.word, word_score=round(hit.score, 4),
                             reply_class=f"p4-word:{hit.word}"))
    named, other = [], []
    for row in rows:
        cls = row["reply_class"]
        if not cls.startswith("p4-") or cls.endswith("?"):
            other.append(cls)
            continue
        kind = cls.partition(":")[0].upper()
        note = p4oracle.word_note(row)
        named.append(normalize(
            t0 + row["onset_ms"] / 1e3, kind,
            f"{cls}  {row['duration_ms']:.0f} ms, spread {row['spread_score']:.2f}"
            + (f", {note}" if note else ""),
            grade=CONFIRMED if kind == "P4-WORD" and row["word"] else None))
        if kind == "P4-WORD" and row["word"]:
            named[-1]["sent"] = {"detail": {"word": str(row["word"])}}
    return named, other


class Pace:
    """How far the readers are behind a stream that arrives as it is heard.

    A read that waits for its audio has caught up with the stream; the audio
    taken in since, against the time that took, is the lag."""

    WAITED_S = .005

    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self.at, self.audio_s = clock(), 0.0

    def read(self, stream, size: int) -> bytes:
        began = self.clock()
        raw = stream.read(size)
        now = self.clock()
        if now - began > self.WAITED_S:
            self.at, self.audio_s = now, 0.0
        else:
            self.audio_s += len(raw) / 2 / FS
        return raw

    @property
    def lag_s(self) -> float:
        return self.clock() - self.at - self.audio_s


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path.cwd() / "tools"))
    import numpy as np
    from corpuslib import detector
    from hfmodem.monitor.channel import tuned
    from hfmodem.shrike import p4chirp, p4frame
    from pchat_watch import p4stream

    ap = argparse.ArgumentParser()
    ap.add_argument("--centre", type=float)
    ap.add_argument("--bw", type=float, default=BW_HZ)
    ap.add_argument("--recording", action="store_true",
                    help="read every window at the pace of the decoder")
    ap.add_argument("--exhaustive", action="store_true",
                    help="for a recording: the track's header search over the whole band, "
                         "every burst named, the receiver's own windows read as well, and "
                         "nothing given up for time")
    args = ap.parse_args(argv)
    chan = tuned(args.centre, args.bw)
    shift = chan.offset if chan else (lambda hz: hz)
    search = TRACK_OFFSET_HZ if chan or args.exhaustive else MAX_OFFSET_HZ

    reader = p4stream.Reader(TRACK_SPAN_HZ) if chan else p4stream.Reader()
    narrow = chan is not None and chan.half_hz < PACKET_HALF_HZ
    pace = Pace()
    warned = False
    buf = np.zeros(0)
    base = 0                       # global sample index of buf[0]
    done = 0                       # samples from base already decoded
    settled = -1.0                 # bursts that start before this are named
    spread: list[tuple[float, float]] = []
    emitted: list[tuple[float, tuple | str]] = []
    step, lookback = int(STEP_S * FS), int(LOOKBACK_S * FS)
    whole = round(p4chirp.PACKET_S * FS)

    def family(kind: str) -> str:
        return "P4-CHIRP" if kind.startswith("P4-CHIRP") else kind

    def key(det: dict) -> tuple | str:
        """What a detection is known by for a moment. Two stations' packets can
        start together, so a packet is its status and bytes."""
        return tuple(det["packet"][1:3]) if det["kind"] == "P4-FRAME" else family(det["kind"])

    def new(t: float, said: tuple | str) -> bool:
        return not any(said == k and abs(t - at) < DEDUP_S for at, k in emitted)

    def chirps(audio, t0: float, final: bool, wide: bool) -> list[dict]:
        events = detector.chirp_events(audio, search)
        if wide and not chan:
            centre, strength = detector.chirp_carrier(audio)
            if strength >= detector.CARRIER_KNEE and abs(centre) > search / 2:
                events += detector.chirp_events(audio, search, centre)
        out = []
        for ev in sorted(events, key=lambda ev: ev["t"]):
            t = t0 + ev["t"]
            if not (final or ev["t"] * FS + whole <= len(audio)) or not new(t, family(ev["kind"])):
                continue
            if "raw_hex" not in ev:
                out.append(normalize(t, ev["kind"], ev["detail"], shift(ev["offset_hz"])))
                continue
            data = bytes.fromhex(ev["raw_hex"])
            pkt = reader.note(round(t * FS), p4chirp.PACKET_S, ev["offset_hz"], p4frame.Frame(
                data, p4frame.Status.from_byte(ev["status"]), 0))
            out.append(packet(t, ev["kind"], "entry chirp", pkt.level, ev["status"], data,
                              pkt.text, shift(ev["offset_hz"]), repeat=pkt.repeat))
            emitted.append((t, "P4-CHIRP"))
        return out

    def packets(audio, final: bool, link_only: bool) -> list[dict]:
        if narrow:
            return []
        read, unread = reader.push(audio, last=final, link_only=link_only)
        return [packet(p.at / FS, "P4-FRAME", p.form.replace("-", " "), p.level,
                       p.frame.status.byte, p.frame.data, p.text, shift(p.cfo_hz),
                       repeat=p.repeat) for p in read] + [
            normalize(f.at / FS, UNREAD[f.form.name],
                      f"{f.form.name.partition('/')[0].replace('-', ' ')} found, not read; "
                      f"match {f.strength:.2f}", shift(f.cfo_hz)) | {"sent": {"check": False}}
            for f in unread]

    def words(audio, t0: float, upto: float, said: list[float]) -> list[dict]:
        def read(start: float, end: float) -> bool:
            return reader.covers(start * FS, end * FS)

        named, other = bursts(audio, t0, settled, upto, read)
        said = [*said, *(d["t"] for d in named), *(at for at, _ in emitted)]
        # The spread places nothing, so it is given only where nothing else is.
        alone = [(score, t) for t, score in spread
                 if t <= upto and not any(abs(t - at) < LOOKBACK_S for at in said)]
        if alone:
            score, t = max(alone)
            named.append(normalize(t, "P4-SPREAD", f"SF-16 spread {score:.3f}" + (
                f"; its bursts read {', '.join(sorted(set(other)))}" if other else "")))
        return named

    def receiver(audio, t0: float) -> list[dict]:
        from pchat_watch.pactor import p4_fields

        return [packet(t0 + row["offset_s"], "P4-FRAME", row["packet_kind"], row["level"],
                       row["status"], bytes.fromhex(row["raw_hex"]), bytes.fromhex(row["text_hex"]),
                       None if row.get("cfo_hz") is None else shift(row["cfo_hz"]),
                       note=row["reason"] or "") for row in p4_fields(audio, FS)
                if not reader.covers((t0 + row["offset_s"]) * FS, (t0 + row["end_offset_s"]) * FS)]

    def decode(lo: int, hi: int, final: bool) -> None:
        nonlocal emitted, settled, spread, warned
        audio, t0, end = buf[lo:hi], (base + lo) / FS, (base + hi) / FS
        lag = 0.0 if args.recording or args.exhaustive else pace.lag_s
        if lag >= SHED_NAMES_S and not warned:
            print("PACTOR-4 is behind live audio. Skipping some searches.", file=sys.stderr, flush=True)
            warned = True
        found = chirps(audio, t0, final, lag < SHED_NAMES_S)
        found += packets(buf[done:hi], final, lag >= SHED_SEARCH_S)
        if args.exhaustive:
            found += receiver(audio, t0)
        upto = end if final else end - SETTLED_S
        if lag < SHED_NAMES_S:
            fresh = max(lo, done - int(SPREAD_HOP_S * FS))
            spread += spreads(buf[fresh:hi], (base + fresh) / FS)
            if spread or reader.linked(end * FS) or args.exhaustive:
                found += words(audio, t0, upto, [d["t"] for d in found])
        settled = upto
        spread = [(t, score) for t, score in spread if t > upto]
        for det in sorted(found, key=lambda d: d["t"]):
            if det["kind"] == "P4-CHIRP-CRC" or new(det["t"], key(det)):
                emitted.append((det["t"], key(det)))
                _emit(det)
        _emit({"heard": round(max(0.0, end - HEARD_S), 3)})
        emitted = [(t, k) for t, k in emitted if t > end - 2 * LOOKBACK_S]

    if not chan:
        _emit({"heard": 0.0})
    while raw := pace.read(sys.stdin.buffer, READ_BYTES):
        x = np.frombuffer(raw, "<i2").astype(float) / 32768.0
        buf = np.concatenate([buf, chan.push(x) if chan else x])
        while len(buf) - done >= step:
            decode(max(0, done - lookback), done + step, final=False)
            done += step
            keep = max(0, done - lookback)
            buf, base, done = buf[keep:], base + keep, done - keep
    if chan:
        buf = np.concatenate([buf, chan.flush()])
    decode(max(0, done - lookback), len(buf), final=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
