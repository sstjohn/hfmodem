# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""besra monitor runner: live s16le on stdin -> normalised detection JSON out.

This is the whole besra adapter. It drives the *real* decode path —
``hfmodem.besra.phy.demodulator.Demodulator``, the same demodulator the live
receiver and ``python -m hfmodem.besra.monitor`` run — so nothing here
reimplements DSP. ARDOP is a 12 kHz waveform and the stream arrives at 48 kHz,
so each window is decimated 4:1 on its way in.

ARDOP Burst links are followed by ``hfmodem.besra.burst.monitor.BurstMonitor``,
which takes the same audio as one unbroken stream. The connect requests and IDs
the demodulator reads go to it, since most of a Burst link names no station.

The demodulator locates every frame in a buffer by its leader, so the stream is
carried as consecutive blocks with a lookback wide enough for the longest ARDOP
frame (5.5 s, ``4FSK.2000.600``) to fall wholly inside one window, frames deduped
across the overlap.

``--centre HZ`` makes this a track's instance: the audio is cut to ``--bw`` around
that centre and moved to 1500 Hz before it is decimated, and the leader offset
is reported from where the track sits.

``normalize`` is pure and carries the confidence policy, and it is deliberately
strict. An ARDOP frame is named by ten 4FSK symbols, and VARA and PACTOR energy
reaches that bar often enough that besra needs a per-frame-class quality floor to
hold them off. So only a frame whose *content* validated behind the header — a
data frame's RS and payload CRC, or a ConReq/ID/Ping's Packed6 callsign — is
CONFIRMED. A bare control or ack frame has nothing behind the header to check, so
it is TENTATIVE, and a frame that failed its integrity check is not a detection
at all.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

from hfmodem.monitor import FS

BESRA_FS = 12000
#: ARDOP's widest waveform, 2000 Hz, and the skirts, when no width is asked for
BW_HZ = 2600.0
READ_BYTES = 9600               # ~0.1 s of s16le
BLOCK_S = 6.0                   # decode this much fresh audio at a time
LOOKBACK_S = 6.0                # > the longest ARDOP frame, so one straddling a
                                # block boundary is whole in the next window
DEDUP_S = 0.5                   # same frame within this of an emitted one -> dup
MAX_LAG_S = 30.0                # un-decoded backlog past this is skipped to stay current

CONFIRMED, TENTATIVE = "confirmed", "tentative"

#: Frames with nothing behind the frame-type header to corroborate it: no
#: callsign, no payload CRC, at most three body bytes carrying a majority vote.
#: The header is effectively their whole proof, so they never grade better than
#: tentative. ConAck* joins them by prefix.
_BARE = {"BREAK", "IDLE", "DISC", "END", "ConRejBusy", "ConRejBW",
         "DATAACK", "DATANAK", "PingAck"}


#: The title that a Winlink message is sent behind; the message itself is compressed.
_TITLE = re.compile(rb"\x01[^\0]([ -~]{1,80})\0\d{1,6}\0\x02")
#: What the Burst monitor tells, as kinds beside the ARDOP frame names.
BURST = {"offer": "Burst offer", "link": "Burst link", "midway": "Burst link, midway",
         "unread": "Burst, not read", "mode": "Burst mode", "data": "Burst data",
         "encrypted": "Burst encrypted", "missed": "Burst not heard",
         "closed": "Burst closed", "aborted": "Burst aborted"}


def normalize(t: float, name: str, ok: bool, detail: str = "",
              station: str = "", offset_hz: float | None = None) -> dict | None:
    """A besra ``DecodedFrame`` -> a normalised detection dict, or None for a
    frame that proved nothing."""
    if not ok:
        return None                    # integrity said no; that is not a detection
    bare = name in _BARE or name.startswith("ConAck")
    grade = TENTATIVE if bare else CONFIRMED
    role = "caller" if name.startswith("ConReq") or name == "Ping" else ""
    return {"t": round(t, 3), "modem": "besra", "protocol": "ARDOP",
            "kind": name, "grade": grade, "station": station, "role": role,
            "detail": detail,
            "offset_hz": None if offset_hz is None else round(offset_hz, 1)}


def burst(told, t: float, shift=lambda hz: hz) -> dict:
    """What the Burst monitor ``Told`` -> a normalised detection dict.

    Every kind but ``unread`` rests on a word whose check passed.
    """
    station, role, detail = told.sender, "sender" if told.sender else "", told.detail
    of_link = told.kind in ("link", "midway", "mode", "closed", "aborted")
    if told.caller and (of_link or told.kind == "offer"):
        station, role = told.caller, "caller"
        detail = "  ".join(p for p in (f"> {told.called}", detail) if p)
    elif told.kind == "midway":
        detail += "; only the call names the stations"
    elif told.caller and not told.sender:
        detail = f"{told.caller} or {told.called}  {detail}"
    det = {"t": round(t, 3), "modem": "besra", "protocol": "ARDOP", "kind": BURST[told.kind],
           "grade": TENTATIVE if told.kind == "unread" else CONFIRMED,
           "station": station, "role": role, "detail": detail,
           "offset_hz": None if of_link else round(shift(told.hz), 1) + 0.0,
           "monitor": {"burst": told.kind, "caller": told.caller, "called": told.called}}
    if told.session:
        det["monitor"] |= {"session": told.session, "placed": told.link.placed,
                           "hz": [None if hz is None else shift(hz) for hz in told.link.hz]}
    if told.data:
        det["monitor"]["bytes"] = told.data.hex()
        text = told.data.decode("utf-8", "replace")
        plain = "".join(c if c.isprintable() and c != "\ufffd" or c in "\r\n\t" else "." for c in text)
        if sum(a != b for a, b in zip(plain, text)) > len(text) / 10:
            det["detail"] += f"  {len(told.data)} B of binary data"
            det["text_lines"] = ["mail: " + title.decode() for title in _TITLE.findall(told.data)]
        else:
            det["text_lines"] = [line for line in plain.splitlines() if line.strip()]
    return det


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _detail(f) -> str:
    """The same one-line summary ``besra.monitor`` prints for each frame class."""
    if f.name.startswith("ConReq") or f.name == "Ping":
        return f"> {f.target}"
    if f.name == "IDFrame":
        return f.grid or ""
    if f.name.startswith("ConAck"):
        return f"leader {f.conack_timing_ms} ms"
    if f.name == "PingAck":
        return f"S/N {f.pingack_sn_db} dB  Q {f.pingack_quality}"
    return f"{len(f.payload)} B" if f.payload else ""


def main(argv: list[str] | None = None) -> int:
    import numpy as np
    from scipy.signal import resample_poly
    from hfmodem.besra.burst.known import Known
    from hfmodem.besra.burst.monitor import BurstMonitor, Link
    from hfmodem.besra.phy.demodulator import Demodulator
    from hfmodem.core.resample import FirDecimator

    from hfmodem.monitor.channel import tuned

    ap = argparse.ArgumentParser()
    ap.add_argument("--centre", type=float)
    ap.add_argument("--bw", type=float, default=BW_HZ)
    ap.add_argument("--no-burst", action="store_true",
                    help="leave ARDOP Burst to the runner that hears the whole band")
    ap.add_argument("--burst-links", type=json.loads, default=[],
                    help="Burst links other instances followed, as their detections gave them")
    args = ap.parse_args(argv)
    chan = tuned(args.centre, args.bw)
    shift = chan.offset if chan else (lambda hz: hz)
    demod = Demodulator()
    away = shift(0.0)
    links = {k["session"]: Link((k["caller"], k["called"]),
                                tuple(None if hz is None else hz - away for hz in k["hz"]),
                                k["placed"]) for k in args.burst_links}
    bursts = None if args.no_burst else BurstMonitor(stations=Known().stations(), links=links)
    decimate = FirDecimator(FS, BESRA_FS)
    buf = np.zeros(0, dtype=float)
    base = 0                       # global sample index of buf[0], at FS
    done = 0                       # samples from base already decoded
    emitted: list[tuple[float, str]] = []
    block, lookback = int(BLOCK_S * FS), int(LOOKBACK_S * FS)

    def decode(lo: int, hi: int) -> None:
        nonlocal emitted
        if hi - lo < FS // 2:
            return
        t0 = (base + lo) / FS
        said = []
        for f in demod.decode(resample_poly(buf[lo:hi], 1, FS // BESRA_FS)):
            t = t0 + f.offset / BESRA_FS
            if bursts and f.ok and f.caller and f.target:
                bursts.called(f.caller, f.target, round(t * BESRA_FS))
            elif bursts and f.ok and f.caller:
                bursts.on_dial(f.caller)
            if any(n == f.name and abs(t - pt) < DEDUP_S for pt, n in emitted):
                continue
            det = normalize(t, f.name, f.ok, _detail(f), f.caller or "",
                            shift(f.cfo_hz))
            if det:
                # Only a detection takes a slot. The lookback is there so a frame
                # cut by a block boundary is whole in the next window, and the cut
                # copy fails integrity -- so recording it here let the truncated
                # sighting suppress the whole one and the frame was never reported
                # at all, `normalize` having refused the only copy that reached it.
                emitted.append((t, f.name))
                if f.session_id == 0xff and f.payload.startswith((b'<3|', b'<5|')):
                    from hfmodem.contact.chat_heard import fec_heard
                    from hfmodem.contact.mailgate import parse
                    from hfmodem.kestrel.broadcast import Broadcast
                    message = fec_heard(f.payload, t)
                    if (isinstance(message, Broadcast) and message.destination == 'ALL'
                            and parse(message.source, message.info)):
                        det.update(station=message.source, detail=message.text,
                                   monitor=dict(mailgate='ardop', body=message.info.hex(), quality=f.quality))
                said.append(det)
        if bursts:
            said += [burst(told, told.at / BESRA_FS, shift)
                     for told in bursts.feed(decimate.push(buf[done:hi]))]
        for det in sorted(said, key=lambda det: det["t"]):
            _emit(det)
        if chan:
            _emit({"heard": round((base + hi) / FS - LOOKBACK_S, 3)})
        cutoff = (base + hi) / FS - (BLOCK_S + LOOKBACK_S)
        emitted = [(t, n) for t, n in emitted if t > cutoff]

    def compact() -> None:
        nonlocal buf, base, done
        keep = max(0, done - lookback)
        if keep:
            buf = buf[keep:]
            base += keep
            done -= keep

    stdin = sys.stdin.buffer
    while True:
        raw = stdin.read(READ_BYTES)
        if not raw:
            break
        x = np.frombuffer(raw, "<i2").astype(float)
        buf = np.concatenate([buf, chan.push(x) if chan else x])
        if len(buf) - done > MAX_LAG_S * FS:      # slower than realtime: skip stale
            skipped = (len(buf) - block) - done
            done = len(buf) - block
            if bursts:
                bursts.skip(skipped // (FS // BESRA_FS))
            print(f"falling behind; skipped {skipped / FS:.1f}s to stay current",
                  file=sys.stderr, flush=True)
        while len(buf) - done >= block:
            lo = max(0, done - lookback)
            hi = done + block
            decode(lo, hi)
            done = hi
            compact()
    if chan:
        buf = np.concatenate([buf, chan.flush()])
    if len(buf) > done:
        decode(max(0, done - lookback), len(buf))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
