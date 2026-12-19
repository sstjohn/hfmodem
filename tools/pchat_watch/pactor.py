# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline PACTOR triage. Only stock receive operations on supplied samples."""
from collections import Counter

import numpy as np

from hfmodem.shrike import compress, p2rx, pactor2, pchat_unproto, spec
from hfmodem.shrike.pchat_connected import Record

from .gate import Gate, add_candidates, ranked_candidates


class ClipEvents(list):
    def __init__(self, events, candidates):
        super().__init__(events)
        self.candidates = candidates


def inspect_shapes(iq, rate):
    gate, found = Gate(rate, acquire=False), {}
    for start in range(0, len(iq), gate.block_frames):
        chunk = iq[start:start + gate.block_frames]
        gate.push(chunk)
        add_candidates(found, gate.metrics['candidates'], start/rate, (start+len(chunk))/rate)
    return ranked_candidates(found)


def refine_centres(iq, rate, candidates):
    """Locate wide-band edges for tuning; the gate's occupancy grid is coarse.

    Equal-tail power edges are less sensitive to payload/carrier imbalance
    than a spectral centroid. This is only a tuning estimate, never a decode.
    """
    out = []
    for candidate in candidates:
        row = dict(candidate)
        if row['shape'] == 'wide':
            lo, hi = int(row['start_s']*rate), int(row['end_s']*rate)
            z = iq[lo:hi, 0].astype(float) + 1j*iq[lo:hi, 1]
            n = 4096
            if len(z) >= n:
                power = np.mean(abs(np.fft.fft(z[:len(z)//n*n].reshape(-1, n)*np.hanning(n)))**2, axis=0)
                f = np.fft.fftfreq(n, 1/rate)
                order = np.argsort(f)
                f, power = f[order], power[order]
                selected = abs(f - row['centre_hz']) < 1400
                w = np.maximum(power[selected] - np.percentile(power[selected], 10), 0)
                if w.sum():
                    cdf = np.cumsum(w)/w.sum()
                    row['gate_centre_hz'] = row['centre_hz']
                    row['centre_hz'] = float(np.mean(np.interp([.02, .98], cdf, f[selected])))
        if not any(c['shape'] == row['shape'] and abs(c['centre_hz']-row['centre_hz']) < 100 for c in out):
            out.append(row)
    return out


def p2_fields(audio, fs, evidence=None):
    """Read observed markers with the stock cycle reader's geometry.

    A single marker must not extrapolate an ARQ grid over unrelated audio.
    The batch reader's grid and combining memory assume an established link;
    broad offline triage has neither. Adjacent acquisition bins share one try.
    """
    marks = []
    for mark in sorted(p2rx.find_markers(audio, fs, threshold=.94), key=lambda m: -m[4]):
        if not any(abs(mark[0]-old[0]) < .15 and abs(mark[1]-old[1]) <= 2 for old in marks):
            marks.append(mark)
    if not marks:
        return
    if evidence is not None:
        from .evidence import p2_acquisitions
        evidence.extend(p2_acquisitions(audio, fs, marks))
    phasors = p2rx.bin_phasors(audio, fs)
    for at, pair, descriptor, sense, score, swapped in sorted(marks):
        level, long = (descriptor >> 1) & 3, bool(descriptor & 8)
        path = (pactor2.PATHS_LONG if long else pactor2.PATHS)[level]
        wins = p2rx.burst_window(phasors if sense > 0 else np.conj(phasors), pair, at,
                               path.n_symbols, 1 << path.bits_per_cell, swapped=swapped, slack=1)
        wire = p2rx.decode_burst(wins, path) if wins is not None else None
        if wire is None:
            continue
        status = wire[-3]
        text = compress.Supervisor().feed(compress.decompress(
            wire[:-3], (status >> 2) & 7, spec.Protocol.PACTOR2))
        yield dict(offset_s=at, frame_type='P2 packet', mode='P2', sender=None,
                   raw_hex=wire.hex(), body=pchat_unproto.safe_text(text), text_hex=text.hex(),
                   check='CRC valid', status=status, level=level+1, long=long,
                   marker_score=float(score), marker_bin=int(pair), marker_sense=int(sense))


def p4_fields(audio, fs, evidence=None, *, carrier=None, searches=None):
    """Finite overlapping receive windows; no host, device, ARQ or emissions.

    Only CRC-valid frames are called decoded. Header/word-only observations
    remain candidates. The receiver's existing acquisition limits still apply,
    and a normal-short it leaves unread is read once more off its own lattice.
    """
    from hfmodem.shrike.p4receiver import P4Receiver
    from hfmodem.shrike import p4rx, p4short, p4shorttx
    receiver = P4Receiver(fs, admitted=True, chirp=True, breakin=True)
    seen, attempted, rows = set(), set(), []
    if evidence is not None:
        from .evidence import p4_acquisitions
        evidence.extend(p4_acquisitions(audio, fs))
    for start in range(0, len(audio), 3 * fs):
        lo = max(0, start - 4 * fs)
        receiver.read_window(audio[lo:start + 3 * fs], lo, whole=True)
        for observation in receiver.observations:
            frame = observation.frame
            # Passive acquisition names a normal's training lattice without
            # an ARQ clock. The finite offline body reader can decode it now.
            if (frame is None and observation.kind == 'normal' and observation.lattice >= .35
                    and observation.stream_sample not in attempted):
                begin = max(0, observation.stream_sample - round(.1 * fs))
                end = observation.stream_sample + round(1.0 * fs)
                if end > len(audio):
                    continue
                attempted.add(observation.stream_sample)
                baseband = p4rx.audio_to_baseband(audio[begin:end], fs)
                training = round((observation.stream_sample-begin)*p4rx.SAMPLE_RATE/fs) + p4shorttx.HEADER_CHIPS*16
                frame = p4short.decode_body(baseband, first_training_start=training,
                                            frequency_offset=observation.cfo_hz)
            if frame is None or observation.provisional:
                continue
            key = (observation.stream_sample, frame.status.byte, frame.data)
            if key in seen:
                continue
            seen.add(key)
            rows.append(_p4_row(observation.stream_sample/fs, observation.duration_s, frame,
                                observation.speedlevel, str(observation.kind)))
    rows += p4_normals(audio, fs, carrier, skip=[row['offset_s'] for row in rows], searches=searches)
    yield from sorted(rows, key=lambda row: row['offset_s'])


#: A normal-short is 0.805 s on the air, but over a noise floor the segmenter
#: runs it into the answer word 0.16 s behind it.
NORMAL_MAX_S = 1.25


def p4_normals(audio, fs, carrier=None, *, skip=(), searches=None):
    """Every normal-short burst read whole off its own training lattice.

    Any carrier and any level: the stock link a monitor hears is seldom on its
    centre, and climbs to SL8. `carrier` is a link's known offset from 1500 Hz,
    and each read hands its own to the next. A burst it does not read costs a
    search of the whole span, of which at most `searches` are made. Bursts
    starting within 0.2 s of a `skip` offset are already read.
    """
    from hfmodem.shrike import p4oracle
    rows = []
    for onset, duration in p4oracle.bursts(audio, fs):
        if (not p4oracle.NORMAL_MIN_S <= duration <= NORMAL_MAX_S
                or any(abs(onset - at) < .2 for at in skip)
                or p4oracle.occupied_bw(audio[round(onset*fs):round((onset+duration)*fs)], fs)
                <= p4oracle.NORMAL_BW_HZ):
            continue
        lo = max(0, round((onset - .15) * fs))
        piece = audio[lo:round((onset + duration + .2) * fs)]
        read = carrier is not None and p4oracle.read_normal(piece, fs, carrier)
        if not read and searches != 0:
            searches = None if searches is None else searches - 1
            read = p4oracle.read_normal(piece, fs)
        if not read:
            continue
        carrier = read.cfo_hz
        rows.append(_p4_row((lo + read.first) / fs, duration, read.frame, read.level, 'normal',
                            cfo_hz=round(read.cfo_hz, 1)))
    return rows


def _p4_row(at, duration, frame, level, kind, **extra):
    # Unknown extended source framing is retained as bytes, not text.
    text = b''
    reason = None
    if frame.status.extended:
        reason = 'unsupported source framing; raw field retained'
    else:
        text = compress.Supervisor().feed(compress.decompress(
            frame.data, frame.status.source_mode, spec.Protocol.PACTOR3))
    return dict(offset_s=at, end_offset_s=at + duration, frame_type='P4 packet', mode='P4',
                sender=None, raw_hex=frame.data.hex(), body=pchat_unproto.safe_text(text),
                text_hex=text.hex(), status=frame.status.byte, check='CRC valid',
                level=level, packet_kind=kind, reason=reason, **extra)


def event_mode(event):
    if event['frame_type'].endswith(' gap'):
        return None
    if event.get('mode'):
        return event['mode']
    if event['frame_type'].startswith('P3'):
        return 'P3'
    if event['frame_type'].startswith('RUP'):
        return 'RUP'
    return 'P1'


def classification(events, candidates, *, error=False):
    modes = Counter(filter(None, (event_mode(e) for e in events)))
    calls = set()
    for event in events:
        calls.update(event.get('callsigns', []))
        calls.update(event[k] for k in ('sender', 'called', 'recipient') if event.get(k))
        if event.get('text_hex'):
            calls.update(Record(bytes.fromhex(event['text_hex']), 0, 0, 'unknown', 'field', True).callsigns)
    excerpts = list(dict.fromkeys(e['body'][:200] for e in events if e.get('body')))[:5]
    supported = [c for c in candidates if c.get('evidence')]
    label = 'decoded' if modes else ('analysis incomplete' if error else
                                    'pactorish, undecoded' if supported else 'not pactor')
    return dict(label=label, modes=dict(modes), callsigns=sorted(calls), excerpts=excerpts,
                basis='decoded receive evidence' if modes else 'analysis incomplete; retried' if error else
                '; '.join(sorted({c['evidence'] for c in supported})) if supported else
                'no supported receiver acquisition; best-effort negative')
