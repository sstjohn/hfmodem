# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline PACTOR triage. Only stock receive operations on supplied samples."""
from collections import Counter

import numpy as np
from scipy.signal import resample_poly

from hfmodem.shrike import compress, p2rx, p4host, pactor2, pchat_unproto, spec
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


def p4_fields(audio, fs, evidence=None, *, carriers=(), searches=None):
    """Every CRC-valid PACTOR-4 packet in ``audio``; no host, device, ARQ or
    emissions, and no knowledge of the link.

    `p4stream.Reader` finds packets of every form on their own. The link
    receiver's windows add the entry chirps, and what its longer searches read.
    The chat pane gives a search budget per window. Between full scans it
    follows recent carriers and the dial centre, including entry chirps.
    """
    from hfmodem.shrike.p4receiver import P4Receiver
    from .p4stream import FS, Reader
    if evidence is not None:
        from .evidence import p4_acquisitions
        evidence.extend(p4_acquisitions(audio, fs))
    samples = resample_poly(audio, FS, fs) if fs != FS else audio
    centres = (0., *carriers)
    reader = Reader(carriers=centres if searches == 0 else None)
    packets, _ = reader.push(samples, last=True)
    rows = [_p4_row(p.at/FS, p.duration, p.frame, p.level, p.form, cfo_hz=round(p.cfo_hz, 1))
            for p in packets]
    if searches is not None:
        rows.extend(_pane_chirps(samples, carriers, searches))
        yield from sorted(rows, key=lambda row: row['offset_s'])
        return
    receiver = P4Receiver(fs, admitted=True, chirp=True, breakin=True)
    for start in range(0, len(audio), 3 * fs):
        lo = max(0, start - 4 * fs)
        receiver.read_window(audio[lo:start + 3 * fs], lo, whole=True)
        for observation in receiver.observations:
            at, frame = observation.stream_sample/fs, observation.frame
            if (frame is None or observation.provisional
                    or any(abs(at - row['offset_s']) < .2 for row in rows)):
                continue
            level = str(observation.speedlevel or '').removeprefix('SL').partition('-')[0]
            rows.append(_p4_row(at, observation.duration_s, frame, level, str(observation.kind)))
    yield from sorted(rows, key=lambda row: row['offset_s'])


def _pane_chirps(audio, carriers, searches):
    from corpuslib import detector
    from hfmodem.shrike import p4chirp, p4frame
    from .p4stream import Reader

    # A decoded carrier needs only the link's drift allowance. The dial centre
    # and the coarse sweep estimate cover a wider range.
    places = [(0., 60.)]
    if searches:
        hz, strength = detector.chirp_carrier(audio)
        if strength >= detector.CARRIER_KNEE:
            places.append((hz, 60.))
    places.extend((hz, Reader.LINK_HZ) for hz in carriers)
    tried = []
    for centre, width in places:
        if any(abs(centre - hz) <= span / 2 for hz, span in tried):
            continue
        tried.append((centre, width))
        for event in detector.chirp_events(audio, width, centre):
            if 'raw_hex' in event:
                frame = p4frame.Frame(bytes.fromhex(event['raw_hex']),
                                      p4frame.Status.from_byte(event['status']), 0)
                yield _p4_row(event['t'], p4chirp.PACKET_S, frame, '1', 'chirp',
                              cfo_hz=event['offset_hz'])


def _p4_row(at, duration, frame, level, kind, **extra):
    if p4host.readable_source(frame.status, frame.data):
        payload = p4host.source_payload(frame.status, frame.data)
        if not frame.status.source_mode:
            payload = compress.decompress(payload, spec.DataType.ASCII_8BIT)
        text = compress.Supervisor().feed(payload)
        reason = None
    else:
        text = b''
        reason = 'unsupported source framing; raw field retained'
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
