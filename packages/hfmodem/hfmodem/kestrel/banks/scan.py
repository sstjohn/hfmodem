# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline triage of recordings for frames the built-in tables do not decode.
It never transmits and opens no device.

A candidate is strong structure without a built-in-table decode. It is not
proof of another bank: an absent callsign, fading, interference or corruption
can look the same. OFDM lock uses the built-in scramble and pilot tables, so a
changed scramble falls back to cyclic-prefix structure rather than becoming a
candidate.

A line is strong when its structure is rare in noise: a handshake missing at
most one preamble tone, an index frame lighting STRONG_REFERENCES of its 24
reference columns (real frames light 20 to 24, noise at most 9), an OFDM frame
past the locator's lattice floor and phy's acquired-frame floor, and a BW500
base frame locked at phy.BASE_REFERENCE_LOCK. Fixed acknowledgement and token
bursts, and cyclic-prefix, one-hot or DBPSK shapes, never become candidates.
Tone candidates come from table-free band, pulse, stagger and frame-length
fits; their CRC decodes use the built-in varatone tables.

Roles follow explicit handshake and link-setup evidence and contiguous
half-duplex turns, and lapse after ROLE_IDLE seconds without a burst. Both
handshake calls name the called station; only a link-setup names the caller.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import gcd
import json
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly

from hfhost.recordings import stream_info
from hfmodem.core import wav
from hfmodem.kestrel import monitor as M
from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.rx import varahf2300 as RX
from hfmodem.kestrel.rx.beacon import ADVANCED_TEXT
from hfmodem.kestrel.rx import varahf500 as V500
from hfmodem.kestrel.rx import varaofdm as OFDM
from hfmodem.kestrel.rx import varatone as TONE
from hfmodem.kestrel.rx.cq_stream import CQDetector
from hfmodem.kestrel.vara import vara_frames as VF
from hfmodem.kestrel.vara import vara_mfsk as MK

from .observe import _sample, _tone_choices

FS = M.FS
CHUNK = 4800
BANDWIDTHS = ("500", "2300", "2750")
STRONG_REFERENCES = 20
ROLE_IDLE = 10


def read(path) -> tuple[np.ndarray, float]:
    with open(wav.stored(path), 'rb') as f:
        rate = stream_info(f)[0]
    return wav.read(path), float(rate)


def to48k(audio, rate):
    audio = np.asarray(audio, dtype=float)
    g = gcd(FS, int(rate))
    return audio if FS == rate else resample_poly(audio, FS // g, int(rate) // g)


def call_variants(calls):
    return list(dict.fromkeys(c for call in calls if call
                             for c in (call.upper(), call.upper().split('-')[0])))


def harvest(audio, rate) -> set[str]:
    detector = CQDetector(rate)
    calls = []
    chunk = round(rate)
    for i in range(0, len(audio) + 20 * chunk, chunk):
        samples = audio[i:i + chunk] if i < len(audio) else np.zeros(chunk)
        for result in detector.feed(samples):
            if call := getattr(result, 'call', ''):
                calls.append(call)
            if text := getattr(result, 'text', ''):
                if match := ADVANCED_TEXT.fullmatch(text.strip()):
                    calls.append(match[1])
            if source := getattr(result, 'source', ''):
                calls.append(source)
    return set(call_variants(calls))


def retry(rows, calls, bws, read=read):
    groups = defaultdict(list)
    for r in rows:
        if r['family'] == 'handshake' and r['demod'] and r['decode'] is False:
            groups[r['recording']].append(r)
    confirmed = 0
    for recording, group in groups.items():
        audio, rate = read(recording)
        audio = to48k(audio, rate)
        facts = metadata(Path(recording))
        for r in group:
            sample = round(r['t'] * FS)
            result = M.Result(r['kind'], '', r['metric'], offset_hz=r['offset_hz'])
            result = current_handshake(audio, sample, result, calls, bws)
            if result.gateway:
                r.clear()
                r.update(handshake_row(recording, sample, result, facts))
                r['end_t'] = r.pop('_end') / FS
                confirmed += 1
    return confirmed


def metadata(path: Path) -> dict:
    """Read the recording sidecar, falling back to a UTC filename stamp."""
    facts = {}
    for sidecar in (path.with_suffix('.json'), Path(str(path) + '.json')):
        if sidecar.is_file():
            facts = json.loads(sidecar.read_text())
            break
    start = facts.get('utc_start')
    if start:
        start = datetime.fromisoformat(start.replace('Z', '+00:00'))
        if start.tzinfo is None:
            raise ValueError(f'{path}: utc_start must include a timezone')
    elif stamp := re.search(r'\d{8}T\d{6}Z', path.name):
        start = datetime.strptime(stamp[0], '%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
    return {**{k: facts[k] for k in ('dial_khz', 'receiver', 'target', 'bw') if k in facts},
            'start': start}


def row(recording, sample, bw, family, kind, demod, metric, decode,
        call='', *, strong=False, structure=False, facts=None):
    facts = facts or {}
    t = max(0, int(sample)) / FS
    start = facts.get('start')
    utc = ((start + timedelta(seconds=t)).astimezone(timezone.utc)
           .isoformat().replace('+00:00', 'Z')) if start else None
    verdict = ('structure' if structure else 'fixed' if decode is None else
               'decoded' if decode else 'candidate' if demod and strong else 'weak')
    return dict(recording=str(recording), t=t, utc=utc, bw=bw, family=family,
                kind=kind, demod=bool(demod), metric=metric, decode=decode,
                call=call, verdict=verdict,
                role='unknown', station='', caller='', called='', endpoint='unknown',
                **{k: facts[k] for k in ('dial_khz', 'receiver', 'target') if k in facts})


def handshake_row(recording, sample, result, facts):
    pre, total = map(int, re.search(r'(\d+)/(\d+) preamble', result.quality).groups())
    bw = next((bw for bw in BANDWIDTHS if f'BW{bw}' in result.info), '')
    if not bw and result.gateway:
        bw = '2300'
    if not bw and str(facts.get('bw', '')) in BANDWIDTHS:
        bw = str(facts['bw'])
    # A retry keys a one-tone preamble, so a payload that regenerates a callsign
    # is the sync evidence there; the scanner only accepts it at ACCEPT or better.
    item = row(recording, sample, bw, 'handshake', result.kind,
               pre >= total - M.SCAN_PRE_SLACK or bool(result.gateway), result.quality,
               bool(result.gateway), result.gateway, strong=pre >= total - 1, facts=facts)
    item['offset_hz'] = float(result.offset_hz) if result.offset_hz is not None else None
    kind = VF.CR if result.kind == 'CR' else VF.CONNECT_RESPONSE
    item['_end'] = sample + (len(kind.preamble) + kind.n_payload - 1) * MK.HOP + MK.STRIDE
    return item


def current_handshake(audio, sample, result, calls, bws):
    """Confirm scanner near misses against the other bandwidths and levels of the built-in offers."""
    if result.gateway or not calls:
        return result
    shift = round((result.offset_hz or 0) * MK.NFFT / FS)
    span = (len(VF.CR.preamble) + VF.CR.n_payload) * MK.HOP + MK.STRIDE
    clip = np.pad(audio[max(0, sample):max(0, sample + span)], (max(0, -sample), 0))
    best = None
    for bw in bws:
        kinds = ([VF.connect_request(bw)] if result.kind == 'CR' else
                 [VF.connect_response(bw, level) for level in (1, 2, 3, 4)])
        n = len(kinds[0].preamble) + kinds[0].n_payload
        heard = np.asarray(MK.demod_tones(clip[:n * MK.HOP + MK.STRIDE], n,
                                         band=MK.band_for(bw, shift))) - shift
        for kind in kinds:
            call, matches, total = VF.best_match(heard, calls, kind)
            if matches >= M.ACCEPT * total and (best is None or matches / total > best[0]):
                best = (matches / total, M.Result(result.kind, f'current offer at BW{bw}',
                        f'{matches}/{total} payload, ' + result.quality.split(', ')[-1],
                        gateway=call, offset_hz=result.offset_hz))
    return best[1] if best else result


def remaining(start, stop, occupied):
    """Subtract frame intervals from a half-open search window."""
    cursor = start
    for left, right in sorted(occupied):
        if right <= cursor or left >= stop:
            continue
        if left > cursor:
            yield cursor, left
        cursor = max(cursor, right)
    if cursor < stop:
        yield cursor, stop


def ofdm_bandwidth(cells, locks):
    """The widest locked bandwidth whose own outer carriers carry the burst.

    Every bandwidth's QAM pilots and scramble sit on shared absolute bins, so a
    BW2300 burst also locks BW500 on its middle 11 carriers and BW2750 on its
    empty edges, and lock scores cannot choose. Occupancy can.
    """
    locks = sorted(locks, key=lambda item: OFDM._FAMILIES[int(item[0])][2])
    bw, lock = locks[0]
    power = np.mean(np.abs(cells[lock.start:lock.start + OFDM.FRAME]) ** 2, axis=0)
    for wider, wide in locks[1:]:
        _, first, n = OFDM._FAMILIES[int(bw)]
        _, wfirst, wn = OFDM._FAMILIES[int(wider)]
        outer = np.r_[power[wfirst:first], power[first + n:wfirst + wn]].mean()
        # -6 dB: a band edge at the Kiwi's 300 Hz cut-off still counts as filled.
        if outer >= power[first:first + n].mean() / 4:
            bw, lock = wider, wide
    return bw, lock


def wide_rows(recording, audio, start, stop, bws, facts, *, allow_ofdm=True, occupied=()):
    """Read every index or OFDM frame in a bracket, retaining failed locks."""
    levels = tuple(lv for bw in bws if bw in RX.INDEX_LEVELS_BW
                   for lv in RX.INDEX_LEVELS_BW[bw])
    out = []
    pending = [(start, stop)] if levels else []
    while pending:
        cursor, limit = pending.pop()
        if limit - cursor < RX._PARTIAL_REFS * 512:
            continue
        locks = [lock for lock in RX.index_guard(audio[cursor:limit], levels=levels)
                 if lock[1] >= RX._PARTIAL_REFS]
        if not locks:
            continue
        lv, hits, total, offset = locks[0]
        r = RX.RECORDS[lv]
        bw = next(bw for bw in bws if lv in RX.INDEX_LEVELS_BW.get(bw, ()))
        training = cursor + offset - r.lead * r.dw50
        end = min(limit, cursor + offset + r.ncols * r.dw50)
        fr = RX.decode_over(audio, max(cursor, training), end, level=lv,
                            least=RX._PARTIAL_REFS)
        call = VF.caller_from_link_setup(fr.frame_bytes) if M._is_link_setup(fr) else ''
        metric = f'{hits}/{total} refs {r.name}'
        if fr.quality is not None:
            metric += f' snr {fr.quality:.1f} dB'
        out.append(row(recording, training, bw, 'index', 'link-setup' if call else 'data',
                       True, metric, bool(fr.crc_ok), call, strong=hits >= STRONG_REFERENCES, facts=facts))
        # Split at the data origin: contiguous frames share one initial lead.
        out[-1]['_end'] = end
        pending.extend([(cursor, cursor + offset), (end, limit)])
    if not allow_ofdm:
        return out
    pending = list(remaining(start, stop, list(occupied) +
                             [(round(r['t'] * FS), r['_end']) for r in out]))
    seen = set()
    while pending:
        cursor, limit = map(int, pending.pop())
        seg = audio[cursor:limit]
        cells, _, origin = OFDM._cell_grid(seg)
        locks = [(bw, lock) for bw in bws
                 if (lock := OFDM.locate(cells, int(bw))) is not None]
        if not locks:
            continue
        bw, lock = ofdm_bandwidth(cells, locks)
        symbols = {}
        result = OFDM.decode_burst(seg, int(bw),
                                  on_symbols=lambda fr: symbols.update({fr.frame_index: fr.snr_db}))
        span = OFDM.FRAME if lock.qam else OFDM.PSK_SYMS - OFDM.PSK_LEAD
        occupied = []
        if result.observations:
            frames = [(obs.origin.training_origin, obs.origin.end_sample,
                       obs.body is not None, symbols.get(obs.ordinal, float('nan')))
                      for obs in result.observations]
        else:
            # Without observations no frame SNR is exposed; keep the locks as weak lines.
            lead = OFDM.QAM_LEAD if lock.qam else OFDM.PSK_LEAD
            frames = [(origin + (lock.start + i * span) * OFDM.SYM,
                       origin + (lock.start + (i + 1) * span + lead) * OFDM.SYM,
                       False, float('nan')) for i in range(lock.frames)]
        for training, end, decoded, snr in frames:
            left, right = cursor + training, min(limit, cursor + end)
            occupied.append((left, right))
            if left in seen:
                continue
            seen.add(left)
            strong = np.isfinite(snr) and snr > phy._LOCATED_SNR
            metric = f'OFDM lock {lock.score:.2f}'
            if np.isfinite(snr):
                metric += f' snr {snr:.1f} dB'
            out.append(row(recording, left, bw, 'ofdm', 'data', strong, metric,
                           decoded, strong=strong, facts=facts))
            out[-1]['_end'] = right
        pending.extend(remaining(cursor, limit, occupied))
    return out


def bw500_rows(recording, audio, bws, facts):
    if '500' not in bws:
        return []
    out = []
    # burst_spans requires a falling edge, including for a file ending keyed.
    padded = np.pad(audio, (0, FS // 4))
    for start, stop in V500.burst_spans(padded):
        stop = min(stop, len(audio))
        frames = V500.decode_burst_frames(audio, start, stop)
        for ordinal, fr in enumerate(frames):
            if fr.level == V500.BASE_LEVEL:
                # lock_score sees only the initial grid, not an advanced frame's references.
                lock = V500.lock_score(audio, start) if ordinal == 0 else None
                demod = strong = lock is not None and lock >= phy.BASE_REFERENCE_LOCK
                metric = (f'lock {lock:.2f}' if lock is not None else 'lock unavailable')
                metric += f', consistency {fr.self_consistency:.3f}'
            else:
                hits = round(24 * fr.self_consistency)
                demod, strong = hits >= V500._L3_GUARD_MIN, hits >= STRONG_REFERENCES
                metric = f'{hits}/24 refs level {fr.level}'
            if not demod and not fr.crc_ok and ordinal == 0:
                continue
            call = VF.caller_from_link_setup(fr.frame_bytes) if fr.is_connect else ''
            item = row(recording, fr.origin.training_origin, '500', 'bw500',
                       'link-setup' if fr.is_connect else 'data', demod, metric,
                       bool(fr.crc_ok), call, strong=strong, facts=facts)
            item['_end'] = fr.origin.end_sample
            out.append(item)
    return out


def decoded_tone_rows(recording, origin, result, bw, facts):
    out = []
    for obs in result.observations:
        item = row(recording, origin + obs.origin.training_origin, str(bw),
                   'tone', 'data', True, f'tone snr {result.quality.snr_db:.1f} dB',
                   obs.body is not None, strong=True, facts=facts)
        item.update(level=result.level, levels=[result.level],
                    offset_hz=result.quality.offset_hz,
                    _end=origin + obs.origin.end_sample)
        out.append(item)
    return out


def current_tone_rows(recording, clip, left, start, stop, bws, facts):
    """A clean built-in-table read can rescue a faded, incomplete envelope fit."""
    x = TONE.Audio(clip)
    for (bw, _), rec in TONE.ROWS.items():
        if str(bw) not in bws:
            continue
        locks = [(TONE.lock(x.matched(rec.centres[0], df, rec.pulse)[None], rec), df)
                 for df in TONE._TRIALS]
        (n0, score), df = max(locks, key=lambda t: t[0][1])
        end = left + n0 + rec.nsym * TONE.H
        if score < .25 or left + n0 >= stop or end <= start:
            continue
        read = TONE._read(x, rec, df, n0=n0)
        if read.score < .2:
            continue
        result = TONE._decode_window(read)
        if result.ok:
            return decoded_tone_rows(recording, left, result, bw, facts)
    return []


def tone_rows(recording, audio, start, stop, bws, facts):
    """Fit table-free geometry first, then read only the compatible tone rows."""
    # Fading can split a four-second tone frame into much shorter gate brackets.
    pad = 5 * FS
    left, right = max(0, start - pad), min(len(audio), stop + pad)
    clip = audio[left:right]
    x = TONE.Audio(clip)
    choices = _tone_choices(clip, tuple(map(int, bws)), start - left, stop - left,
                            matched=lambda centre, pulse: x.matched(centre, 0, pulse))
    choices = [c for c in choices if left + c[3] < stop and
               start < left + c[3] + (8 + c[2] * c[1].columns) * TONE.H]
    if not choices:
        return current_tone_rows(recording, clip, left, start, stop, bws, facts)
    pulsed = []
    for fit in choices:
        _, g, _, n0, v, _ = fit
        y = np.stack([x.matched(c, 0, g.pulse) for c in g.centres])
        between = _sample(y, g.stagger, n0 + TONE.H // 2, v.shape[1])
        if np.mean(abs(between) ** 2) < .9 * np.mean(abs(v) ** 2):
            pulsed.append(fit)
    if not pulsed:
        return current_tone_rows(recording, clip, left, start, stop, bws, facts)
    best = max(c[0] for c in pulsed)
    fits = [c for c in pulsed if c[0] >= .95 * best]
    fits.sort(key=lambda c: c[0], reverse=True)
    results = []
    for _, g, frames, n0, _, _ in fits:
        key = g.bw, g.record + 1
        if key not in TONE.ROWS:
            continue
        rec = TONE.ROWS[key]
        a = max(0, n0 - 4096)
        b = min(len(clip), n0 + (8 + frames * g.columns) * TONE.H + 4096)
        result = TONE._decode_window(TONE._read(TONE.Audio(clip[a:b]), rec))
        results.append((g, result, left + a))
        if result.ok:
            break
    clean = next(((g, r, origin) for g, r, origin in results if r.ok), None)
    if clean:
        g, result, origin = clean
        return decoded_tone_rows(recording, origin, result, g.bw, facts)
    _, g, frames, n0, _, _ = fits[0]
    levels = sorted({fit[1].record + 1 for fit in fits})
    widths = sorted({str(fit[1].bw) for fit in fits})
    out = []
    for ordinal in range(frames):
        onset = left + n0 + (8 + ordinal * g.columns if ordinal else 0) * TONE.H
        end = onset + (8 + g.columns if ordinal == 0 else g.columns) * TONE.H
        item = row(recording, onset, widths[0] if len(widths) == 1 else '',
                   'tone', 'data', True,
                   f'{len(g.stagger)} bands {g.step} Hz, 512-sample pulse, '
                   f'{g.columns} body symbols', False, strong=True, facts=facts)
        item.update(level=levels[0] if len(levels) == 1 else None, levels=levels,
                    bw_candidates=widths, _end=min(right, end))
        out.append(item)
    return out


def match_bursts(audio, start, stop, templates, *, pairs=False):
    """Match short built-in-table bursts on one shared, bandwidth-wide FFT track."""
    grid = 128
    left, right = max(0, start - MK.HOP), min(len(audio), stop + MK.HOP)
    track = M._top3_track(audio[left:right], grid, band=(19, 109))[0]
    heard = np.sort(track[:, :2], axis=1) if pairs else track[:, 0]
    found = []
    for key, tones, npre in templates:
        tones = np.asarray(tones)
        offsets = np.arange(len(tones)) * (MK.HOP // grid)
        count = len(track) - offsets[-1]
        if count <= 0:
            continue
        windows = heard[np.arange(count)[:, None] + offsets]
        for shift in M.SCAN_SHIFTS:
            hits = windows == tones + shift
            if pairs:
                hits = hits.all(axis=2)
            payload = hits[:, npre:].sum(axis=1)
            preamble = hits[:, :npre].sum(axis=1)
            valid = np.flatnonzero((payload >= M.ACCEPT * (len(tones) - npre)) &
                                   (preamble >= max(0, npre - 2)))
            if not len(valid):
                continue
            best = max(valid, key=lambda i: (payload[i], preamble[i]))
            at = left + int(best) * grid - MK._WOFF
            if at >= stop or at + len(tones) * MK.HOP <= start:
                continue
            score = (payload[best] / (len(tones) - npre), int(preamble[best]), len(tones))
            found.append((score, key, at, int(payload[best]), int(preamble[best]), shift))
    if not found:
        return None
    best = max(found, key=lambda f: f[0])
    if pairs and len({f[1][0] for f in found if f[0] == best[0]}) > 1:
        return None
    return best[1:]


def recover_handshakes(rows, audio, calls, bws, facts):
    """Recover short requests/offers in named sessions or a single-call crop."""
    templates = {}
    for r in rows:
        if r['family'] != 'other' or r['end_t'] - r['t'] > 2:
            continue
        call = r['called'] or (calls[0] if len(calls) == 1 else '')
        if not call:
            continue
        if call not in templates:
            forms = []
            for bw in bws:
                kinds = [VF.connect_request(bw), VF.connect_request_retry(bw)]
                kinds += [VF.connect_response(bw, lv) for lv in (1, 2, 3, 4)]
                kinds += [VF.chat_setup_response(bw, lv) for lv in (1, 2, 3, 4)]
                forms.extend(((bw, call, kind), VF.handshake_tones(call, kind), len(kind.preamble))
                             for kind in kinds)
            templates[call] = forms
        match = match_bursts(audio, round(r['t'] * FS), round(r['end_t'] * FS), templates[call])
        if match is None:
            continue
        (bw, call, kind), at, hits, pre, shift = match
        name = 'CR' if kind.name.startswith('connect-request') else 'connect-response'
        item = row(r['recording'], at, bw, 'handshake', name, True,
                   f'{hits}/{kind.n_payload} payload, {pre}/{len(kind.preamble)} preamble',
                   True, call, facts=facts)
        item.update(offset_hz=MK.carrier_to_hz(shift),
                    end_t=(at + (len(kind.preamble) + kind.n_payload) * MK.HOP + MK.WOLA_N) / FS)
        r.clear()
        r.update(item)


def control_roles(rows, audio, bws):
    templates = {}
    single = {
        'caller': (*(replace(VF.SESSION_CONFIRM, preadv=1 + 30 * frame) for frame in range(7)),
                   VF.SESSION_OVER_RESPONSE, VF.SESSION_OVER_RESPONSE_SHORT,
                   VF.SESSION_OVER_NAK, VF.SESSION_OVER_NAK_SHORT, VF.SESSION_DATA_NAK_CALLER_SHORT,
                   VF.SESSION_DATA_NAK_CALLER_QUERY,
                   VF.SESSION_TURN_REQUEST, VF.SESSION_TURN_IDLE, VF.SESSION_DRAINED,
                   VF.SESSION_TURN_RELEASE, VF.SESSION_TURN_REQUEST_SHORT, VF.SESSION_TURN_IDLE_SHORT,
                   *VF.SESSION_INTERMEDIATE_ANSWER_QUERIES, *VF.SESSION_ANSWER_QUERIES_SHORT),
        'called': (VF.SESSION_TURN_REQUEST_RESPONDER, VF.SESSION_TURN_IDLE_RESPONDER,
                   VF.SESSION_RESPONDER_IDLE, VF.SESSION_RESPONDER_IDLE_SHORT,
                   VF.SESSION_RESPONDER_OVER_IDLE, VF.SESSION_RESPONDER_OVER_IDLE_SHORT,
                   VF.SESSION_OVER_NAK_RESPONDER, VF.SESSION_OVER_NAK_RESPONDER_SHORT,
                   VF.SESSION_IDLE_RESPONSE, VF.SESSION_INTERMEDIATE_QUERY_ANSWER,
                   VF.SESSION_RETRY_QUERY_ANSWER, VF.SESSION_RETRY_QUERY_ANSWER_B,
                   VF.SESSION_DRAINED_RESPONDER, VF.SESSION_TURN_RELEASE_RESPONDER,
                   VF.SESSION_TURN_REQUEST_RESPONDER_SHORT, VF.SESSION_TURN_IDLE_RESPONDER_SHORT),
    }
    holding = {VF.SESSION_RESPONDER_IDLE.name, VF.SESSION_RESPONDER_IDLE_SHORT.name,
               VF.SESSION_RESPONDER_OVER_IDLE.name, VF.SESSION_RESPONDER_OVER_IDLE_SHORT.name,
               VF.SESSION_TURN_IDLE.name, VF.SESSION_TURN_IDLE_RESPONDER.name,
               VF.SESSION_TURN_REQUEST.name, VF.SESSION_TURN_REQUEST_RESPONDER.name}
    for r in rows:
        if r['family'] not in ('other', 'ack') or not r['caller'] or not r['called']:
            continue
        if r['end_t'] - r['t'] > 2:
            continue
        key = r['caller'], r['called']
        if key not in templates:
            forms = []
            singles = []
            for bw in bws:
                for role, kinds in single.items():
                    for kind in kinds:
                        kind = VF.for_bw(kind, bw)
                        call = key[0] if kind.keyed_by == 'caller' else key[1]
                        singles.append(((role, bw, kind.name, kind.name in holding),
                                        VF.handshake_tones(call, kind), len(kind.preamble)))
                for frame in (0, 1):
                    forms.extend(((role, bw, 'control', False), tones, 4) for role, tones in
                                 zip(('caller', 'called'), VF.control_bursts(key[0], bw, frame)))
                for answers in VF.over_continue_frames(key[1], bw, range(18)).values():
                    forms.extend(((role, bw, 'answer', False), tones, 1) for role, tones in
                                 zip(('caller', 'called'), answers))
            templates[key] = forms, singles
        match = match_bursts(audio, round(r['t'] * FS), round(r['end_t'] * FS),
                             templates[key][0], pairs=True)
        if match is None:
            match = match_bursts(audio, round(r['t'] * FS), round(r['end_t'] * FS), templates[key][1])
        if match:
            role, _, kind, holds = match[0]
            r.update(sender_role=role, sender_kind=kind,
                     next_role=role if holds else 'called' if role == 'caller' else 'caller')
        elif r['family'] == 'ack':
            r['sender_unresolved'] = True


def attribute_roles(rows, gateways=()):
    """Attribute a recording's turns; never bridge an unobserved or mixed turn."""
    gateways = set(call_variants(gateways))
    recordings = defaultdict(list)
    for r in rows:
        r.update(role='unknown', station='', caller='', called='', endpoint='unknown')
        recordings[r['recording']].append(r)
    for group in recordings.values():
        caller = called = ''
        previous = None
        turn = 'unknown'
        next_turn = 'unknown'
        turn_kind = ''
        turn_end = 0
        session = []
        for r in sorted(group, key=lambda r: r['t']):
            gap = r['t'] - previous.get('end_t', previous['t']) if previous else None
            if gap is None or gap > ROLE_IDLE or gap < -.1:
                caller = called = ''
                session = []
                previous = None
                turn = 'unknown'
            explicit = ('caller' if r['kind'] in ('CR', 'link-setup') else
                        'called' if r['kind'] == 'connect-response' else r.get('sender_role', ''))
            named_called = r['call'] if r['family'] == 'handshake' and r['decode'] else ''
            named_caller = r['call'] if r['kind'] == 'link-setup' and r['decode'] else ''
            if ((named_called and called and named_called != called) or
                    (named_caller and caller and named_caller != caller) or
                    (r['kind'] == 'CR' and any(s['kind'] == 'link-setup' for s in session))):
                caller = called = ''
                session = []
                previous = None
                turn = 'unknown'
            caller, called = named_caller or caller, named_called or called
            if explicit:
                turn = explicit
            elif r.get('sender_unresolved'):
                turn = 'unknown'
            elif previous and turn != 'unknown' and r['family'] != 'other':
                answer = r['family'] == 'ack' or r['kind'] in ('data-ack', 'nak')
                if r['t'] - turn_end > .08 or answer:
                    turn = ('unknown' if turn_kind == 'data' and r['kind'] == 'data'
                            else next_turn)
            if explicit or r['family'] != 'other':
                r['role'] = turn
                turn_end = r.get('end_t', r['t'])
                next_turn = r.get('next_role', 'called' if turn == 'caller' else
                                  'caller' if turn == 'called' else 'unknown')
                turn_kind = r['kind']
            session.append(r)
            for s in session:
                s.update(caller=caller, called=called)
                s['station'] = caller if s['role'] == 'caller' else called if s['role'] == 'called' else ''
                s['endpoint'] = (('client' if s['role'] == 'caller' else 'gateway')
                                 if called in gateways and s['role'] != 'unknown' else 'unknown')
            previous = r
    return rows


def scan_audio(audio, calls, *, recording='', bws=BANDWIDTHS, facts=None):
    """Run the raw-stream handshake scanner and the monitor gate on 48 kHz mono."""
    facts = facts or {}
    audio = np.asarray(audio, dtype=float)
    if not len(audio):
        return []
    gate, scanner = M.MonitorGate(), M.HandshakeScanner(calls)
    handshakes, brackets = [], []
    for i in range(0, len(audio), CHUNK):
        chunk = audio[i:i + CHUNK]
        handshakes.extend(scanner.push(chunk))
        brackets.extend((s, burst, gate.level_db(burst), gate.reference())
                        for s, burst in gate.push(chunk))
    # HandshakeScanner has no flush; silence supplies its unscored trailing windows.
    handshakes.extend(scanner.push(np.zeros(scanner._span * M.SCAN_GRID + M.MK.NFFT + M.SCAN_BLOCK)))
    brackets.extend((s, burst, gate.level_db(burst), gate.reference())
                    for s, burst in gate.flush())
    # Short fixture crops may start keyed, before the adaptive floor has seen
    # idle band. The offline envelope recovers those without changing the gate.
    spans = RX.detect_overs(audio)
    if not brackets:
        spans += M.find_bursts(audio, lo_s=M.SEG_LO_S)
    for start, stop in spans:
        if not any(s < stop and start < s + len(b) for s, b, _, _ in brackets):
            burst = audio[start:stop]
            brackets.append((start, burst, gate.level_db(burst), gate.reference()))
    out = [handshake_row(recording, s, current_handshake(audio, s, r, calls, bws), facts)
           for s, r in handshakes if s < len(audio)]
    out = [r for r in out if not r['bw'] or r['bw'] in bws]
    narrow = bw500_rows(recording, audio, bws, facts)
    handshake_spans = []
    for sample, result in handshakes:
        kind = VF.CR if result.kind == 'CR' else VF.CONNECT_RESPONSE
        span = (len(kind.preamble) + kind.n_payload - 1) * MK.HOP + MK.STRIDE
        handshake_spans.append((sample, sample + span))
    for bracket, burst, level, reference in brackets:
        for start, stop in remaining(bracket, bracket + len(burst), handshake_spans):
            start, stop = int(start), int(stop)
            wide = (wide_rows(recording, audio, start, stop, bws, facts,
                              occupied=[(round(r['t'] * FS), r['_end']) for r in narrow])
                    if stop - start >= V500.BURST_MIN else [])
            protected = [(round(r['t'] * FS), r['_end']) for r in wide
                         if r['family'] != 'ofdm' or r['verdict'] != 'weak']
            tones = []
            for a, b in remaining(start, stop, protected):
                if b - a >= 1.5 * FS:
                    tones.extend(tone_rows(recording, audio, int(a), int(b), bws, facts))
            tone_spans = [(round(r['t'] * FS), r['_end']) for r in tones]
            wide = [r for r in wide if not (r['family'] == 'ofdm' and r['verdict'] == 'weak'
                    and any(left < r['_end'] and round(r['t'] * FS) < right
                            for left, right in tone_spans))]
            wide.extend(tones)
            wide_spans = [(round(r['t'] * FS), r['_end']) for r in wide]
            narrow = [r for r in narrow if not any(
                left < r['_end'] and round(r['t'] * FS) < right for left, right in wide_spans)]
            occupied = wide_spans + [(round(r['t'] * FS), r['_end']) for r in narrow]
            out.extend(wide)
            for left, right in remaining(start, stop, occupied):
                left, right = int(left), int(right)
                if right - left < M.SEG_LO_S * FS:
                    continue
                result = M.classify(audio[left:right], calls, decode_wideband=False,
                                    level_db=level, reference=reference)
                if result.kind in M.SCANNED:
                    continue
                fixed = result.kind == 'connected-ack' or result.kind in M.VC.TOKENS
                family = ('ack' if result.kind == 'connected-ack' else
                          'token' if result.kind in M.VC.TOKENS else 'other')
                bw = '500' if family == 'token' else ''
                if bw and bw not in bws:
                    continue
                out.append(row(recording, left, bw, family, result.kind, fixed,
                               result.quality, None, structure=not fixed, facts=facts))
                out[-1]['_end'] = right
    out.extend(narrow)
    protected = [r for r in out if r['family'] == 'ofdm' and r['verdict'] != 'weak']
    out = [r for r in out if r['family'] != 'tone' or not any(
           s['t'] * FS < r['_end'] and r['t'] * FS < s['_end'] for s in protected)]
    tones = [r for r in out if r['family'] == 'tone']
    out = [r for r in out if r['family'] != 'ofdm' or r['verdict'] != 'weak' or not any(
           s['t'] * FS < r['_end'] and r['t'] * FS < s['_end'] for s in tones)]
    unique = []
    for r in sorted(out, key=lambda r: (not r['decode'], r['t'])):
        if r['family'] == 'tone' and any(s['family'] == 'tone' and s['bw'] == r['bw']
                and abs(s['t'] - r['t']) < .1 for s in unique):
            continue
        unique.append(r)
    out = unique
    for r in out:
        r['end_t'] = r.pop('_end', round(r['t'] * FS)) / FS
    out.sort(key=lambda r: r['t'])
    attribute_roles(out)
    recover_handshakes(out, audio, calls, bws, facts)
    attribute_roles(out)
    control_roles(out, audio, bws)
    return attribute_roles(out)


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['bw'], r['family']].append(r)
    lines = []
    for (bw, family), group in sorted(groups.items()):
        demod = sum(r['demod'] for r in group)
        decoded = sum(r['decode'] is True for r in group)
        dependent = [r for r in group if r['demod'] and r['decode'] is not None]
        clean = sum(r['decode'] is True for r in dependent)
        candidates = [r for r in group if r['verdict'] == 'candidate']
        ratio = f'{clean}/{len(dependent)} ({clean / len(dependent):.1%})' if dependent else 'n/a'
        lines.append(f'BW{bw or "?"} {family}: demodulated={demod} decoded={decoded} '
                     f'candidates={len(candidates)} decode ratio={ratio}')
        lines.extend(f'  candidate {r["recording"]} t={r["t"]:.3f}s'
                     + (f' utc={r["utc"]}' if r['utc'] else '') for r in candidates)
        if family == 'tone':
            counts = defaultdict(lambda: [0, 0])
            for r in group:
                levels = '/'.join(map(str, r['levels']))
                role = r['endpoint'] if r['endpoint'] != 'unknown' else r['role']
                count = counts[levels, role]
                count[0] += r['decode'] is True
                count[1] += r['verdict'] == 'candidate'
            lines.extend(f'  L{level} {role}: decoded={counts[0]} candidates={counts[1]}'
                         for (level, role), counts in sorted(counts.items()))
        roles = defaultdict(int)
        for r in group:
            roles[r['endpoint'] if r['endpoint'] != 'unknown' else r['role']] += 1
        lines.append('  roles: ' + ' '.join(f'{role}={count}' for role, count in sorted(roles.items())))
    return '\n'.join(lines) or 'No frames detected.'


def recording_paths(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(p for p in path.iterdir() if p.suffix.lower() in ('.wav', '.flac'))
        else:
            yield path


def scan(paths, calls=(), *, bws=BANDWIDTHS, gateways=()):
    """Scan recordings (files or directories of them) with ``calls`` and
    ``gateways`` as candidate callsigns, plus every callsign the recordings
    themselves name; frames scanned before a callsign was learned are retried."""
    bws = tuple(dict.fromkeys(bws))
    if not bws or any(bw not in BANDWIDTHS for bw in bws):
        raise ValueError(f'bandwidths must be among {",".join(BANDWIDTHS)}')
    calls = list(dict.fromkeys([*call_variants(gateways),
                                *(c.strip().upper() for c in calls if c.strip())]))
    rows, scanned, harvested = [], {}, set()
    for path in recording_paths(paths):
        audio, rate = read(path)
        harvested.update(harvest(audio, rate))
        candidates = list(dict.fromkeys(calls + sorted(harvested)))
        scanned[str(path)] = set(candidates)
        found = scan_audio(to48k(audio, rate), candidates, recording=path,
                           bws=bws, facts=metadata(path))
        harvested.update(call_variants(r['call'] for r in found
                         if (r['family'] == 'handshake' and r['decode']) or
                         (r['family'] in ('bw500', 'index') and r['kind'] == 'link-setup')))
        rows.extend(found)
    candidates = list(dict.fromkeys(calls + sorted(harvested)))
    final = set(candidates)
    retry([r for r in rows if not final <= scanned[r['recording']]], candidates, bws, read=read)
    # An undecoded handshake keeps every call the recordings were heard to name,
    # so recovery can try them against other recordings' handshakes too.
    for r in rows:
        if r['family'] == 'handshake' and not r['call']:
            r['heard'] = candidates
    return attribute_roles(rows, gateways)
