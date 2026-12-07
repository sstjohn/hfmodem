# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Evidence adapters for Kestrel's current short-frame vocabulary.

A template match identifies a waveform, not a successful exchange or a sender.
Signals without a match retain an explicit unverified identity.
"""
from dataclasses import replace
from functools import lru_cache

import numpy as np
from hfmodem.kestrel import monitor as M
from hfmodem.kestrel.vara import vara_frames as VF, vara_mfsk as MK


@lru_cache(maxsize=64)
def templates(calls, bw):
    if len(calls) != 2:
        return (), ()
    caller, called = calls
    kinds = [v for name, value in vars(VF).items() if name.startswith('SESSION_')
             for v in (value if isinstance(value, tuple) else (value,))
             if isinstance(v, VF.BurstKind)]
    kinds += [replace(VF.SESSION_CONFIRM, preadv=1 + 30 * frame) for frame in range(7)]
    kinds += [VF.connect_request(str(bw)), VF.connect_request_retry(str(bw))]
    kinds += [f(str(bw), lv) for f in (VF.connect_response, VF.chat_setup_response) for lv in (1, 2, 3, 4)]
    singles = {}
    for kind in kinds:
        kind = VF.for_bw(kind, str(bw))
        call = caller if kind.keyed_by == 'caller' else called
        tones = tuple(VF.handshake_tones(call, kind))
        singles.setdefault((tones, len(kind.preamble)), set()).add(kind.name)
    pairs = {}
    def add(name, forms):
        for form in forms:
            tones = tuple(tuple(sorted(pair)) for pair in form)
            pairs.setdefault((tones, 4 if len(tones) == 11 else 1), set()).add(name)
    for frame in (0, 1):
        add('acknowledgement' if frame == 0 else 'idle poll', VF.control_bursts(caller, str(bw), frame))
    for index, forms in VF.over_continue_frames(called, str(bw), range(18)).items():
        add(f'answer {index}', forms)
    add('turn grant', (VF.turn_grant(called, str(bw)), VF.caller_turn_grant(called, str(bw))))
    return tuple((tones, pre, tuple(sorted(names))) for (tones, pre), names in singles.items()), tuple((tones, pre, tuple(sorted(names))) for (tones, pre), names in pairs.items())


def short_frame(segment, calls, bw):
    """Use the receiver's tone grid and acceptance floor; require clear symbols.

    Two-tone replies require every payload pair: their small alphabets contain
    neighbouring forms. Aliases remain aliases, never an invented unique name.
    """
    if not .25 * M.FS <= len(segment) <= 2.5 * M.FS or len(calls) != 2:
        return None
    grid = 128
    bins, clear, _ = M._top3_track(segment, grid, band=(19, 109))
    found = []
    for paired, forms in enumerate(templates(tuple(calls), bw)):
        heard = np.sort(bins[:, :2], axis=1) if paired else bins[:, 0]
        for tones, pre, names in forms:
            tones = np.asarray(tones)
            offsets = np.arange(len(tones)) * (MK.HOP // grid)
            count = len(bins) - offsets[-1]
            if count <= 0:
                continue
            idx = np.arange(count)[:, None] + offsets
            windows = heard[idx]
            for shift in M.SCAN_SHIFTS:
                hits = windows == tones + shift
                if paired:
                    hits = hits.all(axis=2)
                hits &= clear[idx, int(paired)] >= 2
                payload, lead = hits[:, pre:].sum(1), hits[:, :pre].sum(1)
                need = len(tones) - pre
                valid = np.flatnonzero((payload >= (need if paired else M.ACCEPT * need)) & (lead >= max(1, pre - 1)))
                if len(valid):
                    best = max(valid, key=lambda i: (payload[i], lead[i]))
                    found.append((payload[best] / need, int(lead[best]), len(tones), names,
                                  int(payload[best]), need, shift, bool(paired)))
    if not found:
        return None
    best = max(found, key=lambda f: f[:3])
    names = sorted({name for f in found if f[:3] == best[:3] for name in f[3]})
    label = ' / '.join(n.removeprefix('session-').replace('-', ' ') for n in names)
    return dict(kind='Control · ' + label, status='control pattern matched · no CRC',
                frame_type='control', identity_verified=True, bandwidth_hz=bw,
                detail=f'{best[4]}/{best[5]} payload symbols; {best[1]} preamble symbols; '
                       f'{MK.carrier_to_hz(best[6]):+.1f} Hz offset. Waveform identity; sender not established.')


def unresolved(result, segment, reference, level):
    """Keep shape and measured strength separate from frame identity."""
    shapes = {'one-hot burst': 'keyed carrier', 'DBPSK burst': 'phase-keyed signal',
              'high-SL over': 'multicarrier signal', 'wideband': 'wideband signal'}
    measurements = dict(level_above_floor_db=level,
                        rms_dbfs=float(20 * np.log10(max(1e-12, np.sqrt(np.mean(segment ** 2))))),
                        peak_dbfs=float(20 * np.log10(max(1e-12, np.max(np.abs(segment))))))
    edges = M.occupied_band_hz(segment, reference) if reference is not None else None
    if edges is not None:
        measurements.update(occupied_band_hz=list(edges[:2]), peak_excess_db=edges[2])
    # This is an edge-measurement threshold, not a claim that a decoder could
    # never recover the signal. Lack of a reference is never called low signal.
    reason = ('below spectral measurement threshold' if reference is not None and edges is None
              else 'no verified frame identity')
    shape = shapes.get(result.kind)
    kind = f'Unidentified {shape}' if shape else 'Not decoded: ' + reason
    return dict(kind=kind, status='not decoded · identity unverified', identity_verified=False,
                frame_type='observation', measurements=measurements,
                detail=(f'{shape}; ' if shape else '') + reason + '. No verified sender or CRC. '
                       + (f'Peak spectral excess below {M.BAND_MIN_SNR_DB:g} dB. ' if reference is not None and edges is None else '')
                       + (f'Measured band {edges[0]:.0f}–{edges[1]:.0f} Hz; peak excess {edges[2]:+.1f} dB. ' if edges is not None else '')
                       + (f'Burst level {level:+.1f} dB above the tracked floor.' if level is not None else 'No floor estimate yet.'))
