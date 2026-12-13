# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Finite, receive-only acquisition evidence. Spectra supply tuning, never labels."""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import resample

from hfmodem.shrike import p1rx, p3rx

FS = 12000
SHIFTS = (0, -2500, 2500, -5000, 5000)


def usb(iq, rate, shift):
    """Use the exact sidecar clock, with the survey's 70..3500 Hz USB filter."""
    z = (iq[:, 0] + 1j * iq[:, 1]) / 32768
    z *= np.exp(-2j * np.pi * shift * np.arange(len(z)) / rate)
    frequencies = np.fft.fftfreq(len(z), 1 / rate)
    spectrum = np.fft.fft(z)
    spectrum[(frequencies < 70) | (frequencies > 3500)] = 0
    return resample(2 * np.fft.ifft(spectrum).real, round(len(z) / rate * FS))


# Separate quantities: do not compare a P2 marker with a P3 header fit.
P2_MARKER = .97
P3_HEADER = .90
P3_VARIABLE = .97
P4_TRAINING = .55
P4_SPREAD = .85
PAIR_DB = 4.5
PAIR_ANTICORRELATION = -.08, -.15  # raw, fading-normalized
PAIR_LINE = 10
# A whole 13.7 s RUP frame lies in some 16 s window at a 2 s step.
RUP_WINDOW, RUP_STEP = 16, 2
RUP_SHIFTS = (-4000, -2000, 0, 2000, 4000)


def packet_support(audio, fs, start, duration):
    """Require a sustained packet and its end, not a millisecond impulse.

    Ten-ms power cells explicitly refuse impulses, carriers/CW without a
    packet end and speech's intermittent envelope. Acquisition still must fire.
    The end may be absent only at a capture boundary; that is not support.
    """
    a, b = round(start*fs), round((start+duration)*fs)
    if a < 0 or b + round(.08*fs) > len(audio):
        return False
    n = round(.01*fs)
    x = audio[a:b]
    if len(x) < n*20:
        return False
    power = np.mean(x[:len(x)//n*n].reshape(-1, n)**2, axis=1)
    middle = float(np.median(power))
    tail = float(np.mean(audio[b+round(.025*fs):b+round(.075*fs)]**2))
    return bool(middle > 0 and np.quantile(power, .15) > middle*.16
                and np.max(power) < middle*15 and tail < middle*.45)


def cadence(rows):
    """Accept measured packet support or another acquired packet on its cycle."""
    out = []
    for row in rows:
        cycle = row.get('cycle_s', 1.25)
        peers = [other for other in rows if other is not row
                 and other['mode'] == row['mode']
                 and abs(other.get('centre_hz', 0)-row.get('centre_hz', 0)) < 60
                 and abs(abs(other['start_s']-row['start_s'])-cycle) <= .035]
        if row.get('packet_supported') or peers:
            out.append(dict(row, evidence=row['evidence'] + (
                '; measured packet extent' if row.get('packet_supported') else f'; {cycle:g} s acquisition cadence')))
    return out


def p1_acquisitions(audio, fs):
    """Stock 200-Hz mark/space correlators, 100/200 Bd eye and sync prefix.

    Require a two-state eye over a whole 0.96-s packet, symbol transitions
    concentrated on the bit clock, and measured unkey or ARQ cadence. MFSK,
    speech harmonics, CW and paired carriers cannot supply this combination.
    """
    x = p1rx._to_fs(np.asarray(audio, dtype=float), fs)
    fs = p1rx.FS
    out = []
    for baud in (100, 200):
        sps, bits = fs//baud, int(.96*baud)
        tones = p1rx._Tones(x, sps)
        if tones.n < fs:
            continue
        # Smooth only to discover burst rises; the receiver scores symbols.
        env = uniform_filter1d(tones.env, max(1, fs//100))
        floor = np.quantile(env, .2)
        hot = env > max(floor*2.5, float(np.max(env))*.12)
        rises = np.flatnonzero(hot & ~np.r_[False, hot[:-1]])
        last = -fs
        for onset in rises:
            if onset-last < .7*fs:
                continue
            starts = np.arange(max(0, onset-sps), onset+2*sps+1, max(1, sps//8))
            starts = starts[tones.fits(starts, sps, bits)]
            if not len(starts):
                continue
            eye = p1rx._eye(tones, starts, sps, bits)
            positions = starts[:, None] + np.arange(bits)*sps
            clock_eye = np.mean(abs(tones.mark[positions]-tones.space[positions]) /
                                np.maximum(tones.env[positions], 1e-12), axis=1)
            i = int(np.argmax(clock_eye))
            at = int(starts[i])
            idx = at + np.arange(bits)*sps
            m, s = tones.mark[idx], tones.space[idx]
            decisions = m > s
            balance = float(np.mean(decisions))
            transitions = np.flatnonzero(decisions[1:] != decisions[:-1])
            if eye[i] < .68 or not .2 < balance < .8 or len(transitions) < bits*.2:
                continue
            # A clocked two-tone signal has closed eyes halfway through its
            # transitions, unlike speech, CW or a tone hopping on another clock.
            mid = idx[transitions] + sps//2
            closure = np.median(abs(tones.mark[mid]-tones.space[mid]) /
                                np.maximum(tones.env[mid], 1e-12))
            if closure > eye[i]*.75:
                continue
            prefix = decisions[:8]
            if min(np.count_nonzero(prefix != (np.arange(8)%2)),
                   np.count_nonzero(prefix == (np.arange(8)%2))) > 1:
                continue
            start = at/fs
            out.append(dict(mode='P1', start_s=start, end_s=start+.96,
                            score=float(eye[i]), baud=baud, cycle_s=1.25,
                            packet_supported=packet_support(x, fs, start, .96),
                            evidence=f'P1 200 Hz FSK; {baud} Bd eye and sync; bit-clock transitions'))
            last = at
    return cadence(out)


def p3_acquisitions(audio, fs):
    out = []
    # Bound the baseband bank and overlap complete long packets.
    for begin in range(0, len(audio), 8*fs):
        lo = max(0, begin-4*fs)
        segment = audio[lo:begin+8*fs]
        if len(segment) < fs//2:
            continue
        bank = p3rx.HeadedPreparation(len(segment), fs=fs).baseband(segment)
        heads = [(h, P3_HEADER, 'constant') for h in p3rx.header_anchors(bank, len(segment), fs=fs)]
        heads += [(h, P3_VARIABLE, 'variable') for h in p3rx.vh_anchors(bank, len(segment), fs=fs)]
        for head, threshold, kind in heads:
            start = (lo+head.at)/fs
            if head.fit < threshold or any(abs(start-r['start_s']) < .08 for r in out):
                continue
            duration = 3.28 if head.long_cycle else .8
            out.append(dict(mode='P3', start_s=start, end_s=start+duration,
                            score=float(head.fit), threshold=threshold,
                            cycle_s=3.75 if head.long_cycle else 1.25,
                            packet_supported=packet_support(audio, fs, start, duration),
                            evidence=f'P3 stock {kind} header correlation'))
    return cadence(out)


def p2_acquisitions(audio, fs, marks=None):
    from hfmodem.shrike import p2rx
    rows = []
    for at, pair, descriptor, sense, score, swapped in (
            p2rx.find_markers(audio, fs, threshold=P2_MARKER) if marks is None else marks):
        if score < P2_MARKER:
            continue
        duration = 3.28 if descriptor & 8 else .8
        start = at-.08
        if any(abs(start-r['start_s']) < .08 and abs(1200+25*pair-r['centre_hz']) < 60 for r in rows):
            continue
        rows.append(dict(mode='P2', start_s=start, end_s=start+duration,
                         centre_hz=1200+25*pair, score=float(score), threshold=P2_MARKER,
                         cycle_s=3.75 if descriptor & 8 else 1.25,
                         packet_supported=packet_support(audio, fs, start, duration),
                         evidence='P2 stock staggered two-carrier marker correlation'))
    return cadence(rows)


def p2_packets(audio, fs):
    """Marker acquisition, plus CRC-valid packets read at the weaker .94 markers."""
    from hfmodem.shrike import p2rx
    from .pactor import p2_fields
    marks = p2rx.find_markers(audio, fs, threshold=.94)
    rows = p2_acquisitions(audio, fs, marks)
    if marks:
        rows += [dict(mode='P2', start_s=f['offset_s']-.08, end_s=f['offset_s']-.08+(3.28 if f['long'] else .8),
                      centre_hz=1200+25*f['marker_bin'], score=f['marker_score'],
                      evidence='P2 CRC-valid packet')
                 for f in p2_fields(resample(audio, len(audio)*4), 4*fs)]
    return rows


def p4_acquisitions(audio, fs):
    """The passive receiver's envelope, despreading and training acquisition.

    No FEC/body trials are needed to decide whether acquisition fired. Require
    complete packet widths before spending the training search on an onset.
    """
    from hfmodem.shrike import p4oracle, p4shorttx, p4rx, p4short, p4chirprx, p4robusttx
    rows = []
    for start, duration in p4oracle.bursts(audio, fs, bridge_s=.035):
        if not (.65 <= duration <= .95 or 3.15 <= duration <= 3.4):
            continue
        piece = audio[round(start*fs):round((start+duration+.025)*fs)]
        fraction, _, cfo = p4oracle.despread(piece[:round(.24*fs)], fs)
        if fraction >= P4_SPREAD:
            # Despread energy alone isn't a header word.
            field = p4oracle.robust_field(piece, fs, p4robusttx.SHORT_SYMBOLS if duration < 1 else 369)
            if field['p4_hdr'] not in ('A', 'B'):
                continue
            score, threshold, kind = fraction, P4_SPREAD, 'despread header'
        elif duration < 1:
            score, training, cfo = p4oracle.training_origin(piece, fs)
            if score < P4_TRAINING:
                continue
            start += (training-p4shorttx.HEADER_CHIPS*p4rx.SAMPLES_PER_CHIP)/p4rx.SAMPLE_RATE
            threshold, kind = P4_TRAINING, 'training lattice'
        else:
            # Long normal packets use the stock 25-training layout, not the
            # six-block short lattice. Search the receiver's bounded CFO grid.
            z = p4rx.audio_to_baseband(piece, fs)
            lock = max((p4short.place_long(z, p4short.GEOM, float(cfo),
                                          offsets=p4short.WIDE[::8], trainings=5)
                        for cfo in np.arange(-120., 121., 5.)), key=lambda fit: fit[0])
            score, training, cfo = lock
            if score >= P4_TRAINING:
                score, training, cfo = p4short.place_long(z, training, cfo,
                                                        offsets=p4short.NARROW, trainings=25)
            if score >= P4_TRAINING:
                start += (training-p4short.GEOM)/p4rx.SAMPLE_RATE
                threshold, kind = P4_TRAINING, 'long training lattice'
            else:
                # The envelope supplies a bounded prediction, never admission.
                head = max((p4chirprx.acquire_header(audio, fs=fs,
                            nominal_sample=max(0, round(start*fs)), frequency_offset=float(cfo))
                            for cfo in (-100., -50., 0., 50., 100.)),
                           key=lambda h: h.score if h else 0)
                if head is None or head.score < .94:
                    continue
                start, score = head.start_sample/fs, head.score
                threshold, kind = .94, 'chirp header'
        rows.append(dict(mode='P4', start_s=start, end_s=start+duration,
                         score=float(score), threshold=threshold,
                         cycle_s=3.75 if duration > 1 else 1.25,
                         packet_supported=packet_support(audio, fs, start, duration),
                         evidence=f'P4 stock {kind} correlation'))
    return cadence(rows)


def _pair_keying(z, rate, mark, space):
    """Ten-ms tone energies: (raw, fading-normalized) anticorrelation and the 100/200 Bd line."""
    t = np.arange(len(z))/rate
    n = round(.01*rate)
    energy = []
    for f in (mark, space):
        y = z*np.exp(-2j*np.pi*f*t)
        energy.append(abs(uniform_filter1d(y.real, n) + 1j*uniform_filter1d(y.imag, n))[::n//8]**2)
    m, s = energy
    w = 16  # 20 ms cells: one tone at a time, unlike speech or two carriers.
    m20, s20 = (e[:len(e)//w*w].reshape(-1, w).mean(1) for e in (m, s))
    # Common fading makes the tones rise and fall together; normalized by their
    # 200 ms sum, keyed FSK still alternates and a steady pair does not.
    slow = uniform_filter1d(m20 + s20, 10) + 1e-30
    corr = (float(np.corrcoef(m20, s20)[0, 1]), float(np.corrcoef(m20/slow, s20/slow)[0, 1]))
    x = abs(m - s)
    x = x - x.mean()
    tt = t[::n//8][:len(x)]
    line = 0.
    for baud in (100, 200):
        # The keying line against 36 neighbouring frequencies; RTTY's 45.45 Bd
        # harmonics at 90.9 and 136.4 Hz fall outside the +-3.5 Hz guard.
        freq = np.r_[baud, baud + np.r_[-30:-3.5:1.5, 4:30.5:1.5]]
        power = abs(np.exp(-2j*np.pi*freq[:, None]*tt[None, :]) @ x)**2
        line = max(line, float(power[0]/np.mean(power[1:])))
    return corr, line


def p1_tone_pairs(iq, rate, window=4.):
    """A narrow 200 Hz FSK pair at any centre, with two-state keying.

    PACTOR-1's 200 Hz-shift FSK leaves two discrete lines with nothing between
    or beside them; weak unproto sits near the noise in a 10 ms symbol band
    while these lines still stand out in a 2.9 Hz FFT bin. Keying must show as
    mark/space anticorrelation or a 100/200 Bd line, on two windows within
    three seconds. Speech harmonic combs, hum sidebands, lone carriers and RTTY's
    170 Hz shift fail the pair test; MFSK and noise fail the keying test.
    """
    z = iq[:, 0].astype(float) + 1j*iq[:, 1]
    n, width = 4096, round(window*rate)
    df = rate/n
    hits = []
    for a in range(0, len(z)-width+1, round(rate)):
        seg = z[a:a+width]
        frames = seg[:len(seg)//n*n].reshape(-1, n)*np.hanning(n)
        db = 10*np.log10(np.mean(abs(np.fft.fftshift(np.fft.fft(frames), axes=1))**2, axis=0) + 1e-12)
        excess = db - median_filter(db, size=2*round(150/df)+1, mode='nearest')
        f = (np.arange(n) - n//2)*df
        peaks = np.flatnonzero((excess >= PAIR_DB) & (db >= np.roll(db, 1)) & (db >= np.roll(db, -1)))
        for i in peaks:
            for j in peaks[abs(f[peaks]-f[i]-200.5) <= 4]:
                level = min(excess[i], excess[j])
                beside = peaks[(f[peaks] > f[i]-250) & (f[peaks] < f[j]+250) & (peaks != i) & (peaks != j)]
                if abs(excess[i]-excess[j]) > 8 or (len(beside) and excess[beside].max() > level-2):
                    continue
                corr, line = _pair_keying(seg, rate, f[i], f[j])
                alternating = all(c <= limit for c, limit in zip(corr, PAIR_ANTICORRELATION))
                if alternating or line >= PAIR_LINE:
                    hits.append(dict(mode='P1', start_s=a/rate, end_s=(a+width)/rate,
                                     centre_hz=float(f[i]+f[j])/2, score=float(level), threshold=PAIR_DB,
                                     anticorrelation=corr[1], keying_line=line,
                                     evidence=f'P1 200 Hz tone pair at {f[i]:+.0f}/{f[j]:+.0f} Hz; '
                                              + ('two-state keying' if alternating else 'keying line')))
    return [h for h in hits if any(o is not h and abs(o['centre_hz']-h['centre_hz']) < 6
                                   and abs(o['start_s']-h['start_s']) <= 3 for o in hits)]


def rup_beacons(iq, rate):
    """CRC-valid Robust Unproto beacons across the span.

    Its chirp prefix alone scores as high on noise and speech as on a weak
    beacon, so only the stock decode counts. The receiver searches +-1 kHz
    around each shift, so these shifts cover the span.
    """
    from hfmodem.shrike import rup
    if len(iq) < rup.SYMBOLS*rup.L/rup.RATE*rate:
        return []
    out = []
    for shift in RUP_SHIFTS:
        audio = usb(iq.astype(float), rate, shift)[-RUP_WINDOW*FS:]
        for beacon in rup.observe(audio, FS):
            out.append(dict(mode='RUP', start_s=beacon.first_sample/FS + (len(iq)/rate - len(audio)/FS),
                            end_s=beacon.end_sample/FS + (len(iq)/rate - len(audio)/FS),
                            centre_hz=shift+1500+beacon.frequency_offset, score=beacon.snr_db,
                            dial_shift_hz=shift, evidence='RUP CRC-valid beacon'))
    return out


def acquire_clip(iq, rate, candidates=None, limit=None):
    """Same finite tuning proposals as the digest; spectra cannot admit a clip.

    Candidates arrive ranked. The live gate tunes only its first `limit`
    shifts per window to stay within real time; the digest tunes them all.
    """
    from .pactor import inspect_shapes, refine_centres
    candidates = refine_centres(iq, rate, inspect_shapes(iq, rate)) if candidates is None else candidates
    shifts = []
    for candidate in candidates:
        shift = round(candidate['centre_hz']-1500)
        shift = next((old for old in (*SHIFTS, *shifts) if abs(shift-old) < 100), shift)
        if shift not in shifts:
            shifts.append(shift)
    out = []
    for shift in shifts[:limit]:
        nearby = [c for c in candidates if abs(c['centre_hz']-(shift+1500)) < 100]
        if not nearby:
            continue
        audio = usb(iq.astype(float), rate, shift)
        rows = []
        if any(c['shape'] == 'pair-200' for c in nearby):
            rows += p1_acquisitions(audio, FS)
        # ARQ sessions change between P2 and P3/P4 shapes on one centre.
        rows += p2_packets(audio, FS)
        if any(c['shape'] != 'pair-200' for c in nearby):
            rows += p3_acquisitions(audio, FS)
        # Chirp headers can leave only the 840-Hz proposal above the noise.
        if any(c['shape'] != 'pair-200' for c in nearby):
            rows += p4_acquisitions(audio, FS)
        out.extend(dict(r, centre_hz=shift+r.get('centre_hz', 1500), dial_shift_hz=shift) for r in rows)
    return out + p1_tone_pairs(iq, rate)
