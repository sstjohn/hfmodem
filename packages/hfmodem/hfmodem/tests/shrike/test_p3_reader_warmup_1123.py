# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The P3 readers are warm before the first slot, so the first read on air
costs what the answer reserves were sized to.

At nice 0 and load average 9 (11-23), a reader's first call in a fresh process
ran up to twice its later ones: long SL1 30.4 ms against 18.2 (K4MSU 11-07 15:31
holds 11 and 13), the SL4 long read 45.2 against 35.0 (KB5LZK 11-17 04:41Z
7372574). The reserves hold the later figure, and the session opening pays the
first.
"""
import contextlib
import inspect
import io
import json
import subprocess
import sys
import time

import numpy as np
import pytest

from hfmodem.shrike import onair, rxfront


def test_the_readers_are_warmed_before_the_stream_opens():
    """`_run` warms them before it opens the stream and before the session is
    driven, so no slot is owed while they run."""
    source = inspect.getsource(inspect.unwrap(onair._run))
    warm = source.index('_p3_warm_readers()')
    assert warm < source.index('_LiveInput(') < source.index('_drive_session(')


def test_the_station_warms_them_before_its_first_transport():
    """The hostmode station Winlink clients drive warms them in its serving
    thread before it builds the first transport, so before any capture or call;
    a transport it rebuilds between contacts finds them warm."""
    from hfmodem.shrike import station_runtime
    source = inspect.getsource(inspect.unwrap(station_runtime.StationPtcRuntime._run))
    assert source.index('_p3_warm_readers()') < source.index('_new_transport(')
    contact = inspect.getsource(station_runtime.StationPtcRuntime._contact)
    assert '_p3_warm_readers' not in contact


def test_the_warm_up_reads_every_path(monkeypatch):
    """SL1 and SL2 on both cycles, both 0 Hz retries, the short wideband read
    and the SL3 and SL4 long-field decode, each on a packet and on noise."""
    calls = []
    for name in ('sl1_packet_at', 'sl2_packet_at', 'level_at', 'wideband_packet_at'):
        read = getattr(rxfront.SyncedRx, name)
        monkeypatch.setattr(rxfront.SyncedRx, name, lambda self, audio, at, *a, _n=name,
                            _read=read, **k: calls.append((_n, k.get('long_cycle'), audio.size))
                            or _read(self, audio, at, *a, **k))
    decode = onair._p3_decode_header_level
    monkeypatch.setattr(onair, '_p3_decode_header_level', lambda window, header, sl: calls.append(
        ('decode', bool(header.vh & 8), sl)) or decode(window, header, sl))
    assert onair._p3_warm_readers.__wrapped__() > 0
    named = lambda n: [c for c in calls if c[0] == n]
    assert sorted(c[1] for c in named('sl1_packet_at')) == [False] * 2 + [True] * 2
    assert sorted(c[1] for c in named('sl2_packet_at')) == [False] * 4 + [True] * 4
    # The tracked retry reads the cycle off the header: a long window is longer.
    short, long = sorted({c[2] for c in named('level_at')})
    assert [c[2] for c in named('level_at')].count(short) == 2 and long > short
    assert len(named('wideband_packet_at')) == 4
    assert sorted(c[1:] for c in named('decode')) == sorted(
        [(False, 3), (False, 4), (True, 3), (True, 4)] * 2)


def _first_reads():
    """In a fresh process: warm up, then each tape row's first real read, timed
    by the reader it is admitted for, against that reader's reserve."""
    from hfmodem.tests.shrike import test_p3_irs_sl3_ack_1003 as K
    from hfmodem.tests.shrike import test_p3_sl2_offset_band_0926 as B
    from hfmodem.tests.shrike import test_p3_long_climb_1117 as C
    from hfmodem.tests.shrike import test_p3_long_prekey_1107 as P
    R = onair._SessionRx
    warm = onair._p3_warm_readers()

    def noisy(audio):
        rms = np.sqrt(np.mean(audio[audio != 0] ** 2))
        return audio + np.random.default_rng(0).normal(0, rms * 2, audio.size)

    def clean_sl1():
        p = K.PINS['clean']['1003-0000'][0]
        origin = p['row'] - 6500
        audio = K.stream('1003-0000')[origin:p['row'] + 42000].astype(float) / 32768
        return K.receiver(p['row'], level=1, hz=p['hz'], requested=False), audio, origin

    def k4(hold):
        audio, p = K.crop(hold)
        return K.receiver(p['row'], requested=False), noisy(audio), p['origin']

    def kb(hold):
        row = B.ROWS[hold]
        return B.receiver(row), noisy(B.recorded(row)), row['start']

    def climb(row0, held, asked, faded=False):
        row = C.ROWS[row0]
        audio = C.recorded(row)
        return C.receiver(row, held, asked), noisy(audio) if faded else audio, row['start']

    def prekey(i):
        row = P.ROWS[i]
        return P.receiver(row), noisy(P.recorded(row)), row['start']

    rows = {'10-03 00:00 SL1': clean_sl1, 'K4MSU 10-03 hold 245': lambda: k4(245),
            'KB5LZK 09-26 hold 23': lambda: kb(23),
            '4672654': lambda: climb(4672654, 2, None, True),
            '4672654 asked SL3': lambda: climb(4672654, 2, 3),
            '7372574 from SL2': lambda: climb(7372574, 2, 4),
            'K4MSU 11-07 hold 11': lambda: prekey(0)}
    out = []
    for label, build in rows.items():
        s, audio, origin = build()
        long_cycle = s.rx._p3_reads_long()
        level = max(s.rx._p3_expected() or (2,))
        spans = []
        stage = onair._p3_stage

        def p3_stage(sessrx, name, started, _spans=spans):
            stage(sessrx, name, started)
            _spans.append((name, (time.perf_counter() - started) * 1e3))
        retry = s.rx._p3_sl2_at_nominal

        def at_nominal(read, audio, reserve_s, _spans=spans):
            t = time.perf_counter()
            try:
                return retry(read, audio, reserve_s)
            finally:
                _spans.append(('retry', (time.perf_counter() - t) * 1e3, reserve_s))
        onair._p3_stage = p3_stage
        s.rx._p3_sl2_at_nominal = at_nominal
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                onair._scan_frame(s.rx, audio, origin, tracked_only=True)
        finally:
            onair._p3_stage = stage
        bounded = 0.
        for span in spans:
            if span[0] == 'retry':
                tracked = span[2] == R.P3_SL2_TRACKED_RETRY_RESERVE_S[long_cycle]
                out.append((label, 'SL2 tracked retry' if tracked else 'SL2 0 Hz retry',
                            span[1], span[2] * 1e3, long_cycle))
                if not tracked:
                    bounded += span[1]
        for name, ms in (span for span in spans if span[0] != 'retry'):
            if name == 'sl1':
                out.append((label, 'SL1', ms, R.P3_SL1_RESERVE_S[long_cycle] * 1e3, long_cycle))
            elif name == 'sl2':
                out.append((label, 'SL2', ms - bounded, R.P3_SL2_RESERVE_S[long_cycle] * 1e3,
                            long_cycle))
            elif name == 'long':
                out.append((label, f'SL{level} long', ms, R.P3_LONG_RESERVE_S[level] * 1e3, True))
    print('JSON', json.dumps(dict(warm=warm, reads=out)))


def _first_reads_report():
    try:
        _first_reads()
    except pytest.skip.Exception as exc:
        print('JSON', json.dumps(dict(skip=str(exc))))


@pytest.mark.wall_clock
def test_after_the_warm_up_each_first_read_fits_its_reserve():
    """Each tape row's first read after the warm-up, in a fresh process: the
    worst of each reader at nice 0 (11-23), with noise 6 dB over the recording
    where the miss is the costly read."""
    run = subprocess.run(
        [sys.executable, '-c', 'from hfmodem.tests.shrike.test_p3_reader_warmup_1123 '
         'import _first_reads_report; _first_reads_report()'],
        capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]
    line = [l for l in run.stdout.splitlines() if l.startswith('JSON ')]
    assert line, run.stderr[-2000:]
    got = json.loads(line[-1][5:])
    if 'skip' in got:
        pytest.skip(got['skip'])
    reads = got['reads']
    assert {r[1] for r in reads} >= {'SL1', 'SL2', 'SL2 0 Hz retry', 'SL2 tracked retry',
                                     'SL3 long', 'SL4 long'}
    over = [r for r in reads if r[2] > r[3]]
    print(f"WARM_METRIC warm-up {got['warm'] * 1e3:.0f} ms; "
          + '; '.join(f'{r[0]} {r[1]} {r[2]:.1f}/{r[3]:.1f}' for r in reads))
    print('WARM_JSON ' + json.dumps(got))
    assert not over, over
