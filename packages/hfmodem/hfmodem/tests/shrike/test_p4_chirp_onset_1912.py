# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our chirp keys whole, its first sample 1.256 s behind its announcing short's.

On tape a chirp starts 1.2554-1.2591 s after the short that announces it. Ours
started 1.2435 s after it (WS8EOC-40 12-12 20:01Z, 59688 samples in the
submitted and received lanes): the transmit trim took 358 samples off its head
and it keyed on the short raster. No gateway took one."""

import numpy as np
import pytest

from hfmodem.shrike import onair, p4chirp, p4robusttx
from hfmodem.shrike.p4turn import P4Turn
from hfmodem.tests.shrike.onair_support import _Rig
from hfmodem.tests.shrike.p3_cycle_support import NativeCycleClock
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx

SOURCE = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 61139009\r' + b'next field'*8
CHIRP_N = len(p4chirp.entry_packet(SOURCE[:22], 0x61))


@pytest.fixture(scope='module')
def keyed():
    anchor = round(2*FS)
    audio = np.zeros(anchor + 13*FS, np.float32)
    for index, answer in enumerate(('X27', 'U27', 'U27')):
        at = anchor + index*60000 + round(.930*FS)
        wave = p4robusttx.robust_word(answer)
        audio[at:at+len(wave)] = wave
    stream = Stream(audio)
    stream.sample_now = lambda: stream.pos
    stream.transmit = True
    stream.key_notice, stream.tx_latency_n, stream._blk = 1796, 144, 128
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now()+stream.key_notice-at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_link_options.p4_data = 'chirp'
    tx.p4_link_options.p4_link_timeout = 12
    tx.p4_probe.emissions = [dict(audio_start=anchor, audio_end=anchor+36367)]
    stream.pos = anchor + 36367
    tx.p4_link_host.arq.on_host_data(SOURCE)
    key = tx._tx

    def emit(*args, **kwargs):
        key(*args, **kwargs)
        stream.pos = max(stream.pos, tx.tx_end)

    tx._tx = emit
    with pytest.MonkeyPatch.context() as mp:
        def seed(m, *a, **kw):
            m.start(anchor)
            m.keyed(anchor)
        mp.setattr(P4Turn, 'seed_opening', seed)
        onair._run_p4_link(tx, stream, onair._MasterGrid(anchor, 60000, 0,
                                                         packet_n=36000, cs_n=12000, d_max_n=4800))
    return tx.p4_probe.emissions


def test_every_short_keys_without_its_first_46_samples():
    for value in range(64):
        for header in 'AB':
            env = np.abs(p4robusttx.robust_short(value, header, fs=FS))
            assert int(np.argmax(env > .02*env.max())) == 46


def test_the_chirp_keys_whole_1256_ms_behind_its_short(keyed):
    chirps = [e for e in keyed if e.get('status', 0) in range(0x60, 0x64)]
    short = max((e for e in keyed if e.get('value') is not None
                 and e['audio_start'] < chirps[0]['audio_start']), key=lambda e: e['audio_start'])
    assert chirps[0]['audio_end'] - chirps[0]['audio_start'] == CHIRP_N
    assert chirps[0]['audio_start'] - (short['audio_start'] - 46) == round(1.256*FS)


def test_a_repeat_keys_whole_3750_ms_behind_the_chirp_before_it(keyed):
    chirps = [e for e in keyed if e.get('status', 0) in range(0x60, 0x64)]
    assert len(chirps) >= 2
    assert [b['audio_start'] - a['audio_start'] for a, b in zip(chirps, chirps[1:])] == \
        [round(3.75*FS)] * (len(chirps) - 1)
    assert all(e['audio_end'] - e['audio_start'] == CHIRP_N for e in chirps)


def test_the_key_path_puts_the_whole_chirp_on_air_at_its_placement(tmp_path, monkeypatch):
    live = NativeCycleClock(monkeypatch, seconds=30, blk=1)
    tx = onair.RadioTx(_Rig(), transmit=True, settle=.04, outdir=tmp_path, record_audio=False)
    tx.live = live
    grid = onair._MasterGrid(240000, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800)
    chirp = p4chirp.entry_packet(SOURCE[:22], 0x61)
    tx.aim(grid, 0)
    tx._tx(p4robusttx.robust_short(53, 'B'), 'P4 LINK short 53')
    assert (tx.tx_audio_start, tx.tx_end) == (240000, 240000 + 36455 - 46 - 42)
    tx.aim(grid, 1)
    tx.p4_chirp_delay_n = onair.P4_CHIRP_DELAY_N
    tx._tx(chirp, 'P4 LINK chirp')
    assert (tx.tx_audio_start, tx.tx_end) == (300242, 300242 + CHIRP_N)
    assert tx.tx_audio_start - (240000 - 46) == round(1.256*FS)
    assert np.array_equal(live.submitted[-1][1], tx._keyed_audio(chirp, whole=True))
