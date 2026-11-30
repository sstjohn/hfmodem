# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every native P2 waveform uses the phase placement measured on K4MCK."""

from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, pactor2, placement, robust, spec
from hfmodem.tests.shrike.test_p2qso import _grid


FS = onair.FS
STOCK_PHASE_N = round(.01875 * FS)
K4MCK_SAMPLE0_N = round(.0011 * FS)  # P2-AUDIT-1122, stock slot 2.


def _tx(tmp_path, flags=(), *, protocol=spec.Protocol.PACTOR2):
    args = onair.build_parser().parse_args(flags)
    onair._p1_response_defaults(args)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    tx.host = SimpleNamespace(protocol=protocol)
    # Mirror _run's phase setup on versions where that path has a setting.
    if hasattr(args, 'p2_phase_delay_ms'):
        tx.p2_phase_delay_n = round(args.p2_phase_delay_ms / 1000 * FS)
    tx.aim(_grid(long=False), 4)
    placed = []

    def capture(audio, what, *, lead_n, **_):
        leveled = onair.levels.at_drive(audio, tx._psk_drive)
        trim = int(np.flatnonzero(abs(leveled) > .02 * max(abs(leveled)))[0])
        sample0 = tx.boundary - lead_n - trim
        placed.append((sample0, sample0 + pactor2.pulse_lead(), tx.boundary))

    tx._tx = capture
    return tx, placed


def _stock_placement(placed):
    sample0, phase, boundary = placed[-1]
    assert abs(sample0 - boundary - K4MCK_SAMPLE0_N) <= round(.0015 * FS)
    assert phase - boundary == STOCK_PHASE_N


@pytest.mark.parametrize('path', ['ordinary-upgrade', 'p2-mail', 'robust-bridge'])
@pytest.mark.parametrize('burst', ['short', 'long', 'cs'])
def test_native_p2_data_and_cs_share_stock_epoch(tmp_path, path, burst):
    flags = {'ordinary-upgrade': [], 'p2-mail': ['--p2-mail'],
             'robust-bridge': ['--after-robust', 'p2']}[path]
    tx, placed = _tx(tmp_path, flags)
    if burst == 'short':
        tx.send_p2_packet(1, b'', spec.status_byte(1))
    elif burst == 'long':
        tx.send_p2_long_packet(1, b'', spec.status_byte(1))
    else:
        tx.send_p2_cs(0)
    _stock_placement(placed)


def test_p2sl1_entry_uses_stock_epoch_while_host_is_p3(tmp_path):
    tx, placed = _tx(tmp_path, ['--p3-entry', 'p2sl1'],
                     protocol=spec.Protocol.PACTOR3)
    tx.send_p2_entry_packet(b'', spec.status_byte(1))
    _stock_placement(placed)


def test_claimed_bridge_uses_the_same_epoch(tmp_path):
    tx, placed = _tx(tmp_path)
    invite = SimpleNamespace(slot=3, phase=.971, offered=4)
    bridge = SimpleNamespace(cycles=0, candidate=None, swap_offset=None, status=0x19)
    path = pactor2.PATHS[1]
    field = pactor2.build_field(
        placement.field_info(b'k4mck\r', path.crc_bytes - 3, bridge.status), path)
    wave = pactor2.data_burst(field, path)
    tx.p2_claim = robust.P2Claim(invite, bridge, False, wave, 'P2 claimed bridge')
    tx.cancel_pending_cs = lambda: None
    host = SimpleNamespace(protocol=spec.Protocol.PACTOR2,
                           enter_robust_bridge=lambda **_: True)
    result = onair._start_p2_claim(tx, host, tx.raster)
    assert result is bridge
    _stock_placement(placed)


def test_robust_k9_opening_uses_the_same_epoch(tmp_path):
    tx, placed = _tx(tmp_path, ['--after-robust', 'p2'])
    bridge = SimpleNamespace(cycles=0, swap_offset=0)
    onair._key_robust_bridge(tx, bridge, opening=True)
    _stock_placement(placed)


def test_irs_cs_keeps_stock_absolute_turnaround_with_stock_epoch(tmp_path):
    tx, placed = _tx(tmp_path)
    tx.raster.sending = False
    tx.raster.note_p2_packet(0)
    tx.aim(tx.raster, 1)
    tx.send_p2_cs(0)
    _stock_placement(placed)
    assert placed[-1][1] == round(pactor2.cs_slot(pactor2.PATHS[0]) * FS)
