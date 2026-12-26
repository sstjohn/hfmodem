# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The lines a P4 link adds to its transcript so the console can read it as overs.

The decoded bytes of each CRC-valid frame (`[p4 frame]`), the counters that
stand between the link and its next state (`[p4 over]`), a capture loss the
moment the link sees it, the P1 stall's repeat requests and the silent
listen's entry ceiling. The console's reading of them is `tools/consolelib/view.py`.
"""

import importlib.util
import re
from pathlib import Path

import numpy as np

from hfmodem.tests.evidence import require_input
from hfmodem.shrike import onair, p4breakintx
from hfmodem.tests.shrike.test_p4_p1_opening_1215 import caller, control, recording
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx

ROOT = Path(__file__).resolve().parents[5]
GREETING = b'RMS Trimode 1.4.4.0\r\nW9SSJ has '


def screen(text):
    path = require_input(ROOT / 'tools/consolelib/view.py')
    spec = importlib.util.spec_from_file_location('view', path)
    view = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(view)
    shown = view.View()
    out = [s for line in text.splitlines(keepends=True) for s in shown.feed(line)]
    return ''.join(out + list(shown.close()))


class Keying(Tx):
    """The fake radio, printing its key the way `RadioTx._tx` does."""

    def _tx(self, audio, what):
        super()._tx(audio, what)
        print(f"  TX[{len(self.slots_used)}] {what}  ({len(audio) / FS:.1f}s)  -- keying")


def grid():
    return onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800)


def greeting_link(capsys, stream=None):
    """WS8EOC-80 at 20:34 opened with this field three times over, a cycle apart."""
    audio = np.zeros(9 * FS)
    body = p4breakintx.changeover_packet(GREETING, 0)
    for k in range(3):
        at = round((0.923 + 1.25 * k) * FS)
        audio[at:at + len(body)] = body
    stream = stream or Stream(audio)
    stream.audio = audio
    tx = Keying(stream)
    tx.p4_link_options.p4_link_timeout = 8
    onair._run_p4_link(tx, stream, grid())
    return capsys.readouterr().out


def test_each_crc_valid_frame_prints_its_bytes(capsys):
    log = greeting_link(capsys)
    frames = re.findall(r"\[p4 frame\] body at ([\d.]+) status=0x00 data=([0-9a-f]+)", log)
    assert [at for at, _ in frames] == ['0.923', '2.173', '3.423']
    assert {bytes.fromhex(data) for _, data in frames} == {GREETING}
    shown = screen('    [p4 probe] path: robust packets on the P1 ACK\n' + log)
    # The word is said as soon as it is read, and the packet behind it when that is in.
    assert ('    0.92 ← Y27 asks for the turn\n'
            '    0.92 ← body c0 0x00 CRC ok "RMS Trimode 1.4.4.0␍␊W9SSJ has "\n') in shown
    assert '(repeat ×3, identical)' in shown


def test_every_cycle_closes_with_its_counters(capsys):
    log = greeting_link(capsys)
    decided = re.findall(r"\[p4 decision\] \S+ peer=([\d.]+)", log)
    closed = re.findall(r"\[p4 over\] at ([\d.]+)", log)
    # The ceiling can end the last cycle before it closes; the view renders it at LINK DOWN.
    assert closed == decided[:len(closed)] and len(decided) - len(closed) <= 1
    last = re.findall(r"\[p4 over\] at [\d.]+ (.*)", log)[-1]
    assert last.startswith('state=IRS_ANSWER expect=packet silent=2/71 unread=0 ')
    assert 'slot_accepted=false' in last and 'purpose=repeat-request' in last


def test_2031_ladder_counts_each_short_against_its_budget(capsys):
    # Row 34, k0078b V27 x30 replaces the eight-copy retry budget. This
    # 13 s replay of the 20:31Z opening now reaches its session ceiling.
    stream = Stream(np.zeros(14 * FS))
    tx = Keying(stream)
    tx.p4_probe.emissions[0].update(value=7, header='A')
    tx.p4_probe.values = (7, 38)
    tx.p4_link_options.p4_link_timeout = 13
    onair._run_p4_link(tx, stream, grid())
    log = capsys.readouterr().out
    assert re.findall(r"try=(\d+/30)", log) == [f'{n}/30' for n in range(2, 12)]
    shown = screen('    [p4 probe] path: robust packets on the P1 ACK\n' + log).splitlines()
    ours = [line for line in shown if '→' in line]
    assert [re.sub(r", link \d+/13 s", "", line) for line in ours] == [
        f'{1.25 * k:8.2f} → short v7 opening (try {k + 1}/30)' for k in range(1, 11)]
    assert [line for line in shown if 'no decoded reply' in line][-1] == \
        '   12.19 ← no decoded reply (expected word, silent 10/16)'
    assert shown[-1] == ('         == LINK DOWN: session ceiling -- 0 frames decoded, '
                         '10 keys sent, greeting lines read: 0; stuck at our short v7 ×10')


class Losing(Stream):
    """1259's input lost 456 samples mid-link; the arm said so only at teardown."""
    lost = 0

    def take_until(self, end):
        out = super().take_until(end)
        if self.pos >= 2 * FS and not self.lost:
            self.lost = 456
        return out


def test_capture_loss_is_said_in_the_cycle_it_happens(capsys):
    log = greeting_link(capsys, Losing(None))
    assert len(re.findall(r"!!!! CAPTURE LOSS: the input lost 456 samples \(10 ms\) by ([\d.]+) "
                          r"in the P4 link", log)) == 1
    line = next(line for line in log.splitlines() if 'CAPTURE LOSS:' in line)
    assert '456 samples for the session so far' in line
    assert len(line) < 300
    assert re.search(r"\n +\d+\.\d\d !! stream lost 456 samples \(10 ms\)\n",
                     screen('    [p4 probe] path: robust packets on the P1 ACK\n' + log))


def test_stall_reports_its_request_count_and_retains_p1(capsys):
    # Class B / k0003 CS1 -> v7 and K4MSU 20:54Z's CS4 train:
    # the former synthetic count -> shorts assertion has no stock/table rule.
    audio, _, _ = recording('k4msu')
    host, peer = caller()
    rx = onair._SessionRx(host, tag='P1-OPENING')
    for k in range(13):
        rx.new_cycle()
        rx._on(control(audio, 27.373063 + k * 1.25), anchored=True)
        host.arq.on_cycle()
        onair._drain_host_log(host)
    log = capsys.readouterr().out
    diagnostic = ('first P1 packet still unacknowledged after '
                  '12 request observations; continuing P1')
    assert log.count(diagnostic) == 1
    assert not peer.entries and peer.frames == [(1, 100, b'1w9ssj\r')] * 13
    assert peer.headers == [0xAA] * 13
    assert host._first_packet_requests == 12 and not host.p1_stalled
