# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Carry the 2026-12-07 21:30Z and 21:32Z P2 turns through a greeting.

Each WAV is the RX stream of its capture from the end of our last ISS
packet (W6IDS TX6, slot 5; KC0TPS TX40, slot 39) through the gateway's
CS3-headed changeover: 213038194663Z-5948d77b samples 343489-390000 and
213235109436Z-8a9a4bfe samples 2383489-2430600. On air both gateways
repeated that counter-0 changeover against every CS1 we keyed in its own
carrier arrangement. Here every IRS reply takes the opposite one, our own
raster's parity, as does our own changeover, and the modeled gateway goes
on with its greeting. W6IDS's is the one it sent
at 04:52Z that day; no KC0TPS greeting is on file, so its follows that
shape. Both run at the stations' 128-sample callbacks.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p2rx, pactor2, placement, spec
from hfmodem.winlink import B2FSession
from hfmodem.winlink.client import MailClient

from .onair_support import _CallbackBench, _Rig
from .p3_arq_support import cs_event
from .test_p2_entry_replies_1207 import FS, SLOT_N, _collect_reply, _finish_breakin
from .test_p2_granted_retry import granted


@dataclass(frozen=True)
class Turn:
    station: str
    stamp: str
    slot: int
    phase: int
    end: int
    head: int
    body: bytes
    greeting: bytes


TURNS = (
    Turn("w6ids", "213038", 5, 303694, 390000, 348920, b"RMS",
         b"RMS Trimode 1.4.4.2 Welcome to the W6IDS RMS HYBRID Winlink gateway, "
         b"Richmond IN.\\\r\nW9SSJ has 116 daily minutes remaining with W6IDS (EM79NV)\r"
         b"[WL2K-5.0-B2FWIHJM$]\r;PQ: 03839744\rCMS via W6IDS >\r"),
    Turn("kc0tps", "213235", 39, 2343694, 2430600, 2389560, b"",
         b"RMS Trimode 1.4.4.2 Welcome to the KC0TPS Winlink gateway.\r\n"
         b"W9SSJ has 120 daily minutes remaining with KC0TPS\r"
         b"[WL2K-5.0-B2FWIHJM$]\r;PQ: 23782972\rCMS via KC0TPS >\r"),
)
TURN_PCM = {turn.station: f"{turn.station}-20261207T{turn.stamp}-p2-turn.wav" for turn in TURNS}


def _read_turn(turn, start):
    path = Path(__file__).with_name("fixtures") / TURN_PCM[turn.station]
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (FS, 2, 1)
        assert wav.getnframes() == turn.end - start
        return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768


def _keyed_word(grid, pcm, word, swapped):
    keyed = grid._p2_keyed_reply
    assert keyed.swapped == swapped
    pad = round(.042 * FS)
    replay = np.pad(pcm, pad)
    at = keyed.phase - (keyed.emitted_end - pcm.size) + pad
    assert p2rx.control_signal_at(replay, at, swapped=swapped, reach=(120, 120))[:2] == (word, 0)
    return replay, at


def _owed(count):
    return arq.CS_REQUEST if count & 1 else arq.CS_ACK


def _arrangement(count):
    # Controls and changeovers go out on our own raster's parity, opposite
    # the packet they answer.
    return bool(count & 1)


@pytest.mark.parametrize("turn", TURNS, ids=lambda turn: turn.station)
def test_recorded_turn_takes_the_greeting_and_hands_the_link_back(turn, tmp_path, monkeypatch):
    host, _ = granted()
    host.on_rx_event(cs_event(arq.CS_ACK, spec.Protocol.PACTOR2))
    host.arq.dxcall = turn.station.upper()
    host.arq.cfg.max_sl = 1
    mail = MailClient(B2FSession("W9SSJ", role="calling", target=host.arq.dxcall,
                                password="secret", client_sid="[HFModem-1.0-B2FHM$]"),
                      onair._mail_send_callback(host))
    host.app = mail
    grid = onair._MasterGrid(turn.phase - 900 - turn.slot * SLOT_N, SLOT_N, 0,
                             packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol = spec.Protocol.PACTOR2
    grid.align(turn.slot, True)
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path, settle=.040, tr_switch_s=.070)
    tx.attach(host)
    host.peer = tx
    monkeypatch.setattr(onair.session, "write_wav", lambda *args: None)
    monkeypatch.setattr(onair.wav, "write", lambda *args, **kwargs: None)
    tx.aim(grid, turn.slot)
    host.arq.on_host_over()
    tx.send_p2_packet(1, b"", 0x5b)
    start = grid._p2_keyed_reply.emitted_end

    payloads = [turn.greeting[i:i + 5] for i in range(len(turn.body), len(turn.greeting), 5)]
    first = turn.slot + 1
    last = first + len(payloads)
    live = _CallbackBench(seconds=0, blk=128, lat_in=788, holdback=916)
    live.LAT = live._lat = 756
    live.tx_latency_n = 336
    live.audio = np.zeros(turn.head + (last - first + 3) * SLOT_N, np.float32)
    live.audio[start:turn.end] = _read_turn(turn, start)
    live.limit = live.audio.size
    live.pos, live.now = start, start + live.lat_in
    tx.live, tx.rig, tx.transmit = live, _Rig(), True
    emitted = []
    transmit = live.transmit

    def submit(pcm, **kwargs):
        emitted.append(pcm)
        return transmit(pcm, **kwargs)

    monkeypatch.setattr(live, "transmit", submit)
    rx = onair._SessionRx(host, tag="REPLAY")

    path = pactor2.PATHS[0]
    for count, payload in enumerate(payloads, 1):
        status = count & spec.STATUS_SEQ
        if count == len(payloads):
            status |= spec.STATUS_CHANGEOVER
        field = pactor2.build_field(placement.field_info(payload, path.crc_bytes - 3, status), path)
        audio = pactor2.data_burst(field, path, swapped=not count & 1)
        at = turn.head + count * SLOT_N - pactor2.pulse_lead()
        live.audio[at:at + audio.size] = audio

    for slot in range(first, last + 1):
        count = slot - first
        tx.aim(grid, slot)
        token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
        if slot == first:
            heard, at, audio, origin = onair._read_held_window(
                live, grid, tx, rx, slot, audio, origin)
            assert heard == arq.CS_BREAKIN and at == pytest.approx(turn.head, abs=240)
            assert rx.cs_log[-1].carrier_swapped
            assert _finish_breakin(live, grid, tx, rx, slot, audio, origin, token) == slot
            assert host.arq.role == arq.IRS and host.arq.rx_seq == 0
        else:
            phase = onair._p2_irs_phase(grid, slot)
            assert phase == pytest.approx(turn.head + count * SLOT_N, abs=240)
            onair._receive_p2_irs(live, grid, tx, rx, slot, audio, origin,
                                  round(tx.settle * FS), phase)
            host.tick()
            host.arq.finish_receive_opportunity(token)
        onair._hold_mail_turns(host, mail, wait_greeting=True)
        onair._grid_reversal(grid, host)
        grid.cycles += 1
        assert tx.slots_used == list(range(turn.slot, slot + 1))
        assert grid._p2_keyed_reply.phase == (
            turn.phase + (slot - turn.slot) * SLOT_N + onair.P2_TURN_N)
        word = arq.CS_BREAKIN if slot == last else _owed(count)
        keyed_pcm, keyed_at = _keyed_word(grid, emitted[-1], word, swapped=_arrangement(count))
        live.pos = grid._p2_keyed_reply.emitted_end
        live.now = live.pos + live.lat_in

    assert host.arq.role == arq.ISS
    assert mail.session.remote_sid == "[WL2K-5.0-B2FWIHJM$]"
    assert [line for ours, line, _ in mail.session.exchange if not ours][-1] == (
        f"CMS via {turn.station.upper()} >")
    reply = "\r".join(mail.session.sent_text).encode() + b"\r"
    sent = p2rx.changeover_body(keyed_pcm, keyed_at, bin_pair=12, swapped=_arrangement(count))
    assert sent == pactor2.changeover_field(reply[:3], spec.STATUS_LONG_CYCLE)

    keyed = grid._p2_keyed_reply
    cs = pactor2.control_signal(arq.CS_ACK, swapped=keyed.swapped)
    at = keyed.nominal + turn.head - turn.phase - round(.892 * FS) - pactor2.pulse_lead()
    live.audio[at:at + cs.size] = cs
    slot = last + 1
    tx.aim(grid, slot)
    token, audio, origin, _ = _collect_reply(live, grid, tx, rx, slot)
    assert onair._read_held_window(live, grid, tx, rx, slot, audio, origin)[0] == arq.CS_ACK
    host.tick()
    host.arq.finish_receive_opportunity(token)
    assert tx.slots_used == list(range(turn.slot, slot + 1))
    assert host.arq._inflight.seq == 1
    assert host.arq._inflight.payload == reply[3:3 + len(host.arq._inflight.payload)]


def test_w6ids_stale_energy_does_not_displace_the_owed_slot_44():
    phase, slot = 2_448_980, 41
    due = phase + round(.892 * FS)
    grid = onair._MasterGrid(due - onair.P2_PHASE_DELAY_N - slot * SLOT_N,
                             SLOT_N, 0, packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol, grid.sending = spec.Protocol.PACTOR2, False
    grid.note_p2_turn(phase, slot, False)
    grid.cycles += 3
    grid.peer_onset = 2_573_189
    carrier = grid.boundary(44) - round(.040 * FS)
    assert grid.key_refusal(carrier, 11_195 + round(.040 * FS)) is None


@pytest.mark.parametrize('late', [0, 1, 2])
def test_a_turn_stands_in_the_slot_its_head_was_read_in(late):
    """A window opened for `slot` can run on past repeats of the changeover."""
    phase, slot = 2_448_980, 41
    due = phase + round(.892 * FS)
    grid = onair._MasterGrid(due - onair.P2_PHASE_DELAY_N - slot * SLOT_N,
                             SLOT_N, 0, packet_n=46_080, cs_n=5_760, d_max_n=6_240)
    grid.protocol, grid.sending = spec.Protocol.PACTOR2, False
    aimed = []
    onair._aim_p2_turn(grid, SimpleNamespace(aim=lambda grid, slot: aimed.append(slot)),
                       slot, phase + late * SLOT_N, False)
    assert grid._p2_turn == (phase + late * SLOT_N, slot + late, False)
    assert aimed == [slot + late]
