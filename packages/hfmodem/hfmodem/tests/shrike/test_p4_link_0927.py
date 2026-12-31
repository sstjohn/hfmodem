# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""No-radio driver tests with a synthetic peer and the real receiver/turn machine."""

from types import SimpleNamespace
import numpy as np
import pytest
from hfmodem.shrike import arq, onair, p4breakintx
from hfmodem.shrike.p4probe import EntryProbe
from hfmodem.shrike.p4receiver import Kind, P4Receiver
from hfmodem.tests.shrike.test_p4turn import IO, LINK_1125
from hfmodem.tests.evidence import CAPTURES
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint

FS = 48000


class Stream:
    def __init__(self, audio):
        self.audio = audio
        self.pos = 0

    def sample_now(self):
        return self.pos

    def clamp_late(self, at):
        return max(0, self.pos - at)

    def take_until(self, end):
        end = min(end, len(self.audio))
        out = self.audio[self.pos : end]
        self.pos = end
        return out


class Tx:
    def __init__(self, peer):
        self.peer = peer
        self.settle = 0.074
        self._host_cw_lpm = round(5 * onair.cwid.WPM)
        self.slots_used = []
        self.refused = False
        self.sessrx = SimpleNamespace(p4=P4Receiver(FS, admitted=True))
        self.p4_probe = EntryProbe(2, 60)
        self.p4_probe.request(0, b"", 0)
        self.p4_probe.emissions = [dict(audio_start=0, audio_end=round(0.758 * FS))]
        self._p4_link_options = onair.build_parser().parse_args([])
        vars(self._p4_link_options).update(LINK_1125)
        self.p4_link_mail = None
        self.p4_link_host = SimpleNamespace(
            rcvd_total=0, arq=arq.PactorArq(IO()), deliver=lambda b: None, supervisor=lambda *a: None,
            service_cipher=lambda: None
        )
        self.p4_link_host.arq.state = arq.State.CONNECTED

    @property
    def p4_link_options(self):
        return self._p4_link_options

    @p4_link_options.setter
    def p4_link_options(self, options):
        self._p4_link_options = onair.build_parser().parse_args([])
        vars(self._p4_link_options).update(LINK_1125)
        vars(self._p4_link_options).update(vars(options))

    def aim(self, raster, slot):
        self.raster = raster
        self.slot = slot

    def _tx(self, audio, what):
        self.tx_audio_start = self.raster.boundary(self.slot) + (getattr(self, 'p4_chirp_delay_n', None) or 0)
        self.tx_end = self.tx_audio_start + len(audio)
        self.slots_used.append(self.slot)


@pytest.mark.parametrize("offset", [-0.025, 0.0, 0.025])
def test_driver_answers_each_accepted_copy_at_its_own_instant(offset):
    audio = np.zeros(5 * FS)
    y = round((0.923 + offset) * FS)
    body = p4breakintx.changeover_packet(b"hello", 0)
    audio[y : y + len(body)] = body
    stream = Stream(audio)
    tx = Tx(stream)
    onair._run_p4_link(
        tx,
        stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800),
    )
    emitted = tx.p4_probe.emissions[1:]
    assert emitted and emitted[0]["word"] == "X27"
    assert abs(emitted[0]["audio_start"] - (y + round(0.92 * FS))) <= 1


def test_bad_copy_draws_v27_and_valid_repeat_gets_its_own_ack():
    audio = np.zeros(6 * FS)
    y = round(0.923 * FS)
    good = p4breakintx.changeover_packet(b"hello", 0)
    bad = good.copy()
    for start in range(round(0.30 * FS), len(bad), round(0.05 * FS)):
        bad[start : start + round(0.025 * FS)] *= -1
    audio[y : y + len(bad)] = bad
    repeat = y + round(1.25 * FS)
    audio[repeat : repeat + len(good)] = good
    stream = Stream(audio)
    tx = Tx(stream)
    tx.p4_link_options.p4_link_timeout = 5
    received = []
    tx.p4_link_host.deliver = received.append
    onair._run_p4_link(
        tx,
        stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800),
    )
    request, *emitted = tx.p4_probe.emissions[1:]
    assert request["word"] == "V27"
    assert abs(request["audio_start"] - (y + round(0.92 * FS))) <= 1
    assert emitted[0]["word"] == "X27"
    assert abs(emitted[0]["audio_start"] - (repeat + round(0.92 * FS))) <= 1
    assert all(e['word'] == 'X27' for e in emitted[1:])
    assert all(not e['current_slot_accepted'] for e in tx.p4_probe.link_events
               if e['event'] == 'Keyed' and e['at'] > emitted[0]['audio_start'])
    assert received == [b"hello"]


@pytest.mark.parametrize("read_ms,keys", [(26, 1), (46, 1), (76, 0)])
def test_driver_admission_accounts_for_decode_cost_and_a_stall(
    monkeypatch, read_ms, keys
):
    audio = np.zeros(3 * FS)
    y = round(0.923 * FS)
    body = p4breakintx.changeover_packet(b"hello", 0)
    audio[y : y + len(body)] = body
    stream = Stream(audio)
    stream.wall = 0
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.key_notice = 1652
    stream.transmit = True
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.p4_link_options.p4_link_timeout = 1.9
    monkeypatch.setattr(onair, "_prekey_lead", lambda *a: 2131)
    read = tx.sessrx.p4.read_window

    def timed(*a, **kw):
        records = read(*a, **kw)
        if any(r.observation.kind.value == "body" for r in records):
            stream.wall = stream.pos + round(read_ms / 1000 * FS)
        return records

    monkeypatch.setattr(tx.sessrx.p4, "read_window", timed)
    onair._run_p4_link(
        tx,
        stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800),
    )
    assert len(tx.p4_probe.emissions) - 1 == keys
    if keys:
        assert abs(tx.p4_probe.emissions[-1]["audio_start"] - (y + round(0.92 * FS))) <= 1
    assert tx.p4_link_host.arq._buffer_raw == 0


def test_driver_retransmits_unacknowledged_data_without_changing_its_waveform(monkeypatch):
    from hfmodem.shrike import p4turn
    original = p4turn.P4Turn
    def completed(*args, **kwargs):
        return original(*args, **{**kwargs, "app_done": True})
    monkeypatch.setattr(p4turn, "P4Turn", completed)
    from hfmodem.shrike import p4robusttx

    audio = np.zeros(10 * FS)
    for onset, wave in (
        (0.923, p4breakintx.changeover_packet(b"hello", 0)),
        (2.173, p4robusttx.robust_short(13)),
        (4.013, p4breakintx.changeover_packet(b"", 0x40)),
    ):
        at = round(onset * FS)
        audio[at : at + len(wave)] = wave
    stream = Stream(audio)
    tx = Tx(stream)
    tx.p4_link_options.p4_link_timeout = 8
    tx.p4_link_options.p4_data = "body"
    tx.p4_link_host.arq.on_host_data(b"hi")
    onair._run_p4_link(
        tx,
        stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800),
    )
    records = tx.p4_probe.emissions[1:]
    assert len(records) == 5
    assert records[0]["word"] == "X27" and records[1]["status"] == 0x40
    assert abs(records[2]["audio_start"] - round(4.933 * FS)) <= 1
    assert np.array_equal(
        np.diff([r["audio_start"] for r in records[2:]]), [60000, 60000]
    )
    assert all(r["waveform_sha256"] == records[2]["waveform_sha256"] for r in records[2:])
    assert all(r["status"] == 0 for r in records[2:])
    assert tx.p4_link_host.arq._buffer_raw == len(tx.p4_link_host.arq._outbuf) > 0


def test_unread_coding_keeps_mail_open_until_the_link_timeout(monkeypatch):
    audio = np.zeros(3 * FS)
    y = round(0.923 * FS)
    wave = p4breakintx.changeover_packet(b"unsupported", 12)
    audio[y : y + len(wave)] = wave
    stream = Stream(audio)
    tx = Tx(stream)
    tx.p4_link_options.p4_link_timeout = 1.9
    tx.p4_link_host._txbuf = 0  # No host bytes are queued in this source-failure control.
    tx.p4_link_mail = SimpleNamespace(
        done=False, progress=None, session=SimpleNamespace(failure=None, sent_text=False)
    )
    closed = []
    turns = []
    # 621dd2763 counts the hold through the real budget and link counters.
    tx.p4_link_host.wire_sent_total = tx.p4_link_host.rcvd_total = 0

    class Budget(onair._HoldBudget):
        def close(self, n):
            closed.append((n, len(turns)))
            super().close(n)

    tx.p4_link_budget = Budget(16)
    monkeypatch.setattr(onair, "_mail_app_turns", lambda *a, **kw: turns.append(1))
    onair._run_p4_link(
        tx,
        stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800),
    )
    assert tx.p4_link_mail.session.failure is None
    assert [e['mode'] for e in tx.p4_probe.link_events if e['event'] == 'source-unread'] == [3]
    assert tx.p4_link_mail.done is False
    assert tx.p4_probe.stopped is None and not closed
    # Class B / row 34 and standing rule (27e2193dd), N5TW 12-16 21:17Z: the
    # failed source closes nothing; the packet still draws its V27, taking
    # nothing, and the typed link timeout ends the run.
    assert [(e.get("kind"), e.get("word")) for e in tx.p4_probe.emissions[1:]] == [
        (Kind.WORD, "V27")]
    assert tx.p4_probe.reason == "session ceiling"


@pytest.mark.parametrize("first", ["T27", "body"])
def test_driver_preserves_peer_sample_positions_when_transmit_flushes(first):
    from hfmodem.shrike import p4robusttx

    audio = np.zeros(6 * FS)
    y = round(.923 * FS)
    wave = (p4breakintx.changeover_packet(b"hello", 0) if first == "body"
            else p4robusttx.robust_word(first))
    audio[y:y + len(wave)] = wave
    following = y + round(1.25 * FS)
    wave = p4breakintx.changeover_packet(b"next", 0)
    audio[following:following + len(wave)] = wave
    stream = Stream(audio)
    tx = Tx(stream)
    key = tx._tx

    def flushing_key(audio, what):
        key(audio, what)
        stream.pos = tx.tx_end

    tx._tx = flushing_key
    received = []
    tx.p4_link_host.deliver = received.append
    onair._run_p4_link(
        tx, stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800),
    )
    assert b"next" in received
    # B2 28:36.567-28:39.067: each packet read draws the word not keyed last.
    ack = "V27" if first == "body" else "X27"
    answers = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed'
               and e.get('current_slot_accepted', True) and e.get('word') == ack]
    assert abs(answers[-1]["at"] - (following + round(.920 * FS))) <= 1


def test_ve3kpg_recording_keeps_answers_after_our_transmissions():
    import json

    capture = CAPTURES / "onair-0928-0943"
    if not (capture / "stream.flac").exists():
        pytest.skip("local VE3KPG flight recording absent")
    audio = onair.session.load_wav(str(capture / "stream.flac"), FS)
    entry = json.loads((capture / "p4-probe.json").read_text())["emissions"][0]
    stream = Stream(audio)
    stream.pos = entry["audio_end"]
    tx = Tx(stream)
    tx.p4_probe.emissions = [entry]
    key = tx._tx

    def flushing_key(audio, what):
        key(audio, what)
        stream.pos = tx.tx_end

    tx._tx = flushing_key
    onair._run_p4_link(
        tx, stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800),
    )
    words = [r for r in tx.p4_probe.heard if r["outcome"] == "new"]
    assert [r["word"] for r in words] == ["T27"] * 6 + ["X27", "Z27"]
    assert any(e.get("value") == 38 for e in tx.p4_probe.emissions[1:])


def test_robust_packet_after_three_flushed_word_keys_keeps_its_noise_floor():
    from hfmodem.shrike import p4robusttx

    audio = np.random.default_rng(92804).normal(0, .002, 7*FS)
    first = round(.923*FS)
    for k in range(3):
        wave = p4breakintx.changeover_packet(f'part {k}'.encode(), 0)
        at = first+k*60000
        audio[at:at+len(wave)] += wave
    at = first+3*60000
    wave = p4robusttx.robust_short(13, 'A')
    audio[at:at+len(wave)] += wave
    stream = Stream(audio)
    tx = Tx(stream)
    key = tx._tx
    def flushing(audio, what):
        key(audio, what)
        stream.pos = tx.tx_end
    tx._tx = flushing
    delivered = []
    tx.p4_link_host.deliver = delivered.append
    onair._run_p4_link(tx, stream,
        onair._MasterGrid(0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    assert delivered[:3] == [b'part 0', b'part 1', b'part 2']
    words = tx.p4_probe.emissions[1:]
    # S2 3.112: a rung behind our X27 that asks for no change of form draws V27.
    assert [e['word'] for e in words[:4]] == ['X27', 'V27', 'X27', 'V27']
    assert abs(words[3]['audio_start']-(at+round(.920*FS))) <= 2


@pytest.mark.parametrize('arm,end', [('1151', 30.8), ('2200', 32.1)])
def test_recorded_normals_draw_a_changed_word_every_slot(arm, end):
    import json

    capture = CAPTURES / f'onair-0929-{arm}'
    if not (capture / 'stream.flac').exists():
        pytest.skip(f'local WS8EOC {arm} recording absent')
    audio = onair.session.load_wav(str(capture / 'stream.flac'), FS)[:round(end*FS)]
    stream = Stream(audio)
    tx = Tx(stream)
    tx.p4_probe.emissions = json.loads((capture / 'p4-probe.json').read_text())['emissions'][:1]
    tx.p4_probe.values = (7, 38)
    stream.pos = tx.p4_probe.emissions[0]['audio_end']
    tx.settle = .044
    tx.p4_link_options.p4_link_timeout = 16
    key = tx._tx

    def flushing(audio, what):
        key(audio, what)
        stream.pos = tx.tx_end

    tx._tx = flushing
    onair._run_p4_link(tx, stream, onair._MasterGrid(
        0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    # Class B / rows 1-2, rule 3: WS8EOC 09-29 c0 repeats five times,
    # then c1 twice and c2 three times. KB5LZK 05:33Z keeps the short-copy
    # word.
    keyed = [e for e in tx.p4_probe.link_events if e['event'] == 'Keyed']
    choices = [e for e in tx.p4_probe.link_events if e['event'] == 'normal-answer']
    assert {e['counter'] for e in choices} == {0, 1, 2}
    assert [e['word'] for e in keyed] == [e['word'] for e in choices] == (
        ['X27'] * 5 + ['V27'] * 2 + ['X27'] * 3)
    assert [e['register'] for e in choices] == ['V27'] + [e['word'] for e in keyed[:-1]]
    assert all(abs(b['at'] - a['at'] - round(1.25 * FS)) <= FS // 200
               for a, b in zip(keyed, keyed[1:]))


def test_link_fingerprint_rejects_a_changed_sample_block():
    from hfmodem.shrike import p4robusttx
    wave = p4robusttx.robust_word('X27')
    reference = fingerprint(wave)
    changed = wave.copy()
    peak = int(np.argmax(np.abs(changed)))
    changed[max(0, peak - 24):peak + 24] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(changed, reference)
