# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Generated transmissions through passive streaming adapters and stdin."""
import datetime as dt
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from creance.monitor.runners import single_runner as R, lanner_runner as L
from creance.monitor.activity import Detection


def heard(rx, audio, rate):
    x = resample_poly(audio, 48000 // rate, 1) if rate != 48000 else audio
    out = []
    for at in range(0, len(x), 4800):
        out += rx.push(x[at:at + 4800])
    out += rx.flush()
    for row in out:
        Detection.from_json(row)
    return out


@pytest.mark.parametrize('standard,mode', [
    ('110', '1200S'), ('4285', '1200S'), ('4529', '600S'), ('4539', '3200S'),
    ('WBHF', '1200S'), ('39', '600/33/A10.8'), ('16', '1200'), ('FSK', '75W')])
def test_each_bateleur_receiver_decodes_its_waveform(standard, mode):
    from hfmodem.bateleur.modem import Mode
    sent = b'CQ N1CALL TEST 73'
    args = R.parser().parse_args(['--protocol', 'test', '--standard', standard, '--mode', mode])
    rx = R.receiver(args)
    audio = np.concatenate([np.zeros(3000), Mode.parse(standard, mode).render(sent), np.zeros(9600)])
    rows = heard(rx, audio, 9600)
    # The raw 16-tone waveform pads this odd-length message to whole symbols.
    expected = sent.decode() + (r'\x00' if standard == '16' else '')
    assert ''.join(r.get('text', '') for r in rows) == expected
    assert any(r['kind'] == 'START' for r in rows)
    assert all(0 <= r['t'] <= len(audio) / 9600 for r in rows)


def test_a_faded_serial_signal_is_shown_as_waited_for():
    from hfmodem.bateleur import stream
    args = R.parser().parse_args(['--protocol', 'mil110', '--standard', '110'])
    rows = list(R.receiver(args).events([stream.Faded(), stream.Returned()]))
    assert [r['kind'] for r in rows] == ['FADE', 'RETURN']


def test_async_serial_deframer_preserves_characters_across_chunks():
    from hfmodem.bateleur import charframe, mil110
    sent = b'HELLO 73'
    framed = charframe.pack(charframe.frame(sent, charframe.CharFormat.parse('7E1')), 'lsb')
    args = R.parser().parse_args(['--protocol', 'mil110', '--standard', '110', '--framing', '7E1'])
    rows = heard(R.receiver(args), mil110.transmit(framed, '1200S'), 9600)
    assert ''.join(r.get('text', '') for r in rows) == sent.decode()


def test_robust_packet_releases_crc_checked_frames():
    from hfmodem.ax25.frame import ui_frame
    from hfmodem.brubru import tx
    frame = ui_frame('N1CALL', 'CQ', b'HELLO MONITOR')
    burst, = tx.transmit([frame])
    rows = heard(R.Packet('rpr'), burst.audio, 9600)
    assert len(rows) == 1
    assert frame.hex() in rows[0]['detail']
    assert rows[0]['grade'] == 'confirmed'


def test_hf_packet_shows_a_digipeated_report_once_with_its_path():
    from hfmodem.ax25.frame import ui_frame
    from hfmodem.brubru import fsk
    frames = [ui_frame('N1CALL-9', 'APRS', b'!4300.00N/08900.00W>hello', via) for via in ((), ('N2DIG',))]
    quiet = np.zeros(4800)
    audio = np.concatenate([part for raw in frames for part in (quiet, fsk.modulate(fsk.line(raw), 1580))] + [quiet])
    rows = heard(R.receiver(R.parser().parse_args(['--protocol', 'packet'])), audio, 9600)
    assert [r['monitor']['repeat'] for r in rows] == [False, True]
    assert rows[0]['station'] == 'N1CALL-9'
    assert rows[0]['text'] == 'car, 43.0000 N 89.0000 W: hello'
    assert rows[1]['monitor']['path'] == 'N2DIG'
    assert rows[0]['monitor']['aprs']['symbol'] == '/>'


def test_ale_receives_calls_and_message_without_a_controller():
    from hfmodem.bateleur.ale import fsk, words as W
    x = fsk.modulate(W.call('JOE', 'SAM', scan_words=4, message=W.amd_words('HELLO')))
    rows = heard(R.Packet('ale'), x, 8000)
    assert any(r.get('station') == 'SAM' and 'HELLO' in r['detail'] for r in rows)


def test_selcall_receives_a_page_without_acknowledging():
    from hfmodem.bateleur.selcall import fsk, code
    x = fsk.call_audio(code.Call('page', '567890', '123456', text='HELLO'))
    rows = heard(R.Packet('selcall'), x, 8000)
    assert any(r.get('station') == '123456' and 'HELLO' in r['detail'] for r in rows)


@pytest.mark.parametrize('centre', [None, 500])
def test_dsc_receives_an_alert_at_the_chosen_centre_and_sends_nothing(centre):
    from hfmodem.bateleur.dsc import fsk, code as C
    call = C.Call(C.DISTRESS, '366999999', category=C.DISTRESS, nature=107)
    x = fsk.modulate(C.air_chars(C.encode(call)), dots=200, centre_hz=centre or 1700)
    chosen = ['--audio-centre', str(centre)] if centre else []
    args = R.parser().parse_args(['--protocol', 'dsc', *chosen])
    row, = heard(R.receiver(args), x, 8000)
    assert (row['kind'], row['station'], row['grade']) == ('DISTRESS', '366999999', 'confirmed')


def test_flsu_shows_the_call_or_the_bits_it_could_not_check():
    from hfmodem.bateleur.flsu import bw5, pdu
    bits = [0, 0] + [1, 0, 1] * 16
    rows = heard(R.receiver(R.parser().parse_args(['--protocol', 'flsu'])),
                 bw5.audio([pdu.Pdu(40, 10, argument=18), bits]), bw5.FS)
    assert [(r['kind'], r.get('station'), r['grade']) for r in rows] == [
        ('CALL', '10', 'confirmed'), ('BURST', None, 'tentative')]
    assert 'FROM 10 TO 40' in rows[0]['detail']
    assert rows[1]['sent']['detail']['bits'] == ''.join(map(str, bits))


def test_hfdl_shows_each_unit_of_a_burst():
    from hfmodem.peregrine import code, pdu, phy
    down = pdu.Down(4, 77, (pdu.Unit(pdu.LOGOFF, 0xABCDEF, reason=6), pdu.Unit(pdu.LOGON_DLS, 0x123456)))
    rows = heard(R.Packet('hfdl'), phy.burst(down.encode(), code.mode(600)), 8000)
    assert [r['kind'] for r in rows] == ['DOWN', 'DOWN']
    assert 'ABCDEF' in rows[0]['detail'] and '123456' in rows[1]['detail']


def test_aviation_selcal_gives_the_code_and_the_tuning():
    from hfmodem.peregrine import selcal
    rows = heard(R.Packet('air-selcal'), selcal.call_audio('AB-CD'), 8000)
    assert [(r['kind'], r['detail'], r['grade']) for r in rows] == [('CALL', 'AB-CD', 'confirmed')]


def test_sabir_receives_a_beacon():
    from hfmodem.sabir import offair
    from hfmodem.sabir.arq import wire
    from hfmodem.sabir.floor.mfsk import FloorModem
    b = wire.Beacon.build(wire.capabilities(range(3, 8), wire.FASTCTL), 'N1CALL', profile=1).pack()
    x = offair.to_real(FloorModem().transmit(b))
    rows = heard(R.Sabir(), np.r_[np.zeros(48000), x, np.zeros(48000)], 48000)
    assert any('N1CALL' in r['detail'] and r['grade'] == 'confirmed' for r in rows)


def test_cw_receives_the_selected_audio_tone():
    from hfmodem.core import cwid
    args = R.parser().parse_args(['--protocol', 'cw', '--audio-centre', '1000'])
    x = np.r_[np.zeros(48000), cwid.audio('W1AW', 20, tone_hz=1000), np.zeros(48000)]
    x += np.random.default_rng(44).normal(0, .003, len(x))
    rows = heard(R.receiver(args), x, 48000)
    assert [r['text'] for r in rows] == ['W1AW']


def test_mod110_reports_channel_bits_once_and_does_not_claim_payload_decoding():
    from hfmodem.bateleur import mod110
    sent = np.random.default_rng(42).integers(0, 2, 300, dtype=np.uint8)
    x = np.r_[mod110.synthesize(sent), np.zeros(96000)]
    rows = heard(R.Mod110(), x, 9600)
    assert len(rows) == 1
    assert rows[0]['kind'] == 'CHANNEL-BITS'
    assert 'payload coding unknown' in rows[0]['detail']
    assert np.packbits(sent).tobytes().hex()[:40] in rows[0]['detail']


def test_runner_contract_handles_split_s16le_samples(monkeypatch):
    from hfmodem.bateleur import fsk
    class Split(io.BytesIO):
        def read(self, size=-1):
            return super().read(min(size, 9599))
    audio = resample_poly(fsk.transmit(b'HELLO', '75W'), 5, 1)
    raw = (audio * 20000).astype('<i2').tobytes()
    out = io.StringIO()
    monkeypatch.setattr(R.sys, 'stdin', SimpleNamespace(buffer=Split(raw)))
    monkeypatch.setattr(R.sys, 'stdout', out)
    assert R.main(['--protocol', 'fsk', '--standard', 'FSK', '--mode', '75W']) == 0
    assert ''.join(json.loads(s).get('text', '') for s in out.getvalue().splitlines()) == 'HELLO'


@pytest.mark.parametrize('protocol', ['RTTY', 'SITOR-B', 'NAVTEX'])
def test_lanner_single_protocol_never_runs_the_other_demodulator(monkeypatch, protocol):
    from hfmodem.lanner import rtty, sitor, navtex
    if protocol == 'RTTY':
        audio = rtty.modulate('CQ N1CALL 73\n')
        monkeypatch.setattr(sitor, 'transmissions', lambda *a, **k: pytest.fail('SITOR decoder ran'))
    else:
        audio = navtex.modulate(navtex.Message('Q', 'A', 17, 'HELLO'), phasing_pairs=4)
        monkeypatch.setattr(rtty.Stream, 'feed', lambda *a, **k: pytest.fail('RTTY decoder ran'))
        monkeypatch.setattr(rtty.Stream, 'flush', lambda *a, **k: pytest.fail('RTTY decoder ran'))
    raw = (audio * 32767).astype('<i2').tobytes()
    out = io.StringIO()
    monkeypatch.setattr(L.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(raw)))
    monkeypatch.setattr(L.sys, 'stdout', out)
    assert L.main(['--protocol', protocol, '--search-span', '2500']) == 0
    rows = [json.loads(s) for s in out.getvalue().splitlines()]
    assert rows
    assert {r['protocol'] for r in rows} <= ({'SITOR-B', 'NAVTEX'} if protocol == 'SITOR-B' else {protocol})


@pytest.mark.parametrize('keyed', ['hard', 'shaped'], indirect=True)
def test_rtty_keeps_listening_after_the_signal_moves_in_the_radio_passband(monkeypatch, keyed):
    x = np.r_[keyed('FIRST\n', mark_hz=1085, space_hz=915), np.zeros(3 * 48000),
              keyed('SECOND\n', mark_hz=3985, space_hz=3815)]
    out = io.StringIO()
    monkeypatch.setattr(L.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO((x * 32767).astype('<i2').tobytes())))
    monkeypatch.setattr(L.sys, 'stdout', out)
    assert L.main(['--protocol', 'RTTY', '--search-span', '2500']) == 0
    rows = [json.loads(s) for s in out.getvalue().splitlines()]
    assert ''.join(r['text'] for r in rows) == 'FIRST\nSECOND\n'
    assert rows[0]['centre_hz'] == pytest.approx(1000, abs=10)
    assert rows[-1]['centre_hz'] == pytest.approx(3900, abs=10)


@pytest.mark.parametrize('centre', [350, 3900])
def test_navtex_decodes_at_both_edges_of_a_four_khz_passband(monkeypatch, centre):
    from scipy.signal import hilbert
    from hfmodem.lanner import navtex
    x = navtex.modulate(navtex.Message('Q', 'A', 17, 'FOUR KHZ PASSBAND'), phasing_pairs=4)
    # Translate the generated 1700 Hz pair to the receiver audio frequency.
    x = (hilbert(x) * np.exp(2j * np.pi * (centre - 1700) * np.arange(len(x)) / 48000)).real
    out = io.StringIO()
    monkeypatch.setattr(L.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO((x * 32767).astype('<i2').tobytes())))
    monkeypatch.setattr(L.sys, 'stdout', out)
    assert L.main(['--protocol', 'NAVTEX', '--search-span', '2500']) == 0
    rows = [json.loads(s) for s in out.getvalue().splitlines()]
    assert len(rows) == 1
    assert rows[0]['text'] == 'FOUR KHZ PASSBAND'
    assert rows[0]['centre_hz'] == pytest.approx(centre, abs=10)


@pytest.mark.parametrize('standard,mode', [('FSK', '75V16D'), ('4529', '600S/2400')])
def test_wide_filter_bateleur_subcarriers_decode_without_transmit_limits(standard, mode):
    from hfmodem.bateleur import fsk, s4529
    audio = (fsk if standard == 'FSK' else s4529).transmit(b'WIDE FILTER', mode)
    args = R.parser().parse_args(['--protocol', 'test', '--standard', standard, '--mode', mode])
    rows = heard(R.receiver(args), audio, 9600)
    assert ''.join(r.get('text', '') for r in rows) == 'WIDE FILTER'


def test_rsid_names_the_mode_it_announces():
    from hfmodem.core import rsid
    args = R.parser().parse_args(['--protocol', 'rsid'])
    x = np.r_[np.zeros(48000), rsid.audio(39, 1000), np.zeros(48000)]
    x += np.random.default_rng(44).normal(0, .003, len(x))
    rows = heard(R.receiver(args), x, 48000)
    assert [(r['protocol'], r['kind'], r['grade']) for r in rows] == [('RSID', 'RTTY-45', 'confirmed')]


def wwv(start, seconds, **code):
    from hfmodem.tests.melierax import wwv_signal
    x = wwv_signal.receive(wwv_signal.audio(start, seconds, **code), snr_db=20)
    return heard(R.receiver(R.parser().parse_args(['--protocol', 'wwv'])), x, 48000)


def test_wwv_reports_the_time_it_heard_and_then_ticks():
    start = dt.datetime(2026, 12, 7, 20, 55, 13, tzinfo=dt.timezone.utc)
    rows = wwv(start, 150)
    first, second = [r for r in rows if r['kind'] == 'TIME']
    ticks = [r for r in rows if r['kind'] == 'CLOCK']
    assert (first['grade'], second['grade']) == ('tentative', 'confirmed')
    assert first['station'] == 'WWV'
    assert rows.index(ticks[0]) > rows.index(second)
    assert 'US standard time; no leap day this year' in second['detail']
    assert len(ticks) == int(150 - second['t'])
    for row in (second, *ticks):
        said = dt.datetime.strptime(row['detail'][:19], '%Y-%m-%d %H:%M:%S').replace(tzinfo=dt.timezone.utc)
        assert abs((said - start).total_seconds() - row['t']) < 0.002
    assert ticks[4]['detail'].endswith('; 5 s since the last reading')


@pytest.mark.parametrize('dst,said', [((1, 1), 'US daylight saving time'),
                                      ((0, 1), 'US daylight saving starts today'),
                                      ((1, 0), 'US daylight saving ends today')])
def test_wwv_says_what_the_flags_say(dst, said):
    row = wwv(dt.datetime(2028, 3, 7, 20, 55, 13, tzinfo=dt.timezone.utc), 80, dst=dst, leap=True)[0]
    assert row['detail'].endswith(f'; {said}; leap day this year; leap second this month')


def test_wwv_stops_ticking_when_the_signal_has_been_gone_too_long():
    rx = R.TimeSignal()
    rx.fix = SimpleNamespace(latest=(dt.datetime(2026, 12, 7, 20, 55), 0), period=48000, station='WWV')
    rx.heard = 48000 * 3600
    assert len(list(rx.tick())) == 600


def test_ft8_and_wspr_slots_are_placed_by_a_recording_s_start():
    from hfmodem.harrier.slot import FT8, WSPR, pack, render
    rng = np.random.default_rng(12)
    for mode, text, origin, before in ((FT8, 'CQ N1CAL FN42', 1509.0, 6), (WSPR, 'N1CAL FN42 37', 1200.0, 0)):
        x = rng.normal(0, .05, round((before + mode.slot_s) * 12000))
        sent = render(mode, pack(mode, text), 1500, 12000).audio
        at = round((before + mode.start_s) * 12000)
        x[at:at + len(sent)] += .05 * sent
        args = R.parser().parse_args(['--protocol', mode.name, '--origin', str(origin)])
        row, = heard(R.receiver(args), x, 12000)
        assert (row['protocol'], row['station'], row['grade']) == (mode.name.upper(), 'N1CAL', 'confirmed')
        assert row['t'] == pytest.approx(before) and row['centre_hz'] == pytest.approx(1500, abs=1)


def test_live_slots_follow_the_earliest_arrivals(monkeypatch):
    rx = R.Slots('ft8')
    late = iter([.3, 1.9, .1, .7])
    monkeypatch.setattr(R.time, 'time', lambda: 5000 + rx.samples / R.FS + next(late))
    begun = []
    for _ in range(4):
        rx.samples += 4800
        begun.append(rx.begun() - 5000)
    assert begun == pytest.approx([.3, .3, .1, .1])


def test_a_message_that_only_just_fits_and_a_wrong_clock_are_marked(monkeypatch):
    from hfmodem.harrier.slot import Heard
    rx = R.Slots('wspr', 1200.0)
    told = [Heard('wspr', 1200, 'N1CAL FN42 37', 0, 'N1CAL', '', 'FN42', -20, 1500, .1, sure=s) for s in (True, False)]
    monkeypatch.setattr(rx.listener, 'push', lambda x, now: told)
    assert [r['grade'] for r in rx.push(np.zeros(4800))] == ['confirmed', 'tentative']
    monkeypatch.setattr(rx.listener, 'push', lambda x, now: [])
    rx.listener.clock_off_s = 7.0
    row, = rx.push(np.zeros(4800))
    assert row['kind'] == 'CLOCK' and '7.0 s late' in row['detail'] and 'recording' in row['detail']
    assert rx.push(np.zeros(4800)) == []


@pytest.mark.parametrize('width', [500, 2300])
def test_mercury_tone_calls_across_many_search_windows(width):
    from hfmodem.osprey import frames, modem, profile
    wave = modem.WAVEFORMS[profile.LADDERS[width][0]]
    x = wave.modulate(frames.cq('W9XYZ', width).ljust(wave.payload, b'\0'))
    row, = heard(R.Mercury(), np.concatenate([np.zeros(5360), x]), profile.RATE)
    assert (row['kind'], row['station']) == ('CQ', 'W9XYZ')
    assert row['t'] == pytest.approx(.67, abs=.01)


def test_ion_answer_and_data_across_streaming_blocks():
    from hfmodem.kahu import link, transmit
    answer = transmit.Burst(1, link.user_word(1, 42, tiny=2), link.answer(link.Answer(-8)), ())
    data = transmit.Burst(0, link.user_word(0, 42), None, (link.data_frame(0, b'hello', size=32),))
    audio = np.concatenate([np.zeros(24000), transmit.wave(answer), np.zeros(48000), transmit.wave(data)])
    rx = R.receiver(R.parser().parse_args(['--protocol', 'ion']))
    first, second = heard(rx, audio, R.FS)
    assert first['kind'] == 'ACCEPT' and 'reports -8 dB' in first['detail']
    assert second['kind'] == 'DATA' and '1 of 1 frame, 5 bytes' in second['detail']
    assert first['t'] == pytest.approx(.5, abs=.01)
    assert first['t'] < second['t'] and first['grade'] == second['grade'] == 'confirmed'


def test_ion_monitor_says_what_it_needs_before_it_listens(monkeypatch):
    from hfmodem.kahu import tables

    def missing():
        raise tables.NoCompiler()

    monkeypatch.setattr(tables, 'load', missing)
    with pytest.raises(SystemExit, match='release wheel or a C11 compiler'):
        R.main(['--protocol', 'ion'])


def test_ion_monitor_skips_partial_and_unread_bursts_and_names_controls():
    from hfmodem.kahu import link
    from hfmodem.kahu.receiver import Heard
    rx = R.Ion()
    burst = Heard(1., 2., 0, link.control_user(42), None, (None,), 6., True, 0., 0., 1500.)
    reports = [burst, burst._replace(partial=True, frames=())]
    for kind in (link.POLL, link.TURN, link.IDLE, link.DISCONNECT, link.DISCONNECT_ACK, 1):
        reports.append(burst._replace(user=link.user_word(0, 42, tiny=kind), frames=(), failed=False, extra=0))
    reports.append(burst._replace(frames=(link.full_ack(link.Ack(0, 1, 6, delivered=22), 42),), failed=False))
    rx.rx = SimpleNamespace(feed=lambda x: reports)
    assert [row['kind'] for row in rx.push([])] == [
        'POLL', 'TURN', 'IDLE', 'DISCONNECT', 'DISCONNECT_ACK', 'ACK', 'ACK']


def test_js8_assembles_across_slots_and_drains_the_last_one():
    from hfmodem.harrier import js8, js8_message
    speed = js8.FAST
    frames = js8_message.pack('W9XYZ MSG HELLO', 'K1ABC')
    assert len(frames) > 1
    audio = np.zeros((len(frames) * 10 + 1) * 12000)
    for n, frame in enumerate(frames):
        at = round((2 + n * 10 + speed.signal.start_s) * 12000)
        x = js8.waveform(speed, *frame, 1500, 12000)
        audio[at:at + len(x)] = x
    row, = heard(R.Js8(1008), audio, 12000)
    assert row['station'] == 'K1ABC' and row['grade'] == 'confirmed'
    assert 'W9XYZ MSG HELLO' in row['text']
    assert row['t'] == pytest.approx(2, abs=.01)


def test_ohfd_is_read_at_every_speed_and_placed_by_when_it_began():
    from hfmodem.harrier.slot import MODES, pack, render
    rng = np.random.default_rng(12)
    x = rng.normal(0, .05, 75 * 12000)
    for name, text, at in (('ohfd30', 'K1ABC-7 FN42AB 23dBm', 4), ('ohfd60', 'W1AW FN31PR', 15)):
        sent = render(MODES[name], pack(MODES[name], text), 1500 + at, 12000).audio
        x[at * 12000:at * 12000 + len(sent)] += .05 * sent
    args = R.parser().parse_args(['--protocol', 'ohfd', '--origin', '1200', '--audio-centre', '1500'])
    rows = sorted(heard(R.receiver(args), x, 12000), key=lambda r: r['t'])
    assert [(r['protocol'], r['station'], r['grade']) for r in rows] == [
        ('OHFD30', 'K1ABC', 'confirmed'), ('OHFD60', 'W1AW', 'confirmed')]
    assert [r['t'] for r in rows] == pytest.approx([4, 15], abs=.1)
    assert rows[0]['monitor']['slot'] == pytest.approx(1204, abs=.1) and rows[0]['monitor']['grid'] == 'FN42AB'
