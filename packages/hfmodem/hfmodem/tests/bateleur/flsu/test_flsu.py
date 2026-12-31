# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Fast link setup: messages and bursts read off the air, the burst through
noise and fading, and the lane on a station."""
from __future__ import annotations

import tomllib
from dataclasses import replace

import numpy as np
import pytest

from hfmodem.bateleur import phy, sim
from hfmodem.bateleur.flsu import bw5, pdu as P
from hfmodem.bateleur.flsu.host import FlsuHost, describe
from hfmodem.bateleur.flsu.modem import FlsuModem
from hfmodem.bateleur.measure import spectrum
from hfmodem.bateleur.spec import FS
from hfmodem.core import config
from hfmodem.core.occupied import keyed_hz

CALL = P.Pdu(33, 4, P.ASYNC_REQUEST, 2)
# Bits another decoder read off the air, what they say, and the 25 orthogonal
# symbols that carried them.
OFF_AIR = [
    ("001 00 0000100001 0000000100 0 0 011 111111 000010 10011000", CALL,
     "dddbc32ac17e0e441f21defaf"),
    ("001 00 0000100001 0000000100 0 0 000 111111 000010 00001110",
     replace(CALL, type=P.REQUEST), "5edb832ac0fccee479335a1a5"),
]
SCRAMBLED = {
    "00010100010000010101001100001110110001111111011111": "e4f9c44a58ee18c97d2f23019",
    "00100110101010100100000110111000110001011101011010": "2620be509e3a89796219690cd",
    "00110100010010101110101100001101111100010100110111": "260c5c3a0e9496cd7a8bb3e79",
}


def _read(x, chunk=None):
    rx = bw5.Receiver()
    parts = [x] if chunk is None else [x[i:i + chunk] for i in range(0, len(x), chunk)]
    return sum((rx.push(part) for part in parts), []) + rx.flush()


def _air(messages, *, snr_db=30.0, **kw):
    x = np.r_[np.zeros(3000), bw5.audio(messages), np.zeros(3000)]
    return sim.channel(x, snr_db=snr_db, **kw)


def _walsh(symbols):
    chips = (symbols[-bw5.DATA:] - np.resize(bw5.SPREAD, bw5.DATA)) % 8
    return "".join(f"{sum(int(c > 0) << i for i, c in enumerate(b[[1, 2, 4, 8]])):x}"
                   for b in chips.reshape(bw5.BLOCKS, bw5.WALSH))


@pytest.mark.parametrize("bits, said, walsh", OFF_AIR)
def test_a_call_received_off_the_air_reads_and_is_sent_the_same(bits, said, walsh):
    bits = [int(b) for b in bits.replace(" ", "")]
    assert P.decode(bits) == said
    assert P.encode(said).tolist() == bits
    assert _walsh(bw5.symbols(bits)) == walsh


@pytest.mark.parametrize("bits, walsh", SCRAMBLED.items())
def test_a_scrambled_message_is_carried_whole_and_fails_its_check(bits, walsh):
    bits = [int(b) for b in bits]
    assert P.decode(bits) is None
    assert _walsh(bw5.symbols(bits)) == walsh


def test_the_check_covers_every_bit():
    good = P.encode(CALL)
    for i in range(P.BITS):
        bad = good.copy()
        bad[i] ^= 1
        assert P.decode(bad) is None


def test_every_field_reads_as_it_was_written_and_none_overflows():
    full = P.Pdu(1023, 1023, 7, 63, 63, 1, 1, 3, 7)
    for name, width in P._FIELDS:
        one = replace(P.Pdu(0, 0, 0, 0, 0, protocol=0), **{name: getattr(full, name)})
        assert P.decode(P.encode(one)) == one
        with pytest.raises(ValueError, match=name):
            P.encode(replace(one, **{name: 1 << width}))


@pytest.mark.parametrize("channels, requests", [(1, 0), (2, 3), (7, 10), (9, 13), (20, 27), (45, 61)])
def test_a_scanning_call_outlasts_the_scan(channels, requests):
    call = P.scanning_call(33, 4, channels, argument=2)
    assert call == [CALL] * requests + [replace(CALL, type=P.REQUEST)]


def test_short_bursts_make_a_longer_run():
    assert len(P.scanning_call(33, 4, 8, every_s=bw5.SHORT_S)) == 13
    modem, _, _ = _station(lead_in=bw5.ONCE)
    for channels in range(2, 63):
        call = modem.build(33, channels=channels)
        assert (len(call) - 1) * bw5.SHORT_S >= P.DWELL_S * channels - 1e-9


def test_the_burst_is_as_long_as_it_sounds():
    assert bw5.symbols(P.encode(CALL)).size == bw5.SYMBOLS == 2432
    for lead_in, n in ((bw5.EACH, 3 * 2432), (bw5.ONCE, 256 + 3 * 2176), (bw5.NONE, 3 * 2176)):
        assert bw5.audio([CALL] * 3, lead_in=lead_in).size == phy.sample_count(n)
    with pytest.raises(ValueError, match="lead_in"):
        bw5.audio([CALL], lead_in="twice")


@pytest.mark.parametrize("lead_in, apart", [(bw5.EACH, 2432), (bw5.ONCE, 2176)])
def test_a_run_of_bursts_reads_in_any_chunks_at_the_right_time(lead_in, apart):
    sent = P.scanning_call(33, 4, 2)
    x = np.r_[np.zeros(5000), bw5.audio(sent, lead_in=lead_in), np.zeros(5000)]
    got = _read(x)
    assert [h.pdu for h in got] == sent
    first = 5000 + phy.leadin_samples() + 256 * 4
    assert np.allclose([h.start for h in got], first + apart * 4 * np.arange(len(sent)), atol=2)
    again = _read(x, 777)
    assert [(h.bits, h.start) for h in again] == [(h.bits, h.start) for h in got]


@pytest.mark.parametrize("snr_db, preset", [(-8, "awgn"), (0, "poor"), (0, "2ms-5hz"), (3, "5ms-5hz")])
def test_calls_survive_noise_and_fading_off_frequency(snr_db, preset):
    lost = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        sent = P.Pdu(*map(int, rng.integers(0, 1024, 2)), argument=seed)
        freq_hz = float(rng.uniform(-70, 70))
        got = _read(_air([sent], snr_db=snr_db, preset=preset, freq_hz=freq_hz, seed=seed))
        lost += [h.pdu for h in got] != [sent]
        assert all(abs(h.freq_hz - freq_hz) < 5 for h in got if h.pdu)
    assert lost <= 1


def test_a_sound_card_off_speed_is_followed():
    for ppm in (-100, 100):
        assert [h.pdu for h in _read(_air([CALL] * 3, clock_ppm=ppm))] == [CALL] * 3


def test_a_longer_burst_with_the_same_preamble_is_not_taken_for_one():
    bits = [int(b) for b in next(iter(SCRAMBLED))]
    rng = np.random.default_rng(1)
    more = (bw5._CHIPS[rng.integers(0, 16, 11)].ravel() + np.resize(bw5.SPREAD, bw5.DATA + 11 * 64)[bw5.DATA:]) % 8
    for tail, heard in ((more[:0], 1), (more, 0)):
        x = np.r_[np.zeros(3000), phy.modulate(np.r_[bw5.symbols(bits), tail]), np.zeros(3000)]
        assert len(_read(sim.channel(x, snr_db=20, seed=2))) == heard


def test_noise_and_other_waveforms_say_nothing():
    from hfmodem.bateleur import mil110
    rng = np.random.default_rng(0)
    assert _read(rng.normal(size=60 * FS)) == []
    assert _read(mil110.transmit(bytes(rng.integers(0, 256, 400, dtype=np.uint8)), "1200S")) == []
    assert _read(np.sin(2 * np.pi * 1800 / FS * np.arange(10 * FS))) == []


def test_it_stays_inside_its_declared_span():
    lo, hi = keyed_hz("flsu")
    a, b = spectrum(bw5.audio([CALL, replace(CALL, to=682, frm=341, argument=21)]))
    assert lo <= a and b <= hi


def _station(end=1, **kw):
    sent = []
    modem = FlsuModem(["4", "900"], send=lambda audio, rate: sent.append((audio, rate)) or end,
                      card_rate=FS, **kw)
    host = FlsuHost(modem, port=0)
    host._on_modem = lambda fn: fn()
    modem.observer = host
    return modem, host, sent


@pytest.mark.parametrize("line, messages, said", [
    ("CALL 33", P.scanning_call(33, 4, 1), "SENT REQUEST FROM 4 TO 33 ARGUMENT 0 FLAGS 00 BURSTS 1"),
    ("CALL 33 2 2", P.scanning_call(33, 4, 2, argument=2),
     "SENT REQUEST FROM 4 TO 33 ARGUMENT 2 FLAGS 00 BURSTS 4"),
    ("SEND CONFIRM 33", [P.Pdu(33, 4, P.CONFIRM)],
     "SENT CONFIRM FROM 4 TO 33 ARGUMENT 0 FLAGS 00 BURSTS 1"),
    ("SEND TERMINATE 33 5", [P.Pdu(33, 4, P.TERMINATE, 5)],
     "SENT TERMINATE FROM 4 TO 33 ARGUMENT 5 FLAGS 00 BURSTS 1"),
])
def test_what_the_host_asks_for_goes_on_the_air(line, messages, said):
    modem, host, sent = _station(lead_in=bw5.ONCE)
    assert host.command(line) == f"OK {line.split()[0]} 33"
    (audio, rate), = sent
    assert rate == FS and [h.pdu for h in _read(audio)] == messages
    assert list(host.log) == [said]


def test_a_command_that_makes_no_sense_sends_nothing():
    _, host, sent = _station()
    for line in ("CALL", "CALL 1024", "CALL X", "CALL 5 0", "CALL 5 1 64", "SEND HELLO 5", "DIAL 5", ""):
        assert host.command(line).startswith("ERR ")
    assert not sent


def test_a_refused_transmission_is_reported():
    _, host, _ = _station(end="busy")
    host.command("CALL 33")
    assert list(host.log) == ["SEND FAILED transmission refused: busy"]


def test_the_station_tells_its_own_calls_and_ignores_its_own_signal():
    modem, host, _ = _station()
    scrambled = [int(b) for b in next(iter(SCRAMBLED))]
    x = np.r_[bw5.audio([P.Pdu(900, 7), P.Pdu(33, 7, channel=5), scrambled]), np.zeros(2 * FS)]
    modem._audio(0, x)
    assert list(host.log) == ["HEARD REQUEST FROM 7 TO 900 ARGUMENT 0 FLAGS 00 MINE",
                              "HEARD REQUEST FROM 7 TO 33 CHANNEL 5 ARGUMENT 0 FLAGS 00",
                              "HEARD CHECK-FAILED " + next(iter(SCRAMBLED))]
    host.log.clear()
    modem._quiet_until = 10 ** 9
    modem._audio(x.size, x)
    assert not host.log


def test_anything_unusual_in_a_message_is_shown():
    assert describe(P.Pdu(1, 2, 5, flag_b=1, reserved=2, protocol=3)) == \
        "TYPE 5 FROM 2 TO 1 ARGUMENT 0 FLAGS 01 PROTOCOL 3 RESERVED 2"


def test_the_station_builds_it_and_checks_its_config():
    from hfmodem.station.link import FlsuLink
    from hfmodem.tests.core.test_link import _repo
    base = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    example = base["protocols"]["flsu"]
    assert not example["enabled"] and not example["addresses"]

    def parse(**kw):
        return config.parse(dict(base, protocols={"flsu": dict(example, enabled=True, **kw)}))
    for bad in ([], ["1024"], ["N0CALL"], ["-1"]):
        with pytest.raises(config.ConfigError, match="addresses"):
            parse(addresses=bad)
    with pytest.raises(config.ConfigError, match="lead_in"):
        parse(addresses=["4"], options={"lead_in": "twice"})

    class _St:
        rig = audio = arbiter = None
    st = _St()
    st.cfg = parse(addresses=["4", "900"], options={"lead_in": "once"})
    modem = FlsuLink(st).modem
    assert (modem.addresses, modem.lead_in) == ([4, 900], "once")
