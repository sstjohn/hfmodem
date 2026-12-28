# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hashlib import sha256

import numpy as np
import pytest
from scipy.signal import hilbert, resample_poly, welch

from hfmodem.osprey.frames import check
from hfmodem.osprey.modem import WAVEFORMS, checked
from hfmodem.osprey.profile import MODES, RATE
from hfmodem.osprey.receiver import spectra
from hfmodem.osprey.sequences import bookend, labels, permutation, phase_plan, positions
from .lab import WAVES, channel
from .limiting import linear


def payload(wave):
    return bytes((7*i+3) % 256 for i in range(wave.payload))


OFDM = [
    ("DATAC16", 0xba24, "c0dc8406", "0 0 0 0 0 1 1 2",
     "318cf1a40278ebdd9f7fe8aa280fee2bc56b1078ffe6f7b5428590853df79d8f"),
    ("DATAC15", 0x01bf, "4fb9458b", "0 3 0 1 1 3 3 2",
     "b4771dc85033302d1fd2b2422c79729df8f96379c85d2aceb14be8949ad05a6f"),
    ("DATAC4", 0x62af, "f5f90029", "0 0 0 3 2 3 3 1",
     "8928d08348b0747e4856aa09c30de30def6c5589d8b8d1f3355b074e9943f7e9"),
    ("DATAC3", 0x2beb, "517df7ef", "0 2 0 3 1 0 2 0",
     "9db0a860089e983c2c21466488e19a77e803b4cdf2bf65ad47ec528afeb2b46d"),
    ("DATAC1", 0x7fb0, "88e5f0f2", "0 1 1 2 1 2 0 1",
     "5c89cd5c4cf03e54ac8cd66291867440bd7d29c378f656c813a1213a7323bcef"),
    ("DATAC17", 0x804a, "10b3aed8", "0 1 3 0 3 2 0 0",
     "e5da89554c324b3692e4fbdc76f0e2009d6f084d9b062cd60355f326b624a4f7"),
    ("DATAC17W", 0x506d, "10bc5127", "0 2 3 3 1 3 2 1",
     "95dd9731918b1658d4b74fe87c34aaaab40b616ce057ff68427fb153d15aed0f"),
    ("QAM16C2", 0x5621, "10b3aed8", "0 5 3 11 9 8 8 6",
     "72f279cdef8ea69dd52c631ecec5db6416a79df04134a2194c9d6617e54f7cda"),
    ("QAM16C2W", 0x3b99, "10bc2ed8", "0 7 13 1 10 15 6 10",
     "c80627322fa4b407da604fe805905174cc3c8f3ab64cfff8f9a654fdbbd96795"),
    ("QAM64C2", 0x78b5, "69dcafcb", "0 17 24 40 44 4 35 7",
     "8438c573a52d865eb0f398629a8e1b7a1326f6257ecedd03e66002119fe1940f"),
    ("QAM64C2W", 0xef89, "69c3500b", "0 18 6 15 34 32 63 36",
     "fb35d6f784f12426c51c6a911423dac63ff3cf0f8b61a56e8ac5dc50d09d7216"),
    ("DATAN1", 0x9f27, "d822a904", "0 1 2 0 1 1 3 3",
     "c2dab299c553b9221819cdd24ff613173387d557f50e90213b548a0668f54d56"),
    ("QAM16N1", 0xdf3d, "42acaab5", "0 1 12 12 2 13 14 14",
     "ce1f0e0084d95c087966934856054d7e61054c182907bc66868233b2f345e90a"),
    ("QAM16N2", 0x6af7, "d83956fb", "0 4 11 12 4 13 15 14",
     "86723fa39a0f248bc061b558f4c356c374f266d40cd566e4d6d26d7da740d938"),
]


@pytest.mark.parametrize("name,crc,parity,first,digest", OFDM)
def test_slots(name, crc, parity, first, digest):
    wave = WAVEFORMS[name]
    m = wave.mode
    raw = payload(wave)
    assert check(raw) == crc
    coded = wave.graph.encode(checked(raw, 0))
    assert np.packbits(coded[8*(len(raw)+2):][:32]).tobytes().hex() == parity
    slots = np.empty(len(coded)//m.w, np.uint8)
    slots[positions(m)[2]] = labels(coded, m.w)
    assert " ".join(map(str, slots[:8])) == first
    assert sha256(wave.labels(raw)).hexdigest() == digest


@pytest.mark.parametrize("name,digest", [
    ("PSKC", "f10ace45de16a266b0725bb6d2dc724b7b23c785d901cf0f8befdd5db426dde2"),
    ("PSK3", "36b5f94bb2883c48a0f178064451b450dd2f31d7dc9f5317128391d0eebc82ad"),
    ("MFSK", "33fbba823da9a7d4407c2ac0a252b482e98b032ef5514263093c5755049b97a8")])
def test_labels(name, digest):
    wave = WAVEFORMS[name]
    crc, parity = {"PSKC": (0xba24, "cf6f5311"), "PSK3": (0x0b76, "0ca3e0c2"),
                   "MFSK": (0xf8bc, "d4039aa3")}[name]
    assert check(payload(wave)) == crc
    coded = wave.graph.encode(checked(payload(wave), 0))
    assert np.packbits(coded[wave.mode.k:][:32]).tobytes().hex() == parity
    cells = wave.labels(payload(wave))
    if name == "MFSK":
        assert cells[:16].tolist() == [28, 30, 16, 22, 12, 13, 2, 8, 5, 24, 5, 24, 22, 26, 27, 7]
    assert sha256(cells).hexdigest() == digest


def test_plans():
    assert permutation(1600)[:8].tolist() == [925, 1598, 65, 868, 666, 1581, 973, 441]
    cover, mask = phase_plan(WAVES["PSK3"].mode)
    assert cover[:8, 0].tolist() == [8, 15, 15, 10, 14, 7, 10, 13]
    assert np.flatnonzero(~mask[:, 2])[1:4].tolist() == [7, 38, 69]
    assert bookend(WAVES["QAM64C2"].mode)[:8].tolist() == [49, 8, 12, 44, 0, 11, 14, 14]


@pytest.mark.parametrize("name", WAVES)
def test_path(name):
    wave = WAVES[name]
    raw = payload(wave)
    samples = wave.modulate(raw, 1111)
    assert len(samples) == wave.mode.samples
    received = wave.receive(channel(samples, 24, np.random.default_rng(6), hz=-50), 1111)
    assert received and received.payload == raw
    assert abs(received.start-371) < 45


@pytest.mark.parametrize("name,db", [("DATAC17", 1.7), ("DATAC17W", 2.7)])
def test_weak_wide_qpsk(name, db):
    wave = WAVES[name]
    rng = np.random.default_rng(1729)
    decoded = 0
    for _ in range(20):
        raw = rng.bytes(wave.payload)
        sent = wave.modulate(raw, 12345)
        hz = rng.uniform(-20, 20)
        pad = int(rng.integers(100, 800))
        shifted = (hilbert(sent)*np.exp(2j*np.pi*hz*np.arange(len(sent))/RATE)).real
        x = np.pad(shifted, (pad, 150))
        noise = rng.standard_normal(len(x))*np.sqrt(np.mean(sent**2)*4/3)
        result = wave.receive(x+noise*10**(-db/20), 12345)
        if result:
            assert result.payload == raw and result.seed == 12345
            decoded += 1
    assert decoded >= 18


def test_datac17_selective_fading():
    wave = WAVES["DATAC17"]
    rng = np.random.default_rng(1729)
    raw = rng.bytes(wave.payload)
    z = hilbert(wave.modulate(raw, 12345))
    t = np.arange(len(z))/RATE
    path = z+np.roll(z, 24)*np.exp(2j*np.pi*1.5*t)
    x = (path*np.exp(2j*np.pi*3*t)).real
    x += rng.normal(0, np.sqrt(np.mean(x**2)*4/30), len(x))
    result = wave.receive(x, 12345)
    assert result and result.payload == raw and result.seed == 12345


def test_order_digest():
    from hfmodem.osprey.sequences import gray, points

    digest = sha256()

    def add(values):
        digest.update(np.asarray(values, "<i4").tobytes())

    for wave in WAVES.values():
        m = wave.mode
        if m.blocks:
            for grid in positions(m):
                add(grid)
            add(bookend(m))
            add(bookend(m, True))
        else:
            add(permutation(m.n))
            if m.w == 2:
                for grid in phase_plan(m):
                    add(grid)
    for w, energy in ((2, 1), (4, 5), (6, 42)):
        lattice = points(w)*np.sqrt(energy)
        add(lattice.real.round())
        add(lattice.imag.round())
    add(gray(32))
    assert digest.hexdigest() == "e6a5e7a54f099f8942ad99cc04ab3f59952b63dd4abb5afb150a8e394b001c03"


def test_pilot_signs():
    signs = WAVEFORMS["DATAC17W"].pilots
    assert sha256("".join("01"[int(v < 0)] for v in signs).encode()).hexdigest() == (
        "58191410045634ed12a57711649b09457535cf26de13b88018aaaa75cb02e2aa")


def test_call_tones():
    from hfmodem.osprey.frames import call

    raw = call("N0CALL", "W1AW", 42, 2300).ljust(98, b"\0")
    assert check(raw) == 0x1454
    cells = WAVEFORMS["MFSK"].labels(raw)
    assert cells[:16].tolist() == [7, 29, 9, 5, 20, 1, 14, 13, 6, 22, 2, 30, 6, 15, 18, 2]
    assert sha256(cells).hexdigest() == "0b63c7d58a6fc1e2919a83d02d306e6b1c87b1fd3d4ec5c72f84c73f2beea539"


@pytest.mark.parametrize("seed,first,second", [
    (0x97a3, "0005061f0b121008", "1801161d0a151708"),
    (0x5a5a, "1306091f0a14111a", "100b1211060e091b"),
    (1, "0e06191b1a1e1c15", "1f0a1c150c1e0205"),
    (0xbeef, "1307120c051f1614", "060f19101304050a")])
def test_seeded_tones(seed, first, second):
    from hfmodem.osprey.sequences import patterns

    for sent, expected in zip(patterns(seed), (first, second), strict=True):
        tones = np.tile(list(bytes.fromhex(expected)), 2)
        np.testing.assert_array_equal(sent, (tones+13*np.arange(16)) % 32)


@pytest.mark.parametrize("name", ["PSKC", "DATAC16", "MFSK"])
@pytest.mark.parametrize("length", [256, 512])
def test_frames_are_not_patterns(name, length):
    from hfmodem.osprey.receiver import detect_pattern
    from hfmodem.osprey.sequences import patterns

    wave = WAVES[name]
    rng = np.random.default_rng(2026)
    for _ in range(4):
        seed = int(rng.integers(1, 65536))
        signal = wave.modulate(rng.bytes(wave.payload), seed)
        window = rng.normal(0, np.sqrt(np.mean(signal**2)*4/3*10**-1.5), 20*length+2400)
        frame = signal[2000:2000+len(window)]
        window[:len(frame)] += frame
        assert detect_pattern(window, length, patterns(seed)) is None
        assert detect_pattern(window, length) is None


def test_narrow_control_reply_is_not_ack():
    from hfmodem.osprey.receiver import detect_pattern
    from hfmodem.osprey.sequences import patterns

    seed = 60610
    raw = bytes.fromhex("20c21027ffffffffffff07a000fe")
    signal = WAVES["DATAC16"].modulate(raw, seed)
    noise = np.random.default_rng(8).normal(0, np.sqrt(np.mean(signal**2)*4/3*10**-1.5), len(signal))
    assert detect_pattern((signal+noise)[12880:25520], 512, patterns(seed)) is None


@pytest.mark.parametrize("length", [256, 512])
def test_weak_patterns(length):
    from hfmodem.osprey.modem import tones
    from hfmodem.osprey.receiver import detect_pattern
    from hfmodem.osprey.sequences import patterns

    rng = np.random.default_rng(301)
    for seed in (1, 0xbeef, 0x97a3):
        pair = patterns(seed)
        for i, word in enumerate(pair):
            samples = channel(tones(word, length), -10, rng, hz=50*(-1)**i)
            hit = detect_pattern(samples, length, pair)
            assert hit and hit[1] == bool(i)


def test_pattern_fallback():
    from hfmodem.osprey.modem import tones
    from hfmodem.osprey.receiver import detect_pattern
    from hfmodem.osprey.sequences import agrees, patterns

    rng = np.random.default_rng(81)
    pair = patterns(234)
    assert not agrees(*pair, 3)
    for length in (256, 512):
        for i, word in enumerate(pair):
            samples = channel(tones(word, length), 3, rng, hz=-50, pad=80)
            assert detect_pattern(samples, length, pair)[1] == bool(i)
            assert detect_pattern(samples, length)[1] is False
        assert detect_pattern(rng.normal(size=length*21), length) is None


@pytest.mark.parametrize("name", ("DATAC16", "DATAC1", "QAM16C2", "QAM64C2W"))
def test_clipped(name):
    wave = WAVES[name]
    raw = payload(wave)
    signal = wave.modulate(raw)
    limit = 2.15*signal.std()
    clipped = np.clip(signal, -limit, limit)
    result = wave.receive(channel(clipped, 24, np.random.default_rng(133), ppm=-180))
    assert result and result.payload == raw


def carriers(samples, m):
    rows = samples.reshape(m.blocks+2, m.rows, m.period)
    first = 24-m.carriers//2
    return np.fft.rfft(rows[:, :, -128:])[:, :, first:first+m.carriers]


@pytest.mark.parametrize("name", ["DATAC17W", "QAM16C2W", "QAM64C2W"])
def test_wide_transmit_spectrum(name):
    wave = WAVEFORMS[name]
    rng = np.random.default_rng(2718)
    for seed in range(12345, 12349):
        sent = wave.modulate(rng.bytes(wave.payload), seed)
        # Random payloads excite the carriers evenly. Compare each edge with
        # the mean interior power after removing the cyclic prefixes.
        levels = np.mean(abs(carriers(sent, wave.mode))**2, axis=(0, 1))
        edges_db = 10*np.log10(levels[[0, -1]]/levels[1:-1].mean())
        assert np.all(edges_db > -2.5), edges_db

        # Integrate the entire burst, including guards and section boundaries.
        n = 4*len(sent)
        freq = np.fft.rfftfreq(n, 1/RATE)
        power = abs(np.fft.rfft(sent.astype(float), n))**2
        power[[0, -1]] *= .5  # DC and Nyquist have no negative-frequency partner.
        power /= power.sum()
        low, high = freq[np.searchsorted(power.cumsum(), [.005, .995])]
        assert high-low <= 2750
        assert power[freq > 2950].sum() <= 10**(-35/10)


@pytest.mark.parametrize("name", [case[0] for case in OFDM])
def test_transmitted_ofdm_peaks_and_phases(name):
    wave = WAVES[name]
    rng = np.random.default_rng(446)
    noise = np.random.default_rng(447)
    repeated = [bytes([value])*wave.payload for value in (0, 255, 170, 85)]
    for raw in [rng.bytes(wave.payload) for _ in range(3)]+repeated:
        sent = wave.modulate(raw, 42)
        reference = linear(wave, raw, 42)
        assert len(sent) == len(reference) == wave.mode.samples
        peak = np.max(abs(sent))
        assert np.max(abs(resample_poly(sent, 6, 1))) < .97
        crest = 20*np.log10(peak/np.sqrt(np.mean(sent**2)))
        unlimited = 20*np.log10(np.max(abs(reference))/np.sqrt(np.mean(reference**2)))
        assert 5.3 <= crest <= unlimited+.01
        if raw not in repeated:
            assert crest <= 8.8
        cross = carriers(sent, wave.mode)*carriers(reference, wave.mode).conj()
        for rows in (cross[:, :1], cross[:, 1:]):
            assert np.max(abs(np.angle(rows.sum(axis=(0, 1))))) < .12
        reply = wave.receive(channel(sent, 30, noise, hz=17, ppm=20), 42)
        assert reply and reply.seed == 42 and reply.payload == raw
        reply = wave.receive(channel(sent, 24, rng), 42)
        assert reply and reply.seed == 42 and reply.payload == raw


@pytest.mark.parametrize("name", MODES)
def test_the_stated_width_is_the_one_on_the_air(name):
    wave, rng = WAVES[name], np.random.default_rng(1)
    x = np.concatenate([wave.modulate(rng.bytes(wave.mode.payload), 7) for _ in range(6)])
    hz, power = welch(x, RATE, nperseg=1024)
    # The mean over the carriers, whose peaks stand well above their edges.
    level = power[power > power.max()/4].mean()
    inside = hz[power > level/4]
    assert np.ptp(inside)+hz[1] == pytest.approx(wave.mode.width, abs=2*hz[1], rel=.03)


@pytest.mark.parametrize("length", [128, 256, 512])
def test_a_shift_of_whole_tones_is_read_from_the_one_transform(length):
    rng = np.random.default_rng(length)
    samples, starts = rng.normal(size=4000), np.array([0, 77, 3900])
    shifts = np.arange(-4, 5)
    together = spectra(samples, starts, length, 3.7, shifts)
    for i, shift in enumerate(shifts):
        alone = spectra(samples, starts, length, 3.7+shift*RATE/length)[:, 0]
        assert np.allclose(together[:, i], alone)


@pytest.mark.parametrize("hz", [-50, -13.2, 0, 21, 50])
@pytest.mark.parametrize("name", ["MFSK", "MFSK_N32", "MFSK2K"])
def test_fsk_is_read_at_any_tuning_error(name, hz):
    wave = WAVES[name]
    raw = payload(wave)
    x = channel(wave.modulate(raw, 0), {"MFSK_N32": -11}.get(name, -7), np.random.default_rng(8), hz, 0)
    assert wave.receive(x).payload == raw


def test_only_a_word_with_no_hope_is_given_up_early(monkeypatch):
    graph = WAVES["MFSK"].graph
    rng = np.random.default_rng(5)
    word = 1-2.*graph.encode(rng.integers(0, 2, graph.k))
    rounds = []
    count = np.bincount
    monkeypatch.setattr(np, "bincount", lambda *args, **kw: rounds.append(1) or count(*args, **kw))
    for noise in np.repeat([1.02, 1.05], 20):
        soft = 2*(word+noise*rng.normal(size=graph.n))/noise**2
        rounds.clear()
        patient = graph.decode(soft)
        if len(rounds) < 32:
            assert graph.decode(soft, hopeless=.35) == patient
    rounds.clear()
    graph.decode(rng.normal(size=graph.n), hopeless=.35)
    assert len(rounds) == 12
