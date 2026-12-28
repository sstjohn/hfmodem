# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The mode comparison's speeds and spectra, computed from the modems.

A speed is the text of one full transmission over the time until the next can
start: that transmission, the shortest reply and `TURNS_S`. PACTOR's fixed cycle
already holds all three. A transmission is the longest the modem sends within the
station's 30 s key limit, on a path that loses nothing, without compression.

`python docs/viz/tools/build.py` writes the results into the page.
"""
from html import escape
from math import log10
import re

import numpy as np
from scipy.signal import welch

KEY_S = 30.
TURNS_S = .5
RATE = 12000
SPAN_HZ = 3000
FLOOR_DB = -40

#: Every mode and width setting, in the order of docs/STATUS.md.
ROWS = (('PACTOR-1', ''), ('PACTOR-2', ''), ('PACTOR-3', ''), ('PACTOR-4', ''),
        *(('VARA', w) for w in (500, 2300, 2750)),
        *(('ARDOP', w) for w in (200, 500, 1000, 2000)),
        *(('ARDOP Burst', w) for w in (500, 1000, 2000, 2400)),
        *(('Data2G', w) for w in (500, 1200, 2300)),
        *(('Mercury', w) for w in (500, 2300, 2750)),
        *(('Aether HF', w) for w in (500, 2300)),
        ('Ion HF', ''), ('Robust Packet', ''), ('HF packet', ''), *(('Sabir', w) for w in (500, 1500, 2750)))


# -- speeds, in bit/s, one for each speed the modem sends

def _per_cycle(sizes, cycle):
    return [8 * size / cycle for size in sizes]


def _pactor1(_):
    from hfmodem.shrike import pactor1, spec
    return _per_cycle(pactor1.DATA_FIELD.values(), spec.CYCLE_SHORT_S)


def _pactor2(_):
    from hfmodem.shrike import pactor2, spec
    return _per_cycle([p.crc_bytes - 3 for p in pactor2.PATHS_LONG], spec.CYCLE_LONG_S)


def _pactor3(_):
    from hfmodem.shrike import spec
    return _per_cycle([s.payload_long for s in spec.SPEED_LEVELS.values()], spec.CYCLE_LONG_S)


def _pactor4(_):
    from hfmodem.shrike import p4chirp, p4longrates, p4longtx, p4robustlongtx, spec
    return _per_cycle([p4chirp.PATH.crc_bytes - 3,
                       *(g.data_bytes for g in p4robustlongtx.GEOMETRY.values()),
                       p4longtx.NET_BYTES - 3,
                       *(p4longrates.geometry(sl).data_bytes for sl in p4longrates.LEVELS)], spec.CYCLE_LONG_S)


def _vara(width):
    from hfmodem.kestrel.arq import phy
    from hfmodem.kestrel.rx import varahf500, varahf2300
    from hfmodem.kestrel.vara import vara_frames, vara_mfsk
    bw = str(width)
    reply = vara_frames.CONNECTED_ACK_NSYM * vara_mfsk.HOP / vara_mfsk.FS
    # BW2750's levels below 4 are only received.
    low = {500: varahf500.INDEX_RECORDS, 2300: (1, 2, 3), 2750: ()}[width]
    size = {lv: varahf500.INDEX_RECORDS[lv].payload if width == 500
            else varahf2300.payload_bytes(phy.level_key(bw, lv)) - 1 for lv in low}
    size |= {lv: n - 3 for lv, n in phy.FRAME_BYTES[bw].items()}
    return [16 * n / (phy.burst_samples(bw, lv, 2) / 48000 + reply + TURNS_S) for lv, n in size.items()]


def _ardop(width):
    from hfmodem.besra.arq.session import _DATA_LADDER, DATAACK_MIN
    from hfmodem.besra.frame.frame import FRAMES
    from hfmodem.besra.phy.modulator import SAMPLE_RATE, render_frame

    def seconds(kind):
        return len(render_frame(kind, bytes(FRAMES[kind].net_payload), session_id=1)) / SAMPLE_RATE
    reply = seconds(DATAACK_MIN)
    return [8 * FRAMES[kind].net_payload / (seconds(kind) + reply + TURNS_S) for kind, _ in _DATA_LADDER[width]]


def _burst(width):
    from hfmodem.besra.burst.formats import format_at
    from hfmodem.besra.burst.stream import _CARRIER_IDS, _TONE_READS_AT_DB, KEYING_S
    out = []
    for fmt in (format_at(fid, width) for fid in (*_CARRIER_IDS[width], *_TONE_READS_AT_DB[min(width, 2000)])):
        words = 1
        while not fmt.tone and not fmt.long_word and words < 64 and fmt.seconds(words + 1) <= KEYING_S:
            words += 1
        reply = format_at(38 if fmt.tone else 16, width)
        out.append(8 * words * fmt.payload / (fmt.seconds(words) + reply.seconds(1) + TURNS_S))
    return out


def _data2g(width):
    from hfmodem.goshawk.modes import MODES, WIDTHS
    from hfmodem.goshawk.transfer import burst_target, supported
    out = []
    for rec, mode in MODES.items():
        if mode.width == width and supported(rec, WIDTHS.index(width), KEY_S):
            blocks = min(63, burst_target(mode, 3))
            while mode.samples(blocks) > KEY_S * 8000:
                blocks -= 1
            out.append(8 * blocks * mode.size / ((mode.samples(blocks) + mode.samples(0)) / 8000 + TURNS_S))
    return out


def _mercury(width):
    from hfmodem.osprey.link import Burst
    from hfmodem.osprey.profile import CONTROL, FAST_CONTROL, LADDERS, MODES, fits
    out = []
    for rung, name in enumerate(LADDERS[width]):
        mode, piece = MODES[name], 24 if rung else 23
        count = max(n for n in range(1, mode.maximum + 1) if fits(mode, KEY_S, n))
        carried = (mode.payload - 6) // piece * piece
        reply = Burst(CONTROL if width == 500 or not rung else FAST_CONTROL, (b'',))
        out.append(8 * count * carried / (Burst(name, (b'',) * count).duration + reply.duration + TURNS_S))
    return out


def _aether(width):
    from hfmodem.kite import draft, link, transmit
    air, out = draft.AIRS[width], []
    for kind, _ in draft.LADDERS[width]:
        tones = kind in draft.TONE_KINDS
        control = transmit.samples(draft.TONE_KINDS[0] if tones else air.control, None if tones else air) / draft.RATE
        data = transmit.samples(kind, None if tones else air) / draft.RATE
        count = min(draft.FRAMES, int((KEY_S - control) / data))
        out.append(8 * count * (kind.payload - link.FULL) / (count * data + 2 * control + TURNS_S))
    return out


def _ion_burst(level, frames):
    from hfmodem.kahu import draft, transmit
    rng = np.random.default_rng(5)
    return transmit.Burst(level, 1, None, tuple(rng.bytes(draft.LEVELS[level].frame_bytes) for _ in range(frames)))


def _ion(_):
    from hfmodem.kahu import draft, transmit
    from hfmodem.kahu.session import NORMAL_BURST_S
    out = []
    for number, level in enumerate(draft.LEVELS):
        count = max(1, int(NORMAL_BURST_S / level.seconds))
        while count < 64 and transmit.seconds(_ion_burst(number, count + 1)) <= NORMAL_BURST_S:
            count += 1
        reply = transmit.seconds(transmit.Burst(number, 1, 0, ()))
        out.append(8 * count * level.payload_bytes
                   / (transmit.seconds(_ion_burst(number, count)) + reply + TURNS_S))
    return out


def _packet_wave(size):
    from hfmodem.ax25.frame import ui_frame
    from hfmodem.brubru import fsk
    return fsk.modulate(fsk.line(ui_frame('N0CALL', 'W1AW', np.random.default_rng(5).bytes(size)))), fsk.RATE


def _hf_packet(_):
    # A connection sends one frame of up to 64 characters and waits for its acknowledgement.
    air = [len(audio) / rate for audio, rate in (_packet_wave(64), _packet_wave(0))]
    return [8 * 64 / (sum(air) + TURNS_S)]


def _packets(level, *sizes):
    from hfmodem.ax25.frame import ui_frame
    from hfmodem.brubru import tx
    from hfmodem.brubru.waveform import RATE as rate
    rng = np.random.default_rng(5)
    bursts = tx.transmit([ui_frame('N0CALL', 'W1AW', rng.bytes(n)) for n in sizes], level, max_key_s=KEY_S)
    return np.concatenate([b.audio for b in bursts]), rate


def _robust(_):
    # hfmodem's connections send two packets of 128 bytes before they wait.
    out = []
    for level in (0, 1):
        air = [len(audio) / rate for audio, rate in (_packets(level, 128, 128), _packets(level, 0))]
        out.append(8 * 256 / (sum(air) + TURNS_S))
    return out


def _sabir(width):
    from hfmodem.sabir.arq import ArqConfig, LinkModem
    from hfmodem.sabir.arq.profiles import PROFILES, narrow_over_s
    from hfmodem.sabir.phy.modem import FS
    modem, out = LinkModem(ArqConfig()), []
    control = modem.fast.n_samples(1) / FS
    for profile in PROFILES.values():
        if profile.bandwidth != width:
            continue
        codec = modem.fsm.profile_codec(profile.name)
        if profile.floor:
            data, reply = narrow_over_s(profile, profile.frame_cws), narrow_over_s(profile, 0)
        else:
            coded = np.stack([codec.encode_cw(bytes(codec.data_bytes))] * profile.frame_cws)
            data, reply = len(modem.encode_body(profile, coded)[0]) / FS + control, control
        out.append(8 * profile.frame_cws * codec.data_bytes / (data + reply + TURNS_S))
    return out


SPEEDS = {'PACTOR-1': _pactor1, 'PACTOR-2': _pactor2, 'PACTOR-3': _pactor3, 'PACTOR-4': _pactor4, 'VARA': _vara,
          'ARDOP': _ardop, 'ARDOP Burst': _burst, 'Data2G': _data2g, 'Mercury': _mercury, 'Aether HF': _aether,
          'Ion HF': _ion, 'Robust Packet': _robust, 'HF packet': _hf_packet, 'Sabir': _sabir}


# -- spectra, of the fastest speed's data

def _wave(mode, width):
    rng = np.random.default_rng(5)
    if mode == 'PACTOR-1':
        from hfmodem.shrike import pactor1, spec
        return np.concatenate([pactor1.packet_signal(rng.bytes(20), 200) for _ in range(8)]), spec.SAMPLE_RATE
    if mode == 'PACTOR-2':
        from hfmodem.shrike import pactor2
        path = pactor2.PATHS_LONG[-1]
        return pactor2.data_burst(pactor2.packet_field(rng.bytes(path.crc_bytes - 3), 0, path), path), pactor2.FS_DEFAULT
    if mode == 'PACTOR-3':
        from hfmodem.shrike import placement, spec
        return placement.link_packet(6, rng.bytes(spec.SPEED_LEVELS[6].payload_long), 0, long_cycle=True), spec.SAMPLE_RATE
    if mode == 'PACTOR-4':
        from hfmodem.shrike import p4longrates, p4longtx, spec
        return p4longtx.long_packet(rng.bytes(p4longrates.geometry(10).data_bytes), 0, speedlevel=10), spec.SAMPLE_RATE
    if mode == 'VARA':
        from hfmodem.kestrel.arq import phy
        from hfmodem.kestrel.tx.varahf2300_tx import VB6Rnd
        top = phy.TOP[str(width)]
        bodies = [rng.bytes(phy.FRAME_BYTES[str(width)][top] - 2) for _ in range(2)]
        return phy.render_level(bodies, width, top, VB6Rnd(1)), 48000
    if mode == 'ARDOP':
        from hfmodem.besra.arq.session import _DATA_LADDER
        from hfmodem.besra.frame.frame import FRAMES
        from hfmodem.besra.phy.modulator import SAMPLE_RATE, render_frame
        kind = _DATA_LADDER[width][-1][0]
        return render_frame(kind, rng.bytes(FRAMES[kind].net_payload), session_id=1), SAMPLE_RATE
    if mode == 'ARDOP Burst':
        from hfmodem.besra.burst import wire
        from hfmodem.besra.burst.formats import format_at
        from hfmodem.besra.burst.waveform import render
        fmt = format_at(13, width)
        words = [wire.pack_data(fmt, wire.DataWord(i * fmt.payload, rng.bytes(fmt.payload), 3, i, 6), 300)
                 for i in range(6)]
        return render(fmt, 300, 13 | 5 << 5 | 3 << 11, [wire.word_bits(w) for w in words], shape=True), RATE
    if mode == 'Data2G':
        from hfmodem.goshawk.modes import CONTROL, MODES
        from hfmodem.goshawk.station_runtime import modulate
        from hfmodem.goshawk.wave import Block, Burst
        kind = max((m for m in MODES.values() if m.width == width), key=lambda m: m.size / m.samples(1))
        first = kind if kind.frames else CONTROL
        blocks = [Block(rng.bytes(first.size), 1234), *(Block(rng.bytes(kind.size), 6543) for _ in range(4))]
        return modulate(Burst(kind, tuple(blocks))), 8000
    if mode == 'Mercury':
        from hfmodem.osprey.modem import WAVEFORMS
        from hfmodem.osprey.profile import LADDERS, RATE as rate
        wave = WAVEFORMS[LADDERS[width][-1]]
        return np.concatenate([wave.modulate(rng.bytes(wave.payload)) for _ in range(4)]), rate
    if mode == 'Aether HF':
        from hfmodem.kite import draft, transmit
        kind, air = draft.LADDERS[width][-1][0], draft.AIRS[width]
        return transmit.audio([transmit.Frame(kind, rng.bytes(kind.payload), 0, air) for _ in range(4)], 48000), 48000
    if mode == 'Ion HF':
        from hfmodem.kahu import draft, transmit
        return transmit.wave(_ion_burst(16, 8)), draft.RATE
    if mode == 'HF packet':
        return _packet_wave(64)
    if mode == 'Robust Packet':
        return _packets(1, 128, 128)
    from hfmodem.sabir.arq import ArqConfig, LinkModem
    from hfmodem.sabir.arq.profiles import PROFILES
    from hfmodem.sabir.phy.modem import FS
    modem = LinkModem(ArqConfig())
    profile = [p for p in PROFILES.values() if p.bandwidth == width][-1]
    codec = modem.fsm.profile_codec(profile.name)
    coded = np.stack([codec.encode_cw(rng.bytes(codec.data_bytes)) for _ in range(profile.frame_cws)])
    return modem.encode_body(profile, coded)[0], FS


def spectrum(mode, width):
    """Power density in dB under its peak on a 1 Hz grid to `SPAN_HZ`, and the
    width holding 99 % of the power, half of the rest on each side."""
    audio, rate = _wave(mode, width)
    audio = np.asarray(audio)
    audio = np.pad(np.real(audio).astype(float), rate // 2)
    f, power = welch(audio - audio.mean(), rate, nperseg=rate // 20, nfft=rate, detrend=False)
    share = np.cumsum(power) / power.sum()
    low, high = np.searchsorted(share, (.005, .995))
    power = power[:SPAN_HZ + 1]
    return 10 * np.log10(power / power.max() + 1e-12), int(high - low)


# -- the page

SLOWEST, FASTEST = 3, 15000


def _near(x):
    """Two significant figures."""
    step = 10 ** max(0, len(str(int(x))) - 2)
    return f'{round(x / step) * step:,}'


def _span(rates):
    low, high = _near(min(rates)), _near(max(rates))
    return low if low == high else f'{low} to {high}'


def _place(speed):
    return round(1000 * log10(speed / SLOWEST) / log10(FASTEST / SLOWEST), 1)


def _drawing(title, width, height, body):
    return (f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true" focusable="false">'
            f'<title>{escape(title)}</title>{body}</svg>')


def _row(mode, width, drawing, value):
    return (f'<tr><th scope="row">{mode}{f" {width}" if width else ""}</th><td class="draw">{drawing}</td>'
            f'<td class="num">{value}</td></tr>')


class Comparison:
    def __init__(self):
        self.speed = {row: sorted(SPEEDS[row[0]](row[1])) for row in ROWS}
        self.spectrum = {row: spectrum(*row) for row in ROWS}

    def speeds(self, mode):
        rates = [rate for (name, _), rates in self.speed.items() if name == mode for rate in rates]
        return _span(rates)

    def width(self, mode):
        return f'{round(self.spectrum[mode, ""][1], -1):,}'

    def spectra(self, _):
        rows = []
        for (mode, setting), (level, hz) in self.spectrum.items():
            step = 20
            tops = np.clip(level[:SPAN_HZ].reshape(-1, step).max(1), FLOOR_DB, 0)
            line = ''.join(f'L{at * step + step // 2} {-top:.0f}' for at, top in enumerate(tops))
            hz = f'{round(hz, -1):,} Hz'
            rows.append(_row(mode, setting, _drawing(
                f'{mode} {setting}'.strip() + f': {hz}', SPAN_HZ, -FLOOR_DB,
                f'<path class="grid" d="M1000 0V40M2000 0V40"/>'
                f'<path class="fill" d="M0 {-FLOOR_DB}{line}L{SPAN_HZ} {-FLOOR_DB}Z"/>'), hz))
        return '\n'.join(rows)

    def ladders(self, _):
        grid = ''.join(f'M{_place(x)} 0V20' for x in (10, 100, 1000, 10000))
        rows = []
        for (mode, setting), rates in self.speed.items():
            at = [_place(rate) for rate in rates]
            name = f'{mode} {setting}'.strip()
            rows.append(_row(mode, setting, _drawing(
                f'{name}: ' + ', '.join(dict.fromkeys(map(_near, rates))) + ' bit/s', 1000, 20,
                f'<path class="grid" d="{grid}"/><path class="span" d="M{at[0]} 10H{at[-1]}"/>'
                f'<path class="mark" d="{"".join(f"M{x} 4V16" for x in at)}"/>'),
                _span(rates)))
        return '\n'.join(rows)

    def fill(self, page):
        """The page with everything between `<!--what mode-->` and `<!--/-->` made again."""
        return re.sub(r'(<!--(speeds|width|spectra|ladders) ?([^>]*?)-->).*?(<!--/-->)',
                      lambda m: m[1] + getattr(self, m[2])(m[3]) + m[4], page, flags=re.S)
