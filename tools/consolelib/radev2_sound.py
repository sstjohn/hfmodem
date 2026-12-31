# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One short digital voice over, and the callsigns in other stations' text channels."""
from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile

import numpy as np

from hfmodem.caracara import text, weights
from hfmodem.caracara.speech import RATE as VOICE_RATE
from hfmodem.contact.audio import RATE, resample
from hfmodem.contact.digital_voice import MODES
from hfmodem.contact.watering import RADEV2_HZ
from hfmodem.core import busy
from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.keying import longest_burst_s
from hfmodem.core.regulatory import Emission, NotPermitted
from hfmodem.core.rig import RigError
from hfmodem.macagua import script, speech
from hfmodem.station import freedv_reporter, power, skimmed
from hfmodem.station.arbiter import LIVE, Refused, TxRequest
from hfmodem.station.pskreporter import Reception, Spot

from . import operator

LISTEN_S = 60
SPOKEN_S = 7
#: Acquisition and quiet rounded down to whole 40 ms frames, plus the end symbols and tail.
OVERHEAD_S = 1.50


def words(call):
    return f'{script.phonetic(call)}, testing testing testing, Q R T.'


def duration(call, mode='radev2', grid=''):
    if mode == 'pacev1':
        # Two chirp pairs, two callsign pairs and an optional locator.
        return ((SPOKEN_S * 100 + 11) // 12 + 8 + bool(grid)) * .12 + .1
    # Each eight characters take 112 frames of 40 ms. Leave one full cycle after the speech.
    blocks = (len(call) + text.CHARACTERS - 1) // text.CHARACTERS
    return SPOKEN_S + blocks * text.BLOCK * .04 + OVERHEAD_S


def kept(call):
    folder = operator.data_root() / 'soundings'
    name = call.replace('/', '_')
    path = folder / f'radev2-{name}.npy'
    old = folder / f'freedv-{name}.npy'
    return old if not path.exists() and old.is_file() else path


def emission(dial, watts, mode='radev2'):
    wave = MODES[mode]()
    return Emission(dial, *wave.emission_edges(dial), technique=wave.name, designator=wave.designator, power_w=watts)


def unready(cfg, sends, mode='radev2'):
    call, voice = cfg.station.mycall.upper(), cfg.voice
    if sends and not cfg.station.transmit:
        return 'transmit is disabled for this station: [station] transmit is false'
    if mode == 'pacev1':
        weights.pace_path()
    if sends:
        if not call:
            return 'no callsign: set [station] mycall'
        words(call)
        if mode == 'pacev1':
            from hfmodem.caracara.pace.text import numbers
            numbers(call)
        elif len(call) > text.BLOCKS * text.CHARACTERS:
            return 'the callsign is too long for RADE V2 text'
        seconds = duration(call, mode, cfg.station.grid)
        if seconds > longest_burst_s(cfg.rig.max_key_s, cfg.rig.ptt.settle_s):
            return f'the {MODES[mode].label} test takes {seconds:g} s, too long for [rig] max_key_s'
        if not kept(call).is_file():
            files = speech.synthesis_files(voice.synthesis_model, voice.synthesis_backend, voice.synthesis_voice)
            if (not voice.synthesis_model or not all(path.is_file() for path in files)
                    or voice.worker_python and not shutil.which(voice.worker_python)):
                return f'no saved speech for {call}. Check [voice] synthesis_model and worker_python for the first test'
    if mode == 'radev2':
        MODES[mode].net_path(voice)


@contextmanager
def viewer(cfg, mode='radev2'):
    if cfg.audio.input.startswith('replay'):
        yield None
        return
    if mode == 'pacev1':
        try:
            weights.pace_path()
        except FileNotFoundError:
            yield None
            return
    station_map = map_client(mode)
    with closing(station_map.start()) as client:
        client.ready.wait(4)
        yield client


def listeners(client, band, call):
    if not client or not client.ready.is_set():
        return Counter()
    peers, _ = client.roster.peers(band)
    stations = {(p.freq, p.callsign) for p in peers
                if p.callsign != call and not p.transmitting and p.sideband in ('', 'USB')}
    return Counter(hz for hz, _ in stations)


def choose(client, band, cfg, watts, sends, mode='radev2'):
    counts = listeners(client, band, cfg.station.mycall.upper())
    usual = RADEV2_HZ.get(band) if mode == 'radev2' else None
    candidates = sorted(counts, key=lambda hz: (-counts[hz], hz != usual, hz))
    if usual and usual not in counts:
        candidates.append(usual)
    why = (f'no RADE V2 dial is set for {band} m' if mode == 'radev2'
           else f'no PACE V1 listener on HamDV for {band} m')
    for dial in candidates:
        if sends:
            try:
                cfg.profile.check(emission(dial, watts, mode), control=cfg.control)
            except NotPermitted as error:
                why = str(error)
                continue
        n = counts[dial]
        if n:
            reason = f'{n} station{"s" if n != 1 else ""} listening'
        elif client and client.ready.is_set():
            reason = 'usual dial, no listeners on a usable dial'
        else:
            reason = 'usual dial, FreeDV Reporter unavailable'
        return dict(dial_hz=dial, listener_count=n, dial_reason=f'{dial / 1000:.8g} kHz: {reason}')
    return dict(why_not=why)


def preview(signal, bands, cfg, watts, choices):
    mode = signal.removeprefix('hear-')
    sends, call = signal == mode, cfg.station.mycall.upper()
    try:
        missing = unready(cfg, sends, mode)
    except (OSError, ValueError) as error:
        missing = str(error)
    for band in bands:
        row = dict(signal=signal, band_m=band, **choices[band])
        row['why_not'] = missing or row.get('why_not')
        if sends and not row['why_not']:
            dial = row['dial_hz']
            tx = emission(dial, watts, mode)
            try:
                cfg.profile.check(tx, control=cfg.control)
                if power.is_low(cfg, watts):
                    power.measured(cfg, watts, band)
                row.update(times=1, seconds=duration(call, mode, cfg.station.grid), power_w=watts,
                           low_hz=dial + tx.audio_lo_hz, high_hz=dial + tx.audio_hi_hz,
                           text=f'{call}, testing testing testing, QRT ({MODES[mode].label} text {call})')
            except (NotPermitted, RigError) as error:
                row['why_not'] = str(error)
        yield row


def prepare(cfg, sends, mode='radev2'):
    """Make the entire over before borrowing the station. The receiver needs no speech host."""
    call = cfg.station.mycall.upper()
    wave = MODES[mode]()
    wave.open_nets(cfg.voice)
    if mode == 'radev2' and wave.sender._code is None:
        raise ValueError(wave.notice)
    if not sends:
        return wave, None
    path = kept(call)
    saved = path.is_file()
    if saved:
        samples = np.load(path, allow_pickle=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(speech.Speech(cfg.voice, path.parent, synthesis_only=True)) as host:
            said = host.request('synthesize', text=words(call))
        samples = resample(said['audio'], said['rate'], VOICE_RATE)
    if samples.ndim != 1 or not 0 < len(samples) <= SPOKEN_S * VOICE_RATE:
        raise ValueError(f'{wave.label} test speech must fit in {SPOKEN_S} s. Check [voice] speed')
    spoken = samples
    seconds = duration(call, mode, cfg.station.grid)
    if mode == 'pacev1':
        # Pay for the opening ID from a fixed pause so the duration is exact.
        samples = np.pad(samples, (3840, SPOKEN_S * VOICE_RATE - len(samples)))
    else:
        size = round((seconds - OVERHEAD_S) * VOICE_RATE)
        samples = np.pad(samples, (0, size - len(samples)))
    audio = wave.condition(samples, VOICE_RATE, 1., callsign=call, grid=cfg.station.grid)
    if len(audio) != round(seconds * RATE):
        raise ValueError(f'the {wave.label} over did not fit its preview')
    if not saved:
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / path.name
            np.save(temp, spoken, allow_pickle=False)
            temp.replace(path)
    return wave, audio


def map_client(mode, **options):
    if MODES[mode].hamdv:
        return freedv_reporter.HamDV(mode=MODES[mode].spotted, **options)
    return freedv_reporter.Reporter(**options)


def reporter(cfg, dial, sends, mode='radev2'):
    about = cfg.hamdv if MODES[mode].hamdv else cfg.freedv_reporter
    return map_client(mode, call=cfg.station.mycall if about.report else '', grid=cfg.station.grid,
                      dial=dial, rx_only=not sends, message=about.message).start()


def reports(roster, call, band, dial, start, now, mode='radev2', grid=''):
    """Only a receiver on this dial at the time of its report counts."""
    title = 'HamDV' if MODES[mode].hamdv else 'FreeDV Reporter'
    return [Reception(r.receiver, r.at, band, mode.upper(), r.grid, r.snr, title)
            for r in roster.recent(now) if r.mode == mode.upper() and r.callsign == call
            and r.receiver != call and r.freq == dial and start <= r.at.timestamp() <= start + duration(call, mode, grid) + 30]


def transmit(station, audio, dial, band, watts, admit, keyed, mode):
    cfg, rig = station.cfg, station.rig
    if power.is_low(cfg, watts):
        from hfmodem.core.levels import dithered
        station.level_held = True
        power.lower(rig, cfg)
        drive = power.drive(cfg, power.measured(cfg, watts, band), watts)
        station.arbiter.set_idle_drive(drive)
        if station.arbiter.drive != drive:
            raise RigError('the transmit level could not be set')
        audio = dithered(audio, drive)
    else:
        read = power.hold(rig, cfg, watts)
        if read is not None:
            if watts is not None and read > watts and not power.near(read, watts):
                raise RigError(f'the radio is above {watts:g} W')
            watts = read
    station.arbiter.submit(TxRequest(priority=LIVE, seq=0, protocol=mode, audio=audio, rate=RATE,
                                     emission=emission(dial, watts, mode), settle_s=cfg.rig.ptt.settle_s,
                                     identifies=True, admit=admit, on_ptt=keyed))


def visit(station, wave, audio, band, dial, watts, turns, *, sent, ended, whole, heard, client, offer, clock):
    call = station.cfg.station.mycall.upper()

    def over():
        if why := turns.left(band):
            ended[band] = f'cut short: {why}'
        return station._stop.is_set() or bool(why)

    def admit():
        if over() or station.rig.dial() != dial:
            raise Refused('stopped or the dial moved')

    def keyed(on):
        if on:
            sent[band].append(clock())
        if client:
            client.transmit(on)

    def listen(seconds):
        samples = skimmed.listen(station, seconds, over)
        if station.rig.dial() != dial:
            raise RigError(f'the dial moved during {wave.label} reception')
        now = clock()
        for segment in ear.feed(samples, False, now):
            take(segment)
        return samples

    def take(segment):
        other = wave.callsign(segment.signal)
        if not other or other == call:
            return
        snr, now = segment.signal['snr_db'], clock()
        peers = client.roster.peers(band)[0] if client else []
        grid = segment.signal.get('grid') or next((p.grid_square for p in peers if p.callsign == other and p.freq == dial), '')
        heard[band][other] = Reception(other, datetime.fromtimestamp(now, timezone.utc), band,
                                       wave.name.upper(), grid, snr, 'our receiver')
        print(f'  {band} m {wave.label} {other} {snr:+.0f} dB', flush=True)
        if client:
            client.heard(other, snr)
        offer(Spot(other, dial, round(now), 'decode', wave.spotted, segment.signal.get('grid') or '', snr))

    print(f'  {band} m {wave.label}, listening on {dial / 1e3:.8g} kHz USB', flush=True)
    skimmed.listen(station, skimmed.SETTLE_S, over)
    ear = wave.ear(LISTEN_S)
    if audio is not None and not over():
        samples = listen(skimmed.SENSE_S)
        if over():
            return
        if ear.receiving or busy.is_busy(samples, RATE, wave.emission_edges(dial))[0]:
            ended[band] = 'not sent: the channel was busy'
        else:
            print(f'  {band} m {wave.label}, sending {call}, testing testing testing, QRT', flush=True)
            try:
                transmit(station, audio, dial, band, watts, admit, keyed, wave.name)
            except (Refused, RigError, BurstInvalidated) as error:
                if not over():
                    raise RigError(str(error)) from error
                if sent[band]:
                    ended[band] = 'the transmission was cut short'
                return
            if station.rig.dial() != dial:
                sent[band].clear()
                ended[band] = 'the dial moved during transmission'
                return
            whole.add(band)
            ear = wave.ear(LISTEN_S)
    if not over():
        listen(LISTEN_S if audio is None else LISTEN_S / 2)
        for segment in ear.finish():
            take(segment)
