# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receiver checks while the station is listening for a call."""
from contextlib import nullcontext
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import rfgain
from hfmodem.core.cat import _Driver, EXCHANGE_S
from hfmodem.core.regulatory import centred, Control, Unregulated
from hfmodem.core.rig import Rig
from hfmodem.station.arbiter import TxArbiter, TxRequest, LIVE
from hfmodem.tests.core.test_cat_station_policy import PacedAudio
from hfmodem.station.process import Station
from hfmodem.station.receiver import Receiver
from hfmodem.tests.station.air import Air
from hfmodem.tests.station.test_wmhi_on_air import End

DIAL = 7100100


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))


class Register:
    def __init__(self):
        self.calls = []
        self.value = 128

    def clock(self):
        return time.monotonic() * 48000

    def freq(self):
        self.calls.append('FA;')
        return DIAL

    def read(self, command, prefix):
        self.calls.append(command)
        return '2' if prefix == 'GT0' else f'{self.value:03d}'

    def write(self, command):
        self.calls.append(command)
        self.value = int(command[3:6])


def vara_call(path, setting, wait):
    with Air(noise=.01 if setting == 'low' else .002) as air:
        ends = caller, called = [End(air, 'vara', c, 2750) for c in ('K1ABC', 'N0CALL')]
        cat = Register()
        st = called.station
        rig = st.rig
        rig.cat, rig.asynchronous, rig.transmit = cat, False, True
        rig.dial_read, rig.receiver_free = (0, DIAL), True
        rig.hold = lambda t=None: nullcontext(True)
        rig.dial_aside = lambda: None
        st.cfg.resolved_profile = {'rf_gain_raw_max': 255}
        st.tell = print
        st._stop = st._poll_stop = threading.Event()
        st._idle = lambda: Station._idle(st)
        gain = rfgain.Gain(path)
        gain.start()
        rec = Receiver(st, gain)
        stop = threading.Event()
        errors = []

        def poll():
            try:
                while not stop.wait(.1):
                    rec.poll()
            except Exception as exc:
                errors.append(exc)

        # The same background reaches the decoder and the gain tap.
        if setting != 'low':
            rng = np.random.default_rng(42)
            hear = called.card.hear
            n = np.arange(-64, 65)
            fir = np.sinc(n / 24) * np.cos(2*np.pi*n/32) * np.hanning(len(n))
            fir *= .026 / np.linalg.norm(fir)
            def channel(samples):
                noise = np.convolve(rng.normal(size=len(samples)+len(fir)-1), fir, 'valid')
                hear(samples + noise.astype(np.float32))
            called.card.hear = channel
        worker = threading.Thread(target=poll, daemon=True)
        try:
            air.start()
            for end in ends:
                end.ready()
            time.sleep(1)
            if setting != 'off':
                called.card._lanes.append(rec)
                worker.start()
            time.sleep(wait)
            boundary = st.arbiter.receive_boundary[0]
            start = called.card.samples
            caller.host.say('CONNECT K1ABC N0CALL')
            called.seen('PENDING', 60)
            pending = (called.card.samples - start) / 48000
            retired = st.arbiter.receive_boundary[0] - boundary
            called.seen('CONNECTED', 60)
            connected = (called.card.samples - start) / 48000
            assert not errors
            return pending, connected, retired, cat.calls
        finally:
            stop.set()
            if worker.ident is not None:
                worker.join(5)
            for end in ends:
                end.close()


@pytest.mark.realtime
def test_receiver_keeps_the_first_vara_call(tmp_path):
    pending, _, retired, calls = vara_call(tmp_path / 'gain.json', 'good', 1.5)
    assert not retired and not calls
    assert pending < 4


class Cat(Register, _Driver):
    def __init__(self, pause):
        _Driver.__init__(self, 'ftdx10')
        Register.__init__(self)
        self.pause = pause
        self.started = threading.Event()
        self.resume = threading.Event()
        self.keyed_calls = []

    def open(self):
        pass

    def close(self):
        pass

    def identify(self):
        return 'Yaesu FTDX10'

    def sole_ptt_owner(self, notes):
        return True

    def ptt_state(self, **kwargs):
        return False

    def mode(self):
        return NS(mode='PKTUSB')

    def exchange(self, fn, *args):
        with self._executing(time.monotonic() + EXCHANGE_S):
            if self.keyed_probe():
                self.keyed_calls.append(fn)
            result = fn(*args)
            if len(self.calls) == self.pause:
                self.started.set()
                assert self.resume.wait(4)
            return result

    def freq(self):
        return self.exchange(super().freq)

    def read(self, *args):
        return self.exchange(super().read, *args)

    def write(self, *args):
        return self.exchange(super().write, *args)


class Line:
    port, up, released_low, _line = 'fake', False, None, 'rts'

    def assert_(self, on):
        self.up = on
        self.keyed |= on

    def sense(self):
        return self.up

    def release(self):
        self.up = False
        self.released_low = True


@pytest.mark.parametrize('exchange', [1, 3, 5])
def test_arbiter_key_takes_the_next_exchange(tmp_path, exchange):
    cat, line = Cat(None), Line()
    line.keyed = False
    rig = Rig(model='generic', identity='', cat=cat, ptt=line,
              profile=Unregulated(because='offline test'), control=Control.LOCAL,
              transmit=True, configured_dial_hz=DIAL)
    rig.arm(prove_ptt=False)
    cat.calls.clear()
    cat.pause = exchange
    audio = PacedAudio(np.zeros(48000*5, np.int16))
    arb = TxArbiter(audio, rig)
    owner = NS(rig=rig, arbiter=arb, lanes={}, cfg=NS(resolved_profile=dict(rf_gain_raw_max=255)),
               tell=print, _stop=threading.Event(), _poll_stop=threading.Event())
    owner._idle = lambda: Station._idle(owner)
    gain = rfgain.Gain(tmp_path / 'gain.json')
    gain.start()
    receiver = Receiver(owner, gain)
    thread = threading.Thread(target=receiver.adjust, args=(DIAL, rfgain.Reading(-39, -29)))
    thread.start()
    try:
        assert cat.started.wait(2)
        assert arb.idle
        def release():
            until = time.monotonic() + 2
            while arb.idle and time.monotonic() < until:
                time.sleep(.001)
            cat.resume.set()
        helper = threading.Thread(target=release)
        helper.start()
        try:
            arb.submit(TxRequest(LIVE, 1, 'vara', np.zeros(960), emission=centred(DIAL, 500), settle_s=.01))
        finally:
            helper.join(3)
        assert line.keyed and not cat.keyed_calls
        assert len(cat.calls) == exchange
    finally:
        cat.resume.set()
        thread.join(3)
        arb.close()
        receiver.close()
        rig.close()


@pytest.mark.parametrize('arrival', ['first read', 'write'])
def test_arriving_call_stops_gain_before_the_next_command(tmp_path, arrival):
    lane = NS(active=False, hearing=False)

    class Incoming(Register):
        def read(self, command, prefix):
            result = super().read(command, prefix)
            if arrival == 'first read':
                lane.hearing = True
            return result

        def write(self, command):
            super().write(command)
            lane.hearing = self.value > 128

    cat = Incoming()
    rig = NS(cat=cat, receiver_free=True, hold=lambda t: nullcontext(True))
    owner = NS(rig=rig, arbiter=None, lanes={'one': lane}, _idle=lambda: True,
               cfg=NS(resolved_profile=dict(rf_gain_raw_max=255)))
    gain = rfgain.Gain(tmp_path / 'gain.json')
    gain.start()
    receiver = Receiver(owner, gain)
    assert not receiver.adjust(DIAL, rfgain.Reading(-39, -29))
    if arrival == 'first read':
        assert cat.calls == ['FA;', 'RG0;']
    else:
        assert cat.calls[-1].startswith('RG0') and cat.value > 128
        assert gain.pending
        heard = rfgain.Contact()
        heard.add(rfgain.Reading(-10, 0, True))
        gain.contact(DIAL, heard)
        lane.hearing = False
        assert receiver.adjust(DIAL, rfgain.Reading(-26, -17))
        assert cat.value == 128
    receiver.close()
    assert cat.value == 128 and not gain.pending


def test_unavailable_receiver_keeps_recovery_on_close(tmp_path, capsys):
    cat = Register()
    rig = NS(cat=cat, receiver_free=True, hold=lambda t: nullcontext(True))
    owner = NS(rig=rig, arbiter=None, lanes={}, _idle=lambda: True,
               cfg=NS(resolved_profile=dict(rf_gain_raw_max=255)))
    gain = rfgain.Gain(tmp_path / 'gain.json')
    gain.start()
    receiver = Receiver(owner, gain)
    assert receiver.adjust(DIAL, rfgain.Reading(-39, -29))
    rig.receiver_free = False
    receiver.close()
    assert 'NOT PUT BACK' in capsys.readouterr().out
    recovered = rfgain.Gain(gain.path)
    assert recovered.pending
    recovered.start(receiver.radio)
    assert cat.value == 128 and not recovered.pending


@pytest.mark.parametrize('signal', ['receiving', 'kiss_receiving', 'narrow', 'incoming_pending'])
def test_vara_channel_evidence_before_contact(signal):
    from hfmodem.station.link import KestrelLink

    wire = NS(receiving=False, kiss_receiving=False, narrow=False)
    wire.channel_active = lambda width: width == 500 and wire.narrow
    modem = NS(incoming_pending=False)
    link = KestrelLink.__new__(KestrelLink)
    link.runtime = NS(transport=wire, owner=NS(modem=modem))
    assert not link.hearing
    setattr(modem if signal == 'incoming_pending' else wire, signal, True)
    assert link.hearing


def test_retry_dial_only_for_a_step(tmp_path):
    class LostDial(Register):
        def freq(self):
            value = super().freq()
            if len(self.calls) == 1:
                raise rfgain.RigError('frequency reply lost')
            return value

    cat = LostDial()
    rig = NS(cat=cat, receiver_free=True, hold=lambda t: nullcontext(True), dial_read=None)
    owner = NS(rig=rig, arbiter=None, lanes={}, _idle=lambda: True,
               cfg=NS(resolved_profile=dict(rf_gain_raw_max=255)))
    gain = rfgain.Gain(tmp_path / 'gain.json')
    gain.start()
    receiver = Receiver(owner, gain)
    receiver.poll()
    assert receiver.adjust(DIAL, rfgain.Reading(-26, -17))
    assert not cat.calls
    assert receiver.adjust(DIAL, rfgain.Reading(-36, -23))
    assert cat.calls[:3] == ['FA;', 'FA;', 'RG0;']
    receiver.close()
    assert cat.value == 128


def test_station_burst_and_occupancy_evidence():
    from hfmodem.besra.station_runtime import StationArdopModem
    from hfmodem.station.link import BesraLink, GoshawkLink, OspreyLink, RprLink

    ardop = BesraLink.__new__(BesraLink)
    ardop.modem = StationArdopModem.__new__(StationArdopModem)
    ardop.modem.core = NS(_burst=NS(busy=True))
    assert ardop.hearing
    ardop.modem.core._burst = None
    assert not ardop.hearing
    mercury = OspreyLink.__new__(OspreyLink)
    mercury.runtime = NS(state=NS(arriving=True))
    assert mercury.hearing
    data = GoshawkLink.__new__(GoshawkLink)
    data.runtime, data.modem = None, NS(arriving=False, others_on=True)
    assert data.hearing
    rpr = RprLink.__new__(RprLink)
    rpr.receiver, rpr.access = NS(held=True), NS(clear=lambda: True)
    assert rpr.hearing
    rpr.receiver.held = False
    assert not rpr.hearing
    rpr.access.clear = lambda: False
    assert rpr.hearing


def test_receiver_noise_is_no_mercury_burst():
    from hfmodem.osprey.station_runtime import MercuryRuntime
    from hfmodem.station.link import OspreyLink

    def release_if(idle, *, peer_closed=None):
        assert idle()
        assert peer_closed is None

    mercury = OspreyLink.__new__(OspreyLink)
    contact = NS(receive_boundary=(0, 0), release_if=release_if)
    mercury.runtime = runtime = MercuryRuntime(None, contact=contact)
    runtime.state.listening = True
    noise = np.random.default_rng(1).normal(0, .01, 96000)
    for at in range(0, len(noise), 4800):
        runtime.step(at, noise[at:at+4800])
        assert not mercury.hearing
    assert len(runtime._samples)


def listening(tmp_path):
    cat = Register()
    rig = NS(cat=cat, receiver_free=True, hold=lambda until: nullcontext(True), keyed=False,
             dial_read=(0, DIAL))
    station = NS(rig=rig, arbiter=None, lanes={}, _idle=lambda: True,
                 cfg=NS(resolved_profile=dict(rf_gain_raw_max=255), declared_power_w=None,
                        profile=Unregulated(because='offline test'), control=Control.LOCAL))
    gain = rfgain.Gain(tmp_path / 'gain.json')
    gain.start()
    station._receiver = Receiver(station, gain)
    return station


@pytest.mark.parametrize('guard', ['hearing', 'active', 'contact', None])
def test_clipped_carrier_yields_to_calls(tmp_path, guard):
    st = listening(tmp_path)
    st.lanes['one'] = NS(hearing=guard == 'hearing', active=guard == 'active')
    rec = st._receiver
    if guard == 'contact':
        rec.arbiter = NS(contact='one', idle=True, last_contact_protocol='one')
    for i in range(3):
        rec.push(NS(n0=i*48000, samples=np.sin(2*np.pi*1200*np.arange(48000)/48000)))
        rec.poll()
    assert st.rig.cat.value == (102 if guard is None else 128)
    if guard:
        assert not st.rig.cat.calls


def pactor_input(st, samples):
    from hfmodem.core.audio import StreamChunk
    from hfmodem.shrike.station_io import StationInput
    from hfmodem.station.link import ShrikeLink
    from hfmodem.tests.shrike.test_station_io import Capture

    st.audio = Capture()
    link = st.lanes['pactor'] = ShrikeLink(st)
    port = StationInput(link)
    link.runtime = NS(_port=port, failure=None, active=False)
    port.feed(StreamChunk(0, samples, (), ()))
    return port


@pytest.mark.parametrize('variant', ['normal', 'longpath', 'robust'])
def test_first_pactor_tones_hold_gain_before_an_address(tmp_path, variant):
    from hfmodem.shrike import onair, pactor1

    st = listening(tmp_path)
    signal = pactor1.connect_signal('N0CALL', variant=variant, lead_s=0)
    port = pactor_input(st, np.concatenate([signal, np.zeros(48000)]))
    assert onair._await_call(port, 'N0CALL', .25) is None
    assert st._receiver.hearing()
    assert not st._receiver.adjust(DIAL, rfgain.Reading(-10, 0, True))
    assert not st.rig.cat.calls
    assert onair._await_call(port, 'N0CALL', 1.75) is None
    assert not st._receiver.hearing()


@pytest.mark.parametrize('signal', ['noise', 'carrier'])
def test_pactor_idle_does_not_hold_gain(tmp_path, signal):
    from hfmodem.shrike import onair

    st = listening(tmp_path)
    samples = np.random.default_rng(3).normal(0, .01, 48000)
    if signal == 'carrier':
        samples += np.sin(2*np.pi*1400*np.arange(48000)/48000)
    port = pactor_input(st, samples)
    assert onair._await_call(port, 'N0CALL', 1.) is None
    assert not st._receiver.hearing()


def test_pactor_calls_with_gain_due_midway(tmp_path):
    from scipy.signal import butter, sosfilt
    from hfmodem.shrike import onair, p1rx
    from hfmodem.tests.shrike.test_p1rx import _connect_audio, KE5YTA_ADDR, KE5YTA_RED

    fs = p1rx.FS
    burst = _connect_audio(KE5YTA_ADDR, KE5YTA_RED)
    rng = np.random.default_rng(4)
    band = butter(6, [300, 2700], 'bandpass', fs=fs, output='sos')
    mid = len(burst) // 2
    results = {}
    stepped = []
    for snr in (10, 3, 0, -3):
        off, due = [], []
        for i in range(12):
            noise = sosfilt(band, rng.normal(size=len(burst)))
            noise *= .11 / np.sqrt(2) / noise.std() / 10**(snr/20)
            samples = burst + noise
            rng.normal(size=2*fs)  # Two seconds between calls.
            st = listening(tmp_path / f'{snr}-{i}')
            port = pactor_input(st, samples[mid-fs//2:mid])
            assert onair._await_call(port, 'KE5YTA', .5) is None
            st._receiver.adjust(DIAL, rfgain.Reading(-39, -29))
            heard = samples.copy()
            if st.rig.cat.value > 128:
                stepped.append((snr, i))
                heard[mid:] *= 2
            off.append(p1rx.decode_connect(samples.astype(np.float32)) is not None)
            due.append(p1rx.decode_connect((heard * .3).astype(np.float32)) is not None)
        print(snr, sum(off), sum(due))
        results[snr] = off, due
    assert all(any(off) and due == off for off, due in results.values())
    assert not stepped


@pytest.mark.parametrize('enabled', [True, False])
def test_ardop_leader_before_a_frame(tmp_path, enabled):
    from hfmodem.station.link import BesraLink
    from hfmodem.tests.besra.test_station_runtime import conreq_audio, feed, wait_for

    st = listening(tmp_path)
    st.audio = NS(samples=0)
    if not enabled:
        st._receiver = None
    link = st.lanes['ardop'] = BesraLink(st)
    try:
        link.modem.set_burst(False)
        feed(link, conreq_audio()[:14400])
        def collected():
            link.poll()
            return not link._decoder._pending
        wait_for(collected)
        assert link.hearing == enabled and not link.active
        if enabled:
            assert not st._receiver.adjust(DIAL, rfgain.Reading(-10, 0, True))
            assert not st.rig.cat.calls
        link._reset_decoder(st.audio.samples)
        assert not link.hearing
    finally:
        link.stop()


def test_sabir_open_burst(tmp_path):
    from hfmodem.sabir import monitor, offair
    from hfmodem.sabir.arq import wire
    from hfmodem.sabir.floor.mfsk import FloorModem
    from hfmodem.station.link import SabirLink

    sabir = SabirLink(listening(tmp_path))
    sabir.air.seg.push(np.zeros(8 * monitor.SEG_FRAME))
    assert not sabir.hearing
    call = wire.Control.connect(1, wire.capabilities(range(3, 8), wire.FASTCTL),
                                'K1ABC', destination='N0CALL')
    burst = offair.to_real(FloorModem().transmit(call.pack()))
    sabir.air.seg.push(burst[:len(burst)//2])
    assert sabir.hearing
    sabir.air.seg.flush()
    assert not sabir.hearing


def test_aether_frame_in_progress():
    from hfmodem.kite.receiver import Receiver as AetherReceiver
    from hfmodem.station.link import AetherLink
    from hfmodem.tests.kite.modulator import KINDS, tone_wave

    aether = AetherLink.__new__(AetherLink)
    rx = AetherReceiver(48000)
    aether.runtime = NS(_receiver=rx)
    samples = tone_wave(KINDS['tone-24'], bytes(24))
    rx.take(samples[:len(samples)//2])
    assert aether.hearing
    rx.take(np.zeros(len(samples), complex))
    assert not aether.hearing


@pytest.mark.parametrize('variant', ['normal', 'robust'])
def test_pactor_address_keeps_gain_held_until_contact(tmp_path, variant):
    from hfmodem.shrike import onair, pactor1

    st = listening(tmp_path)
    port = pactor_input(st, pactor1.connect_signal('N0CALL', variant=variant))
    assert onair._await_call(port, 'N0CALL', 1.5) is not None
    assert st._receiver.hearing()


def test_pactor_standby_without_gain(tmp_path):
    from hfmodem.shrike import onair, pactor1

    st = listening(tmp_path)
    st._receiver = None
    port = pactor_input(st, pactor1.connect_signal('N0CALL'))
    assert onair._await_call(port, 'N0CALL', 1.5) is not None
    assert not st.lanes['pactor'].hearing


@pytest.mark.parametrize('kind', ['fsk', 'connect', 'callb'])
def test_pactor_monitor_counts_recent_events(tmp_path, monkeypatch, kind):
    from hfmodem.shrike import rxfront
    from hfmodem.station.link import ShrikeLink

    lane = ShrikeLink(listening(tmp_path))
    event = NS(t=1.9, kind=kind)
    monkeypatch.setattr(rxfront, 'decode_events', lambda samples: iter([event]))
    assert lane.decode(np.zeros(2*48000)) == [event]
    assert lane.hearing
    lane.decode(np.zeros(4*48000))
    assert not lane.hearing
