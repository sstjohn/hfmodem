# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Two stations with real card, arbiter and rig code, and a pretend sound card, radio
and path between them, on the wall clock."""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np

from hfmodem.core import config
from hfmodem.core.audio import StationAudio
from hfmodem.core.regulatory import Control, Emission
from hfmodem.core.rig import Cat, Rig
from hfmodem.lanner.arqhost import SitorHost
from hfmodem.station.arbiter import Identity, TxArbiter
from hfmodem.station.link import SitorLink
from hfmodem.tests.core.fakerig import FakePtt, FakeRigctld
from hfmodem.tests.core.test_link import BENCH, _repo

FS = 48000
N = 128


class Card:
    """What sounddevice would hand out: a stream whose blocks come three at a time."""

    active = False

    def __init__(self, *, in_ms: float, out_ms: float, codec_ms: float, **kw) -> None:
        self.inp, self.out, self.codec = (round(ms * FS / 1000) for ms in (in_ms, out_ms, codec_ms))
        self.latency = (in_ms / 1000, out_ms / 1000)
        self.device = (0, 0)

    def __call__(self, *, callback, **kw):
        self.callback = callback
        return self

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    close = abort = stop


class Radio(FakePtt):
    """RF follows the keying line up after ``rise``, and the receiver is back ``fall``
    after it drops."""

    def __init__(self, rise_ms: float, fall_ms: float) -> None:
        super().__init__()
        self.rise, self.fall = rise_ms / 1000, fall_ms / 1000
        self.keyed: list[list[float]] = []

    def assert_(self, on: bool) -> None:
        was = self.line
        super().assert_(on)
        now = time.monotonic()
        if self.line and not was:
            self.keyed.append([now, np.inf])
        elif was and not self.line:
            self.keyed[-1][1] = now

    def gate(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """When it is sending and when it is deaf."""
        rf, deaf = np.zeros(t.shape, bool), np.zeros(t.shape, bool)
        for up, down in self.keyed[-3:]:
            rf |= (t >= up + self.rise) & (t < down)
            deaf |= (t >= up) & (t < down + self.fall)
        return rf, deaf


class Station:
    def __init__(self, card: Card, radio: Radio, addresses, *, settle_ms=40.0, id_s=600.0, **options) -> None:
        self.card, self.radio = card, radio
        self.bursts: list[list[float]] = []             # when audio reached the transmitter
        fake = FakeRigctld(ptt_type="None", delay=0.01)
        fake.ptt_line = radio
        self._fake = fake
        self.rig = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=radio, profile=BENCH,
                       control=Control.LOCAL, mycall="N0CALL", transmit=True)
        self.rig.arm(prove_ptt=False)
        cfg = config.load(_repo() / "examples" / "station.toml")
        self.cfg = replace(
            cfg, rig=replace(cfg.rig, ptt=replace(cfg.rig.ptt, settle_s=settle_ms / 1000)),
            protocols={"sitor": config.ProtocolConfig(enabled=True, host="sitor", port=0, addresses=addresses,
                                                      options=options)})
        self.audio = StationAudio(input_device=0, output_device=0, tx_latency_n=card.codec)
        self.arbiter = TxArbiter(self.audio, self.rig, identity=Identity("N0CALL", interval_s=id_s))
        self.link = SitorLink(self)
        self.lanes = {"sitor": self.link}
        self.audio.subscribe(self.link.lane)
        self.arbiter.active_protocols = lambda: ("sitor",) if self.link.active else ()
        self.host = SitorHost(self.link.modem, port=0)

    def __call__(self, line: str) -> None:
        answer = self.host.command(line)
        assert answer.startswith("OK"), answer

    @property
    def text(self) -> str:
        return "".join(ln[3:].replace("\\r", "").replace("\\n", "\n")
                       for ln in list(self.host.log) if ln.startswith("RX "))

    def leads(self) -> np.ndarray:
        """For each burst, how long PTT was up before its audio and stayed up after."""
        return np.array([min(((first - up, down - last) for up, down in self.radio.keyed),
                             key=lambda gap: abs(gap[0]) + abs(gap[1])) for first, last in self.bursts])

    def close(self) -> None:
        self.link.stop()
        self.audio.close()
        self.rig.close()
        self._fake.close()


class Path:
    """Runs both cards. ``delay_ms`` is one way, ``snr`` in 3 kHz."""

    def __init__(self, a: Station, b: Station, *, delay_ms: float = 3.0, snr: float | None = 20.0) -> None:
        self.stations = a, b
        self.delay = round(delay_ms * FS / 1000)
        self.sigma = 0.0 if snr is None else 10 ** (-snr / 20) * np.sqrt(FS / 2 / 3000)
        self.rng = np.random.default_rng(1)
        self.air = [np.zeros(1 << 16), np.zeros(1 << 16)]
        self.halt = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="air")

    def __enter__(self) -> Path:
        import sys
        self._saved = sys.modules.get("sounddevice")
        for s in self.stations:
            sys.modules["sounddevice"] = NS(Stream=s.card, query_devices=lambda *a: {"hostapi": 0},
                                            query_hostapis=lambda *a: {"name": "pretend"})
            opening = threading.Thread(target=s.audio.open)
            opening.start()
            while not s.card.active:
                time.sleep(0.001)
            if s is self.stations[0]:
                first = opening
        self._thread.start()
        first.join()
        opening.join()
        for s in self.stations:
            s.link.start()
            threading.Thread(target=self._identify, args=(s,), daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        import sys
        for s in self.stations:
            s.close()
        self.halt.set()
        self._thread.join()
        sys.modules["sounddevice"] = self._saved
        if self._saved is None:
            del sys.modules["sounddevice"]

    def _run(self) -> None:
        t0 = time.monotonic()
        at = 0
        while not self.halt.is_set():
            time.sleep(max(0.0, t0 + (at + 3 * N) / FS - time.monotonic()))
            for start in (at, at + N, at + 2 * N):
                for k, s in enumerate(self.stations):
                    self._block(k, s, start, t0)
            at += 3 * N

    def _identify(self, s: Station) -> None:
        """The part of the station's tick that sends the CW callsign when it is due."""
        while not self.halt.wait(0.05):
            if s.arbiter.identity.due:
                s.arbiter.identify_if_free(Emission(s.rig.dial(), 1470, 1530, technique="cw"))

    def _block(self, k: int, s: Station, at: int, t0: float) -> None:
        """One callback: what the converter took in ``card.inp`` ago, what it puts out
        ``card.out`` from now."""
        heard = at + np.arange(N) - s.card.inp
        t = t0 + heard / FS
        far = self.air[1 - k]
        then = heard - self.delay
        rf, _ = self.stations[1 - k].radio.gate(t0 + then / FS)
        x = np.where((then >= 0) & rf, far[then % len(far)], 0.0) / 0.35 + self.rng.normal(0, self.sigma, N)
        x[s.radio.gate(t)[1]] = 0.0
        out = np.zeros((N, 1), np.float32)
        s.card.callback((0.05 * x[:, None]).astype(np.float32), out, N,
                        NS(currentTime=time.monotonic(), inputBufferAdcTime=t[0],
                           outputBufferDacTime=t0 + (at + s.card.out) / FS), None)
        leaves = at + s.card.out + s.card.codec + np.arange(N)
        self.air[k][leaves % len(self.air[k])] = out[:, 0]
        loud = leaves[np.abs(out[:, 0]) > 1e-3]
        if len(loud):
            first, last = t0 + loud[0] / FS, t0 + loud[-1] / FS
            if s.bursts and first - s.bursts[-1][1] < 0.01:
                s.bursts[-1][1] = last
            else:
                s.bursts.append([first, last])
