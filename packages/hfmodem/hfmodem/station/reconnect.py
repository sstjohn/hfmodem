# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Carry a contact over a short loss of the radio's USB connection.

The keying line, CAT and the sound card go and come back together. While they are
away the rig is retired, as after any unconfirmed unkey, and nothing keys. It is
used again only once the same devices are back, the line reads low, the radio says
it receives, and dial, mode and output volume are what they were.
"""
import os
import threading
import time

from hfmodem.core import devices, quiet, usb, volume
from hfmodem.core.audio import AudioError, BurstInvalidated
from hfmodem.core.band import QSY_TOLERANCE_HZ
from hfmodem.core.ptt import PttError
from hfmodem.core.rig import ADRIFT_S, RigError
from hfmodem.core.rigs import RIGS
from hfmodem.station.arbiter import Refused

#: How long the radio may be gone.
AWAY_S = 10.0
#: How long it may then take to answer. rigctld takes about 3 s to reopen its port, 8 s after two drops.
ANSWER_S = 12.0
#: A cable takes its devices away one by one.
TOGETHER_S = 0.5
#: A panic waits no longer than this for the ports of a radio that otherwise looks present.
PRESENT_S = 0.1
SILENT_S = 0.05
POLL_S = 0.2
LEVEL_S = 3.0

GONE = 'The radio\'s USB connection went away. Nothing is sent; waiting up to 10 s for it.'
BACK = 'The radio is back on USB and receiving. Going on.'


class NotBack(Exception):
    pass


def attach(station):
    """A watch on this station's radio, or None where its devices could not be told on their return."""
    cfg, rig = station.cfg, station.rig
    if (os.name != 'posix' or station.replay is not None or station.receive or quiet.on()
            or rig is None or station.arbiter is None or cfg.rig.ptt.backend not in ('rts', 'dtr')):
        return None
    found = Reconnect(station)
    if not found.known:
        return None
    rig.unplugged = found.unplugged
    found.start()
    return found


class Reconnect:
    def __init__(self, station):
        self.station = station
        self.rig, self.audio, self.arbiter = station.rig, station.audio, station.arbiter
        cfg = station.cfg
        self.sound = cfg.audio.input, cfg.audio.output
        self.ports = {path: usb.port(path) for path in
                      (cfg.rig.ptt.port, cfg.resolved_profile.get('cat_port')) if path}
        self.cards = self._cards()
        self.known = bool(cfg.rig.ptt.port) and all(self.ports.values()) and all(self.cards)
        self.level = volume.level(self.sound[1]) if self.known else None
        self.modes = {RIGS.get(cfg.rig.model, {}).get('mode')}
        if self.known:
            try:
                self.modes.add(self.rig.cat.mode_name())
            except (OSError, RigError):
                pass
        self.away = False
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._settled = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name='station-usb', daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        self._settled.set()
        self._thread.join(ADRIFT_S)
        return not self._thread.is_alive()

    def _cards(self):
        return [usb.card(name, kind) for name, kind in zip(self.sound, ('in', 'out'))]

    # -- noticing ----------------------------------------------------------

    def unplugged(self):
        """Every port of the radio has left the computer, not the keying line alone."""
        began = time.monotonic()
        try:
            while here := [path for path in self.ports if usb.port(path) is not None]:
                going = len(here) < len(self.ports) or self.audio.silent_s > SILENT_S
                if time.monotonic() - began >= (TOGETHER_S if going else PRESENT_S):
                    return False
                time.sleep(.02)
        except OSError:
            return False
        return True

    def _seems_present(self):
        return (not self.rig.adrift and self.audio.silent_s < SILENT_S
                and all(map(os.path.exists, self.ports)))

    def explains(self, error=None):
        """Whether the radio's absence is behind a failure just met."""
        if (not self.away and isinstance(error, (Refused, RigError, BurstInvalidated))
                and self._seems_present()):
            return False
        with self._lock:
            if not self.away and not self._stop.is_set() and self.rig.cast_off():
                self._settled.clear()
                self.away = self.audio.away = True
                self._wake.set()
            return self.away

    def wait(self, keep=lambda: True):
        """Wait out the absence. True where the radio came back; False once it is given up or `keep` ends."""
        while not self._settled.wait(.05):
            if not keep():
                return False
        return not self.rig.retired and not self._stop.is_set() and keep()

    # -- the watch ---------------------------------------------------------

    def _run(self):
        noted = time.monotonic()
        while not self._stop.is_set():
            self._wake.wait(POLL_S)
            self._wake.clear()
            if self._stop.is_set():
                return
            # A stat costs nothing. A port held open can outlive its device on macOS, and then the silent card tells.
            if (self.away or self.rig.adrift or not all(map(os.path.exists, self.ports))
                    or self.audio.silent_s > TOGETHER_S) and self.explains():
                self._ride()
            elif time.monotonic() - noted >= LEVEL_S:
                noted = time.monotonic()
                if self.arbiter.contact is None and self.arbiter.idle:
                    self.level = volume.level(self.sound[1]) or self.level

    def _ride(self):
        self.dial, deadline = self.rig.dial_read, time.monotonic() + AWAY_S
        self.station.tell(GONE)
        try:
            with self.arbiter.standby(2) as held:
                if not held:
                    raise NotBack('a transmission did not end')
                while True:
                    try:
                        self._recover(deadline)
                        break
                    except Exception:
                        # A plug that is still moving comes and goes.
                        if time.monotonic() >= deadline or self._stop.is_set() or self._present():
                            raise
        except Exception as exc:  # noqa: BLE001  whatever it was, the radio is not confirmed
            if not self._stop.is_set():
                self._give_up(f'the radio did not come back from its USB drop: {exc}')
        else:
            self.station.tell(BACK)
        finally:
            with self._lock:
                self.away = False
                self._settled.set()

    def _give_up(self, why):
        self.station.tell(why[0].upper() + why[1:] + '.')
        try:
            self.rig.panic_unkey(why)
        except RigError:
            pass    # said already, and the station fails on it

    def _until(self, deadline, ready, why):
        """Ask again until it works, the time is up or the station closes."""
        last = ''
        while not self._stop.is_set():
            try:
                if ready():
                    return
            except (OSError, RigError, PttError, AudioError, SystemExit) as exc:
                last = f' ({exc})'
            if time.monotonic() >= deadline:
                raise NotBack(why + last)
            self._stop.wait(.1)
        raise NotBack('the station is closing')

    def _present(self):
        return all(usb.port(path) == known for path, known in self.ports.items())

    def _recover(self, deadline):
        rig, cat = self.rig, self.rig.cat
        # Whoever still holds the old devices would give the new ones other names.
        if not self.audio.detach():
            raise NotBack('the sound card is still held')
        rig.ptt.release()

        def answers():
            cat.revive(max(.1, deadline - time.monotonic()))
            return bool(cat.freq())

        try:
            cat.revive(1)       # rigctld lets go of a dead port only when asked something
        except (OSError, RigError):
            pass
        cat.close()
        self._until(deadline, self._present, 'its serial ports are not back')
        self._until(deadline, lambda: self._cards() == self.cards, 'its sound card is not back')
        deadline = time.monotonic() + ANSWER_S
        self._until(deadline, lambda: rig.ptt.open() or True, 'its keying line does not open')
        self._until(deadline, answers, 'CAT does not answer')
        if not rig.receiving():
            raise NotBack('it is not confirmed to be receiving')
        dial = cat.freq()
        if self.dial is None or abs(dial - self.dial[1]) > QSY_TOLERANCE_HZ:
            raise NotBack(f'its dial reads {dial} Hz')
        if (mode := cat.mode_name()) not in self.modes:
            raise NotBack(f'its mode reads {mode}')
        self._until(deadline, self._listen, 'its sound card does not deliver')
        self._until(deadline, lambda: volume.restore(self.sound[1], self.level),
                    'its output volume cannot be put back')
        if self._stop.is_set():
            raise NotBack('the station is closing')
        rig.regain()

    def _listen(self):
        try:
            self.audio.attach(lambda: tuple(devices.find_device(name, kind, required=True)
                                            for name, kind in zip(self.sound, ('in', 'out'))))
        except (Exception, SystemExit) as exc:
            self.audio.detach()
            raise AudioError(str(exc)) from exc
        return True
