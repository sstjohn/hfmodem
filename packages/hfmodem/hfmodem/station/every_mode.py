# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Several of the station's modems as one, for a WMHI host that takes a call in any mode.

Every modem hears the channel at once. The station's arbiter gives the channel to the
first that answers, and the others rest until its contact is over.
"""
from __future__ import annotations

import logging
import threading

from hfmodem.kestrel.host.modem_core import ModemCore, ModemObserver

from . import wmhi

_LOG = logging.getLogger(__name__)


class _Ear(ModemObserver):
    """What one of the modems reports, with its name."""

    def __init__(self, together, mode):
        self._together, self._mode = together, mode

    def modem_connected(self, src, dst, bw):
        self._together._connected(self._mode, src, dst, bw)

    def modem_disconnected(self):
        self._together._disconnected(self._mode)

    def modem_pending(self, cancel=False):
        self._together._pended(self._mode, cancel)

    def modem_busy(self, on):
        self._together._heard(self._mode, on)

    def modem_over(self, *how):
        self._together._pass(self._mode, 'modem_over', *how)

    def modem_data_received(self, blob):
        self._together._pass(self._mode, 'modem_data_received', blob)

    def modem_buffer(self, nbytes):
        self._together._pass(self._mode, 'modem_buffer', nbytes)

    def modem_ptt(self, on):
        self._together._pass(self._mode, 'modem_ptt', on)

    def modem_warning(self, message):
        self._together.observer.modem_warning(f'{self._mode}: {message}')


class EveryMode(ModemCore):
    """`widths` are each mode's own, and `calls_in` is the mode `connect` uses."""

    def __init__(self, modems, widths, calls_in):
        self.modems, self.widths = dict(modems), widths
        self.calls_in = calls_in if calls_in in self.modems else next(iter(self.modems))
        self.observer = None
        self._lock = threading.RLock()
        self._limits, self._nameless = {}, set()
        self._wanted, self._listening = False, set()
        self._on, self._pending, self._told, self._busy = None, [], False, set()

    def start(self, observer):
        self.observer = observer
        self._each('start', lambda mode, modem: modem.start(_Ear(self, mode)), drop=True)
        if not self.modems:
            raise RuntimeError('no mode could be started')

    def stop(self):
        self._each('stop', lambda mode, modem: modem.stop())

    def _each(self, doing, how, drop=False):
        for mode, modem in list(self.modems.items()):
            try:
                how(mode, modem)
            except Exception as error:  # noqa: BLE001 -- one mode's trouble leaves the others working
                _LOG.warning('WMHI: %s did not %s: %s', mode, doing, error)
                if drop:
                    self._drop(mode)

    def _drop(self, mode):
        """Do without a mode that failed until the host attaches again."""
        modem = self.modems.pop(mode)
        self._limits.pop(mode, None)
        self._listening.discard(mode)
        self._pended(mode, True)
        self._heard(mode, False)
        try:
            modem.stop()
        except Exception as error:  # noqa: BLE001 -- it had failed already
            _LOG.warning('WMHI: %s did not stop: %s', mode, error)

    # -- what the host sets

    def call_in(self, mode):
        if mode not in self.modems:
            raise ValueError(f'{mode} is not one of this port\'s modes')
        self.calls_in = mode

    def set_mycall(self, calls):
        """A mode that cannot name the station so neither answers nor calls."""
        self._nameless = set()
        for mode, modem in self.modems.items():
            try:
                modem.set_mycall(calls)
            except (OSError, RuntimeError, ValueError) as error:
                _LOG.warning('WMHI: %s cannot use %s: %s', mode, ' '.join(calls), error)
                self._nameless.add(mode)
        if len(self._nameless) == len(self.modems):
            raise ValueError('no mode can use these calls')
        self._relisten()

    def set_bandwidth(self, bw):
        """Each mode's widest up to `bw`, and narrower callers; a mode with none neither answers nor calls."""
        self._limits = {}
        for mode, modem in list(self.modems.items()):
            fits = [width for width in self.widths[mode] if width <= int(bw)]
            if fits:
                width = str(max(fits))
                narrower = {'answer_max': width} if getattr(modem, 'answers_any_width', False) else {}
                try:
                    modem.set_bandwidth(width, **narrower)
                except (OSError, RuntimeError) as error:
                    _LOG.warning('WMHI: %s did not take its width: %s', mode, error)
                    self._drop(mode)
                else:
                    self._limits[mode] = max(fits)
        self._relisten()

    def set_listen(self, on):
        self._wanted = on
        self._relisten()

    def _relisten(self):
        wanted = {mode for mode in self._limits if mode not in self._nameless} if self._wanted else set()
        for mode in wanted ^ self._listening:
            try:
                self.modems[mode].set_listen(mode in wanted)
            except (OSError, RuntimeError) as error:
                _LOG.warning('WMHI: %s did not turn its answering %s: %s',
                             mode, 'on' if mode in wanted else 'off', error)
                self._drop(mode)
        self._listening = wanted & self.modems.keys()
        if not self.modems:
            raise RuntimeError('every mode has failed')

    def set_cwid(self, on):
        for modem in self.modems.values():
            if hasattr(modem, 'set_cwid'):
                modem.set_cwid(on)

    def request_heartbeat(self, reply):
        """The port is alive while any of its modes is."""
        first = threading.Lock()
        for modem in self.modems.values():
            modem.request_heartbeat(lambda: first.acquire(blocking=False) and reply())

    # -- the one call or link

    def connect(self, src, dst, vias=None):
        mode = self.calls_in
        if mode in self._nameless or mode not in self._limits:
            raise ValueError(f'{mode} cannot call at this width, or from this call')
        with self._lock:
            if self._on is not None:
                raise ValueError(f'{self._on} has the station')
            self._on = mode
        try:
            self.modems[mode].connect(src, dst)
        except BaseException:
            self._on = None
            raise

    @property
    def _modem(self):
        return self.modems.get(self._on)

    @property
    def connected(self):
        modem = self._modem
        return modem is not None and modem.connected

    @property
    def unacknowledged(self):
        modem = self._modem
        return modem.unacknowledged if modem is not None else 0

    @property
    def room(self):
        modem = self._modem
        return getattr(modem, 'room', wmhi.WAITING_LIMIT) if modem is not None else 0

    def transmit(self, blob):
        modem = self._modem
        if modem is None:
            raise ValueError('no link is up')
        getattr(modem, 'reply', modem.transmit)(blob)

    def disconnect(self):
        if (modem := self._modem) is not None:
            modem.disconnect()

    def hang_up(self):
        if (modem := self._modem) is not None:
            getattr(modem, 'hang_up', modem.disconnect)()

    def abort(self):
        with self._lock:
            modes = [self._on] if self._on is not None else list(self._pending)
            self._pending.clear()
            self._told = False
        for mode in modes:
            self.modems[mode].abort()

    @property
    def abort_with_completion(self):
        mode, modem = self._on, self._modem
        told = getattr(modem, 'abort_with_completion', None)
        if told is None:
            return None

        def abort(completed):
            def over():
                with self._lock:
                    if self._on == mode:
                        self._on = None
                completed()
            told(over)
        return abort

    # -- what the modems report, from their own threads

    def _pended(self, mode, cancel):
        with self._lock:
            if cancel == (mode in self._pending):
                (self._pending.remove if cancel else self._pending.append)(mode)
                self._tell_pending()

    def _tell_pending(self):
        """The host hears of one call, however many modes think it theirs."""
        pending = self._on is None and bool(self._pending)
        if pending != self._told:
            self._told = pending
            if pending:
                self.observer.modem_mode(self._pending[0])
            self.observer.modem_pending(not pending)

    def _connected(self, mode, src, dst, bw):
        with self._lock:
            if ours := self._on in (None, mode):
                self._on, self._told = mode, False
                self._pending.clear()
                self.observer.modem_mode(mode)
                self.observer.modem_connected(src, dst, bw or str(self._limits[mode]))
        if not ours:
            _LOG.warning('WMHI: %s connected while %s has the station', mode, self._on)
            self.modems[mode].abort()

    def _disconnected(self, mode):
        with self._lock:
            if mode != self._on:
                return self._pended(mode, True)
            self._on = None
            self.observer.modem_disconnected()
            self._tell_pending()

    def _pass(self, mode, name, *args):
        with self._lock:
            if mode == self._on:
                getattr(self.observer, name)(*args)

    def _heard(self, mode, on):
        with self._lock:
            before = bool(self._busy)
            (self._busy.add if on else self._busy.discard)(mode)
            if bool(self._busy) != before:
                self.observer.modem_busy(on)


class _Within:
    """Stands for a host in front of one modem while the other modems are taken."""

    def __init__(self, run):
        self.run = run

    def close(self):
        pass

    def ensure_retired(self, *, deadline=None):
        pass


class Servers:
    """The modes' own servers, lent together or not at all. `find()` gives those running now."""

    def __init__(self, find):
        self._find, self._lent = find, []

    def lend(self):
        for server in self._find():
            if not getattr(server, 'serving', True):
                continue
            if not server.lend():
                self.take_back()
                return False
            self._lent.append(server)
        return bool(self._lent)

    def take_back(self):
        while self._lent:
            self._lent.pop().take_back()


def serve_all(find, calls_in):
    """`serve` for a host in front of every mode of `find()`: name to (its own `serve`, its `Profile`)."""
    def serve(make):
        found = find()
        widths = {mode: profile.widths for mode, (_, profile) in found.items()}

        def take(modes, modems):
            if not modes:
                host = make(EveryMode(modems, widths, calls_in))
                host.run()
                return host.ensure_retired()
            mode, *rest = modes
            taken = False

            def within(modem):
                nonlocal taken
                taken = True
                return _Within(lambda: take(rest, {**modems, mode: modem}))
            try:
                found[mode][0](within)
            except Exception as error:  # noqa: BLE001 -- one mode's trouble leaves the others working
                if taken:
                    raise
                _LOG.warning('WMHI: %s is left out: %s', mode, error)
                take(rest, modems)
        take(list(found), {})
    return serve


def profile(profiles):
    """What CAPABILITIES says of the modems together."""
    profiles = list(profiles)
    features = {feature for each in profiles for feature in each.features}
    return wmhi.Profile('hfmodem', tuple(sorted({width for each in profiles for width in each.widths})),
                        (*sorted(features), 'MODES'))
