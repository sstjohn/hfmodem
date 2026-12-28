# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""CAT PTT for any radio Hamlib drives, under the supervised receipt and OFF scheduler.

A daemon already answering at the configured address is used as it is. Where none
answers and the station file names the CAT port and Hamlib model, the helper runs
its own there, so the radio is taken down when either process dies. Hamlib keys by
command, or by RTS or DTR where the keying line is on the CAT port itself.
"""
import re
import socket
import subprocess
import sys
import time

from hfhost import executables

from . import claim, native
from .cat import RigctldCat
from .config import line_conf
from .ptt import drop_rts
from .rig import RigError
from .x6100_pc import OFF_S, X6100PcCat, recover

LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')
#: Hamlib's names for keying by command; the second keys a radio's data input.
_MICDATA = ('RIG_MICDATA', 'RIGMICDATA')
_ONE_SHOT_S = 2.5


def _listening(host, port):
    try:
        with socket.create_connection((host, port), 1.0):
            return True
    except OSError:
        return False


class GenericCat(X6100PcCat):
    label = 'CAT'
    #: Opening the port again and asking the radio once more takes longer than the X6100's one write.
    fatal_cleanup_budget_s = X6100PcCat.fatal_cleanup_budget_s + _ONE_SHOT_S

    def __init__(self, host, port, **kwargs):
        super().__init__(f"{host}:{port}", **kwargs)
        self.host, self.port = host, port
        self.model, self.cat_port = self.profile.get('model'), self.profile.get('cat_port')
        #: 'RTS' or 'DTR' where Hamlib keys a line of the CAT port; None keys by command.
        kind = self.profile.get('ptt_type')
        self.line = kind if kind in ('RTS', 'DTR') else None
        self.external_daemon = True

    @property
    def _reachable(self):
        """Whether this computer can open the radio's port without the daemon."""
        return bool(self.model and self.cat_port and self.host in LOCAL_HOSTS)

    def open(self):
        if self._helper is None and not self._reachable and not _listening(self.host, self.port):
            missing = ' and '.join(key for key in ('model', 'cat_port') if not self.profile.get(key))
            raise RigError(f'no rigctld answers at {self.host}:{self.port}. Start one there' + (
                f', or set {missing} in [rig.profiles.generic] and hfmodem runs its own'
                if missing and self.host in LOCAL_HOSTS else ''))
        return super().open()

    def _check_endpoint(self):
        self.external_daemon = not self._reachable or _listening(self.host, self.port)
        self.endpoint = f'{self.host}:{self.port}' if self.external_daemon else self.cat_port
        self._line.port = self.endpoint

    def _conf(self):
        return line_conf(self.line, self.profile.get('cat_lines', {}))

    def _helper_config(self):
        shared = dict(port=self.port, endpoint=self.endpoint, maximum=max(self.limits), label=self.label)
        if self._reachable:
            shared['last_off'] = dict(endpoint=self.cat_port, baud=self.baud, line=self.line, argv=self._off_argv())
        if self.external_daemon:
            return dict(shared, external=True, host=self.host, recoverable=self._reachable)
        program = executables.executable_path('rigctld')
        if not program:
            raise RigError('rigctld was not found. Install Hamlib, or start rigctld and name it in [rig] host and port.')
        return dict(shared, argv=native.owned_rigctld_argv(
            program, self.model, self.endpoint, self.baud, self.port, self._conf()))

    def session_warning(self):
        settle, turn = self.profile['settle'], self.profile['tr_switch_s']
        how = (f'{self.line} of the CAT port, keyed by Hamlib' if self.line else 'CAT PTT') + f' through {self.endpoint}'
        measured = self.profile.get('calibration_status') == 'MEASURED'
        return (f'{how}; key-down to audio {settle * 1000:g} ms, transmit to receive {turn * 1000:g} ms'
                + ('.' if measured else ', not measured on this radio (console rig bench measures them).')
                + (' Keep this rigctld for this station alone.' if self.external_daemon else '')
                + ' Closing the port does not unkey the radio.')

    def sole_ptt_owner(self, notes):
        if not self._ready.is_set() or self.failure or self._closing:
            notes.append('CAT helper ownership unavailable')
            return False
        reply = self.get_conf('ptt_type', _arming=True)
        values = re.findall(r'(?m)^ptt_type=([^\r\n]*)$', reply)
        kind = values[0].strip().upper() if len(values) == 1 else ''
        wanted = (self.line,) if self.line else ('RIG', *_MICDATA)
        if kind not in wanted:
            raise RigError(f'CAT PTT requires rigctld with ptt_type={wanted[0]}; this one has {kind or "no answer"}. '
                           + self._remedy(kind))
        self.on_code = 3 if kind in _MICDATA else 1
        notes.append('operator-managed rigctld reserved for this station; exclusive ownership and RF state unverified'
                     if self.external_daemon else
                     f'hfmodem runs rigctld for {self.endpoint}, ptt_type={kind}')
        return True

    def _remedy(self, kind):
        if self.external_daemon:
            return ('Stop it, and hfmodem runs its own.' if self._reachable else
                    f'Start it with --set-conf=ptt_type={self.line or "RIG"}.')
        if self.line:
            return f'Hamlib does not key this radio by {self.line} of its CAT port: set [rig.ptt] backend = "cat".'
        if kind in ('RTS', 'DTR'):
            return (f'Hamlib keys this radio by {kind}: set [rig.ptt] backend = "rts", line = "{kind.lower()}" '
                    f'and port = "{self.endpoint}".')
        return 'Hamlib has no CAT key command for this radio: set [rig.ptt] line = "rts" or "dtr" and its port.'

    def _recover(self, deadline):
        # The parent reaches this only after its helper has exited.
        if not self.external_daemon:
            return recover(self._daemon, self.endpoint, self.baud, deadline=deadline, last_off=self._last_off)
        # Windows takes two seconds to refuse a connection, so a daemon that is gone gets the short look alone.
        if not self._reachable or _listening(self.host, self.port):
            cat = RigctldCat(self.host, self.port)
            try:
                with cat._connect(deadline) as sock:
                    cat._wire(sock, 'T 0', min(deadline, time.monotonic() + OFF_S))
                return 'daemon accepted recovery OFF; RF unknown'
            except (OSError, UnicodeError, RigError) as exc:
                if not self._reachable or _listening(self.host, self.port):
                    raise RigError(f'OFF unavailable: {exc}') from exc
        return recover(None, self.cat_port, self.baud, deadline=deadline, last_off=self._last_off)

    def _off_argv(self):
        program = None if self.line else executables.executable_path('rigctl')
        if not program:
            return None
        conf = self._conf()
        return [program, '-m', str(self.model), '-r', self.cat_port, '-s', str(self.baud),
                *(['--set-conf=' + conf] if conf else []), 'T', '0']

    def _last_off(self, endpoint, baud):
        return last_off(endpoint, self.line, self._off_argv(), claim_fd=self.claim_fd, log=self.warning)


def last_off(endpoint, line, argv, *, claim_fd, log):
    """The radio's port is free and nothing answers for it: take the key down from here."""
    if line:
        if drop_rts(endpoint, log):
            return f'RTS and DTR of {endpoint} read low'
        raise RigError(f'OFF unavailable: {endpoint} did not read low')
    if not argv:
        raise RigError('OFF unavailable: rigctl was not found')
    try:
        child = native.spawn_native(argv, claim_fd=claim_fd)
    except claim.ClaimError as exc:
        raise RigError(f'OFF unavailable: {exc}') from exc
    try:
        _, error = child._process.communicate(timeout=_ONE_SHOT_S)
    except subprocess.TimeoutExpired:
        child.kill()
        raise RigError('OFF unavailable: the radio did not answer') from None
    if child._process.returncode:
        raise RigError(f'OFF unavailable: {error.decode(errors="replace").strip()}')
    return 'rigctl sent recovery OFF; RF unknown'


def orphaned_off(config, address, *, claim_fd):
    """The helper's own last OFF, where the process it served and the daemon are both gone."""
    last = config['last_off']
    if config.get('external') and _listening(*address):
        return
    print(recover(None, last['endpoint'], last['baud'], last_off=lambda endpoint, baud: last_off(
        endpoint, last['line'], last['argv'], claim_fd=claim_fd, log=lambda line: None)), file=sys.stderr)
