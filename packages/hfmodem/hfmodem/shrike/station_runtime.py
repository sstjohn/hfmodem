# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A serial PTC owner over the station's native PACTOR sample clock.

The worker owns the parser, ARQ and existing onair driver. The station thread
only hands it indexed capture. Neither this module nor the native producer may
open a card, set a dial, or operate PTT independently of the station arbiter.
This runtime answers Normal, Longpath and Robust calls with PACTOR-1 to PACTOR-4
through POSIX PTYs or authenticated serial-supervisor streams serviced on the
same native owner.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import math
import os
import queue
import re
import tempfile
import threading
import time
from types import SimpleNamespace

from hfmodem.core import claim, config, gil
from hfmodem.core.rigs import resolve_tx_timing
from hfmodem.core.identification import CallIdentity
from hfmodem.core.operations import LeaseTimeout
from hfhost.waits import join, wait_until
from hfmodem.station.arbiter import Refused, longest_burst_s

from . import cipher, spec
from .arq import State, parse_connect_arg
from .station_io import FS, StationInput
from .untaken import UntakenP3


class _AttachmentEnded(ConnectionAbortedError):
    pass


_ANNOUNCEMENT = {1: 0, 2: 1, 3: 3, 4: 2}
"""Status bits 4-5 of the setup packet per MYLevel. Level 2 is the PTC-II
ceiling `--pactor2-only` keys: bits45=1, 0x6A9 into P2, never P3 or P4.
Level 3 offers both, and the callee answers with the level they share: 0x59A
into P3, or 0x6A9 into P2 from a callee capped there (stock reference facts (12-12) §3).
Level 4 announces 0x21: a callee with PACTOR-4 acknowledges it and our robust shorts
follow, and one without answers 0x59A or 0x6A9, which the call follows as at level 3.
A callee that answers neither way leaves the setup packet repeating to MAXErr."""


def _apply_level(host, tx):
    level = min(int(host.settings['MYLEVEL']),
                host.cipher_ceiling(host.arq.mycall, host.arq.dxcall or ''))
    host.pactor2_only = level == 2
    host.p2_grant_6a9 = level >= 3
    host.p1_grant_only = host.p4_after_first_ack = host.p1_stall_shorts = False
    tx.p1_status_bits45 = _ANNOUNCEMENT[level]


from hfmodem.core.recording import contact_ended, inherit_boundaries


ID_SUBMIT_MARGIN_S = .25
"""How far ahead of its key a placed ID is submitted: one station tick, its
lane polls and the arbiter's admission, with room to spare."""


def names_station(call, data):
    return re.search(rb'(?<![A-Z0-9])' + re.escape(call.upper().encode()) + rb'(?![A-Z0-9])',
                     data.upper()) is not None


def _say(line):
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        pass        # a transcript that cannot take the line must not cost the ID


class _IdHold:
    """Where the CW ID owed by a contact that failed may key.

    Our bursts open the peer's answer windows, so the ID first lets two cycles
    pass after our last carrier, as FINAL CALL LISTEN does. On the raster the
    contact leaves behind it then keys on our own comb, on the first slot the
    native ID guard clears of the peer. Without that raster, or once placing
    it has failed, it keys unplaced, two nominal cycles after our last output:
    the ID always goes out.
    """

    def __init__(self, history_end, peer_id_until=0):
        self.earliest = self.cap = max(peer_id_until, history_end + 2 * round(1.25 * FS))
        self.raster = None

    @classmethod
    def on_raster(cls, port, tx, arbiter, history):
        from .onair import _keyable_slot
        hold = cls(history.end, getattr(tx, 'peer_id_until', 0))
        raster, slot = tx.raster, tx.slot
        if raster is None or slot is None:
            raise ValueError('the contact left no raster')
        hold.clock, hold.arbiter, hold.epoch = port, arbiter, port.channel_epoch
        hold._check_comb()
        hold.settle_n = round(arbiter.settle_s * FS)
        hold.air_n = hold.settle_n + len(arbiter.identity.burst(FS))
        hold.lead_n = hold.settle_n + round(ID_SUBMIT_MARGIN_S * FS)
        hold.rolls = 0
        last = max(tx.tx_end or 0, history.end)
        earliest = max(hold.earliest, last + 2 * raster.cycle_n)
        while raster.boundary(slot) - hold.settle_n < earliest:
            slot = raster.next_slot(slot)
        hold.raster = raster
        hold.slot = hold._guard(_keyable_slot(port, raster, slot, hold.lead_n, listen=False))
        return hold

    def _check_comb(self):
        port = self.clock
        if (port.capture_broken or port.capture_retired
                or self.arbiter.receive_boundary[0] != self.epoch):
            raise ValueError('the card clock no longer continues the contact raster')

    def _guard(self, slot):
        from .onair import ISS_GUARD_CYCLES, _id_guard_step
        raster = self.raster
        # Every piece of peer evidence ages out within this, so the guard
        # cannot refuse past it.
        self.cap = raster.boundary(slot) + (ISS_GUARD_CYCLES + 2) * raster.cycle_n
        while True:
            refusal, later = _id_guard_step(self.clock, raster, slot, raster.boundary(slot),
                                            self.settle_n, self.air_n, self.lead_n)
            if refusal is None:
                return slot
            slot = later
            assert raster.boundary(slot) <= self.cap, f'station ID guard still refuses: {refusal}'

    def place(self):
        """The card index the ID may be submitted from, and its audio index
        (None: unplaced). A slot the producer can no longer key rolls on, as
        the native ID does, for as many slots as the native ID allows."""
        if self.raster is not None:
            from .onair import ISS_GUARD_CYCLES, _keyable_slot
            try:
                self._check_comb()
                if _keyable_slot(self.clock, self.raster, self.slot, self.settle_n,
                                 listen=False) != self.slot:
                    self.rolls += 1
                    if self.rolls > ISS_GUARD_CYCLES + 2:
                        raise ValueError(f'late to {self.rolls} slots running')
                    self.slot = self._guard(_keyable_slot(self.clock, self.raster,
                        self.raster.next_slot(self.slot), self.lead_n, listen=False))
                at = self.raster.boundary(self.slot)
                return at - self.lead_n - self.clock.key_notice, at
            except Exception as exc:
                self.missed(exc)
        return self.earliest, None

    def missed(self, why):
        """Placing failed, or a placed submission missed its index: no more slots."""
        self.raster = None
        _say(f'!! station ID leaves the contact raster: {why}')


class StationPtcRuntime:
    """One owner, sequential fresh attachments, and fresh contact capture."""
    #: The station's PACTOR owner places Robust Connects (`C %CALL`).
    robust_calls = True

    def __init__(self, link, *, drive_reference_mv=3000, mylevel=3, answers_alone=True):
        if (isinstance(drive_reference_mv, bool)
                or not isinstance(drive_reference_mv, (int, float))
                or not math.isfinite(drive_reference_mv) or drive_reference_mv <= 0):
            raise ValueError('PACTOR drive reference must be finite and positive')
        self.link = link
        station = link.station
        inherit_boundaries(self, station)
        if station.rig is None or station.arbiter is None:
            raise ValueError('PTC station runtime requires the station transmit arbiter')
        if station.arbiter.identity is None or station.arbiter.identity.mode not in ('mode', 'cw', 'none'):
            raise ValueError('PTC station runtime requires configured identification')
        from hfmodem.station.contact import ContactOwner
        self.contact = ContactOwner(station.arbiter, 'pactor')
        pactor = getattr(getattr(station, 'cfg', None), 'protocols', {}).get('pactor')
        self._cipher_modes = getattr(pactor, 'answer_cipher_modes', 'none')
        if self._cipher_modes != 'none':
            cipher.provider()       # loading can take seconds, so before any call
        self.drive_reference_mv = drive_reference_mv
        #: The PTC's MYLEVEL until a program sets another, and the highest a WMHI host reaches.
        self.mylevel = mylevel
        #: Whether the PTC answers calls while no program is attached to it.
        self.answers_alone = answers_alone
        self._stop = threading.Event()
        self._serve = threading.Event()
        self._ready = threading.Event()
        self._port_lock = threading.Lock()
        self._thread = None
        self._port = None
        self._endpoint = None
        self._busy = False
        self.entry_watch = None
        self.untaken_p3 = UntakenP3(claim.state_dir() / 'pactor3-untaken.json')
        #: The caller just granted PACTOR-2 for that reason, until a chat has said so.
        self.granted_p2 = None
        self.failure = None
        self.host = self.tx = None
        self.endpoint = ''
        self.recovery_root = None
        self._retained = 0
        self._managed = False
        self._attachments = queue.Queue(maxsize=1)
        #: Endpoints served so far; each attachment that ends is followed by a fresh one.
        self.served = 0
        self._loan = None

    @property
    def active(self):
        host = self.host
        return self._busy or (host is not None and (getattr(host._owner, 'connect_pending', False)
                    or host.unproto_job is not None
                    or host.arq.state in (State.CONNECTING, State.CONNECTED, State.DISCONNECTING)))

    def moving_dial(self):
        port = self._port
        return nullcontext() if port is None else port.moving_dial()

    def start(self):
        if self._thread is not None:
            raise RuntimeError('PTC station owner already started')
        if self._stop.is_set():
            raise RuntimeError('PTC station owner stopped')
        self._thread = threading.Thread(target=self._run, name='pactor-ptc-owner', daemon=True)
        self._thread.start()

    def start_host(self, endpoint='', *, managed=False):
        if managed and endpoint:
            raise ValueError('managed PTC cannot expose a serial alias')
        if not managed and os.name != 'posix':
            raise OSError('The ptc host creates a POSIX PTY with openpty(), unavailable on Windows; '
                          'configure host = "ptc-managed" with a virtual COM bridge instead')
        if self._serve.is_set() or self._stop.is_set():
            raise RuntimeError('PTC station endpoint already started or stopped')
        self.recovery_root = Path(tempfile.mkdtemp(prefix='hfmodem-ptc-'))
        self._managed = managed
        self.endpoint = '' if managed else str(endpoint or self.recovery_root / 'ptc')
        if self._thread is None:
            self.start()
        self._serve.set()
        if not wait_until(self._ready.wait, time.monotonic() + 5):
            self.stop()
            raise TimeoutError('PTC station endpoint startup timed out')
        if self.failure is not None:
            self.stop()
            raise RuntimeError(f'PTC station endpoint failed: {self.failure}') from self.failure
        print(f'PTC recovery directory: {self.recovery_root}', flush=True)

    def serve_stream(self, stream):
        """Broker thread: hand off a stream and join its actual owner retirement.

        No parser, ARQ, capture or radio operation runs on this thread. The
        broker keeps its lease until the native owner has retired the contact,
        closed capture and reset the attachment, including on station failure.
        """
        if not self._managed or self._stop.is_set() or self.failure is not None:
            raise RuntimeError('PTC stream owner unavailable')
        request = SimpleNamespace(stream=stream, done=threading.Event(), failure=None)
        try:
            self._attachments.put_nowait(request)
        except queue.Full:
            raise RuntimeError('PTC stream attachment already pending') from None
        while not request.done.wait(.05):
            if self._thread is None or not self._thread.is_alive():
                raise RuntimeError('PTC stream owner exited before retirement')
        if request.failure is not None:
            raise RuntimeError('PTC stream attachment failed retirement') from request.failure

    @property
    def serving(self):
        return self.failure is None and not self._stop.is_set()

    def lend(self):
        """Whether the PTC was free for a program of the station's own. If it was, the settings
        are put back when that program leaves."""
        endpoint = self._endpoint
        if not self.serving or self.active or endpoint is None or endpoint.attached or not endpoint.vacant():
            return False
        self._loan = endpoint, dict(self.host.settings), self.host.autostatus
        return True

    def take_back(self):
        loan = self._loan
        if loan is not None and not loan[0].attached:
            self._loan = None               # it never came

    def withdraw(self):
        """Take the serial name away from the program that has just opened it, until the next."""
        self._endpoint.withdraw()

    def _restore(self, endpoint):
        loan, self._loan = self._loan, None
        if loan is None or loan[0] is not endpoint:
            return
        _, before, self.host.autostatus = loan
        for name in [name for name, value in self.host.settings.items() if before.get(name) != value]:
            if name in before:
                self.host._store(name, before[name])
            else:
                del self.host.settings[name]

    def _leave_no_empty_directory(self):
        try:
            self.recovery_root.rmdir()
        except (AttributeError, OSError):   # none was made, or it has something to recover
            pass

    def _drain_lane(self):
        # Publication and lane draining share one boundary, from either thread,
        # so the port sees each index once and in order.
        with self._port_lock:
            chunks = self.link.lane.poll()
            if self._port is not None:
                for chunk in chunks:
                    self._port.feed(chunk)
        return chunks

    def pump(self):
        """Station thread: keeps the lane drained while the owner is not reading."""
        chunks = self._drain_lane()
        if self.failure is not None:
            raise RuntimeError(f'PTC station owner failed: {self.failure}') from self.failure
        return chunks

    def stop(self):
        self._stop.set()
        self._serve.set()
        with self._port_lock:
            if self._port is not None:
                self._port.cancel()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            if not join(thread, time.monotonic() + 5):
                raise LeaseTimeout('PTC owner did not retire; station containment required')

    def retune_hold(self):
        """The arbiter's retune lease, through the scanner hold [%W0] when
        this owner is in it: no call is answered while the rig moves."""
        port = self._port
        return self.link.station.arbiter.try_hold(
            scan_token=port.scan_token if port is not None else None, protocol='pactor')

    def contact_hold(self):
        """The arbiter's hold on our contact for a retune that keeps its link;
        false until a gap between keyings."""
        return self.link.station.arbiter.try_contact_hold(
            'pactor', self.contact.token, authority=None,
            fence=lambda: not self._stop.is_set(), paused=lambda: self._busy)

    def _other_active(self):
        owner = self.link.station.arbiter.contact_protocol
        return (owner is not None and owner != 'pactor') or any(name != 'pactor' and getattr(lane, 'active', False)
                   for name, lane in self.link.station.lanes.items())

    def _scannable(self):
        host = self.host
        return (not self._stop.is_set() and not self._busy and not self._other_active()
                and host is not None and not host._owner.contact_active
                and host.unproto_job is None
                and host.arq.state in (State.DISCONNECTED, State.LISTENING)
                and host.contact_ready() and not self.link.station.arbiter.identity.due)

    def _poll_host(self):
        if self._stop.is_set():
            raise _AttachmentEnded('PTC station stopping')
        for _ in range(2):
            if not self._endpoint.service():
                raise _AttachmentEnded('PTC application detached')

    def _service(self):
        # Idle service has the same prohibition on nested transmission as a
        # serial poll suspended inside native capture/keyed output.
        return self.link.station.arbiter.run_owner_poll(self._poll_host)

    def _validate_unproto(self):
        if self._other_active() or not self.contact.admit():
            raise ValueError('STATION CHANNEL OWNER BUSY')
        if self.link.station.arbiter.identity.due:
            raise ValueError('STATION IDENTIFICATION PENDING')

    def _validate_connect(self, own, remote):
        if self._other_active():
            raise ValueError('STATION CHANNEL OWNER BUSY')
        if self.link.station.arbiter.identity.due:
            raise ValueError('STATION IDENTIFICATION PENDING')
        self.tx.validate_host_answer()
        if (self.host.settings.get('CWID') == '4 2'
                and own.upper() != self.link.station.arbiter.identity.mycall):
            raise ValueError('PTC CWID requires the configured station CW identity')
        if remote.strip():
            _, variant = parse_connect_arg(remote)
        elif self.host.arq.last_connect is not None:
            _, variant = self.host.arq.last_connect
        else:
            return                      # ARQ supplies its normal no-last-call error
        if variant == 'robust' and (self.host.stay_in_pactor1
                                    or not self.host.allows_protocol('PACTOR-2')):
            # The answer is owed the P2 bridge (`enter_robust_bridge`).
            raise ValueError('ROBUST CONNECT NEEDS PACTOR-2')
        if self._retained >= 16:
            raise ValueError('PTC RECOVERY STORAGE FULL')
        if not self.contact.admit():
            raise ValueError('STATION CHANNEL OWNER BUSY')

    def _validate_setting(self, name, arg):
        if ((name == 'CWID' and arg == '4 2')
                or name == 'MYCALL' and self.host.settings.get('CWID') == '4 2'):
            call = arg if name == 'MYCALL' else self.host.mycall
            if call.upper() != self.link.station.arbiter.identity.mycall:
                raise ValueError('PTC CWID requires the configured station CW identity')
        if name == 'TXDELAY' and not getattr(self.tx, 'cat_profile', False):
            from .onair import ANSWER_D_S
            if int(arg) * .005 + .010 > ANSWER_D_S:
                raise ValueError('TXDelay exceeds the native call-answer turnaround')

    def _retire_port(self):
        if self.host is not None:
            contact_ended(self.host.arq, 'PTC transport retired')
        with self._port_lock:
            port, self._port = self._port, None
        if port is not None:
            port.close()

    def _new_transport(self, outdir):
        from . import onair
        from .ptc import PtcHost

        self._retire_port()
        station = self.link.station
        # An interrupted output can publish a retirement floor ahead of the
        # card. Keep servicing host cancellation, without inventing capture.
        while station.arbiter.transmit_history().capture_floor > station.audio.samples:
            if self._endpoint is not None and not self._endpoint.closed:
                self._service()
            if self._stop.wait(.01):
                raise _AttachmentEnded('PTC station stopping')
        with self._port_lock:
            port = StationInput(self.link, owner_poll=self._poll_host,
                responding=lambda: bool(self.host and self.host.arq.answering),
                scannable=self._scannable, pull=self._drain_lane, contact=lambda: self.contact.token)
            self._port = port
        def independent_ptt(_on):
            raise RuntimeError('native PACTOR cannot operate station PTT')
        def key_failure():
            if station.rig.retired:
                raise ConnectionAbortedError('station rig retired')
        proxy = SimpleNamespace(ptt=independent_ptt, key_failure=key_failure)
        tx = onair.RadioTx(proxy, transmit=True, outdir=outdir,
            drive=station.arbiter.drive, settle=station.arbiter.settle_s,
            p1_drive=config.chain_p1_share(station.cfg.audio),
            max_key=station.rig.max_key_s, drive_reference_mv=self.drive_reference_mv,
            record_audio=False,
            cat_profile=getattr(station.rig, "asynchronous", False),
            tr_switch_s=(station.cfg.resolved_profile["tr_switch_s"]
                         if getattr(station.rig, "asynchronous", False) else None))
        tx.live, tx.p4_probe, tx.defer_p3_cs = port, None, True
        transmissions = getattr(station, 'transmissions', None)
        tx.tx_listener = None if transmissions is None else transmissions.append
        tx.unproto_burst_s = longest_burst_s(station.rig.max_key_s, station.arbiter.settle_s)
        if tx.cat_profile:
            port.cat_profile = True
        # Use the documented wire order and the native receiver's default.
        # Reversal swaps CS1/CS2 at zero errors; the CLI's MSB experiment is
        # not the station's control-word contract.
        tx.p1_ack_msb = False
        tx.validate_host_connect = self._validate_connect
        tx.validate_host_unproto = self._validate_unproto
        tx.validate_host_setting = self._validate_setting
        if self.host is None:
            self.host = PtcHost(tx, mycall=station.cfg.station.mycall)
            self.host.use_cipher(self._cipher_modes, getattr(station.cfg.station, 'regulatory', ''))
            self.host.enable_owner(defer_connect=True)
            self.host._store('MYLEVEL', str(self.mylevel))
            self.host._store('MAXERROR', '70')
            self.host._store('MODE', '2')
            self.host.robust_callee = True
            self.host.p2_callers = self._p2_caller
            self.host.overheard = getattr(station, 'overheard', None)
            self._stand_alone()
        else:
            self.host.peer = tx
            tx.attach(self.host)
            for name in ('FSKAMPL', 'PSKAMPL', 'TXDELAY', 'CWSPEED', 'CSDELAY'):
                if name in self.host.settings:
                    tx.set_host_control(name, int(self.host.settings[name]))
        port.host = self.host
        self.host.arq.rx_listener = tx.tx_listener
        self.host.arq.rx_position = lambda: getattr(tx.live, 'pos', None)
        inherit_boundaries(self.host, self)
        inherit_boundaries(self.host.arq, self)
        self.tx = tx
        if tx.settle + .010 > onair.ANSWER_D_S:
            if tx.cat_profile:
                print('!! station PTT settle exceeds the native call-answer turnaround; CAT timing advisory', flush=True)
            elif not self._ready.is_set():
                onair._warn_slow_ptt(station.cfg.selected_rig, tx.settle, answer=True, station=True)
        _apply_level(self.host, tx)
        tx.prepare_p1_setup()
        tx.sessrx = onair._SessionRx(self.host)
        from . import telemetry
        telemetry.bind(tx, tx.sessrx)
        return port

    def _stand_alone(self):
        """The program that set what we answer is gone, or has yet to attach."""
        if not self.answers_alone:
            self.host._store('CONTYPE', '0')

    def _timing_plan(self):
        """The station's transmit timing, as the standalone arm resolves it: a
        CAT-keyed rig's physical timing is its profile's, with no residual."""
        plan = resolve_tx_timing(station_cfg=self.link.station.cfg)
        return (replace(plan, p4_answer_residual_ms=0.0, p4_answer_residual_samples=0)
                if self.tx.cat_profile else plan)

    def _p2_caller(self, call):
        if not self.untaken_p3.holds(call):
            return False
        self.granted_p2 = call
        return True

    def _contact(self, called=None):
        from . import onair

        if not self._answer_timing_ready():
            self._retire_port()
            return
        if not self.contact.admit(receive_epoch=(self._port.channel_epoch if called is not None else None)):
            self._retire_port()
            return
        if self._retained >= 16:
            raise BufferError('PTC recovery storage full; recover retained transfers before restart')
        outdir = Path(tempfile.mkdtemp(prefix='contact-', dir=self.recovery_root))
        host = self.host
        self._busy = True
        identity = self.link.station.arbiter.identity
        port = self._port
        watch = None
        if called is None:
            watch, self.entry_watch = self.entry_watch, None
        host.arq.entry_watch = watch
        host.arq.p3_keyed = host.arq.p3_taken = 0
        retry = False
        try:
            with host._owner.contact():
                try:
                    if called is None:
                        port = self._new_transport(outdir)
                    else:
                        self.tx.outdir = outdir
                        self.tx.drive = self.link.station.arbiter.drive
                    tx = self.tx
                    port.pin_dial()
                    _apply_level(host, tx)
                    args = onair.build_parser().parse_args(['--transmit', '--mycall', host.arq.mycall
                        if called is None else called[1].callsign.upper()])
                    args.answer = 1 if called is not None else 0
                    if called is None and host.arq.connect_variant == 'robust':
                        # As the console flies `--robust`: the answer opens the P2 bridge.
                        args.connect, args.after_robust = 'robust', 'p2'
                    elif called is None and host.arq.connect_variant == 'longpath':
                        args.cycle = spec.CYCLE_SHORT_LONGPATH_S
                        args.connect = 'longpath'
                    args.p1_status_bits45 = tx.p1_status_bits45
                    args.p4_data, args.p4_hold_cycles = 'long', 16
                    args.cwid_optional = False
                    args.id_mode = identity.mode
                    args.tx_timing_plan = self._timing_plan()
                    if called is None and args.p1_status_bits45 == 2:
                        args.p4_link = args.p4_hosted = True
                        onair.resolve_p4_call(args)
                        onair.arm_p4_call(args, tx, host, identity.mycall)
                    identity.begin()
                    onair._drive_session(args, tx=tx, host=host, sessrx=tx.sessrx,
                        live=port, rig=None, dx=host.arq.dxcall, reply=None, outdir=outdir,
                        identity=CallIdentity(args.mycall, identity.mycall, 'station configuration'),
                        called=called, start_admitted=(None if called is not None else
                            lambda: host._owner.start_connect(self._endpoint)), host_controlled=True)
                    retry = watch is not None and watch.pending
                except Refused as exc:
                    # start_connect aborts the admitted call and posts LINK FAILURE.
                    if (called is not None or port.ever_keyed
                            or host._owner.connect_pending or host._owner.retired):
                        raise
                    _say(f'PTC call not sent ({exc}). Listening again.')
                except ConnectionAbortedError as exc:
                    if self._stop.is_set() or not (port.capture_broken or port.capture_retired):
                        raise
                    # A capture fault, or a retune that retired the capture under
                    # the link, costs at most the link it lands in: the driver
                    # has already aborted that link, and the host has its
                    # DISCONNECTED. Once the link is down it is an idle fault.
                    peer = host._owner.failed_link
                    _say(f'PTC idle capture fault ({exc}); listening again' if peer is None else
                         f'PTC link with {peer} ended by a capture fault ({exc}); listening again')
                    host.capture_failure = None     # the next link's end is not this fault's
                finally:
                    host.arq.entry_watch = None
                    if not retry:
                        if watch is not None:
                            watch.cancelled = True
                        self._identified(port)
            if retry:
                # Keep the station reservation and ID debt, but release the
                # serial owner so it can accept a fresh C after the listen.
                watch.ready = True
                try:
                    while watch.pending and not host._owner.connect_pending:
                        self._service()
                        self._stop.wait(.01)
                finally:
                    if not host._owner.connect_pending:
                        self._identified(port)
        finally:
            self._retire_port()
            if host.arq.dxcall:
                self.untaken_p3.settle(host.arq.dxcall, called=called is not None,
                                       keyed=host.arq.p3_keyed, taken=host.arq.p3_taken)
            self._busy = False
            self.contact.release_if(lambda: not self.active)
            retained = host.arq.transfer_unconfirmed
            if retained is not None:
                # The driver's outer retirement can finalize originals after
                # its ordinary report. Never overwrite earlier evidence.
                if (outdir / 'p3-transfer-unconfirmed.json').exists():
                    if ('host_unconfirmed' in retained
                            and not (outdir / 'p3-transfer-unconfirmed-host.bin').exists()):
                        final = outdir / 'retired'
                        final.mkdir()
                        onair._write_unconfirmed_transfer(final, host.arq)
                else:
                    onair._write_unconfirmed_transfer(outdir, host.arq)
            try:
                outdir.rmdir()          # only empty success directories are removed
            except OSError:
                self._retained += 1    # preserve every file, including operator additions

    def _identified(self, port, *, named=False):
        """Discharge the ID our output owes before the channel is idle again.
        Output that `named` the station in its own emission identified it."""
        arbiter = self.link.station.arbiter
        identity = arbiter.identity
        if port is None or not port.ever_keyed or identity.mode == 'none':
            identity.cancel()
            return
        history = arbiter.transmit_history()
        identified = named or arbiter.last_sent.get('ident') == history.end
        hold = None if identified else self._id_hold(port, history)
        identity.end(identified=identified, hold=hold)
        if arbiter.answer_before_id:
            return
        # On failed output, the station's existing ID producer
        # owns the owed identification. Keep this contact busy
        # while the main station discharges it; no new RF here.
        wait_s = (0 if hold is None else
                  max(0, hold.cap - self.link.station.audio.samples) / FS)
        deadline = time.monotonic() + wait_s + self.link.station.rig.max_key_s + 2
        while identity.due and not self._stop.is_set():
            self._service()
            if time.monotonic() >= deadline:
                raise TimeoutError('PTC contact identification not retired')
            self._stop.wait(.01)

    def _unproto(self):
        """Key the host's ended unproto job. A job sent whole that names the
        station, as every PACTOR chat envelope names its sender, identifies it
        in PACTOR; any other owes the CW ID a contact's output does."""
        host, port = self.host, self._port
        if not self.contact.admit():
            host.unproto_failed('the station admitted no transmission')
            return
        self._busy = True
        self.tx.drive = self.link.station.arbiter.drive
        identity = self.link.station.arbiter.identity
        named = names_station(identity.mycall, bytes(host.unproto_job.data))
        sent = False
        try:
            with host._owner.contact():
                port.pin_dial()
                identity.begin()
                try:
                    host.key_unproto()
                    sent = True
                except ConnectionAbortedError:
                    # key_unproto has posted UNPROTO NOT SENT; a lost capture costs the job alone.
                    if self._stop.is_set() or not (port.capture_broken or port.capture_retired):
                        raise
                except (Refused, ConnectionError):
                    pass        # key_unproto has posted UNPROTO NOT SENT
                finally:
                    self._identified(port, named=sent and named)
        finally:
            self._retire_port()
            self._busy = False
            self.contact.release_if(lambda: not self.active)

    def _id_hold(self, port, history):
        # Runs while a failure unwinds: an error here must not cost the ID.
        fallback = _IdHold(history.end, getattr(self.tx, 'peer_id_until', 0))
        if self.link.station.arbiter.answer_before_id:
            return fallback
        try:
            if self.tx is None:
                raise ValueError('the contact left no transmitter')
            return _IdHold.on_raster(port, self.tx, self.link.station.arbiter, history)
        except Exception as exc:
            _say(f'!! station ID placed without the contact raster: {exc}')
            return fallback

    def _answer_timing_ready(self):
        try:
            self.tx.validate_host_answer()
            return True
        except ValueError:
            return False

    def _idle(self):
        from . import onair

        host = self.host
        while not self._stop.is_set():
            self._service()
            self.contact.release_if(lambda: not self.active)
            if host.arq.scan_held:
                # Retired scanner capture owns the token until release/expiry.
                self._stop.wait(.01)
                continue
            if (not host.contact_ready() or self._other_active()
                    or self.link.station.arbiter.id_first
                    or not self._answer_timing_ready()):
                self._retire_port()
                self._stop.wait(.01)
                continue
            if host.unproto_job is not None and not host.unproto_due:
                self._retire_port()         # the host is still writing the job
                self._stop.wait(.01)
                continue
            if (not host._owner.connect_pending and not host.unproto_due
                    and host.arq.state != State.LISTENING):
                self._retire_port()
                self._stop.wait(.01)
                continue
            if self._port is None or self._port.closed or self._port.capture_retired:
                self._new_transport(self.recovery_root)
            if host.unproto_due:
                self._unproto()
                continue
            if host._owner.connect_pending:
                if self._endpoint.pending_bytes:
                    self._stop.wait(.01)
                else:
                    self._contact()
                continue
            port = self._port
            settings = dict(host.settings)
            sequence = self.link.station.arbiter.transmit_history().sequence
            channel_epoch = port.channel_epoch
            def eligible():
                # An ID due stands idle listening down before it keys, as the
                # loop above does, so its end retires no acquisition as a fault.
                return (not self._stop.is_set() and not self._other_active()
                    and not self.link.station.arbiter.id_first
                    and not host.arq.scan_held and host.arq.state == State.LISTENING
                    and host.unproto_job is None
                    and host.contact_ready() and settings == host.settings
                    and channel_epoch == self.link.station.arbiter.receive_boundary[0]
                    and sequence == self.link.station.arbiter.transmit_history().sequence)
            try:
                called = onair._await_call(port, host.answer_calls, None,
                    strict=host.arq.cfg.conintegrity == 1, eligible=eligible,
                    hear=lambda chunk, at: host.hear(chunk, at, channel_epoch))
            except ConnectionAbortedError as exc:
                if (sequence == self.link.station.arbiter.transmit_history().sequence
                        and channel_epoch == self.link.station.arbiter.receive_boundary[0]
                        and not (port.capture_broken and not self._stop.is_set())):
                    raise
                if port.capture_broken:
                    # No contact is owed while idle: a capture fault costs this
                    # acquisition, not the attachment, so listening starts again.
                    _say(f'PTC idle capture fault ({exc}); listening again')
                    host.capture_failure = None     # the next link's end is not this fault's
                called = None           # another lane's output retired idle acquisition
            if called is not None and not host.refuses_call(called[1].variant):
                self._contact(called)
            elif not host.arq.scan_held:
                self._retire_port()

    @gil.joined()
    def _run(self):
        request = None
        try:
            self._serve.wait()
            if self._stop.is_set():
                return
            from . import onair
            # Before the first transport opens capture: no call can be owed yet.
            print(f'P3 readers warmed in {onair._p3_warm_readers() * 1e3:.0f} ms', flush=True)
            self._new_transport(self.recovery_root)
            if self._managed:
                self._retire_port()
            while not self._stop.is_set():
                if self._managed:
                    from .stream_endpoint import PtcStreamEndpoint
                    self._ready.set()
                    try:
                        request = self._attachments.get(timeout=.05)
                    except queue.Empty:
                        continue
                    self._new_transport(self.recovery_root)
                    endpoint = PtcStreamEndpoint(self.host, request.stream)
                else:
                    from .serial_endpoint import PtcSerialEndpoint
                    endpoint = PtcSerialEndpoint(self.host, endpoint=self.endpoint)
                if endpoint.open() is False:
                    self._retire_port()
                    request.done.set()
                    request = None
                    continue
                self._endpoint = endpoint
                self.served += 1
                self._ready.set()
                try:
                    self._idle()
                except _AttachmentEnded:
                    if not self._stop.is_set() and not endpoint.hangup:
                        raise
                finally:
                    self._retire_port()
                    endpoint.close()
                if not self._stop.is_set():
                    self._restore(endpoint)
                    self._stand_alone()
                    self.host.reopen_owner()
                    self._new_transport(self.recovery_root)
                    if self._managed:
                        self._retire_port()
                if request is not None:
                    request.done.set()
                    request = None
        except BaseException as exc:
            if not self._stop.is_set():
                self.failure = exc
        finally:
            try:
                self._retire_port()
            except BaseException as exc:
                self.failure = self.failure or exc
            finally:
                try:
                    if self._endpoint is not None:
                        self._endpoint.close()
                    self.contact.close()
                except BaseException as exc:
                    self.failure = self.failure or exc
                finally:
                    self._leave_no_empty_directory()
                    self._ready.set()
                    if request is not None:
                        request.failure = self.failure
                        request.done.set()
                    while not self._attachments.empty():
                        pending = self._attachments.get_nowait()
                        pending.failure = self.failure or RuntimeError('PTC station stopped')
                        pending.done.set()


class PtcServer:
    """Lifecycle facade; serial service stays on the native protocol owner."""
    def __init__(self, runtime, *, endpoint=''):
        self.runtime, self.endpoint = runtime, endpoint

    def start(self):
        self.runtime.start_host(self.endpoint)
        self.endpoint = self.runtime.endpoint

    @property
    def serving(self):
        return self.runtime.serving

    def lend(self):
        return self.runtime.lend()

    def take_back(self):
        self.runtime.take_back()

    def stop(self, timeout=5.0):
        self.runtime.stop()
        return True
