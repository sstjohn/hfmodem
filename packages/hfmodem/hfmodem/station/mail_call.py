# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One Winlink exchange through a modem of the station that takes a host's commands."""
import threading
import time

from hfmodem.core.progress import Transfer
from hfmodem.core import console, goodbye
from hfmodem.core.contact_end import CallAnswer, mail_end
from hfmodem.core.rig import RigError
from hfmodem.kestrel.host.modem_core import ModemObserver
from hfmodem.core.mail_cap import MAIL_CAP_S
from hfmodem.winlink import MAIL_LIMIT_S, B2FSession, MailClient, MailLimit, MailMeter, MailScreen, summarize, write_inbox

#: How long an operator's stop waits for the link to close before it is dropped.
STOP_CLOSE_S = 20.
CLOSE_S = 90.
CLOSE_CAP_S = 300.
#: How long a finished exchange waits for its FQ to be confirmed. The mail is settled before it.
SIGNOFF_S = 60.
RETIRE_MARGIN_S = 1.
START_S = 30.
TICK_S = .02


def report(mode, way, count, bps, sn=None):
    if way == 'tx':
        what = f'{count} bytes to confirm' if count else 'transmitting'
    else:
        what = f'{count} bytes delivered' if count else 'heard'
    if sn is not None:
        what += f', {sn:.0f} dB SNR'
    if bps:
        what += f', {bps} bit/s'
    return f'  {mode} {way} {what}\n'


class MailCall(ModemObserver):
    """The mail client on one modem's bytes. The modem reports on its own threads;
    what the client answers goes to the modem as far as it has room, at once."""

    reports_transfer = True

    @classmethod
    def on_lane(cls, modem, session, lane):
        station = getattr(lane, 'station', None)
        return cls(modem, session, lane.waveform.name, getattr(station, 'rx_width', None))

    def __init__(self, modem, session, mode, width=None):
        self.width = width
        self.modem, self.mode = modem, mode
        self.connected = self.down = False
        self.failure = self.orderly = self.answer = None
        self._unsent = bytearray()
        self.transfer = Transfer()
        self._arriving = None
        self._given = self._confirmed = self._keyed = 0
        self._cleared = False
        self._tx_rate = self._rx_rate = self._snr = None
        self.frames_heard = 0
        self._data2g = getattr(modem, 'session', None) if mode == 'data2g' else None
        self._mercury = getattr(modem, 'state', None) if mode == 'mercury' else None
        self._last_rx = None
        self._told = False      # the modem says what each burst was, so no line of ours is due
        self._fq = False        # our FQ has gone out, and no confirmation yet
        self.concluded = False  # and the peer has it: nothing is left but the link
        self._lock, self._writing = threading.Lock(), False
        self.client = MailClient(session, self.send, self.clear)

    def send(self, data):
        with self._lock:
            if self._cleared:
                return
            self._unsent += data
            self.transfer.add(len(data), time.monotonic())
        self.push()

    def push(self):
        """Give the modem what it has room for. One thread writes at a time, with no lock
        held: a modem may report from inside `transmit`, or while it holds its own lock."""
        with self._lock:
            if self._writing or not self.connected or self.down or not self._unsent:
                return
            self._writing = True
        try:
            room = max(0, self.modem.room)
            with self._lock:
                chunk = bytes(self._unsent[:room])
                del self._unsent[:len(chunk)]
            if chunk:
                self.modem.transmit(chunk)
                self._given += len(chunk)
        except ValueError:
            pass        # the link ended first; its report follows
        finally:
            self._writing = False

    def clear(self):
        with self._lock:
            if self._cleared:
                return
            self._unsent.clear()
            self._cleared = True     # Dropping the queue acknowledges nothing.
        withdraw = getattr(self.modem, 'withdraw_tx_buffer', None)
        if withdraw is not None:
            withdraw()
        else:
            self.modem.clean_tx_buffer()

    def confirmed(self):
        """Bytes the peer has acknowledged, by the modem's last count of what it holds."""
        return self._confirmed

    def display_confirmed(self):
        if self._cleared:
            return self.transfer.confirmed
        if self.mode == 'sabir':
            return self.modem.display_confirmed
        if self.mode in ('aether', 'ion', 'ohf2800', 'modem73'):
            return getattr(self.modem, 'confirmed', self._confirmed)
        return self._confirmed

    def in_flight(self):
        return max(0, self._keyed - self._confirmed)

    @property
    def written(self):
        return not self._unsent and not self._writing

    def fault(self, why):
        self.failure = why

    # -- the modem's reports

    def modem_connected(self, src, dst, bw):
        if self.width:
            self.width.connected(self.mode, bw)
        self.connected = True
        print(f'  CONNECTED {dst} @ {bw} Hz', flush=True)
        self.client.link_up()

    def modem_over(self, orderly, unacknowledged):
        self.orderly = orderly
        if not self._cleared:
            self._confirmed = max(0, self._given - unacknowledged)
            self._progress()
            self._fq_confirmed()

    def modem_disconnected(self):
        if not self.down:
            self.heard()
            self.down = True
            print('  link down', flush=True)

    def modem_ptt(self, on):
        if on:
            if not self._cleared:
                self._keyed = self._given
            self.heard()
            if not self._told:
                console.defer(report, self.mode, 'tx',
                              0 if self._cleared else self.in_flight(), self._tx_rate)
            self._tx_rate = None
        print(f'PTT {"ON" if on else "OFF"}', flush=True)

    def modem_buffer(self, nbytes):
        if not self._cleared and not self.down and self.orderly is None:
            self.modem_arrived(nbytes)
        self.push()

    def modem_arrived(self, left):
        """The peer lacks `left` of the bytes given, by a report that may also count pieces of
        a block it has not confirmed whole."""
        self.modem_confirmed(self._given - left)

    def modem_confirmed(self, total):
        if not self._cleared:
            self._confirmed = max(self._confirmed, total)
            self._progress()
            self._fq_confirmed()

    def _progress(self, *, answer=False):
        sent = self.transfer
        position = self.display_confirmed()
        if self._cleared or not sent.written or self._writing:
            return
        if position <= sent.confirmed and not (answer and position < sent.written):
            return
        mail = self.client.screen or self.client.session
        message = mail.sending(position) if hasattr(mail, 'sending') else None
        ahead = getattr(self.modem, 'ahead', 0) if self.mode in ('aether', 'ion', 'ohf2800', 'modem73') else 0
        sent.acknowledge(position, time.monotonic(), 0 if message else ahead)
        console.defer('  transfer: {}\n'.format, sent.sending(message, ahead))

    def modem_data_received(self, blob):
        self.heard(len(blob))
        self.client.on_link_data(blob)
        self.transfer.received += len(blob)
        if self.client.linked:
            message = getattr(self.client.screen or self.client.session, 'arriving', None)
            if message == self._arriving:
                message = None
            else:
                self._arriving = message
            console.defer('  transfer: {}\n'.format, self.transfer.receiving(message))

    def modem_told(self, way, text):
        """A burst sent (`tx`) or heard (`rx`), what became of the link, or a warning."""
        self._told = True
        console.defer('  {} {} {}\n'.format, self.mode, way, text)
        if way == 'rx' and not text.startswith('no answer'):
            self._progress(answer=True)
        if way == 'tx' and text.startswith('data') and getattr(self.client.session, 'our_fq', False) and self.written \
                and not self._cleared and self._confirmed < self._given and not self._fq:
            self._fq = True
            self.modem_told('link', 'FQ sent: our side of the exchange is finished')

    def _fq_confirmed(self):
        if self._fq and self._confirmed == self._given:
            self._fq, self.concluded = False, True
            self.modem_told('link', f'FQ confirmed by {self.client.session.target or "the other station"}')

    def modem_warning(self, message):
        if isinstance(message, CallAnswer):
            if self.answer is None:
                self.answer = message
                message.report()
        else:
            print(f'  {message}', flush=True)

    def modem_bitrate(self, level, bps, tx):
        if tx:
            self._tx_rate = bps
        else:
            if self._rx_rate is not None:
                self.heard()
            self._rx_rate = bps

    def modem_snr(self, sn):
        if self.connected and not self.down:
            # Data2G reports SNR for public calls too. Only link traffic and
            # an ID carrying the link key advance its peer receive times.
            session = self._data2g
            mark = (session.last_rx, session.peer_id_until) if session else None
            if mark is None or mark != self._last_rx:
                self.frames_heard += 1
                self._last_rx = mark
        if self._snr is not None:
            self.heard()
        self._snr = sn

    def receptions(self):
        # Mercury's short acknowledgement patterns update the link clock
        # without an SNR report.
        return self.frames_heard, self._mercury.last if self._mercury and self.connected else None

    def heard(self, count=0):
        """A reception can report speed and SNR before it delivers any bytes."""
        if count or self._snr is not None or self._rx_rate is not None:
            if not self._told:
                console.defer(report, self.mode, 'rx', count, self._rx_rate, self._snr)
            self._snr = self._rx_rate = None


def attach(lane, stopped):
    """This lane's modem, once it takes commands."""
    if lane.waveform.name == 'sabir' and not stopped():
        from hfmodem.sabir.host.modem_core import MailModem
        return MailModem(lane)
    until = time.monotonic() + START_S
    while not stopped():
        if lane.revive():
            return lane.modem_factory()
        if time.monotonic() > until:
            raise TimeoutError('the modem did not start')
        time.sleep(TICK_S)


def connect(modem, mode, source, target, scan_s, ready=lambda: None):
    ready()
    if mode == 'aether' and scan_s:
        modem.connect(source, target, scan_s=scan_s)
    else:
        modem.connect(source, target)


def run_exchange(lane, session, gateway, bandwidth, *, scan_s=0, timeout=MAIL_LIMIT_S, stopped=lambda: False,
                 outdir=None, burst_limit=30.04, ready=lambda: None):
    """Call, exchange and close, and leave the transmitter idle."""
    call = screen = outcome = None
    ok = linked = False
    ended = 'the run was cut short before the link was decided'

    print(f'mail: {session.mycall.upper()} -> {gateway.upper()} — connecting as {session.sid}', flush=True)
    try:
        if (modem := attach(lane, stopped)) is None:
            ended = 'the run was stopped before the call'
            outcome = goodbye.NOT_LINKED
            return 1
        call = MailCall.on_lane(modem, session, lane)
        limit = MailLimit(MailMeter(call.client, call.confirmed), timeout,
                          heard=call.receptions, clock=time.monotonic)
        screen = MailScreen(call.client, call.confirmed, call.in_flight,
                            ahead=lambda: getattr(modem, 'ahead', 0),
                            display_confirmed=call.display_confirmed if call.mode in ('aether', 'ion', 'ohf2800', 'modem73', 'sabir') else None).start()
        modem.notice = call.modem_warning
        modem.fault = call.fault
        modem.start(call)
        modem.set_mycall([session.mycall.upper()])
        modem.set_bandwidth(str(bandwidth))
        if getattr(lane, 'advice', None):
            call.modem_warning(lane.advice)
        if not stopped():
            connect(modem, call.mode, session.mycall.upper(), gateway.upper(), scan_s, ready)
        while not (stopped() or call.down or call.failure or session.done):
            if call.connected and not linked:
                linked = True
                limit.restart()
            if limit.left() <= 0:
                break
            if linked:
                call.client.poll()
                call.push()
            time.sleep(TICK_S)
        if stopped():
            ended = 'the run was stopped'
        elif call.failure:
            ended = f'the modem stopped: {call.failure}'
        elif not call.connected:
            ended = call.answer or 'no link — nothing answered the connect request'
            print('mail: NO LINK', flush=True)
        elif session.failure:
            ended = 'the exchange failed and the link was closed'
        elif session.done:
            unsent = session.unsent
            ok = not unsent
            ended = unsent or 'the exchange finished and the link was closed'
        elif call.down:
            ended = 'the link went down mid-exchange'
        else:
            ended = f'{limit.reason} and the link was closed'
            print(limit.report(), flush=True)
    except (ValueError, ConnectionAbortedError, TimeoutError, RigError) as error:
        ended = str(error)
        if call is not None:
            call.fault(ended)
    finally:
        try:
            if call is not None:
                outcome = close(lane, call, stopped, burst_limit)
                if session.done:
                    session.confirm()
                if not call.failure and settled(session) and (outcome or not call.down or call.orderly is False):
                    ok = True
                    outbound = len(session.sent_mids)
                    sent = ('the message was sent and confirmed' if outbound == 1 else
                            f'{outbound} messages were sent and confirmed' if outbound else 'the exchange finished')
                    how = ('you closed the link' if call.down and call.orderly is not False else
                           f'{gateway.upper()} did not confirm the close')
                    ended = f'{sent}; {how}'
                elif outcome:
                    ok = False
                    ended = ('the run was stopped and the link was closed' if outcome == goodbye.CLOSED
                             else 'the run was stopped')
                elif call.failure or not call.down or call.orderly is False:
                    ok = False
                    if call.failure:
                        ended = f'the modem stopped: {call.failure}'
                    elif call.connected:
                        ended = 'link close was not confirmed'
        finally:
            mail_end(ended, complete=ok)
            if screen is not None:
                screen.finish()
            if outcome:
                print(outcome, flush=True)
            print(summarize(session), flush=True)
            if outdir is None:
                session.inbox_store.finish(session)
            if outdir is not None:
                for path in write_inbox(session, outdir):
                    print(f'mail: wrote {path}', flush=True)
    return 0 if ok else 1


def run_radiopost(lane, session, bandwidth, *, scan_s=0, timeout=MAIL_LIMIT_S, stopped=lambda: False, burst_limit=30.04,
                  ready=lambda: None):
    """Call a RadioPost station, which waits for the caller to speak first (RP-3 §5.1)."""
    mycall, called = session.operator, session.called
    call, ended = None, 'the run was stopped before the call'
    print(f'RadioPost: {session.credential.address} calls {called}', flush=True)
    try:
        if (modem := attach(lane, stopped)) is not None:
            call = MailCall.on_lane(modem, session, lane)
            modem.notice, modem.fault = call.modem_warning, call.fault
            modem.start(call)
            modem.set_mycall([mycall])
            modem.set_bandwidth(str(bandwidth))
            if not stopped():
                connect(modem, call.mode, mycall, called, scan_s, ready)
            started = time.monotonic()
            alive, heard = started, call.receptions()
            while not (stopped() or call.down or call.failure or session.done):
                now = time.monotonic()
                if heard != (heard := call.receptions()):
                    alive = now
                if now >= min(alive + timeout, started + MAIL_CAP_S):
                    break
                if call.connected:
                    call.client.poll()
                    call.push()
                    session.tick(sending=not call.written or call.confirmed() < call._given)
                time.sleep(TICK_S)
            if call.down:
                session.link_lost()
            ended = ('the run was stopped' if stopped() else
                     f'the modem stopped: {call.failure}' if call.failure else
                     call.answer or 'no link: nothing answered the call' if not call.connected else
                     session.failure or ('the exchange finished' if session.done else 'the time limit was reached'))
    except (ValueError, ConnectionAbortedError, TimeoutError, RigError) as error:
        ended = str(error)
        if call is not None:
            call.fault(ended)
    finally:
        if call is not None:
            close(lane, call, stopped, burst_limit)
        session.link_lost()
        mail_end(ended)
        print(f'  result: RadioPost, {len(session.sent)} sent, {len(session.received)} received', flush=True)
    return 0 if ended == 'the exchange finished' else 1


def settled(session):
    return (isinstance(session, B2FSession) and session.done and not session.failure
            and (session.remote_ff or not session.our_fq) and not session.unsent and not session.undelivered)


def close(lane, call, stopped, burst_limit):
    """Disconnect once the modem has the last bytes. An operator can stop the drain."""
    modem = call.modem
    linked = call.connected and not call.down
    left = hung_up = False
    hang_up = getattr(modem, 'hang_up', None)
    sign_off = getattr(modem, 'sign_off', None) if settled(call.client.session) else None
    started, heard = time.monotonic(), call.receptions()
    until = started + CLOSE_S
    while True:
        now = time.monotonic()
        if not left and heard != (heard := call.receptions()):
            until = min(now + CLOSE_S, started + CLOSE_CAP_S)
        if not left and stopped():
            left = True
            until = min(until, now + STOP_CLOSE_S)
            call.client.leave()
            if not (call.down or call.failure or sign_off and hung_up):
                call.clear()
        if call.down or call.failure:
            break
        if time.monotonic() >= until:
            if call.connected:
                print('  the other station did not confirm the close; link dropped', flush=True)
            modem.abort()
            call.orderly = False
            break
        try:
            if not left and not hung_up and not call.client.session.done:
                call.clear()
            if call.connected:
                call.client.poll()
                call.push()
            if not hung_up and (call.written or not call.connected):
                hung_up = True
                if call._data2g:
                    call._data2g.peer_closes = call.client.session.done
                if sign_off and not left:
                    sign_off()
                    hang_up = None
                else:
                    modem.disconnect()
            elif hang_up and hung_up and call.connected and not call.concluded and (
                    left or call.client.session.done and now >= started + SIGNOFF_S):
                if not left:
                    print('  the other station did not confirm the sign-off; closing the link', flush=True)
                hang_up()
                hang_up = None
        except ConnectionAbortedError as error:
            call.fault(str(error))
            break
        time.sleep(TICK_S)
    until = time.monotonic() + burst_limit + RETIRE_MARGIN_S
    while lane.active and time.monotonic() < until:
        time.sleep(TICK_S)
    modem.stop()
    call.heard()
    if left:
        if not linked:
            return goodbye.NOT_LINKED
        if call.down and not call.failure and call.orderly is not False:
            return goodbye.CLOSED
        return goodbye.unconfirmed(STOP_CLOSE_S)
