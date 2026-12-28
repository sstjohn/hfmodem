# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station's B2F byte pipe on the connected-packet owner thread."""
from collections import deque
import time

from hfmodem.ax25.connected import DISC, DM, FRMR, REJ, RNR, RR, SABM, UA, State, callsign
from hfmodem.ax25.frame import parse
from hfmodem.core import console, goodbye
from hfmodem.winlink import (MAIL_LIMIT_S, MailClient, MailLimit, MailMeter, MailScreen, say_written, summarize,
                             write_inbox)


#: How long a stopped call waits for the far end's answer to its disconnect.
STOP_CLOSE_S = 10.
RETIRE_MARGIN_S = 1.


#: What a packet does, in the words every mode's screen uses.
UNNUMBERED = {SABM: 'call', UA: 'confirms', DM: 'refuses the call', DISC: 'disconnect', FRMR: 'refuses the frame'}
SUPERVISORY = {RR: 'acknowledged', RNR: 'acknowledged, busy', REJ: 'asks for a repeat'}


def packet_line(way, raw):
    """One line for a packet sent or heard."""
    try:
        frame = parse(raw)
    except ValueError:
        return f'  rpr {way} damaged\n'
    control = frame.control
    what = (f'data #{control >> 1 & 7}, {len(frame.info)} bytes' if not control & 1 else
            SUPERVISORY.get(control & 0x0F, 'control') if not control & 2 else
            UNNUMBERED.get(control & 0xEF, 'control'))
    return f'  rpr {way} {callsign(frame.addresses[way == "rx"])} {what}\n'


class MailHost:
    def __init__(self, engine, session):
        self.engine = engine
        self.pending = deque()
        self.closing = self.connected = self.down = False
        self.alive = True
        self.reason = ''                # why the link went down
        self.client = MailClient(session, self.send, self.clear)
        engine.state_changed = self._state
        engine.receive = self.client.on_link_data
        engine.can_accept = lambda: self.alive
        engine.listen = False

    def packet(self, way, raw):
        console.defer(packet_line, way, raw)

    def send(self, data):
        self.pending.append(bytes(data))

    def clear(self):
        self.pending.clear()
        self.engine.clear_unsent()

    def _state(self, state, remote, reason):
        if state is State.CONNECTED:
            self.connected = True
            print(f'  CONNECTED {remote}', flush=True)
            self.client.link_up()
        elif state is State.DISCONNECTED:
            self.down, self.reason = True, reason
            print('  link down', flush=True)

    def disconnect(self):
        self.closing = True

    def leave(self):
        """Send nothing after the frames already sent. Mail the far end has not taken whole stays ours."""
        self.client.leave()
        self.clear()

    def service(self):
        if self.down or not self.alive:
            return
        if self.engine.state is State.CONNECTED:
            self.client.poll()
            room = self.engine.buffer_limit - self.engine.pending_bytes
            while self.pending and room > 0:
                data = self.pending.popleft()
                chunk = data[:room]
                self.engine.write(chunk)
                room -= len(chunk)
                if len(chunk) < len(data):
                    self.pending.appendleft(data[len(chunk):])
        if self.closing and not self.pending:
            self.closing = False
            self.engine.disconnect()

    def attachment_lost(self):
        self.alive = False
        self.pending.clear()
        self.engine.listen = False
        self.engine.abort('mail attachment lost')


def run_exchange(runtime, session, gateway, *, timeout=MAIL_LIMIT_S, stopped=lambda: False,
                 outdir=None, close_timeout=30., burst_limit=30.04, ready=lambda: None):
    """Connect, exchange, close and retire before releasing the station lane."""
    attachment = runtime.attach('mail', session=session)
    host = attachment.host
    outbound = len(session._out)
    limit = MailLimit(MailMeter(host.client, lambda: runtime.engine.delivered), timeout,
                      heard=lambda: runtime.engine.frames_heard)
    ended = 'the run was cut short before the link was decided'
    engine = runtime.engine
    screen = MailScreen(host.client, lambda: engine.delivered,
                        lambda: sum(len(frame.payload) for frame in tuple(engine.offered))).start()
    ok = left = linked = False

    def status():
        return runtime._call(lambda: (host.connected, host.down, session.done,
                                      session.failure, len(session.sent_mids)))

    try:
        print(f'mail: {session.mycall.upper()} -> {gateway.upper()} — connecting '
              f'as {session.sid}', flush=True)
        ready()
        runtime._call(lambda: runtime.engine.connect(gateway.upper()))
        while True:
            connected, down, done, failure, sent = status()
            if connected and not linked:
                linked = True
                limit.restart()
            stopping = stopped()
            if (stopping or down or not attachment.alive or done
                    or limit.left() <= 0):
                break
            time.sleep(.05)
        if stopping:
            ended = 'the run was stopped and the link was closed'
        elif not connected:
            ended = 'no link — nothing answered the connect request'
            print('mail: NO LINK', flush=True)
        elif failure or attachment.failure:
            ended = 'the exchange failed and the link was closed'
            print('mail: exchange failed — closing the link', flush=True)
        elif done:
            ok = sent == outbound
            ended = ('the exchange finished and the link was closed' if ok else
                     'not every outbound message was sent')
        elif down:
            ended = 'the link went down mid-exchange'
        else:
            ended = f'{limit.reason} and the link was closed'
            print(limit.report(), flush=True)
    finally:
        try:
            if attachment.alive:
                linked = runtime._call(lambda: host.connected and not host.down)
                if stopped():
                    left = True
                    runtime._call(host.leave)
                runtime._call(host.disconnect)
                end = time.monotonic() + (min(close_timeout, STOP_CLOSE_S) if left else close_timeout)
                settled = False
                while attachment.alive:
                    if stopped() and not left:
                        left = True
                        end = min(end, time.monotonic() + STOP_CLOSE_S)
                        runtime._call(host.leave)
                    settled = runtime._call(lambda: host.down and not runtime.active)
                    if settled or time.monotonic() >= end:
                        break
                    time.sleep(.05)
                _, down, done, failure, sent = status()
                drained = runtime._call(lambda: not host.pending and not runtime.engine.discarded
                                         and runtime.engine.pending_bytes == 0)
                if not attachment.alive or attachment.failure:
                    ended = 'the packet attachment failed before the link closed'
                elif not settled:
                    ended = 'link close did not finish before the deadline'
                    runtime._call(lambda: runtime.engine.abort('mail close deadline'))
                elif not drained:
                    ended = 'the link closed with undelivered mail bytes'
                elif failure or attachment.failure:
                    ended = 'the exchange failed and the link was closed'
                elif stopped():
                    ended = 'the run was stopped and the link was closed'
                ok = (ok and settled and down and done and not failure and sent == outbound and drained
                      and attachment.alive and not attachment.failure and not stopped())
            else:
                ok = False
                ended = 'the packet attachment failed before the link closed'
        except BaseException:
            ok = False
            ended = 'link close failed before validation'
            raise
        finally:
            try:
                # Abort cancels queued work; a committed burst must finish on air.
                runtime.detach_and_wait(attachment, timeout=burst_limit + RETIRE_MARGIN_S)
            except BaseException:
                ok = False
                ended = 'packet RF work did not retire successfully'
                raise
            finally:
                print('mail: exchange complete — closing' if ok else
                      'mail: exchange failed — ' + ended, flush=True)
                print(f'session ended: {ended}', flush=True)
                screen.finish()
                if left:
                    print(goodbye.NOT_LINKED if not linked else goodbye.CLOSED
                          if host.reason in ('peer confirmed disconnect', 'peer disconnect')
                          else goodbye.unconfirmed(STOP_CLOSE_S), flush=True)
                print(summarize(session), flush=True)
                if outdir is not None:
                    say_written(write_inbox(session, outdir))
    return 0 if ok else 1
