# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""BBS entrance over a STANAG 5066 subnetwork interface (SIS) client port.

The board binds one SAP and carries a contact in ARQ U_PDUs, each opening with
an envelope header: magic, kind, the caller's session nonce and a per-direction
sequence. A caller opens with OPEN and its callsign, sends LINE input, receives
PAGE output and either side ends with CLOSE. Only an ARQ U_PDU reaches this
SAP from one node, so broadcast and non-ARQ traffic never opens a caller.

The board sends with client delivery confirmation and a time to live. A page
drains on the UNIDATA_REQUEST_CONFIRM whose returned prefix names this page's
session and sequence: the far sublayer delivered it to the caller's client. A
rejection, including expiry of the time to live, is loss and ends the contact,
except that a U_PDU refused as not responding is resubmitted with its sequence
unchanged a bounded number of times: the node refuses what it had queued when
the far end breaks an idle soft link under it.
"""
from dataclasses import dataclass
import queue
import socket
import struct
import time

from hfmodem.bateleur.s5066 import primitives as P
from .stream import Drain, Entrance

MAGIC = b'BB'
HEADER = struct.Struct('>2sBIH')
OPEN, LINE, PAGE, CLOSE = 1, 2, 3, 4
SAP = 12
TTL_S = 300
CALLSIGN_BYTES = 10
RESENDS = 2


def envelope(kind, session, sequence, payload=b''):
    return HEADER.pack(MAGIC, kind, session, sequence) + bytes(payload)


def parse(u_pdu):
    """(kind, session, sequence, payload), or None for anything but an envelope."""
    if len(u_pdu) < HEADER.size:
        return None
    magic, kind, session, sequence = HEADER.unpack_from(u_pdu)
    if magic != MAGIC or kind not in (OPEN, LINE, PAGE, CLOSE):
        return None
    return kind, session, sequence, u_pdu[HEADER.size:]


def arq(confirm=P.CONFIRM_CLIENT):
    return P.ServiceType(P.MODE_ARQ, confirm, True)


class SisClient:
    """One SIS TCP client with its SAP bound."""

    def __init__(self, host, port, sap, *, confirm=P.CONFIRM_CLIENT, timeout=5.0):
        self.sap = sap
        self.framer = P.Framer()
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.backlog = []
        self.send(P.prim(P.BIND_REQUEST, sap=sap, rank=0, service=arq(confirm)))
        end = time.monotonic() + timeout
        while True:
            got = self.read(max(.01, end - time.monotonic()))
            reply = next((p for p in got if p.type in (P.BIND_ACCEPTED, P.BIND_REJECTED)), None)
            self.backlog.extend(p for p in got if p is not reply)
            if reply is not None:
                break
            if time.monotonic() >= end:
                raise TimeoutError('SIS bind unanswered')
        if reply.type != P.BIND_ACCEPTED:
            raise ConnectionRefusedError(f'SIS refused SAP {sap}: reason {reply["reason"]}')
        self.mtu = reply['mtu']

    def send(self, primitive):
        self.sock.settimeout(5.0)
        self.sock.sendall(P.encode(primitive))

    def unidata(self, node, sap, u_pdu, *, ttl=TTL_S, mode=None, group=False):
        if len(u_pdu) > self.mtu:
            raise ValueError('U_PDU exceeds the SIS MTU')
        self.send(P.prim(P.UNIDATA_REQUEST, priority=0, dest_sap=sap, dest=node, group=group,
                         mode=mode or arq(), ttl=ttl, u_pdu=u_pdu))

    def read(self, timeout=.02):
        if self.backlog:
            got, self.backlog = self.backlog, []
            return got
        self.sock.settimeout(timeout)
        try:
            data = self.sock.recv(65536)
        except TimeoutError:
            return []
        if not data:
            raise ConnectionResetError('SIS node closed the client port')
        return self.framer.push(data)

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


@dataclass
class Session:
    node: int
    sap: int
    nonce: int
    heard: int = 0
    said: int = 0


class SisEntrance(Entrance):
    name = 'sis'

    def __init__(self, owner, host, port, *, sap=SAP, observe=None, capabilities=None):
        self.host, self.port, self.sap = host, port, sap
        self.client = None
        super().__init__(owner, observe=observe, capabilities=capabilities)

    def _run(self):
        try:
            self.client = SisClient(self.host, self.port, self.sap)
            self.ready.set()
            self._serve()
        except BaseException as error:
            self.failure = error
        finally:
            if self.client is not None:
                self.client.close()
            self.ready.set()

    def _serve(self):
        client = self.client
        epoch = 0
        session = closing = page = None

        def note(kind, /, **fields):
            self.observe({'epoch': epoch, 't': time.monotonic(), **fields, 'kind': kind})

        def say(kind, payload=b''):
            session.said += 1
            u_pdu = envelope(kind, session.nonce, session.said, payload)
            client.unidata(session.node, session.sap, u_pdu)
            return [session.said, u_pdu, 0]

        def resend(pending, p):
            if p.type != P.UNIDATA_REQUEST_REJECTED or p['reason'] != P.REJECT_NOT_RESPONDING \
                    or pending[2] >= RESENDS:
                return False
            pending[2] += 1
            client.unidata(session.node, session.sap, pending[1])
            note('resent', value=pending[0])
            return True

        def ours(p, kind, sequence):
            # A report returns the U_PDU's prefix: it must name this session's own envelope.
            got = parse(p['u_pdu'])
            return (session is not None and p['dest'] == session.node and p['dest_sap'] == session.sap
                    and got is not None and got[:3] == (kind, session.nonce, sequence))

        def retire(reason):
            nonlocal session, page, closing
            if page is not None:
                note('settled', output_id=page[1], value='discarded', detail=reason)
            if session is not None:
                self._emit('down', epoch, reason)
            session = page = closing = None

        def hangup():
            nonlocal closing, page
            closing = min(time.monotonic() + self.disconnect_s, self.deadline - 1), say(CLOSE, b'goodbye')
            page = None
            note('disconnect')

        def refuse(p, nonce, why):
            client.unidata(p['src'], p['src_sap'], envelope(CLOSE, nonce, 1, why), mode=arq(P.CONFIRM_NONE))
            note('refused', value=why.decode())

        while True:
            if closing is None:
                if self.stop.is_set():
                    if session is None:
                        return
                    hangup()
                elif session is not None and self._abort_epoch == epoch:
                    hangup()
            elif time.monotonic() >= min(closing[0], self.deadline - 1):
                note('abort')
                retire('disconnect deadline expired')
                if self.stop.is_set():
                    return
            if self.events.qsize() > self.events.maxsize - 4:
                time.sleep(.01)
                continue
            for p in client.read(.01):
                if p.type == P.UNBIND_INDICATION:
                    raise ConnectionAbortedError(f'SIS unbound the BBS SAP: reason {p["reason"]}')
                if p.type in (P.UNIDATA_INDICATION, P.EXPEDITED_UNIDATA_INDICATION):
                    got = parse(p['u_pdu'])
                    if p['mode'] != P.MODE_ARQ or p['dest_sap'] != self.sap or got is None:
                        note('ignored', value=dict(src=p['src'], mode=p['mode'], size=len(p['u_pdu'])))
                        continue
                    kind, nonce, sequence, payload = got
                    current = (session is not None and (p['src'], p['src_sap'], nonce)
                               == (session.node, session.sap, session.nonce))
                    if kind == OPEN:
                        if current:
                            note('repeat', value=sequence)
                        elif session is not None or closing is not None:
                            refuse(p, nonce, b'busy')
                        else:
                            try:
                                peer = payload.decode('ascii')
                            except UnicodeError:
                                peer = ''
                            if not (peer.replace('-', '').isalnum() and 0 < len(payload) <= CALLSIGN_BYTES):
                                refuse(p, nonce, b'callsign required')
                                continue
                            session = Session(p['src'], p['src_sap'], nonce, heard=sequence)
                            epoch += 1
                            self._emit('up', epoch, peer.upper())
                    elif not current:
                        note('stale', value=dict(src=p['src'], kind=kind))
                    elif kind == CLOSE:
                        retire('caller closed')
                    elif kind == LINE and sequence <= session.heard:
                        note('repeat', value=sequence)
                    elif kind == LINE and sequence == session.heard + 1:
                        session.heard = sequence
                        if closing is None:
                            self._emit('data', epoch, payload)
                    else:
                        # In-order ARQ never skips: a gap means lost input.
                        note('gap', value=sequence)
                        if closing is None:
                            hangup()
                elif p.type in (P.UNIDATA_REQUEST_CONFIRM, P.UNIDATA_REQUEST_REJECTED):
                    confirmed = p.type == P.UNIDATA_REQUEST_CONFIRM
                    if closing is not None and ours(p, CLOSE, closing[1][0]):
                        if not resend(closing[1], p):
                            retire('hung up' if confirmed else f'goodbye undelivered (reason {p["reason"]})')
                    elif page is not None and ours(p, PAGE, page[2][0]):
                        if resend(page[2], p):
                            continue
                        token, output_id, (sequence, _, _), size = page
                        page = None
                        note('settled', output_id=output_id, value='drained' if confirmed else 'failed',
                             detail='' if confirmed else f'reason {p["reason"]}')
                        if confirmed:
                            self._emit('drain', epoch, Drain(token, output_id, size, size, sequence))
                        elif closing is None:
                            hangup()
            if session is not None and closing is None and page is None:
                try:
                    token, output_id, data = self.commands.get_nowait()
                except queue.Empty:
                    continue
                if token.epoch != epoch:
                    continue
                page = token, output_id, say(PAGE, data), len(data)
                note('sent', output_id=output_id, session_id=token.session_id, value=data.hex())
