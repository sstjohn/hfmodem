# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""P4 source stream and ownership of bytes lent by the ARQ."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from copy import deepcopy
from functools import lru_cache

from . import compress, spec
from .p4credit import SourceReceipt, SourceResult
from .cipher import Field
from .p4frame import Frame, ProtocolStatus
from .p4observation import Kind


RECUT_BYTES = 22, 40, 69, 141, 203, 514, 1031, 1549, 2066
RECUT_TAIL = 16


class P4StreamFailure(ValueError):
    """The application stream can no longer be reconstructed on this link."""


class P4LateFrame(Exception):
    pass


class OpenedFrame(Frame):
    """A frame whose data a payload cipher has opened, to be opened once."""


SPEEDS = {Kind.BODY: {31: 5}, Kind.CHIRP: {22: 1},
          Kind.NORMAL: {40: 5, 84: 6, 128: 7, 172: 9},
          Kind.LONG: {40: 2, 69: 3, 141: 4, 203: 5, 514: 6, 1031: 7, 1549: 8, 2066: 9, 2584: 10}}
"""The speed level of each packet kind by the bytes of its field."""


def packet_form(kind, size, status, empty=False):
    """What a payload cipher is told about a packet; speed 0 is one of no known size."""
    return Field(4, SPEEDS[kind].get(size, 0), kind in (Kind.LONG, Kind.CHIRP),
                 kind == Kind.BODY, status, empty)


def opened(arq, reg, *, sending, sent=False):
    """The observation with its frame in the clear. ``sending`` says that this
    station has sent, and a break-in packet takes the turn from it. ``sent`` says
    that all of the queue has been on the air."""
    obs, cipher = reg.observation, getattr(arq, 'cipher', None)
    if cipher is None or obs.frame is None or isinstance(obs.frame, OpenedFrame):
        return reg
    frame, status, n = obs.frame, obs.frame.status, len(obs.frame.data)
    text = cipher.open(frame.data, packet_form(obs.kind, n, status.byte),
                       turned=sending and obs.kind == Kind.BODY and not arq._outbuf,
                       sent=sending and sent)
    if text is None and status.protocol != ProtocolStatus.CLOSE:
        return replace(reg, observation=replace(obs, frame=None))
    if not text:
        text, status = frame.data[:3] if observed_extension(frame) else b'', replace(status, source_mode=0)
    return replace(reg, observation=replace(obs, frame=OpenedFrame(
        text.ljust(n, bytes([spec.IDLE])), status, frame.crc)))


def _admitted_extension(status, data):
    # The three extension bytes precede the coding tree, including on 0x92.
    return (status.extended
            and status.protocol != ProtocolStatus.CLOSE
            and data.startswith(b"\x01\x01\x01"))


def _echo(field, body):
    """How many leading bytes of `field` re-send `body` from byte zero."""
    if field.startswith(body):
        return len(body)
    return len(field) if body.startswith(field) else 0


def observed_extension(frame):
    return _admitted_extension(frame.status, frame.data)


def readable_source(status, data):
    """Whether this frame's text type decodes to whole characters. A run whose
    count is in the next frame does not, and type 3 is reserved."""
    if status.source_mode:
        return _decoded(status, data) is not None
    return not status.extended or _admitted_extension(status, data)


@lru_cache(maxsize=16)
def _decoded(status, data):
    if not compress.bit_stream(status.source_mode):
        return None
    if status.extended and not _admitted_extension(status, data):
        return None
    # Each field starts at the base tree. Even the last byte can contain
    # both text and the beginning of an IDLE code.
    decoder = compress.Decoder()
    text = decoder.feed(data[3:] if status.extended else data,
                        status.source_mode, spec.Protocol.PACTOR3)
    return None if decoder.unfinished else text


def source_payload(status, data):
    """The source bytes a frame carries, less an admitted extension prefix and fill."""
    if status.source_mode:
        return _decoded(status, bytes(data)) or b''
    return spec.field_payload(data[3:] if _admitted_extension(status, data) else data)


@dataclass
class _Credit:
    prefix: bytes
    provenance: str
    state: str = 'candidate'
    cursor: int = 0
    held: bytes = b''
    expected_counter: int | None = None
    # Rule 7: behind robust shorts the matched bytes are the body again,
    # never held for release as new source.
    repeat: bool = False

    @property
    def live(self):
        return self.state in ('candidate', 'armed', 'matching')


class P4Host:
    def __init__(self, host=None, *, terminal=True):
        self.host = host
        self.terminal = terminal
        # A block the packet link began can end here.
        begun = getattr(getattr(host, 'arq', None), '_rx_si', None)
        self.supervisor = compress.Supervisor() if begun is None else deepcopy(begun)
        self.last = None
        self.last_credit = 0
        self.result = SourceResult()
        self._receipts = {}
        self._active = None
        self._changeover_receipt = None
        self._legacy_serial = 0
        self.failure = None
        self._admit = None
        self._delivery_journal = None
        self._transaction = False
        self._effect_cursor = 0
        self._reset_source()
        self._body = None
        self._source_suspended = False

    def candidate(self, receipt, prefix, provenance):
        if receipt in self._receipts:
            return
        # A BODY has 31 wire bytes. Its decoded prefix can be longer.
        if not prefix or provenance not in ('opening', 'changeover', 'body'):
            raise ValueError('invalid BODY credit candidate')
        if self.failure:
            raise P4StreamFailure(self.failure)
        if self._active is not None:
            raise ValueError('cancel the previous BODY receipt before registering another')
        self._receipts[receipt] = _Credit(bytes(prefix), provenance)
        self._active = receipt
        self._body = bytes(prefix)
        if provenance == 'changeover':
            self._changeover_receipt = receipt

    def arm(self, receipt):
        credit = self._receipts.get(receipt)
        if credit is None:
            return 'ineligible'
        if not credit.live:
            return 'spent'
        if credit.state == 'candidate':
            credit.state = 'armed'
        return 'armed'

    def _result(self, receipt, before=0, *, delivery=b'', duplicate=False,
                committed=0, released=0, reason=None, replayed=0, new=0,
                resegmented=False):
        credit = self._receipts.get(receipt)
        held = len(credit.held) if credit else 0
        self.last_credit = committed
        self.result = SourceResult(
            delivery=delivery, duplicate=duplicate, held_delta=held-before,
            held_total=held, committed_credit=committed, released_source=released,
            state=credit.state if credit else 'idle', cursor=credit.cursor if credit else 0,
            expected_counter=credit.expected_counter if credit else None,
            receipt=receipt, reason=reason, incomplete=self.supervisor._state != compress._TEXT,
            replayed_source_bytes=replayed, new_source_bytes=new, resegmented=resegmented)
        return self.result

    @contextmanager
    def admission(self, admit):
        previous = self._admit
        if admit is not None:
            self._admit = (lambda: previous() and admit()) if previous else admit
        try:
            yield
        finally:
            self._admit = previous

    def _guarded(self, token, call, admit=None):
        """Retry source parsing without repeating completed external effects.

        A callback may succeed before the next callback exhausts admission.
        Parsing state can be restored, but that successful delivery cannot be
        undone. A bounded journal retains its exact callback identity until
        this same operation completes; another operation cannot bypass it.
        """
        admit = admit or self._admit
        journal = self._delivery_journal
        if self._transaction:
            with self.admission(admit):
                return call()
        if journal is not None:
            if journal['token'] != token:
                raise P4LateFrame
            admit = admit or journal['admit']
        if admit is None:
            return call()
        if not admit():
            if journal is None and token[0] != 'accept':
                self._delivery_journal = dict(token=token, done=[], admit=admit)
            raise P4LateFrame
        fields = ('last', 'last_credit', 'result', 'supervisor', '_receipts', '_active',
                  '_changeover_receipt', '_legacy_serial', 'failure', '_source_kind',
                  '_source_counter', '_source_width', '_covered', '_resegmented', '_shorts',
                  '_unread_shorts', '_body', '_source_suspended')
        saved = {name: deepcopy(getattr(self, name)) for name in fields}
        if journal is None:
            journal = dict(token=token, done=[], admit=admit)
            self._delivery_journal = journal
        self._effect_cursor = 0
        self._transaction = True
        try:
            with self.admission(admit):
                result = call()
        except P4LateFrame:
            for name, value in saved.items():
                setattr(self, name, value)
            # A refused release must retain admission across a later timeout or
            # shutdown, even when no callback has completed yet.
            if not journal['done'] and token[0] == 'accept' and not journal.get('release'):
                self._delivery_journal = None
            raise
        except Exception:
            # Ordinary stream failures retain their existing committed state.
            self._delivery_journal = None
            raise
        else:
            self._delivery_journal = None
            return result
        finally:
            self._transaction = False

    def _callback(self, name, *args):
        journal = self._delivery_journal if self._transaction else None
        identity = (name, args)
        if journal is not None and self._effect_cursor < len(journal['done']):
            if journal['done'][self._effect_cursor] != identity:
                raise P4StreamFailure('inconsistent retry of partially delivered P4 source')
            self._effect_cursor += 1
            return
        if self._admit is not None and not self._admit():
            raise P4LateFrame
        getattr(self.host, name)(*args)
        if journal is not None:
            journal['done'].append(identity)
            self._effect_cursor += 1
        listener = getattr(getattr(self.host, 'arq', None), 'rx_listener', None)
        if name == 'deliver' and listener is not None:
            listener(dict(direction='rx', delivered=bytes(args[0])))

    def _feed(self, field):
        payload = self.supervisor.feed(field)
        if self._admit is not None and not self._admit():
            raise P4LateFrame
        if self.host is not None:
            guarded = self._admit is not None and hasattr(self.host, '_p4_sf8_admit')
            if guarded:
                previous = self.host._p4_sf8_admit
                self.host._p4_sf8_admit = self._admit
            try:
                if payload:
                    self._callback('deliver', payload)
                for block in self.supervisor.blocks:
                    self._callback('supervisor', *block)
                self.supervisor.blocks.clear()
            finally:
                if guarded:
                    self.host._p4_sf8_admit = previous
        return payload

    def _retire(self, receipt, state):
        credit = self._receipts[receipt]
        credit.state = state
        if self._active == receipt:
            self._active = None
        if self._changeover_receipt == receipt:
            self._changeover_receipt = None

    def _cancel(self, receipt):
        credit = self._receipts.get(receipt)
        if credit is None or not credit.live:
            return b'', 0
        held, credit.held = credit.held, b''
        if held and self._transaction and self._delivery_journal is not None:
            # An accept may cancel held source internally before its first
            # callback. Rollback must retain that release's admission too.
            self._delivery_journal['release'] = True
        self._retire(receipt, 'cancelled')
        return self._feed(held) if held else b'', len(held)

    def cancel(self, receipt, reason, *, admit=None):
        return self._guarded(("cancel", receipt),
                             lambda: self._cancel_result(receipt, reason), admit)

    def _cancel_result(self, receipt, reason):
        credit = self._receipts.get(receipt)
        before = len(credit.held) if credit else 0
        self._result(receipt, before)
        payload, released = self._cancel(receipt)
        return self._result(receipt, before, delivery=payload, released=released, reason=reason)

    @property
    def behind_shorts(self):
        return bool(self._shorts)

    def settle(self):
        """End the open BODY's credit: equal bytes after it are new source.

        Bytes held for a partly matched restart stay with their credit."""
        if self._active is None or self._receipts[self._active].held:
            return False
        self._retire(self._active, 'spent')
        self.last = self._body = None
        self._source_suspended = False
        return True

    def begin_epoch(self, epoch):
        receipt = self._active
        if receipt is not None and receipt.epoch != epoch:
            # The new answer epoch inherits unresolved source,
            # not the old epoch's answer authority (WS8EOC 12-11 06:02Z).
            self._rebind(replace(receipt, epoch=epoch))
        return self._active

    def _rebind(self, receipt):
        previous = self._active
        if receipt == previous:
            return
        self._receipts[receipt] = replace(self._receipts[previous])
        self._retire(previous, 'superseded')
        self._active = receipt
        if self._receipts[receipt].provenance == 'changeover':
            self._changeover_receipt = receipt

    def end_epoch(self, epoch, reason, *, terminal=False, preserve_source=False,
                  requesting=False, admit=None):
        return self._guarded(("end-epoch", epoch),
            lambda: self._end_epoch(epoch, reason, terminal=terminal,
                                    preserve_source=preserve_source,
                                    requesting=requesting), admit)

    def _end_epoch(self, epoch, reason, *, terminal=False, preserve_source=False,
                   requesting=False):
        receipt = self._active
        if receipt is not None and receipt.epoch != epoch:
            raise ValueError('cannot end a different active receive epoch')
        # Rule 7: a local turn cannot retire unresolved peer
        # source (WS8EOC-80 12-11 06:02Z; byte-ledger gate).
        result = (self._result(receipt, len(self._receipts[receipt].held), reason=reason)
                  if preserve_source and not terminal and receipt is not None
                  else self.cancel(receipt, reason))
        self._source_suspended = preserve_source and not terminal and receipt is not None
        if not requesting or self._source_counter is None:
            # Until our request is granted the peer still sends, and a counted
            # packet it repeats keeps its number.
            self.last = None
            self._reset_source()
        if not self._source_suspended:
            self._body = None
        if terminal and result.incomplete and self.failure is None:
            self.failure = reason + '; incomplete supervisor source'
        return result

    def _reset_source(self):
        self._source_kind = self._source_counter = None
        self._source_width = 0
        self._covered = b''
        self._resegmented = False
        self._reset_shorts()

    def _reset_shorts(self):
        self._shorts = []
        self._unread_shorts = set()

    def peer_short(self, counter, onset=None, *, repeat=False):
        """A robust short read between counted packets, or after a body, holds
        its counter in the sender's sequence; the packet after it carries
        that counter."""
        if self._source_counter is None and self._body is None:
            return
        if counter is None:
            if not self._shorts:
                self._unread_shorts.add(onset)
            elif onset not in self._unread_shorts:
                self._unread_shorts.clear()
        elif self._shorts[-1:] != [counter]:
            # A repeat or a better read of the same burst owns no extra counter.
            if repeat or onset in self._unread_shorts:
                self._unread_shorts.clear()
            self._shorts.append(counter)

    def _walk(self, counter, covered, field):
        """'same' or 'advance' for a packet behind robust shorts, else None.

        Rule 4 / row 12: refused bytes go on behind shorts, the first one
        counter past the refused packet (S1 92.100 c1 -> v8 c2, v59 c3, long
        c3; K4MSU-80 12-19 04:46Z c2 -> v43 c3, v42 c0, normal c0). The
        refused packet is the last taken one again or the one after it."""
        if self._shorts[-1:] != [counter]:
            # The packet after a short carries its counter; any other counter
            # means a packet went unread.
            return None
        refused = (self._shorts[0]-1-self._source_counter) % 4
        if refused == 2 and len(self._unread_shorts) == len(self._shorts) == 1:
            refused = 1
        take = min(len(field), len(covered))
        replay = take and field[:take] == covered[:take]
        if refused == 1:
            if replay:
                # A missed first short could hide a replay of taken bytes.
                self.failure = 'ambiguous P4 source replay: counter gap'
                raise P4StreamFailure(self.failure)
            return 'advance'
        return 'same' if refused == 0 and (replay or not covered or not field) else None

    def _recut_tail(self, kind, covered, field):
        """Where `field` resumes a packet we took whole and its sender cut shorter.

        The shorter copy went unread, and the word we held answered it. Text
        that repeats within the packet cannot tell a recut from new source.
        """
        forms = Kind.LONG, Kind.CHIRP
        if kind not in forms or self._source_kind not in forms:
            return None
        for width in RECUT_BYTES:
            tail = covered[width:]
            if (RECUT_TAIL <= len(tail) < len(field) and field.startswith(tail)
                    and covered.find(tail) == width):
                return width
        return None

    def _counted_source(self, kind, counter, field, wire_width):
        covered = self._covered
        same = counter == self._source_counter
        advance = (self._source_counter is not None
                   and counter == (self._source_counter+1) % 4)
        unresolved = len(covered) > self._source_width
        # Rows 11/12, rule 4: a fail-down recuts outstanding bytes; its
        # counter need not name the original cut. WS8EOC-80 12-17 14:14Z
        # SL6 c0 -> SL5 c1 starts at source offset 203. A complete, unique
        # smaller long field anchors that offset even if its c0 went unread.
        # Equal text in an ordinary next packet is still new source.
        recut = None
        if (not same and kind == self._source_kind == Kind.LONG
                and not unresolved and 0 < len(field) == wire_width < self._source_width):
            offset = covered.find(field)
            if offset >= 0 and covered.find(field, offset+1) < 0:
                recut = offset
        if recut is None and advance and not unresolved and wire_width < self._source_width:
            recut = self._recut_tail(kind, covered, field)
        take = min(len(field), len(covered))
        # Row 12, rule 4: a packet-kind change can restart the source after
        # intervening speed controls. That path requires the retained prefix
        # before crediting a counter-gap replay.
        restart = (recut is not None or kind != self._source_kind and self._source_width > 0
                   and (advance and len(field) >= self._source_width
                        and field[:take] == covered[:take]
                        or not advance and len(field) >= len(covered)
                        and field.startswith(covered)))
        walk = (None if self._source_counter is None or same or advance or restart
                else self._walk(counter, covered, field))
        same, advance = same or walk == 'same', advance or walk == 'advance'
        if self._source_counter is not None and not (same or advance or restart):
            # Rows 1/6, rule 4: new source advances one counter; a recut
            # retains its prefix. N5TRS 12-16 22:00Z c0 -> c2 loses c1.
            missing = ', '.join(f'c{(self._source_counter+i) % 4}'
                                for i in range(1, (counter-self._source_counter) % 4))
            self.failure = (f'P4 receive gap: {missing} missing between '
                            f'c{self._source_counter} and c{counter}; message incomplete')
            raise P4StreamFailure(self.failure)
        if recut is not None:
            covered = covered[recut:]
        elif advance and not restart:
            covered = covered[self._source_width:]
        take = min(len(field), len(covered))
        compatible = field[:take] == covered[:take]
        reason = None
        if (same or advance or restart) and compatible:
            novel = field[take:]
            covered += novel
            self._resegmented = same or unresolved or restart
            continuation = same or unresolved or restart
        else:
            if unresolved:
                self.failure = ('ambiguous P4 source replay: overlap mismatch'
                                if same or advance else 'ambiguous P4 source replay: counter gap')
                raise P4StreamFailure(self.failure)
            if self._source_counter is not None:
                reason = 'unclassified same-counter source'
            novel, covered, take = field, field, 0
            self._resegmented = False
            continuation = False
        self._source_kind = kind
        self._source_counter = counter
        self._source_width = len(field)
        self._covered = covered
        self._reset_shorts()
        return novel, take, continuation, reason

    def accept(self, frame, *, opening_prefix=None, body_long=False, changeover=False,
               counted=False, receipt_context=None, admit=None):
        return self._guarded(('accept', frame.status.byte, frame.data),
            lambda: self._accept(frame, opening_prefix=opening_prefix, body_long=body_long,
                                 changeover=changeover, counted=counted,
                                 receipt_context=receipt_context), admit)

    def _accept(self, frame, *, opening_prefix=None, body_long=False, changeover=False,
                counted=False, receipt_context=None):
        context_receipt = receipt_context.receipt if receipt_context else None
        receipt = self._active if self._active is not None else context_receipt
        credit = self._receipts.get(receipt)
        before = len(credit.held) if credit else 0
        self._result(receipt, before)
        if self.failure:
            raise P4StreamFailure(self.failure)
        field = frame.data
        status = frame.status
        if not readable_source(status, field):
            if status.source_mode:
                reason = f"unsupported P4 source status 0x{status.byte:02x}"
                self._result(receipt, before, reason=reason)
                raise P4StreamFailure(reason)
            prefix = field[:2 + field[1]] if len(field) >= 2 else field
            reason = (f"unsupported P4 extended status 0x{status.byte:02x} "
                      f"prefix {prefix.hex()}")
            payload, released = self._cancel(receipt)
            self._result(receipt, before, delivery=payload, released=released, reason=reason)
            # Source we cannot read stands between any shorts and what follows.
            self._reset_shorts()
            self._body = None
            if self.terminal:
                self.failure = reason
            raise P4StreamFailure(reason)
        identity = (status.byte, frame.data)
        kind = receipt_context.kind if receipt_context else Kind.NORMAL if counted else None
        if (kind == Kind.BODY and status.protocol in (0, 2)
                and credit is not None and credit.live
                and status.counter == receipt.identity[0] & 3
                and source_payload(status, field) == credit.prefix):
            # Rule 7: this unresolved BODY is a retry, even
            # across our acquisition; a spent receipt cannot suppress a new write.
            if not self._source_suspended:
                self._result(receipt, before, delivery=None, duplicate=True,
                             replayed=len(credit.prefix))
                return None
            if context_receipt is not None:
                self._rebind(context_receipt)
                receipt = context_receipt
                credit = self._receipts[receipt]
            credit.cursor, credit.held, credit.expected_counter = 0, b'', None
            if credit.state == 'matching':
                credit.state = 'armed'
            self.last = identity
            self._source_suspended = False
            self._reset_source()
            self._result(receipt, before, delivery=b'', duplicate=True,
                         replayed=len(credit.prefix))
            return b''
        self._source_suspended = False
        # Rule 7: shorts after a body re-send its bytes from byte 0 in the
        # form they announce (N5TW-20 12-19 15:16Z: c0 body, v5, v52, then
        # a c2 chirp carrying its first 22 bytes).
        shorts = self._shorts
        behind = bool(shorts) and self._body is not None
        # Chirps carry the same counted source, even when a long field is
        # retransmitted as several 22-byte fields. Opening BODY credit has its
        # own receipt/counter rules below and must resolve before this history.
        counted_source = (kind in (Kind.NORMAL, Kind.LONG)
                          or kind == Kind.CHIRP and not (credit and credit.live))
        if not counted_source:
            self._reset_source()
        if identity == self.last:
            if counted_source:
                self._source_kind = kind
            self._result(receipt, before, delivery=None, duplicate=True,
                         replayed=len(source_payload(status, field)),
                         resegmented=self._resegmented)
            return None
        if self._admit is not None and not self._admit():
            raise P4LateFrame
        self.last = identity
        field = source_payload(status, field)
        replayed, continuation, source_reason = 0, False, None
        if counted_source:
            field, replayed, continuation, source_reason = self._counted_source(
                kind, status.counter, field, len(frame.data))
        new = len(field)
        payload, released, committed = b'', 0, 0
        interrupted, reason = False, None
        # A request holding no source leaves the BODY's bytes owed (row 14).
        request = kind == Kind.BODY and not field and status.protocol != 1
        if credit is not None and credit.live and not continuation and not request:
            matching = credit.state == 'matching'
            chirp = (kind == Kind.CHIRP and context_receipt == receipt
                     and status.protocol == 3)
            if chirp and (matching or not status.extended
                          and (credit.state == 'armed' or behind)):
                # The first chirp carries the last short's counter; an armed
                # credit with none read is c1.
                expected = (credit.expected_counter if matching
                            else shorts[-1] if shorts else 1)
                remaining = credit.prefix[credit.cursor:]
                take = min(len(field), len(remaining))
                if status.counter == expected and field[:take] == remaining[:take]:
                    credit.state = 'matching'
                    credit.repeat = credit.repeat or behind
                    self._changeover_receipt = None
                    credit.expected_counter = (status.counter+1) % 4
                    credit.cursor += take
                    if not credit.repeat:
                        credit.held += field[:take]
                    if field and credit.cursor == len(credit.prefix):
                        committed = len(credit.prefix)
                        credit.held = b''
                        self._retire(receipt, 'committed')
                        self._body = None
                        payload = self._feed(field[take:])
                    self._result(receipt, before, delivery=payload, committed=committed,
                                 replayed=take)
                    return payload
                if behind and field and _echo(field, credit.prefix):
                    self._result(receipt, before, delivery=b'', duplicate=True,
                                 replayed=len(field))
                    return b''
                interrupted = True
                reason = 'counter gap' if status.counter != expected else 'prefix mismatch'
            elif matching or kind == Kind.CHIRP:
                interrupted = True
                reason = 'incompatible source' if matching else 'ineligible chirp'
            elif receipt_context is not None and context_receipt != receipt:
                interrupted = True
                reason = 'lost receipt'
            elif kind == Kind.BODY and identity != receipt.identity:
                interrupted = True
                reason = 'incompatible BODY'
            elif status.protocol == 1:
                interrupted = True
                reason = 'source close'
            if interrupted:
                payload, released = self._cancel(receipt)
            elif counted or kind in (Kind.NORMAL, Kind.LONG) or opening_prefix is not None:
                legacy_changeover = self._changeover_receipt == receipt and counted
                self._retire(receipt, 'spent')
                if body_long and kind == Kind.LONG and (
                        status.counter == 2 or credit.provenance == 'body'):
                    # Row 14 / rule 7: the announced c2 long repeats its
                    # BODY from byte zero; a differing head owns new source.
                    # A BODY read behind our grant restarts in c2 or c1
                    # (VE3KPG-80 12-18 07:12Z and 07:13Z).
                    if field.startswith(credit.prefix):
                        committed = len(credit.prefix)
                        field = field[committed:]
                        replayed += committed
                        new -= committed
                    else:
                        reason = 'BODY-to-long prefix mismatch'
                elif (opening_prefix is not None and len(opening_prefix) == 31
                        and not status.extended and status.counter == 1
                        and status.protocol != 1 and len(frame.data) > 31
                        and field.startswith(credit.prefix) and credit.prefix == opening_prefix):
                    committed = len(credit.prefix)
                    field = field[committed:]
                elif legacy_changeover and field.startswith(credit.prefix):
                    committed = len(credit.prefix)
                    field = field[committed:]
        elif (not continuation and receipt_context is None and opening_prefix is not None
                and len(opening_prefix) == 31 and not status.extended
                and status.counter == 1 and status.protocol != 1
                and len(frame.data) > 31 and field.startswith(opening_prefix)):
            committed = 31
            field = field[31:]
        if behind and not (continuation or committed) and field and (
                echo := _echo(field, self._body)):
            # Behind its shorts the body's bytes are a repeat, whether its
            # credit is live or already resolved.
            field = field[echo:]
            replayed += echo
            new -= echo
            reason = None
        if changeover and field and self._active is not None:
            flushed, extra = self._cancel(self._active)
            payload += flushed
            released += extra
        if field or committed:
            # Read again whole, the BODY owes nothing: equal bytes in a later
            # packet are its counter's to judge.
            self._body = None
        payload += self._feed(field)
        if changeover and field:
            new_receipt = context_receipt
            if new_receipt is None:
                self._legacy_serial += 1
                new_receipt = SourceReceipt(-1, (Kind.BODY, self._legacy_serial), identity)
            self.candidate(new_receipt, field, 'changeover')
        self._result(receipt, before, delivery=payload, committed=committed,
                     released=released, reason=reason or source_reason,
                     replayed=replayed, new=new, resegmented=self._resegmented)
        if kind == Kind.BODY or kind == Kind.CHIRP and not counted_source:
            self._reset_source()
        return payload


def prefix(source, size):
    """The lender's escaped-byte boundary, without changing its ownership."""
    end = min(size, len(source))
    i = 0
    while i < end:
        width = 2 if source[i] == compress.SB else 1
        if i+width > end:
            return source[:i]
        i += width
    return source[:end]


class P4Outbox:
    def __init__(self, arq):
        # The opening can preempt the next P1 packet after the ARQ cuts it.
        arq.requeue_unkeyed()
        self.arq = arq
        self.inflight = self.held = b""

    @property
    def queued(self):
        return bool(self.arq._outbuf)

    def ahead(self, n):
        """The field the next transfer would lend, and whether more lies behind it."""
        field = prefix(bytes(self.arq._outbuf), n)
        return field, len(self.arq._outbuf) > len(field)

    def transfer(self, n=31):
        if not self.inflight:
            self.inflight = (self.arq.lend_bytes(n, held=self.held) if self.held
                             else self.arq.lend_bytes(n))
        return self.inflight

    def hold(self, successor=b""):
        """A keyed successor still sits at the head of the queue."""
        self.held, self.inflight = self.inflight, b""
        if successor:
            self.held += self.arq.lend_bytes(len(successor), held=self.held)

    def confirm_held(self):
        if self.inflight:
            self.arq.settle_bytes(self.held, remaining=self.inflight)
        else:
            self.arq.settle_bytes(self.held)
        self.held = b""

    def requeue_all(self):
        if self.held or self.inflight:
            self.arq.return_bytes(self.held + self.inflight)
            self.held = self.inflight = b""

    def commit(self):
        if self.inflight:
            self.arq.settle_bytes(self.inflight)
            self.inflight = b""

    def requeue(self):
        if self.inflight:
            if self.held:
                self.arq.return_bytes(self.inflight, held=self.held)
            else:
                self.arq.return_bytes(self.inflight)
            self.inflight = b""
