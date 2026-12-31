# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SITOR mode A: one end of the two-way link, a 450 ms cycle at a time.

``Link`` knows no audio and no clock. Each cycle its owner puts `transmit` on the air
and hands `receive` what came back: ``expects`` words, None for one that did not have
the constant ratio. The caller transmits first in a cycle.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from hfmodem.lanner import ccir476, ita2
from hfmodem.lanner.identity import SIGNALS, Identity

CYCLE_S = 0.45
WORD_S = 0.07
BLOCK_S = 3 * WORD_S

CALL_CYCLES = 128
LOST_CYCLES = 32
END_SENDS = 4
CHECK_SENDS = 4

#: The answer was one that restores another contact (M.625 3.5.7 and 3.5.8).
TAKEN = "the station is waiting for another caller to come back; call again in a minute"


def _service(name: str) -> int:
    return ccir476.word([c == "B" for c in ccir476.SERVICE_SIGNALS[name]])


CS1, CS2, CS3, CS4, CS5 = (_service(f"CS{k}") for k in range(1, 6))
ALPHA, BETA, RQ = _service("idle_alpha"), _service("idle_beta"), _service("signal_repetition")
CS = {1: CS1, 2: CS2}

QUERY = (RQ, RQ, RQ)
IDLE = (BETA, BETA, BETA)
TURN = (BETA, ALPHA, BETA)
END = (ALPHA, ALPHA, ALPHA)

_CODE = {row[1]: ccir476.from_ita2(sum((z == "Z") << i for i, z in enumerate(row[3])))
         for row in ccir476.CCIR476_TABLE}
_LETTER = {w: name for name, w in _CODE.items() if len(name) == 1}
_LTRS, _FIGS = _CODE["LTRS"], _CODE["FIGS"]
_PLUS, _QUERY, _WRU = _CODE["Z"], _CODE["B"], _CODE["D"]
OVER = (_FIGS, _PLUS, _QUERY)
WHO = (_FIGS, _WRU, BETA)


def call_blocks(identity: Identity) -> list[tuple[int, ...]]:
    x = [_CODE[c] for c in identity.signals]
    if len(x) == 4:
        return [(x[0], RQ, x[1]), (x[2], x[3], RQ)]
    return [(x[0], RQ, x[1]), (RQ, x[2], x[3]), tuple(x[4:])]


def _identity_blocks(identity: Identity) -> list[tuple[int, ...]]:
    y = [_CODE[c] for c in identity.signals]
    return [(y[0], ALPHA, y[1]), (ALPHA, y[2], y[3]), tuple(y[4:]), QUERY]


def _identity_part(step: int, words) -> str:
    """The letters in identification block ``step``, "" if these words are not one."""
    fixed = {0: 1, 1: 0}.get(step)
    if fixed is not None and words[fixed] != ALPHA:
        return ""
    letters = [_LETTER.get(w, "") for k, w in enumerate(words) if k != fixed]
    return "".join(letters) if all(c and c in SIGNALS for c in letters) else ""


@dataclass(frozen=True)
class Event:
    kind: str   # LINKED RESUMED (`_resumed`) TEXT IDLE DELIVERED SENDING RECEIVING REPHASING ENDED
    text: str = ""


class Link:
    STANDBY = "standby"
    CALLING = "calling"             # caller, sends the call signal
    IDENTIFYING = "identifying"     # caller, sends its own identity
    ANSWERING = "answering"         # called, until the caller has identified itself
    SENDING = "sending"             # has the traffic
    YIELDING = "yielding"           # had the traffic, answers CS3
    RECEIVING = "receiving"
    TAKING = "taking"               # sends CS3
    STARTING = "starting"           # has taken the traffic, waits for the first request
    CLOSED = "closed"               # confirms an end of communication as often as it is sent
    LOST = "lost"                   # called, waits to be called again

    def __init__(self, own=(), *, answerback: str = "", rephase: bool = True, quiet_s: float = 0,
                 tell=lambda ev: None) -> None:
        self.own = [Identity.parse(i) for i in own]
        self.encode(answerback)
        self.answerback = answerback
        self.may_rephase = rephase
        self.quiet_cycles = round(quiet_s / CYCLE_S)    # without text either way, then close; 0 for never
        self.tell = tell
        self._reset()

    def _reset(self) -> None:
        self.state = self.STANDBY
        self.caller = False
        self.peer: Identity | None = None       # the station at the other end, once known
        self.called: Identity | None = None     # whom the call was for
        self._own: Identity | None = None
        self._rephasing = self._had_traffic = self._resuming = False
        self._idle = 0                          # cycles without progress
        self._quiet = 0                         # and without text
        # What the operator wants next.
        self._over = self._take = self._close = self._who = False
        self._why = "ended"
        # Traffic. The number is of the block being sent or, receiving, the one wanted.
        self._text: deque[str] = deque()
        self._words: deque[int] = deque()       # of the last character begun, if it is not all sent
        self._begun = ""                        # the characters the last block carries any of
        self._reply: deque[tuple[int, ...]] = deque()
        self._undelivered = False
        self._number = 1
        self._block: tuple[int, ...] | None = None
        self._ask = False
        self._ends = 0
        self._fresh = 0
        self._lacking = False
        self._encoder = ita2.Encoder("itu")
        self._decoder = ita2.Decoder("itu", unshift_on_space=False)
        self._case = _LTRS                      # as the last shift either way left it
        self._tail: tuple[int, ...] = ()
        # Phasing and identification.
        self._step = 0
        self._letters = ["", "", ""]
        self._answer = self._final = None       # what ANSWERING and CLOSED send
        self._wrong: int | None = None
        self._wrongs = 0
        self._heard: list[tuple[int, ...]] = []

    # -- what the operator asks for ---------------------------------------------------

    @property
    def linked(self) -> bool:
        return self.state not in (self.STANDBY, self.CLOSED)

    @property
    def waiting(self) -> int:
        """Characters of ours the other end has not confirmed."""
        return len(self._text) + bool(self._undelivered and not self._text)

    def call(self, identity: Identity) -> None:
        if self.linked:
            raise ValueError("already in a contact")
        own = next((i for i in self.own if len(i.signals) == 7), None)
        if len(identity.signals) == 7 and own is None:
            raise ValueError("a nine-digit call needs a nine-digit address of your own")
        self._reset()
        self.caller, self.called, self.peer, self._own = True, identity, identity, own
        self._enter(self.CALLING)

    @staticmethod
    def encode(text: str) -> None:
        """Raise for a character telex has not got."""
        bad = ita2.Encoder("itu").feed(text)[1]
        if bad:
            raise ValueError(f"no telex character for {''.join(sorted(set(bad)))!r}")

    def send(self, text: str) -> None:
        self._need_link()
        self.encode(text)
        self._text.extend(text)
        self._undelivered = bool(self._text) or self._undelivered

    def forget(self) -> str:
        """Drop the text that has not been started on, and return it."""
        text = "".join(self._text)
        self._text.clear()
        return text

    def over(self) -> None:
        """Hand the traffic over once our text has gone."""
        self._need_link()
        self._over = True

    def take(self) -> None:
        """Take the traffic from the other end."""
        self._need_link()
        self._take = not self._sending

    def who(self) -> None:
        """Ask for the other end's answerback."""
        self._need_link()
        self._who = True

    def close(self) -> None:
        """End the contact once our text has gone, taking the traffic first if need be."""
        self._need_link()
        if self.state in (self.CALLING, self.LOST):
            self.drop()
            return
        self._close = True
        self._take = not self._sending

    def drop(self) -> None:
        """Stop now, with nothing more on the air."""
        if self.linked:
            self._end("stopped")
        self._enter(self.STANDBY)

    def fail(self, why: str) -> None:
        self._end(why)

    def _need_link(self) -> None:
        if not self.linked:
            raise ValueError("not in a contact")

    @property
    def _sending(self) -> bool:
        return self.state in (self.SENDING, self.STARTING)

    # -- the cycle ----------------------------------------------------------------------

    @property
    def expects(self) -> int:
        """How many words to look for. Of the three RQ that answer a turn the first is
        enough, and a caller has no time for the rest."""
        return 1 if self.state in (self.CALLING, self.IDENTIFYING, self.SENDING,
                                   self.YIELDING, self.STARTING) else 3

    @property
    def outgoing(self) -> tuple[int, ...] | None:
        """What `transmit` would send now: a block, one signal, or nothing."""
        s = self.state
        if s == self.CALLING:
            blocks = call_blocks(self.called)
            return blocks[self._step % len(blocks)]
        if s == self.IDENTIFYING:
            return _identity_blocks(self._own)[self._step]
        if s == self.ANSWERING:
            return (self._answer,)
        if s == self.SENDING:
            return QUERY if self._ask else self._block
        if s == self.YIELDING:
            return TURN
        if s == self.RECEIVING:
            return (CS[self._number],)
        if s == self.TAKING:
            return (CS3,)
        if s == self.STARTING:
            return (RQ,) if self.caller else QUERY
        return None if s != self.CLOSED or self._answer is None else (self._answer,)

    @property
    def outgoing_text(self) -> str:
        if self.state != self.SENDING or self._ask:
            return ""
        return self._begun[:-1] if self._words else self._begun

    def transmit(self) -> tuple[int, ...] | None:
        """`outgoing`, which has now been sent."""
        out = self.outgoing
        self._ends += out == END
        if self.state == self.CLOSED:
            self._answer = None
        return out

    def receive(self, words) -> None:
        words = tuple(words)
        self._idle += 1
        if not self._called_again(words):
            on = {self.CALLING: self._on_call, self.IDENTIFYING: self._on_check,
                  self.ANSWERING: self._on_identity, self.SENDING: self._on_control,
                  self.YIELDING: self._on_yield, self.RECEIVING: self._on_block,
                  self.TAKING: self._on_take, self.STARTING: self._on_start,
                  self.CLOSED: self._on_closed}.get(self.state)
            if on is not None:
                on(words)
        if self.state in (self.SENDING, self.RECEIVING):
            self._quiet += 1
            if self._quiet == self.quiet_cycles:
                self.close()
        self._watch()

    def _watch(self) -> None:
        s = self.state
        limit = {self.CALLING: LOST_CYCLES if self._rephasing else CALL_CYCLES,
                 self.CLOSED: END_SENDS + 1}.get(s, LOST_CYCLES)
        if self._idle < limit or s == self.STANDBY:
            return
        if s == self.CLOSED:
            self._enter(self.STANDBY)
        elif self._rephasing or s == self.LOST:
            self._end("lost, and not restored")
        elif s == self.CALLING:
            self._end("no answer")
        elif s in (self.IDENTIFYING, self.ANSWERING) or self._block == END or not self.may_rephase:
            self._end("lost")
        else:
            self._had_traffic = s in (self.SENDING, self.STARTING, self.YIELDING)
            self._rephasing, self._lacking, self._step = True, True, 0
            self._enter(self.CALLING if self.caller else self.LOST)
            self.tell(Event("REPHASING"))

    def _enter(self, state: str) -> None:
        self.state, self._idle = state, 0
        if state == self.RECEIVING and self._close:
            self._take = True

    def _end(self, why: str, state: str = STANDBY) -> None:
        self._enter(state)
        self.tell(Event("ENDED", why))

    # -- phasing and identification -------------------------------------------------------

    def answer(self, identity: Identity) -> None:
        """Another station has sent this call signal, one of ours."""
        restoring = self.state == self.LOST and identity == self.called
        if not restoring:
            if self.linked:
                self._end("lost, and called on another number")
            self._reset()
        self.called = identity
        if len(identity.signals) == 7:
            self._step, self._letters = 0, ["", "", ""]
            self._answer = CS5 if restoring else CS4
            self._enter(self.ANSWERING)
        elif restoring:
            self._restore()
        else:
            self._begin()

    def _called_again(self, words) -> bool:
        """The caller has given up before us and calls on the old cycle. Seven-signal
        calls need noticing, for their third block would pass as text."""
        if (self.caller or self.called is None or len(self.called.signals) != 7 or len(words) != 3
                or self.state in (self.LOST, self.ANSWERING, self.STANDBY, self.CLOSED)):
            return False
        self._heard = (self._heard + [words])[-3:]
        if self._heard != call_blocks(self.called) or not self.may_rephase:
            return False
        self._had_traffic = self.state in (self.SENDING, self.STARTING, self.YIELDING)
        self._rephasing = self._lacking = True
        self._enter(self.LOST)
        self.answer(self.called)
        return True

    def _begin(self) -> None:
        """The called station starts by receiving, and decides what the caller starts with."""
        self.tell(Event("LINKED", str(self.peer or "")))
        if not self.caller:
            self._receive_from(1)
            self._lacking = True            # CS3 now would send the caller away

    def _restore(self) -> None:
        """The called station's part of a restored link: ask for the block we lack, or for the
        traffic back."""
        self._rephasing = False
        if self._had_traffic:
            self._resuming = True           # which of our blocks is missing comes with the request
            self._enter(self.TAKING)
        else:
            self._enter(self.RECEIVING)
            self._resumed()

    def _resumed(self, missing: str = "") -> None:
        """Four signals don't say who sends them, and it may be somebody else by now. The
        rest of our text, ``missing`` of the last block first, is then not sent but told."""
        left = ""
        if len(self.called.signals) == 4:
            if missing:
                self._block = None
            self._unsend(missing or self._stranded)
            left = self.forget()
            self._undelivered = False
        self.tell(Event("RESUMED", left))

    def _phased(self, cs: int) -> None:
        """The caller's part, on the first control signal that answers."""
        restored, self._rephasing = self._rephasing, False
        if restored:
            self.tell(Event("RESUMED"))
        else:
            self._begin()
        if cs == CS3:
            self._yield(self._number, fresh=not restored)
            return
        number = 1 if cs == CS1 else 2
        if restored and not self._had_traffic and not self._take:
            self._number, self._block = number, OVER
            self._enter(self.SENDING)
        else:
            self._send_from(number)

    def _on_call(self, words) -> None:
        cs = words[0]
        self._step += 1
        if cs in (CS1, CS2) or cs == CS3 and self._rephasing:
            self._phased(cs)
        elif cs == CS3:
            self._end(TAKEN)
        elif cs == CS4 and self._rephasing:
            self._part("lost, and not restored")
        elif cs == CS5 and not self._rephasing:
            self._part(TAKEN)
        elif cs in (CS4, CS5) and self.called.signals[4:]:
            self._step, self._wrong, self._wrongs = 0, None, 0
            self._enter(self.IDENTIFYING)

    def _part(self, why: str) -> None:
        """Send the end of communication."""
        self._why, self._number, self._block, self._ask = why, 1, END, False
        self._enter(self.SENDING)

    def _on_check(self, words) -> None:
        got = words[0]
        if self._step == 3:
            if got in (CS1, CS2, CS3):
                self._phased(got)
        elif got in (None, RQ, CS4, CS5):
            pass
        elif _LETTER.get(got) == self.called.checks[self._step]:
            self._step, self._wrong, self._wrongs, self._idle = self._step + 1, None, 0, 0
        elif got == self._wrong:
            self._part("answered by another station")
        else:
            self._wrong, self._wrongs = got, self._wrongs + 1
            if self._wrongs > CHECK_SENDS:
                self._end("answered by another station")

    def _on_identity(self, words) -> None:
        if words == END:
            self._answer = self._final = CS1
            if self._rephasing:
                self._enter(self.LOST)
            else:
                self._end("ended by the other station", self.CLOSED)
            return
        if self._step == 3 and words == QUERY:
            self._identified(Identity("".join(self._letters)))
            return
        for step in (self._step, self._step - 1):
            part = _identity_part(step, words) if 0 <= step < 3 and None not in words else ""
            if not part:
                continue
            same = step == self._step or part == self._letters[step]
            self._letters[step] = part
            self._answer = _CODE[self.called.checks[step]] if same else RQ
            if step == self._step:
                self._step, self._idle = step + 1, 0
            return
        if self._step:
            self._answer = RQ

    def _identified(self, who: Identity) -> None:
        if not self._rephasing:
            self.peer = who
            self._begin()
        elif who == self.peer:
            self._restore()
        else:
            self._enter(self.LOST)

    # -- sending ----------------------------------------------------------------------------

    def _send_from(self, number: int) -> None:
        """Start, or go on, sending with the block asked for."""
        self._enter(self.SENDING)
        self._take = False
        self.tell(Event("SENDING"))
        if self._block is None or number != self._number:
            # What came in between may have left another shift than the rest was written for.
            self._unsend(self._stranded)
            self._fill(number)
        self._ask = False

    def _fill(self, number: int) -> None:
        self._number, self._idle = number, 0
        self._begun = self._stranded
        if self._reply:
            self._block = self._reply.popleft()
        elif self._words or self._text:
            while self._text and len(self._words) < 3:
                self._begun += self._text.popleft()
                self._words.extend(map(ccir476.from_ita2, self._encoder.feed(self._begun[-1])[0]))
            words = [self._words.popleft() for _ in range(min(3, len(self._words)))]
            self._block = tuple(words + [BETA] * (3 - len(words)))
            self._quiet = 0
        elif self._who:
            self._who, self._block = False, WHO
            self._encoder.reset()
        elif self._close:
            self._why, self._block = "ended", END
        elif self._over:
            self._over, self._block = False, OVER
            self._encoder.reset()
        else:
            self._block = IDLE
        self._case = next((w for w in reversed(self._block) if w in (_LTRS, _FIGS)), self._case)

    @property
    def _stranded(self) -> str:
        """The character whose shift has gone, or its CR, and not the rest."""
        return self._begun[-1:] if self._words else ""

    def _unsend(self, begun: str) -> None:
        """Put characters back, to be sent afresh with their shift."""
        self._text.extendleft(reversed(begun))
        self._words.clear()
        self._begun = ""
        self._encoder.reset()

    def _confirmed(self) -> None:
        if self._undelivered and not self._text and not self._words:
            self._undelivered = False
            self.tell(Event("DELIVERED"))

    def _on_control(self, words) -> None:
        cs = words[0]
        if self._block == END:
            if cs == CS[3 - self._number] or self._ends >= END_SENDS:
                self._end(self._why)
        elif cs == CS[self._number]:
            self._ask = False
        elif cs in (CS1, CS2):
            self._confirmed()
            self._ask = False
            self._fill(3 - self._number)
        elif cs == CS3:
            self._confirmed()
            self._yield(3 - self._number, fresh=True)
        else:
            self._ask = True

    def _yield(self, number: int, *, fresh: bool) -> None:
        """Let the other end take the traffic; we shall ask it for block ``number``."""
        if self._reply:
            self._reply.appendleft((self._case, BETA, BETA))
        self._number, self._block, self._fresh = number, None, int(fresh)
        self._enter(self.YIELDING)

    def _on_yield(self, words) -> None:
        if words[0] == RQ:
            fresh = self._fresh
            self._receive_from(self._number)
            self._fresh, self._lacking = fresh, not fresh

    # -- receiving --------------------------------------------------------------------------

    def _receive_from(self, number: int) -> None:
        self._enter(self.RECEIVING)
        self._number, self._block, self._tail, self._fresh = number, None, (), 0
        self._lacking = False
        self._decoder.feed(ccir476.to_ita2(self._case))
        self.tell(Event("RECEIVING"))

    def _on_block(self, words) -> None:
        if words == END:
            self._answer = self._final = CS[3 - self._number]
            self._end("ended by the other station", self.CLOSED)
        elif RQ in words:
            if self._take and not self._lacking:
                self._enter(self.TAKING)
            elif self._fresh:
                # After a turn some stations wait for CS1, whatever was asked for before it.
                self._fresh += 1
                if self._fresh > 3:
                    self._fresh, self._number = 1, 3 - self._number
        elif None in words:
            # CS3 would confirm the block we have just missed.
            self._lacking, self._fresh = True, 0
        elif ALPHA not in words:
            self._idle = self._fresh = 0
            self._lacking = False
            self._number = 3 - self._number
            self._read(words)
            if self._take:
                self._enter(self.TAKING)

    def _read(self, words) -> None:
        text = ""
        for w in words:
            if w == BETA:
                continue
            text += self._decoder.feed(ccir476.to_ita2(w))
            if w in (_LTRS, _FIGS):
                self._case = w
            self._tail = (*self._tail[-1:], w) if self._case == _FIGS else ()
            if self._tail == (_PLUS, _QUERY):
                self._take = True
            elif self._tail[-1:] == (_WRU,):
                self._take = True
                self._reply.extend(self._answerback_blocks())
        if text:
            self._quiet = 0
            self.tell(Event("TEXT", text))
        if BETA in words:
            self.tell(Event("IDLE"))

    def _answerback_blocks(self) -> list[tuple[int, ...]]:
        words = [ccir476.from_ita2(c) for c in ita2.encode(self.answerback, "itu")] if self.answerback else []
        words += [BETA] * (-len(words) % 3)
        return [tuple(words[k:k + 3]) for k in range(0, len(words), 3)] + [IDLE, IDLE, OVER]

    def _on_take(self, words) -> None:
        if words == TURN:
            self._enter(self.STARTING)
        elif words == END:
            self._on_block(words)

    def _on_start(self, words) -> None:
        cs = words[0]
        if cs in (CS1, CS2):
            number = 1 if cs == CS1 else 2
            if self._resuming:
                self._resuming = False
                self._resumed(self._begun if self._block and number == self._number else "")
            self._send_from(number)
        elif cs == CS3:
            self._yield(1, fresh=True)

    def _on_closed(self, words) -> None:
        if words in (END, QUERY):
            self._answer = self._final
