# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SITOR mode A on a station: the thread that keeps the cycle, and its settings."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, fields

from hfmodem.core.hostio import join_threads
from hfmodem.lanner import arq
from hfmodem.lanner.arqmodem import FS, Modem
from hfmodem.lanner.identity import Identity

_LINKED_POLL_S = 0.0015
_IDLE_POLL_S = 0.01


@dataclass(frozen=True)
class Settings:
    answerback: str = ""
    answer: bool = True
    rephase: bool = True
    quiet_s: float = 300.0          # a link with no text either way is closed; 0 leaves it up
    reply_ms: float | None = None   # from the end of a received signal to our answer; None works it out


def settings(options: dict) -> Settings:
    known = {f.name for f in fields(Settings)}
    if unknown := set(options) - known:
        raise ValueError(f"unknown {', '.join(sorted(unknown))}; there are {', '.join(sorted(known))}")
    s = Settings(**options)
    if not isinstance(s.answerback, str):
        raise ValueError("answerback is text")
    arq.Link.encode(s.answerback)
    if type(s.answer) is not bool or type(s.rephase) is not bool:
        raise ValueError("answer and rephase are true or false")
    if type(s.quiet_s) not in (int, float) or not 0 <= s.quiet_s <= 86400:
        raise ValueError("quiet_s is 0 to 86400 seconds")
    if s.reply_ms is not None and (type(s.reply_ms) not in (int, float) or not 10 <= s.reply_ms <= 150):
        raise ValueError("reply_ms is 10 to 150 milliseconds")
    return s


class ArqStation:
    """``take()`` returns the (index, audio) received since the last call; ``send`` is as
    ``Modem`` has it. ``admit()`` says whether a contact may begin, and ``release`` is
    called while there is none. ``turn`` runs after every step."""

    def __init__(self, own, chosen: Settings, *, take, send, admit=lambda: True, release=lambda: None,
                 log=lambda text: None) -> None:
        self.settings = chosen
        self.peer_closed = None
        self.observer = None
        self.link = arq.Link(own, answerback=chosen.answerback, rephase=chosen.rephase,
                             quiet_s=chosen.quiet_s, tell=self._tell)
        self.modem = Modem(self.link, lambda *a: self._send_audio(*a), lead=0, turn=0,
                           answering=chosen.answer, refused=self._refused, admit=admit)
        self._take, self._send_audio, self._release, self._log = take, send, release, log
        self.turn = lambda: None
        self._posted: queue.SimpleQueue = queue.SimpleQueue()
        self._wake = threading.Event()
        self._running = False
        self._thread: threading.Thread | None = None

    @property
    def linked(self) -> bool:
        return self.modem.busy

    def call(self, identity: Identity) -> None:
        self.modem.call(identity)

    def post(self, fn) -> None:
        """Run ``fn`` on the station's thread."""
        self._posted.put(fn)
        self._wake.set()

    def start(self, *, lead: int = 0, turn: int = 0) -> None:
        self.modem.lead = lead
        reply = self.settings.reply_ms
        self.modem.turn = turn if reply is None else max(lead, round(reply * FS / 1000))
        self._running = True
        self._thread = threading.Thread(target=self._run, name="sitor", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> bool:
        self._running = False
        self._wake.set()
        return join_threads((self._thread,), time.monotonic() + timeout)

    def step(self) -> None:
        for at, audio in self._take():
            self.modem.feed(at, audio)
        self.modem.advance()
        self.turn()
        if not self.modem.busy:
            self._release()
            self.peer_closed = None

    def _run(self) -> None:
        while self._running:
            self._wake.wait(_LINKED_POLL_S if self.linked else _IDLE_POLL_S)
            self._wake.clear()
            try:
                while not self._posted.empty():
                    self._posted.get_nowait()()
                self.step()
            except Exception as exc:
                self._log(f"sitor: {type(exc).__name__}: {exc}")
                self.link.drop()

    def _tell(self, event: arq.Event) -> None:
        if event.kind == 'ENDED':
            self.peer_closed = {'ended': False, 'ended by the other station': True}.get(event.text)
        if self.observer is not None:
            self.observer.event(event)

    def _refused(self, why: str) -> None:
        self._tell(arq.Event("TX_REFUSED", why))
