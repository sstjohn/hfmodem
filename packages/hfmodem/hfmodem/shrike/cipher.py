# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR link payload cipher seam.

A package may register one :class:`CipherProvider` under the
``hfmodem.pactor.cipher`` entry-point group. It works on the counted data field
of each packet: after text coding and fill, before status, CRC and channel
coding. The same field in the same :class:`Field` form always gives the same
bytes, so a repeated packet is bit-identical and still combines, and one cut
again for another speed is made afresh.

A provider may also exchange supervisor blocks with the other station's while
the link is set up. Host text waits until the link's mode is known.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.metadata import entry_points
from typing import NamedTuple, Protocol

from . import compress, pactor1, spec

GROUP = "hfmodem.pactor.cipher"

#: Begins every line about a link's encryption.
NOTICE = "ENCRYPTION: "

#: How long the provider's own thread may work before the link is ended.
STALL_S = 15.0

#: Sealed fields kept so that a packet can be repeated after the provider has failed.
KEEP = 256


@dataclass(frozen=True)
class LinkContext:
    """``calling`` is "" at an answering station, which opens the link before
    it has read who is calling. ``called`` is "" when a monitor did not hear it."""
    calling: str
    called: str
    local_is_caller: bool
    monitoring: bool = False


class Field(NamedTuple):
    """What a packet says about its counted data field besides the bytes."""
    pactor: int         # 1 to 4
    speed: int          # speed level, from 1; in PACTOR-1, 1 is 100 Bd and 2 is 200 Bd
    long: bool
    turn: bool          # a changeover packet
    status: int         # the status byte, which goes out as it is
    empty: bool = False  # nothing but fill, as the sending station knows


class Sealed(bytes):
    """A data field that has been through the link's cipher. No other goes on the
    air while the link is encrypted or has yet to agree. ``text`` is the field as
    it was, for this station's own operator."""

    def __new__(cls, field, text=None):
        made = super().__new__(cls, field)
        made.text = bytes(field if text is None else text)
        return made

    @property
    def encrypted(self) -> bool:
        return self != self.text


class PacketCipher(Protocol):
    """One link. A ValueError from any method carries a message for the
    operator and ends the link.

    ``mode`` is None while the stations have yet to agree, "" on a link in the
    clear, and otherwise a word for the operator. ``seal`` and ``open`` keep the
    length and are called while a packet is due, so they must be quick; ``open``
    may return b"" for a field with nothing in it, and sees each packet once. A
    packet whose ``open`` fails is not acknowledged."""

    @property
    def mode(self) -> str | None: ...

    def seal(self, field: bytes, form: Field) -> bytes: ...

    def open(self, field: bytes, form: Field) -> bytes: ...

    def request(self) -> bytes:
        """Supervisor blocks a caller sends just ahead of its callsign."""

    def record(self, code: str, params: bytes) -> tuple[bytes, Callable[[], None] | None]:
        """A supervisor block from the peer: the blocks to answer with, and
        work too slow for this call, which hfmodem runs on another thread."""

    def turned(self) -> None:
        """The peer has taken the turn after this station's sending."""

    def progress(self) -> None:
        """The peer has sent text."""


class CipherProvider(Protocol):
    """``open`` runs on a thread of its own and returns None for a link in the
    clear. ``ceiling`` is the highest PACTOR level whose every packet form the
    provider can serve on this link; the link is kept to it. ``ceiling`` and
    ``required`` are called while a call is answered, so they must be quick."""

    def ceiling(self, link: LinkContext) -> int: ...

    def required(self, link: LinkContext) -> bool: ...

    def open(self, link: LinkContext) -> PacketCipher | None: ...


class Unusable:
    """Stands for an installed provider that could not be loaded. It refuses
    every link, so none meant to be encrypted goes out in the clear."""

    def __init__(self, reason: str):
        self.reason = reason

    def _refuse(self, *_):
        raise ValueError(self.reason)

    ceiling = required = open = _refuse


@cache
def provider() -> CipherProvider | None:
    """The installed provider, or None, looked up once per process."""
    name = ""
    try:
        for ep in entry_points(group=GROUP):
            name = f" {ep.name!r}"
            return ep.load()
    except Exception as exc:
        # The type only: an exception's text can hold a key.
        reason = f"the payload cipher{name} could not be loaded ({type(exc).__name__})"
        logging.getLogger(__name__).warning("PACTOR: %s", reason)
        return Unusable(reason)
    return None


def failed(exc: Exception) -> str:
    """What the operator is told. Only a ValueError's text is meant for them."""
    if isinstance(exc, ValueError) and not isinstance(exc, UnicodeError) and str(exc):
        return str(exc)
    return f"the payload cipher failed ({type(exc).__name__})"


def characters(field: bytes, status: int, protocol: spec.Protocol) -> bytes:
    """What a field in the clear says, however it was coded and cut."""
    p1 = protocol is spec.Protocol.PACTOR1
    coded = (pactor1.packet_payload if p1 else spec.field_payload)(field, status)
    return compress.Decoder().feed(coded, status >> 2 & (3 if p1 else 7), protocol)


def settled(call: str, mode: str) -> str:
    return f"{NOTICE}link with {call} is " + (f"encrypted ({mode})" if mode else "in the clear")


def part97_notice(mode: str, call: str) -> str:
    return f"{NOTICE}part97 profile selected: this link to {call} is encrypted ({mode})"


class LinkCipher:
    """One link's provider, opened on another thread so that a call and its
    answer never wait for it."""

    def __init__(self, provider: CipherProvider, link: LinkContext, allowed: bool = True,
                 ceiling: int = 4):
        self._ceiling = ceiling
        self._made: dict[tuple[bytes, Field], Sealed] = {}
        self._method: PacketCipher | None = None
        self._clear = not allowed
        self._since: float | None = None        # when the thread started its work
        self._last: tuple | None = None
        self._heard = b""                       # what the peer has said in the clear in its turn
        #: This station has sent a field since the peer last took the turn.
        self.sending = False
        #: Why the link must end, once it must.
        self.error: str | None = None
        #: Both callsigns are known, so the peer's setup has been read to its end.
        self.up = False
        #: Host text may go out.
        self.settled = False
        if allowed:
            self._run(lambda: self._open(provider, link))

    def _open(self, provider, link) -> None:
        self._method = provider.open(link)
        self._clear = self._method is None

    def _run(self, job: Callable[[], None]) -> None:
        self._since = time.monotonic()

        def work():
            try:
                job()
            except Exception as exc:
                self.error = self.error or failed(exc)
            finally:
                self._since = None
        threading.Thread(target=work, name="pactor-cipher", daemon=True).start()

    @property
    def working(self) -> bool:
        return self._since is not None

    @property
    def active(self) -> bool:
        """The link is encrypted, or may yet be."""
        return not self._clear and self.poll() != ""

    @property
    def encrypted(self) -> bool:
        """Text on the link is encrypted now."""
        return bool(not self._clear and self.poll())

    def poll(self) -> str | None:
        """The link's mode, or None while it is open or the thread is at work."""
        since = self._since
        if since is not None:
            if time.monotonic() - since > STALL_S:
                self.error = self.error or "the payload cipher does not answer"
            return None
        if self.error is not None or self._clear:
            return "" if self.error is None else None
        return self._ask(lambda method: method.mode)

    def _ask(self, call: Callable[[PacketCipher], object]):
        """The method's answer; a failure ends the link."""
        try:
            if self.error is not None:
                raise ValueError(self.error)
            if self._method is None:
                raise ValueError("the payload cipher was not ready in time")
            return call(self._method)
        except Exception as exc:
            self.error = self.error or failed(exc)
            return None

    def seal(self, field: bytes, form: Field) -> Sealed | None:
        """The field to send, or None when it must not be sent. After a failure
        that is still a field sealed before it, or one that holds only fill."""
        if self._clear:
            return Sealed(field)
        self.sending, key = True, (bytes(field), form)
        sealed = self._ask(lambda method: bytes(method.seal(field, form)))
        if sealed is not None and len(sealed) != len(field):
            self.error = f"the payload cipher turned {len(field)} bytes into {len(sealed)}"
            sealed = None
        if sealed is None:
            return Sealed(field) if form.empty else self._made.get(key)
        self._made.pop(key, None)
        self._made[key] = Sealed(sealed, field)
        if len(self._made) > KEEP:
            del self._made[next(iter(self._made))]
        return self._made[key]

    def open(self, field: bytes, form: Field, *, turned: bool = False,
             sent: bool = False) -> bytes | None:
        """The peer's field: b"" when it holds nothing, None when it cannot be
        read. ``turned`` says that this packet takes the turn and acknowledges all
        that this station had to send. ``sent`` says only that all of it has been
        on the air. Then the peer takes the turn with a packet that says something
        new, because text waits at a station that has not read our setup.

        A peer that has not heard our answer to its setup repeats it in the
        clear, perhaps cut again for another speed. That is no new packet."""
        if self._clear:
            return field
        if form.pactor > self._ceiling:
            return None
        if self._last is None or self._last[0] != (field, form):
            said = (characters(field, form.status, spec.Protocol(f"PACTOR-{form.pactor}"))
                    if self._heard or not self.settled else b"")
            if said and said in self._heard:
                opened = field if self.error is None else None
            else:
                if self.sending and (turned or sent and said and self.up):
                    self.sending, self._heard = False, b""
                    self._ask(lambda method: method.turned())
                if not self.poll():
                    self._heard += said
                opened = self._ask(lambda method: bytes(method.open(field, form)))
            self._last = (field, form), opened
        return self._last[1]

    def request(self) -> bytes:
        return b"" if self._clear else self._ask(lambda method: method.request()) or b""

    def record(self, code: str, params: bytes) -> bytes:
        if self._clear:
            return b""
        reply, work = self._ask(lambda method: method.record(code, params)) or (b"", None)
        if work is not None:
            self._run(work)
        return reply

    def progress(self) -> None:
        if not self._clear:
            self._ask(lambda method: method.progress())
