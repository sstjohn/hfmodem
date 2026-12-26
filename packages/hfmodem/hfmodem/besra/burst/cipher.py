# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ARDOP Burst payload cipher seam.

A package may register one :class:`CipherProvider` under the
``hfmodem.ardop.cipher`` entry-point group. Besra asks it for the mode a link
announces in its control words, opens a :class:`StreamCipher` once both stations
have announced the same one, and passes each direction's byte stream through it
between the host and the data words. Each link calls the provider from one thread of
its own, so different links may call it at the same time.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import cache
from importlib.metadata import entry_points
from typing import Protocol

GROUP = "hfmodem.ardop.cipher"
OFF, RANDOM, FIXED = 0, 1, 2
NAMES = {OFF: "no encryption", RANDOM: "RANDOM", FIXED: "FIXED"}


@dataclass(frozen=True)
class LinkContext:
    """``called`` is "" when the monitor did not hear the called station."""
    calling: str
    called: str
    local_is_caller: bool
    monitoring: bool = False


class StreamCipher(Protocol):
    def preamble(self) -> bytes: ...

    def encrypt(self, data: bytes) -> bytes: ...

    def decrypt(self, data: bytes) -> bytes: ...


class CipherProvider(Protocol):
    def offered_mode(self, link: LinkContext) -> int: ...

    def required(self, link: LinkContext) -> bool: ...

    def open(self, mode: int, link: LinkContext) -> StreamCipher | None: ...


class Unusable:
    """Stands in for an installed provider that did not load, so that no link it might
    have encrypted goes on in the clear."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def offered_mode(self, link: LinkContext) -> int:
        raise ValueError(self.reason)

    def required(self, link: LinkContext) -> bool:
        raise ValueError(self.reason)

    def open(self, mode: int, link: LinkContext) -> StreamCipher | None:
        raise ValueError(self.reason)


@cache
def provider() -> CipherProvider | None:
    """The installed provider, looked up once per process, or None if none is installed."""
    for ep in entry_points(group=GROUP):
        try:
            return ep.load()
        except Exception as exc:
            reason = f"the payload cipher {ep.name!r} could not be loaded ({type(exc).__name__})"
            logging.getLogger(__name__).warning("ARDOP: %s", reason)
            return Unusable(reason)
    return None


#: ``answer_cipher_modes``: the announced modes this station answers.
ANSWER_MODES = {"none": frozenset(), "all": frozenset({RANDOM, FIXED})}

#: Begins every STATUS line about a link's encryption.
NOTICE = "ENCRYPTION: "
UNSUPPORTED = "this version of hfmodem does not support encrypted transmission"
NOT_ENABLED = "answering encrypted links is not enabled"


def name(mode: int) -> str:
    return NAMES.get(mode, f"encryption mode {mode}")


def failed(exc: Exception) -> str:
    """A ValueError's text is meant for the operator. Any other might show a key."""
    if isinstance(exc, ValueError) and not isinstance(exc, UnicodeError) and str(exc):
        return str(exc)
    return f"the payload cipher failed ({type(exc).__name__})"


@dataclass(frozen=True)
class Terms:
    """What this station wants of one link. With a ``refusal`` the link may not go on."""
    link: LinkContext
    mode: int = OFF
    required: bool = False
    refusal: str | None = None

    @property
    def peer(self) -> str:
        return self.link.called if self.link.local_is_caller else self.link.calling

    def legacy(self) -> str:
        return (f"link with {self.peer} is in the clear: "
                "encryption needs ARDOP Burst, and this is an older ARDOP link")

    def settled(self, theirs: int) -> str:
        """What the operator is told once the peer's mode is known."""
        if self.mode and theirs == self.mode:
            return f"link with {self.peer} is encrypted ({name(theirs)})"
        clear = f"link with {self.peer} is in the clear"
        if self.mode:
            return f"{clear}: we announced {name(self.mode)}, it announced {name(theirs)}"
        if theirs:
            why = UNSUPPORTED if provider() is None else (
                "our payload cipher offers none" if self.link.local_is_caller else NOT_ENABLED)
            return f"{clear}: it announced {name(theirs)}, but {why}"
        return clear


def answers(link: LinkContext, answer: str) -> bool:
    """Whether a link may be encrypted: any that we call, and those ``answer`` admits."""
    return link.local_is_caller or bool(ANSWER_MODES[answer])


def _terms(provider: CipherProvider, link: LinkContext, answer: str) -> Terms:
    if not answers(link, answer):
        try:
            required = provider.required(link)
        except Exception as exc:
            # Settings that cannot be read may be ones that require encryption.
            return Terms(link, refusal=failed(exc))
        return Terms(link, refusal=f"encryption is required, but {NOT_ENABLED}"
                     if required else None)
    try:
        mode, required = int(provider.offered_mode(link)), bool(provider.required(link))
        if mode not in NAMES:
            raise ValueError(f"the payload cipher offered an undefined mode, {mode}")
    except Exception as exc:
        return Terms(link, refusal=failed(exc))
    if required and not mode:
        return Terms(link, refusal="the payload cipher requires encryption but offers no mode")
    return Terms(link, mode, required)


#: How long one call of the provider may take before the link is given up.
LIMIT_S = 15.
#: A provider that is done within this holds up nothing; the link goes on without a slower one.
PATIENCE_S = .1


class LinkCipher:
    """Runs one link's provider on a thread of its own.

    The provider is asked for its terms at once. The link hands over work and collects
    the results, in order, from :meth:`poll`: ``("opened", preamble)``, ``("plain", bytes)``,
    ``("sealed", bytes)``, ``("blocked", None)`` and, last of all, ``("failed", reason)``.
    """

    def __init__(self, provider: CipherProvider, link: LinkContext, answer: str = "none") -> None:
        self.link, self.answer = link, answer
        self._terms: Terms | None = None
        self._wake = threading.Condition()
        self._jobs: deque[tuple[str, bytes | int]] = deque([("terms", b"")])
        self._done: deque[tuple[str, bytes | str | None]] = deque()
        self._since = self._busy = time.monotonic()
        self._closed = False
        threading.Thread(target=self._run, args=(provider,), name="ardop-cipher",
                         daemon=True).start()

    @property
    def terms(self) -> Terms | None:
        """None while the provider is still being asked."""
        if self._terms is None and self._late():
            self._terms = Terms(self.link, refusal=self._overdue())
        return self._terms

    def _late(self) -> bool:
        with self._wake:
            return bool(self._jobs) and time.monotonic() - self._busy > LIMIT_S

    @staticmethod
    def _overdue() -> str:
        return f"the payload cipher took longer than {LIMIT_S:.0f} s"

    def open(self) -> None:
        self._put("open", self._terms.mode)

    def encrypt(self, data: bytes) -> None:
        self._put("sealed", data)

    def decrypt(self, data: bytes) -> None:
        self._put("plain", data)

    def _put(self, kind: str, data: bytes | int) -> None:
        with self._wake:
            if not self._jobs:
                self._since = self._busy = time.monotonic()
            self._jobs.append((kind, data))
            self._wake.notify_all()

    @property
    def decrypting(self) -> bool:
        with self._wake:
            return any(kind == "plain" for kind, _ in (*self._jobs, *self._done))

    def wait(self, patience: float = PATIENCE_S) -> None:
        """Until there is no work left, or it has gone on for ``patience`` seconds."""
        with self._wake:
            self._wake.wait_for(lambda: not self._jobs or self._closed,
                                max(0., self._since + patience - time.monotonic()))

    def poll(self) -> list[tuple[str, bytes | str | None]]:
        self.wait()
        with self._wake:
            done = list(self._done)
            self._done.clear()
        if self._late():
            self.release()
            done.append(("failed", self._overdue()))
        return done

    def release(self) -> None:
        with self._wake:
            self._closed = True
            self._jobs.clear()
            self._wake.notify_all()

    def _run(self, provider: CipherProvider) -> None:
        stream = None
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._jobs or self._closed)
                if self._closed:
                    return
                self._busy = time.monotonic()
                kind, data = self._jobs[0]
            result = kind, None
            try:
                if kind == "terms":
                    terms = _terms(provider, self.link, self.answer)
                elif kind == "open":
                    stream = provider.open(data, self.link)
                    if stream is None:
                        raise ValueError(f"the payload cipher does not serve {name(data)}")
                    result = "opened", bytes(stream.preamble())
                elif kind == "plain":
                    result = kind, bytes(stream.decrypt(data))
                else:
                    result = kind, bytes(stream.encrypt(data))
                    if not result[1]:
                        raise ValueError("the payload cipher returned no bytes")
            except Exception as exc:
                result = (("blocked", None) if kind == "sealed" and isinstance(exc, BlockingIOError)
                          else ("failed", failed(exc)))
            with self._wake:
                if self._closed:
                    return
                self._jobs.popleft()
                if kind == "terms":
                    self._terms = self._terms or terms
                else:
                    self._done.append(result)
                self._closed = result[0] == "failed"
                self._wake.notify_all()


def part97_notice(mode: int, call: str) -> str:
    return f"part97 profile selected: this link to {call} is encrypted ({name(mode)})"
