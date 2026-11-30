# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA link payload cipher seam.

A package may register one :class:`CipherProvider` under the
``hfmodem.vara.cipher`` entry-point group. Kestrel asks it for the mode an
outgoing identity record announces, opens a :class:`PayloadCipher` for each
link whose mode is nonzero, and passes every over's payload through it between
compression and framing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from importlib.metadata import entry_points
from typing import Protocol

GROUP = "hfmodem.vara.cipher"
NEGOTIATED, UNDEFINED = 1, 3


@dataclass(frozen=True)
class LinkContext:
    """``called`` is "" when the monitor did not hear the called station; a
    provider that needs it returns None from ``open``."""
    mode: int
    calling: str
    called: str
    bandwidth_hz: int
    level: int
    local_is_caller: bool
    monitoring: bool = False


class PayloadCipher(Protocol):
    def encrypt(self, payload: bytes, link: LinkContext) -> bytes: ...

    def decrypt(self, payload: bytes, link: LinkContext) -> bytes: ...


class CipherProvider(Protocol):
    def offered_mode(self, link: LinkContext) -> int: ...

    def open(self, link: LinkContext) -> PayloadCipher | None: ...


@cache
def provider() -> CipherProvider | None:
    """The installed provider, or None, looked up once per process. A
    provider that fails to load counts as none, with one warning."""
    try:
        for ep in entry_points(group=GROUP):
            return ep.load()
    except Exception as exc:
        logging.getLogger(__name__).warning("VARA payload cipher provider failed to load: %r", exc)
    return None


#: ``answer_cipher_modes``: the announced modes this station answers.
ANSWER_MODES = {"none": frozenset(), "obfuscated": frozenset({1}), "all": frozenset({1, 2})}

_PART97 = {1: "obfuscated (key derived from callsign and link parameters)",
           2: "encrypted (shared password)"}


def kind(mode: int) -> str:
    return "obfuscated" if mode == NEGOTIATED else "encrypted"


def unsupported(mode: int) -> str:
    return f"this version of hfmodem does not support {kind(mode)} transmission"


def undefined(mode: int, call: str) -> str:
    return f"declined link request from {call}: unsupported encryption mode {mode}"


def declined(mode: int, call: str) -> str:
    return (f"declined {kind(mode)} link request from {call}: "
            f"answering {kind(mode)} links is not enabled")


def part97_notice(mode: int, call: str) -> str:
    return (f"part97 profile selected: this link to {call} is "
            + _PART97.get(mode, f"encrypted (mode {mode})"))
