# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The config checks registered by the package root."""
from __future__ import annotations

from typing import TYPE_CHECKING

from hfhost.config import ConfigError

if TYPE_CHECKING:
    from hfmodem.core.config import ProtocolConfig


def validate(p: "ProtocolConfig", ctx: str, provided: frozenset[str] = frozenset()) -> None:
    if not p.enabled:
        return
    from .modem import settings
    try:
        s = settings(p.options)
    except ValueError as exc:
        raise ConfigError(f"{ctx}: options: {exc}") from None
    if any(type(f) not in (int, float) or not 1_500_000 <= f <= 30_000_000 for f in p.channels):
        raise ConfigError(f"{ctx}: channels are HF dial frequencies in Hz")
    if p.channels and s.role == "ground":
        raise ConfigError(f"{ctx}: a ground station stays on the radio's channel; remove channels")


def validate_selcal(p: "ProtocolConfig", ctx: str, provided: frozenset[str] = frozenset()) -> None:
    if not p.enabled:
        return
    from .selcal import parse
    for code in p.addresses:
        try:
            parse(str(code))
        except ValueError as exc:
            raise ConfigError(f"{ctx}: addresses: {exc}") from None
