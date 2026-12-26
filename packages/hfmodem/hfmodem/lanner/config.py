# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Validate ``[protocols.sitor]``."""
from __future__ import annotations

from typing import TYPE_CHECKING

from hfhost.config import ConfigError

if TYPE_CHECKING:
    from hfmodem.core.config import ProtocolConfig


def validate(p: "ProtocolConfig", ctx: str, provided: frozenset[str] = frozenset()) -> None:
    if not p.enabled:
        return
    from .arqstation import settings
    from .identity import Identity
    try:
        if not p.addresses:
            raise ValueError("a station needs a number to be called by")
        own = [Identity.parse(str(a)) for a in p.addresses]
        if len(set(own)) != len(own):
            raise ValueError("the same station number twice")
    except ValueError as exc:
        raise ConfigError(f"{ctx}: addresses: {exc}") from None
    try:
        settings(p.options)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{ctx}: options: {exc}") from None
