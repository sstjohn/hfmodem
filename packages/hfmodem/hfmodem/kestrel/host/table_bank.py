# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The table banks a modem process runs under, chosen once at start-up."""
from __future__ import annotations

from hfhost.config import ConfigError
from hfmodem.core import config
from hfmodem.kestrel import banks

HELP = 'table bank directory; overrides [protocols.vara] table_bank and table_banks'


def start(override: str | None = None, *, path: str | None = None, cfg=None, peer: str | None = None,
          log=print) -> banks.Bank:
    """Load, prove and install the process bank: the one the flag names, else
    the one the station file at ``path`` names. Return the bank an outbound
    link to ``peer`` flies under: the station file's entry for it in
    ``[protocols.vara.table_banks]`` where there is one and no flag, else the
    process bank.

    With nothing named, nothing is installed or logged and the built-in tables
    stay in effect. A bank that does not load, or a flyable flavor with no
    connect vector, refuses start-up.
    """
    if path and cfg is None and override is None:
        try:
            cfg = config.load(path)
        except (OSError, ValueError) as exc:
            raise ConfigError(f'station file {path}: {exc}') from exc
    directory = config.table_bank(override, path, cfg)
    process = banks.BUILTIN if directory is None else _proven(directory, log)
    if process is not banks.BUILTIN:
        banks.install(process)
    if peer is None or override is not None:
        return process
    entry = config.peer_table_bank(peer, path, cfg)
    if entry is None:
        return process
    call, directory = entry
    return banks.BUILTIN if directory is None else _proven(directory, log, peer=call)


def _proven(directory, log, *, peer=None):
    try:
        bank = banks.load(directory)
    except (OSError, ValueError) as exc:
        raise ConfigError(f'table bank {directory}: {exc}') from exc
    if bank.flavor != 'xara-keygen-v1' and not any(v['kind'] == 'connect' for v in bank.vectors):
        raise ConfigError(f'table bank {directory}: a {bank.flavor} description flies only with a connect vector')
    coverage = ' '.join(f'{part}={covered or "-"}' for part, covered in bank.coverage.items())
    log(f'TABLE_BANK {f"peer={peer} " if peer else ""}revision={bank.revision} flavor={bank.flavor} '
        f'digest={bank.digest} coverage {coverage} vectors={len(bank.vectors)} '
        f'unproven={",".join(bank.unproven) or "-"}')
    return bank
