# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which stations have Burst, from the links made with them."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path

from hfmodem.core.contactlog import atomic_json
from hfmodem.core.public_data import data_root

log = logging.getLogger(__name__)
_IMPORTED = '_arms_imported'


def _station(call: str) -> str:
    return call.strip().upper().removesuffix('-0')


def _finished(arms: Path) -> dict[str, str]:
    kept = {}
    for path in arms.glob('*/provenance.json'):
        try:
            row = json.loads(path.read_text(encoding='utf-8'))
            if row.get('protocol', 'ardop') != 'ardop' or not row.get('ended_utc'):
                continue
            call = _station(row['call'])
            ended = datetime.fromisoformat(row['ended_utc'])
            if not call or ended.tzinfo is None:
                continue
            seen = ended.astimezone(timezone.utc).isoformat(timespec='seconds')
            if seen <= kept.get(call, ''):
                continue
            with path.with_name('arm.log').open(encoding='utf-8', errors='replace') as lines:
                if any(line.strip().startswith('BURST-STREAM CONNECTED ') for line in lines):
                    kept[call] = seen
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            continue
    return kept


class Known:
    """Last Burst link per station and SSID, recorded at the end of the contact."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or data_root() / 'ardop' / 'burst.json')

    @classmethod
    def for_station(cls, root: Path | None = None, arms: Path | None = None) -> Known:
        known = cls((root or data_root()) / 'ardop' / 'burst.json')
        try:
            if arms is not None and known._read().get(_IMPORTED) is not True:
                known._merge(_finished(arms), importing=True)
        except Exception as exc:
            log.warning('Burst stations not imported into %s: %r', known.path, exc)
        return known

    def _read(self) -> dict:
        try:
            record = json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}
        if not isinstance(record, dict):
            raise ValueError('expected a station list')
        return record

    def stations(self) -> dict[str, str]:
        try:
            return {call: seen for call, seen in self._read().items()
                    if call != _IMPORTED and isinstance(seen, str)}
        except Exception as exc:
            log.warning('Burst stations not read from %s: %r', self.path, exc)
            return {}

    def __contains__(self, call: str) -> bool:
        return _station(call) in self.stations()

    def _merge(self, links: dict[str, str], *, importing=False) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Lock a stable file across replacement, after scanning the logs.
        with self.path.with_suffix('.lock').open('a+b') as lock:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                record = self._read()
            except (ValueError, RecursionError):
                if importing:
                    raise
                record = {}
            if importing:
                if record.get(_IMPORTED) is True:
                    return
                record[_IMPORTED] = True
            for call, seen in links.items():
                previous = record.get(call)
                if not isinstance(previous, str) or seen > previous:
                    record[call] = seen
            atomic_json(self.path, dict(sorted(record.items())))

    def keep(self, call: str) -> None:
        seen = datetime.now(timezone.utc).isoformat(timespec='seconds')
        try:
            self._merge({_station(call): seen})
        except Exception as exc:
            log.warning('Burst station not kept in %s: %r', self.path, exc)
