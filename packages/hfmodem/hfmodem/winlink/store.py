# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Inbox snapshot shared by the byte session and its disk writer.

Load before connecting; the protocol pump itself performs no filesystem I/O.
Completed messages and interrupted compressed streams are deliberately separate.
"""
from pathlib import Path

from .lzhuf import MAX_MESSAGE
from .message import Message, MessageError


class InboxStore:
    def __init__(self, directories=()):
        self.mids: set[str] = set()
        self.partials: dict[str, bytes] = {}
        self.partial_paths: dict[str, list[Path]] = {}
        self.discarded: set[str] = set()
        for directory in sorted({Path(p) for p in directories}):
            for path in sorted(directory.glob('*.b2f')):
                try:
                    message = Message.parse(path.read_bytes())
                except (OSError, MessageError):
                    continue
                if message.mid:
                    self.mids.add(message.mid)
            for path in sorted(directory.glob('*.partial.lzh')):
                mid = path.name.removesuffix('.partial.lzh')
                self.partial_paths.setdefault(mid, []).append(path)
                # Bound reads of stale files before trusting any proposal.
                try:
                    with path.open('rb') as stream:
                        data = stream.read(MAX_MESSAGE + 1)
                except OSError:
                    continue
                if len(data) <= MAX_MESSAGE and len(data) > len(self.partials.get(mid, b'')):
                    self.partials[mid] = data

    def discard_partial(self, mid):
        self.partials.pop(mid, None)
        self.discarded.add(mid)

    def remove_discarded(self, outdir):
        """Called by write_inbox, including after a failed integrity check."""
        for mid in self.discarded:
            paths = list(self.partial_paths.get(mid, []))
            name = f'{mid}.partial.lzh'
            if '/' not in name and '\\' not in name and '\0' not in name:
                paths.append(Path(outdir) / name)
            for path in set(paths):
                path.unlink(missing_ok=True)
