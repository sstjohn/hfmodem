# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The JSON lines a monitor writes about a recording: docs/monitor-json.md."""
from __future__ import annotations

import json
import wave

import numpy as np

from . import FS

SCHEMA, VERSION = 'hfmodem.monitor', 1
#: What `start_sample` marks.
LEADER, FIRST_SYMBOL, SLOT, DETECTED = 'leader', 'first_symbol', 'slot', 'detected'
FACTS = ('start_sample', 'end_sample', 'start_is', 'kind', 'frame_type', 'check', 'payload_hex', 'text',
         'caller', 'target', 'sender', 'sender_from', 'session', 'offset_hz', 'snr_db', 'quality', 'detail')


def _record(record: str, **facts) -> dict:
    return dict(schema=SCHEMA, version=VERSION, record=record, **facts)


def transmission(mode: str, **known) -> dict:
    """One transmission; whatever is not given is null."""
    if unknown := known.keys() - set(FACTS):
        raise TypeError(f'not in the schema: {", ".join(sorted(unknown))}')
    return _record('transmission', mode=mode, **{name: known.get(name) for name in FACTS})


def end(samples: int, error: str | None, **about) -> dict:
    return _record('end', samples=samples, completed=error is None, error=error, **about)


def read(path) -> tuple[np.ndarray, str | None]:
    """The samples of a 48 kHz 16-bit mono WAV, and what kept the rest from being read."""
    nothing = np.empty(0, dtype='<i2')
    try:
        with wave.open(str(path), 'rb') as audio:
            form = audio.getframerate(), 8 * audio.getsampwidth(), audio.getnchannels()
            if form != (FS, 16, 1):
                return nothing, 'not 48000 Hz, 16-bit, mono: {} Hz, {}-bit, {} channels'.format(*form)
            said = audio.getnframes()
            raw = audio.readframes(said)
    except (OSError, EOFError, wave.Error) as error:
        return nothing, f'not read: {error or "the file ends in its header"}'
    pcm = np.frombuffer(raw[:len(raw) // 2 * 2], dtype='<i2')
    return pcm, None if len(pcm) == said else f'the file ends after {len(pcm)} of {said} samples'


def dump(record: dict) -> str:
    return json.dumps(record, allow_nan=False)


def rounded(value, digits=1):
    return None if value is None or not np.isfinite(value) else round(float(value), digits) + 0.
