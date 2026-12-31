# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recording policy selection, free of the sample storage behind it."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from . import public_data

POLICIES = ('off', 'contacts', 'everything')
OFF_WARNING = 'Recording off: session and contact audio will not be saved.'


def capture_root(config=None) -> Path:
    if config and config.audio.capture_dir:
        return Path(config.audio.capture_dir).expanduser()
    return public_data.data_root() / 'captures'


def add_recording_argument(parser):
    parser.add_argument('--recording', choices=POLICIES, default=None,
                        help='what audio to keep: off, contacts or everything; default from the station file')


@dataclass(frozen=True)
class ResolvedRecording:
    policy: str
    source: str


def resolve_recording(explicit=None, *, config=None, no_record=False, record=None,
                      environ=None, report=print):
    environ = os.environ if environ is None else environ
    inherited = environ.get('HFMODEM_RECORDING')
    if inherited is not None and inherited not in POLICIES:
        raise ValueError('Invalid HFMODEM_RECORDING policy')
    choices = [v for v in (explicit, 'off' if no_record else None,
                           'everything' if record is not None else None) if v is not None]
    if any(v not in POLICIES for v in choices):
        raise ValueError('Invalid recording policy')
    if len(set(choices)) > 1:
        raise ValueError('Contradictory explicit recording selections')
    if config is None and environ.get('HFMODEM_STATION'):
        from hfmodem.core.config import load
        config = load(environ['HFMODEM_STATION'], environ=environ)
    if choices:
        result = ResolvedRecording(choices[0], 'explicit')
    elif inherited is not None:
        result = ResolvedRecording(inherited, 'inherited')
    elif config is not None:
        result = ResolvedRecording(config.recording.policy, 'station')
    else:
        result = ResolvedRecording('everything', 'default')
    environ['HFMODEM_RECORDING'] = result.policy
    if result.policy == 'off' and inherited is None:
        report(OFF_WARNING)
    return result
