# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Playback attenuation of the selected sound device, in dB."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys


def is_usb_codec(device):
    name = ' '.join(device.split())
    if re.fullmatch(r'(?:plug)?hw:(?:CARD=)?CODEC(?:,(?:DEV=)?[0-9]+(?:,(?:SUBDEV=)?[0-9]+)?)?', name):
        return True
    return re.fullmatch(r'USB AUDIO CODEC(?:(?:: (?:-|USB AUDIO))? \(hw:[0-9]+,[0-9]+\))?',
                        name, re.IGNORECASE) is not None


def codec_db(scalar):
    """CoreAudio scalar law for the FTDX10 USB AUDIO CODEC."""
    if type(scalar) in (float, int) and 0 < scalar <= 1:
        return 64 * math.sqrt(scalar) - 64
    return None


def _card(device):
    match = re.search(r'(?:^|\()(?:plug)?hw:(?:CARD=)?([\w-]+)(?:,|\)|$)', device)
    if match:
        return match[1]
    cards = Path('/proc/asound/cards').read_text(errors='replace')
    name = ' '.join(device.casefold().split())
    matches = [number for number, label in re.findall(r'^\s*(\d+) \[.*?\].*? - (.*)$', cards, re.M)
               if name and name == ' '.join(label.casefold().split())]
    return matches[0] if len(matches) == 1 else None


def _pcm(device):
    """What `amixer` says of the card's playback control, or nothing."""
    try:
        card = _card(device)
        if not card:
            return ''
        result = subprocess.run(['amixer', '-c', card, 'sget', 'PCM'], capture_output=True,
                                text=True, timeout=2, env=dict(os.environ, LC_ALL='C'))
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ''
    return '' if result.returncode else result.stdout


def level(device):
    """The playback control as the card itself counts it, for `restore`; None where it cannot be read."""
    from .coexist import test_run
    if not device or test_run():
        return None
    if sys.platform == 'darwin':
        from . import coreaudio
        return coreaudio.output_level(device)
    found = re.findall(r'\bPlayback\s+(\d+)\s+\[\d+%\](?:.*\[(on|off)\])?', _pcm(device))
    return tuple((int(raw), switch) for raw, switch in found) or None


def restore(device, wanted):
    """Put back what `level` read; whether the card now reads so."""
    if level(device) == wanted:
        return True
    if wanted is None:
        return False
    if sys.platform == 'darwin':
        from . import coreaudio
        coreaudio.set_output_level(device, wanted)
    else:
        switch = {'on': ['unmute'], 'off': ['mute']}.get(wanted[0][1], [])
        try:
            subprocess.run(['amixer', '-c', _card(device), 'sset', 'PCM',
                            ','.join(str(raw) for raw, _ in wanted), *switch],
                           capture_output=True, timeout=2)
        except (OSError, subprocess.SubprocessError, TypeError):
            return False
    return level(device) == wanted


def alsa_db(device):
    readings = set()
    for line in _pcm(device).splitlines():
        if not re.search(r'\bPlayback\s+\d+', line) or 'Limits:' in line:
            continue
        match = re.search(r'\[([-+]?\d+(?:\.\d+)?)dB\]', line)
        if not match or '[off]' in line:
            return None
        readings.add(float(match[1]))
    return readings.pop() if len(readings) == 1 else None


def muted(device):
    from .coexist import test_run
    if not device or test_run():
        return False
    if sys.platform.startswith('linux'):
        return '[off]' in _pcm(device)
    if sys.platform == 'darwin':
        from . import coreaudio
        return coreaudio.muted(device)
    return False


def unread(device):
    """Why `output_db` has no figure for the device."""
    return 'Output is muted' if muted(device) else 'Output volume unreadable'


def output_db(device):
    from .coexist import test_run
    if not device or test_run():
        return None
    if sys.platform.startswith('linux'):
        return alsa_db(device)
    if sys.platform == 'darwin':
        from . import coreaudio
        return coreaudio.output_db(device)
    return None
