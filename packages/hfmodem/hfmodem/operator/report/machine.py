# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The computer as a report describes it, learned without opening an audio device or the network."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from hfmodem import __version__
from .privacy import device


def _said(*command, seconds=8):
    """A system tool's output, or '' where it is absent, slow or refuses."""
    flags = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
    try:
        run = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=seconds,
                             stdin=subprocess.DEVNULL, **flags)
    except (OSError, subprocess.SubprocessError):
        return ''
    return run.stdout if run.returncode == 0 else ''


def commit():
    """The checkout's commit, or None in an installed copy."""
    here = str(Path(__file__).resolve().parent)
    # An installed copy may sit inside somebody's unrelated repository.
    head = (_said('git', '-C', here, 'ls-files', '--error-unmatch', 'machine.py')
            and _said('git', '-C', here, 'rev-parse', 'HEAD').strip())
    if not head:
        return None
    changed = bool(_said('git', '-C', here, 'status', '--porcelain', '--untracked-files=no').strip())
    return head + (' with local changes' if changed else '')


def sound_cards():
    """Names the operating system already knows; opening one could disturb a running station."""
    if sys.platform == 'darwin':
        try:
            groups = json.loads(_said('system_profiler', '-json', 'SPAudioDataType'))['SPAudioDataType']
        except (ValueError, KeyError):
            return []
        keep = {'_name': 'name', 'coreaudio_device_srate': 'rate', 'coreaudio_device_input': 'inputs',
                'coreaudio_device_output': 'outputs'}
        return [{plain: item[name] for name, plain in keep.items() if name in item}
                for group in groups for item in group.get('_items', [])]
    if os.name == 'nt':
        try:
            found = json.loads(_said('powershell', '-NoProfile', '-Command',
                                     'Get-CimInstance Win32_SoundDevice | Select-Object Name '
                                     '| ConvertTo-Json', seconds=20))
        except ValueError:
            return []
        return found if isinstance(found, list) else [found]
    try:
        text = Path('/proc/asound/cards').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return []
    return [{'name': name.strip()} for name in re.findall(r'^ *\d+ \[[^\]]*\]: (.+)$', text, re.M)]


class _Timex(ctypes.Structure):
    _fields_ = [('modes', ctypes.c_uint),
                ('offset', ctypes.c_long), ('freq', ctypes.c_long),
                ('maxerror', ctypes.c_long), ('esterror', ctypes.c_long), ('status', ctypes.c_int),
                ('rest', ctypes.c_byte * 256)]


def clock():
    """What this computer believes about its own clock error. No time server is asked."""
    if os.name == 'nt':
        text = _said('w32tm', '/query', '/status', '/verbose')
        kept = [line.strip() for line in text.splitlines()
                if re.search(r'offset|dispersion|last successful|leap|stratum|phase', line, re.I)]
        return {'source': 'w32tm', 'says': kept} if kept else {'offset_s': None, 'why': 'Windows Time gave no status'}
    if tracking := _said('chronyc', '-n', 'tracking'):
        kept = [line for line in tracking.splitlines() if re.match(r'Stratum|System time|Last offset|RMS|Leap', line)]
        return {'source': 'chrony', 'says': kept}
    try:
        state = _Timex()
        result = ctypes.CDLL(None, use_errno=True).ntp_adjtime(ctypes.byref(state))
    except (AttributeError, OSError):
        return {'offset_s': None, 'why': 'the system does not say'}
    unit = 1e-9 if state.status & 0x2000 else 1e-6
    disciplined = result != 5 and not state.status & 0x40
    return {'source': 'kernel', 'disciplined': disciplined,
            # A system that only steps its clock leaves zero here, which measures nothing.
            'offset_s': state.offset * unit if disciplined and state.offset else None,
            'estimated_error_s': state.esterror * 1e-6 if disciplined else None}


def describe():
    from importlib.metadata import PackageNotFoundError, version
    from importlib.util import find_spec
    packages = {}
    for name in ('numpy', 'scipy', 'sounddevice', 'pyserial', 'textual'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        load = [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        load = None
    cards = [{'name': device(card.get('name') or card.get('Name') or '')}
             | {key: card[key] for key in ('rate', 'inputs', 'outputs') if isinstance(card.get(key), int)}
             for card in sound_cards()]
    return dict(hfmodem=__version__, commit=commit(),
                native_code=find_spec('hfmodem.core._dsp') is not None,
                system=platform.platform(), machine=platform.machine(), processors=os.cpu_count(),
                python=platform.python_version(), packages=packages, load_average_now=load,
                sound_cards=cards, clock_now=clock())
