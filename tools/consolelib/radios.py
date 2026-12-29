# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The radios Hamlib knows, by maker and model, and what each needs for data modes."""
from __future__ import annotations

import re
import subprocess
from typing import NamedTuple

from hfcapture import native_command
from hfmodem.core import hamlib
from hfmodem.core.cat import power_scale
from hfmodem.core.rigs import RIGS

SPEEDS = (38400, 19200, 115200, 9600, 57600, 4800)
#: Longer than Hamlib's own tries at a radio that does not answer.
READ_S = 8.0

USB_ICOM = ('SET > Connectors: DATA MOD = USB, and USB MOD Level sets the transmit audio.',)
NO_CODEC = 'This radio has no USB sound card: connect a sound interface.'

#: What to set on the radio itself, from its maker's manual, by Hamlib model.
MENUS = {
    3073: USB_ICOM,
    3085: ('SET > Connectors: DATA MOD = USB; USB AF/IF Output > AF Output Level sets the receive audio.',),
    2037: ('Menu 69 (data audio input) = USB; menus 71 and 72 set the USB audio levels.',
           'Menus 59 and 60 (linear amplifier): settings 3 and 5 delay transmit to about 45 ms.'),
    2041: ('Hold DATA and set DATA SEND (PF) to USB Audio; menu 7-06 sets the USB audio input level.',),
    2029: (NO_CODEC, 'CONFIG:TX DLY = NOR 008, the shortest.'),
    2043: ('CONFIG:TX DLY = NOR 008, the shortest.',),
    2045: (NO_CODEC,),
    2047: ('TX DLY, PTT In to KEY Out = 0 ms.',
           'A 100 Hz low cut in SSB transmit adds about 20 ms; choose a higher one.',
           'Its USB cable gives two serial ports: CAT on the first, and to key by RTS, '
           'Serial USB-PC2: RTS = PTT and the RTS line of the second.'),
}

#: Radios with a profile of their own.
NAMED = {1036: 'ft891', 1042: 'ftdx10'}


class Radio(NamedTuple):
    model: int
    maker: str
    name: str

    def __str__(self):
        return self.name if self.name.startswith(self.maker) else f'{self.maker} {self.name}'


class Facts(NamedTuple):
    """What Hamlib reports for one model. `watts` is its HF power, None where that is not listed."""
    network: bool
    speeds: tuple[int, ...]
    mode: str
    cat_ptt: bool
    name: str
    sets_dial: bool
    sets_mode: bool
    sets_power: bool
    watts: float | None


def _run(*args):
    done = subprocess.run([hamlib.executable_path('rigctl', prefer_local=True), *args], text=True,
                          capture_output=True, timeout=READ_S, stdin=subprocess.DEVNULL)
    return done.stdout


def listed():
    """Every radio and radio program Hamlib lists; its own test radios are left out."""
    text = _run('-l').splitlines()
    head = next((line for line in text if 'Mfg' in line and 'Model' in line), None)
    if head is None:
        raise ValueError('rigctl -l gave no list of radios. Check the Hamlib installation.')
    maker, name, version = (head.index(word) for word in ('Mfg', 'Model', 'Version'))
    radios = [Radio(int(line[:maker]), line[maker:name].strip(), line[name:version].strip())
              for line in text if line[:maker].strip().isdigit()]
    return [radio for radio in radios if radio.maker != 'Hamlib']


def _plain(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def find(words, radios):
    """The radios whose maker and model hold every word; an exact model comes alone."""
    parts = [part for part in map(_plain, words.split()) if part]
    found = [radio for radio in radios if parts and all(part in _plain(radio.maker + radio.name) for part in parts)]
    whole = ''.join(parts)
    return [radio for radio in found if whole in (_plain(radio.name), _plain(radio.maker + radio.name))] or found


def facts(model):
    text = _run('-m', str(model), '-u')

    def line(label):
        match = re.search(rf'(?m)^{label}:[ \t]*(.*)$', text)
        return match.group(1).strip() if match else ''
    if not line('Model name'):
        raise ValueError(f'Hamlib does not know radio model {model}.')
    limits = re.match(r'(\d+)\.\.(\d+)', line('Serial speed'))
    low, high = map(int, limits.groups()) if limits else (0, 0)
    speeds = tuple(speed for speed in SPEEDS if low <= speed <= high) or ((high,) if high else ())
    def can(what):
        return line(f'Can set {what}').startswith('Y')
    # Each transmit range gives its first and last frequency, then the modes and power in it.
    ranges = re.findall(r'(?ms)^\s+(\d+) Hz - \d+ Hz\n((?:(?!^\s+\d+ Hz - ).)*?)High power: ([\d.]+) (m?)W', text)
    watts = [float(high) / (1000 if milli else 1) for low, modes, high, milli in ranges
             if int(low) < 30_000_000 and 'USB' in modes.split()]
    # A radio with a profile of its own has its power there; Hamlib lists 100 W for the 20 W G90.
    full = power_scale(dict(RIGS['generic'], model=model), None, listed=lambda: max(watts, default=None))
    return Facts(network=line('Port type') == 'Network link', speeds=speeds,
                 mode='PKTUSB' if 'PKTUSB' in line('Mode list').split() else 'USB',
                 cat_ptt=can('PTT'), name=line('Model name'), sets_dial=can('Frequency'), sets_mode=can('Mode'),
                 sets_power=bool(re.search(r'\bRFPOWER\b', line('Set level'))), watts=full)


def read_dial(model, port, baud=None, conf=''):
    """The dial in Hz, or None where the radio does not answer. Sets nothing."""
    args = ['-m', str(model), '-r', port] + (['-s', str(baud)] if baud else [])
    if conf:
        args.append('--set-conf=' + conf)
    done = native_command([hamlib.executable_path('rigctl', prefer_local=True), *args, 'f'], timeout=READ_S)
    value = done.stdout.strip().splitlines()[-1:] if done.returncode == 0 else []
    return int(float(value[0])) if value and re.fullmatch(r'\d+(\.\d+)?', value[0]) and float(value[0]) > 0 else None


def find_speed(model, port, speeds, conf='', say=print):
    """The first speed at which the radio gives its dial: (baud, Hz), or None."""
    for baud in speeds:
        say(f'  reading the dial at {baud} baud')
        if hz := read_dial(model, port, baud, conf):
            return baud, hz
    return None
