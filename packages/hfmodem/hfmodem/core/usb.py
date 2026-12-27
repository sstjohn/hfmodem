# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which USB device a serial port or a sound card is, without opening it."""
from pathlib import Path
import sys

from . import serialline


def port(path):
    """The adapter behind a serial port and which of its ports this is; None without a USB serial number."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    found = next((p for p in ports if serialline.same_port(path, p.device)), None)
    if found is None or not found.serial_number:
        return None
    # macOS puts both ports of an adapter at one location and tells them apart by name alone.
    interface = found.device if sys.platform == 'darwin' else (found.location or '').partition(':')[2]
    return found.vid, found.pid, found.serial_number, interface


def card(name, kind):
    """The sound card by its serial number, or by its USB socket where it has none; None if it is not there."""
    try:
        if sys.platform == 'darwin':
            from . import coreaudio
            scope = coreaudio.SCOPE_INPUT if kind == 'in' else coreaudio.SCOPE_OUTPUT
            found = [did for did, label in coreaudio.devices()
                     if name.casefold() in label.casefold() and coreaudio.streams(did, scope)]
            return coreaudio.uid(found[0]) if len(found) == 1 else None
        from .volume import _card
        number = _card(name)
        if number and not number.isdigit():
            number = Path('/proc/asound', number).resolve().name.removeprefix('card')
        # The card hangs off an interface of the USB device.
        device = Path(f'/sys/class/sound/card{int(number)}/device').resolve(strict=True).parent
        stated = device / 'serial'
        return ((device / 'idVendor').read_text().strip(), (device / 'idProduct').read_text().strip(),
                stated.read_text().strip() if stated.exists() else device.name)
    except (OSError, ValueError, TypeError):
        return None
