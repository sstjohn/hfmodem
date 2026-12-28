# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import dataclass

from ..core.occupied import OCCUPIED_HZ

AUDIO_CENTRE_HZ = 1500


@dataclass(frozen=True)
class TransmitForm:
    name: str
    protocol: str
    nominal_hz: int
    extent_hz: tuple[float, float]


def _wide(name, protocol, nominal_hz, bandwidth):
    low, high = OCCUPIED_HZ[protocol, bandwidth]
    return TransmitForm(name, protocol, nominal_hz, (low - AUDIO_CENTRE_HZ, high - AUDIO_CENTRE_HZ))


# Narrow extents are the keyed-sample measurements in design §3 (Q7).
# Wide extents use core.occupied's bounds; P4 uses the SCL CF recording in Q13.
FORMS = {
    'p1-unproto-100': TransmitForm('P1 unproto 100 Bd', 'pactor', 500, (-175, 175)),
    'p1-unproto-200': TransmitForm('P1 unproto 200 Bd', 'pactor', 500, (-225, 225)),
    'vara-500-cq': TransmitForm('VARA 500 CQ', 'vara', 500, (-410, 365)),
    'vara-500-beacon': TransmitForm('VARA 500 advanced beacon', 'vara', 500, (-365, 360)),
    'vara-500-ui-1': TransmitForm('VARA 500 UI level 1', 'vara', 500, (-385, 340)),
    'vara-500-ui-2': TransmitForm('VARA 500 UI level 2', 'vara', 500, (-365, 360)),
    'vara-500-ui-4': TransmitForm('VARA 500 UI level 4', 'vara', 500, (-365, 320)),
    '4FSK.500.100': TransmitForm('ARDOP FEC 4FSK.500.100', 'ardop', 500, (-210, 210)),
    '4FSK.500.100S': TransmitForm('ARDOP FEC 4FSK.500.100S', 'ardop', 500, (-210, 205)),
    '4PSK.500.100': TransmitForm('ARDOP FEC 4PSK.500.100', 'ardop', 500, (-220, 225)),
    '4FSK.200.50S': TransmitForm('ARDOP FEC 4FSK.200.50S', 'ardop', 200, (-110, 110)),
    'ardop-id': TransmitForm('ARDOP ID frame', 'ardop', 200, (-110, 110)),
    'p3-wide': _wide('P3 wide', 'pactor', 2400, ''),
    'p4-wide': TransmitForm('P4 wide', 'pactor', 2400, (-1140, 1110)),
    'vara-2300': _wide('VARA 2300', 'vara', 2300, '2300'),
    'vara-2750': _wide('VARA 2750', 'vara', 2750, '2750'),
    'aether-500': _wide('Aether HF 500', 'aether', 500, '500'),
    'aether-2300': _wide('Aether HF 2300', 'aether', 2300, '2300'),
    'ion-2450': _wide('Ion HF 2450', 'ion', 2450, '2450'),
    'ardop-200': _wide('ARDOP 200', 'ardop', 200, '200'),
    'ardop-500': _wide('ARDOP 500', 'ardop', 500, '500'),
    'ardop-1000': _wide('ARDOP 1000', 'ardop', 1000, '1000'),
    'ardop-2000': _wide('ARDOP 2000', 'ardop', 2000, '2000'),
    'ardop-2400': _wide('ARDOP 2400', 'ardop', 2400, '2400'),
    'mercury-500': _wide('Mercury 500', 'mercury', 500, '500'),
    'mercury-2300': _wide('Mercury 2300', 'mercury', 2300, '2300'),
    'mercury-2750': _wide('Mercury 2750', 'mercury', 2750, '2750'),
    'data2g-500': _wide('Data2G 500', 'data2g', 500, '500'),
    'data2g-1200': _wide('Data2G 1200', 'data2g', 1200, '1200'),
    'data2g-2300': _wide('Data2G 2300', 'data2g', 2300, '2300'),
    'js8': TransmitForm('JS8', 'js8', 50, (-95, 315)),
    'rpr-500': _wide('Robust Packet', 'rpr', 500, '500'),
    'packet-500': _wide('HF packet', 'packet', 500, '500'),
    # A block of three signals; some one-signal controls reach 505.
    'sitor': TransmitForm('SITOR-A', 'sitor', 500, (-65, 465)),
}


def fits(channel, form):
    bound = channel.spacing_hz - channel.slot_width_hz / 2
    return (form.nominal_hz <= channel.slot_width_hz
            and -bound <= form.extent_hz[0] <= form.extent_hz[1] <= bound)


def audio_span(form):
    low, high = (AUDIO_CENTRE_HZ + edge for edge in form.extent_hz)
    return f'{low:.0f}-{high:.0f} Hz'


def placement(channel, form, dial_hz):
    if isinstance(form, str):
        form = FORMS[form]
    warnings = []
    if form.nominal_hz > channel.slot_width_hz:
        warnings.append(f'{form.name} is {form.nominal_hz} Hz wide; {channel.id} allows {channel.slot_width_hz} Hz')
    bound = channel.spacing_hz - channel.slot_width_hz / 2
    if form.extent_hz[0] < -bound or form.extent_hz[1] > bound:
        warnings.append(f'{form.name} takes {audio_span(form)}, outside the '
                        f'{AUDIO_CENTRE_HZ - bound:.0f}-{AUDIO_CENTRE_HZ + bound:.0f} Hz this channel has')
    low, high = (dial_hz + AUDIO_CENTRE_HZ + edge for edge in form.extent_hz)
    if not channel.contains_span(min(dial_hz, low), max(dial_hz, high)):
        warnings.append(f'band edge: {form.name} at {dial_hz} Hz does not fit the {channel.band} m band')
    origin = channel.calling_hz or channel.dial_hz
    slots = channel.slot_dials
    centres = ((0, origin), *slots)
    own_slot, own_dial = min(centres, key=lambda row: abs(row[1] - dial_hz))
    half = channel.slot_width_hz / 2
    for slot, dial in slots:
        if slot == own_slot and abs(own_dial - dial_hz) <= half:
            continue
        centre = dial + AUDIO_CENTRE_HZ
        if low < centre + half and high > centre - half:
            warnings.append(f'{form.name} overlaps slot {slot} ({dial / 1e3:.3f} kHz)')
    if channel.calling_hz is not None and dial_hz != channel.calling_hz:
        cf = FORMS[channel.cf_widest]
        centre = channel.calling_hz + AUDIO_CENTRE_HZ
        # A CF form that fits a slot is protected by its slot window: measured
        # -26 dB skirts of neighbouring 500 Hz forms touch at 750 Hz spacing while
        # each stays 26 dB down in the other's window (Q7). A wider CF form is
        # protected over its whole extent.
        cf_low, cf_high = (-half, half)
        if cf.nominal_hz > channel.slot_width_hz:
            cf_low, cf_high = min(cf_low, cf.extent_hz[0]), max(cf_high, cf.extent_hz[1])
        if low < centre + cf_high and high > centre + cf_low:
            warnings.append(f'{form.name} overlaps {cf.name} on the calling frequency '
                            f'({channel.calling_hz / 1e3:.3f} kHz)')
    if slots and dial_hz not in dict(centres).values():
        # VARA's <Q:n> carries a dial offset in 10 Hz units.
        if form.protocol != 'vara' or (dial_hz - origin) % 10 or abs(own_dial - dial_hz) > half:
            warnings.append(f'slot conventions: {dial_hz} Hz is outside the channel slot centres'
                            + (' and VARA 10 Hz offsets' if form.protocol == 'vara' else ''))
    return warnings


def modem_caps(channel, *, vara_bandwidth=None, ardop_bandwidth=2000):
    from .chat_channels import MODES
    caps = {name: next((cap for form, cap in reversed(mode.ceilings)
                        if fits(channel, FORMS[form])
                        and (name != 'ardop' or FORMS[form].nominal_hz <= ardop_bandwidth)), None)
            for name, mode in MODES.items()}
    if vara_bandwidth is not None:
        caps['vara'] = f'BW{vara_bandwidth}'
    return caps
