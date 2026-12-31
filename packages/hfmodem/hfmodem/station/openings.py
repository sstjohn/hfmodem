# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The bursts a link opens with, rendered again to look for the mark of `core.mark` in what was heard."""
import numpy as np

from hfmodem.besra import crc
from hfmodem.besra.phy import modulator
from hfmodem.core import mark
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.kestrel.vara import vara_frames, vara_mfsk

#: A call and its repeats, the answer, and the exchange that follows before a program is told of the link.
HEARD_S = 25
BY_CALL = 'vara', 'ardop'


def bursts(mode, caller, called, calling, decoded=None):
    """(rate, every burst the other station may have opened with): the answer if we were `calling`, else the call."""
    if mode == 'mercury':
        from hfmodem.osprey.profile import RATE
        return RATE, [decoded.render()]
    if mode == 'data2g':
        from hfmodem.goshawk.station_runtime import modulate
        return 8000, [modulate(decoded)]
    if mode == 'ohf2800':
        from hfmodem.aplomado.wave import burst
        head = decoded.header
        return CARD_RATE_HZ, [burst(head.call, head.gear, head.rv, head.sequence, decoded.payload, hz=decoded.hz)]
    if mode == 'modem73':
        from hfmodem.modem73.session import Burst
        burst = Burst(((decoded.format, decoded.payload),), 1)
        return CARD_RATE_HZ, [burst.samples()[38400:]]
    if mode == 'ion':
        from hfmodem.kahu.transmit import Burst, wave
        return CARD_RATE_HZ, [wave(Burst(decoded.level, decoded.user, decoded.extra, decoded.frames))]
    if mode == 'aether':
        from hfmodem.kite import draft, link, transmit
        from hfmodem.kite.session import call_frames
        said = link.read(decoded)
        width = said.fields['bandwidth']
        if decoded.control:
            air = draft.AIRS.get(decoded.air)
            kind = air.control if air else draft.TONE_KINDS[0]
            turns = [(transmit.Frame(kind, decoded.payload, decoded.version, air),)]
        else:
            # The tone copy may be all that decoded of a two-frame call.
            if decoded.air is None:
                forms = ('floor', 'both')
            elif decoded.follows is None:
                forms = ('quick', 'both')
            else:
                forms = ('both',) if decoded.follows else ('quick',)
            turns = [call_frames(width, said.session, said.body, form) for form in forms]
        return CARD_RATE_HZ, [transmit.audio(turn, CARD_RATE_HZ) for turn in turns]
    if mode == 'ardop':
        kinds = range(0x39, 0x3D) if calling else range(0x31, 0x39)
        fields = dict(timing=240) if calling else dict(caller=caller, target=called)
        return 12000, [modulator.render_frame(kind, session_id=crc.session_id(caller, called) if calling else 0xFF, **fields)
                       for kind in kinds]
    if mode != 'vara':
        raise ValueError(mode)
    kinds = []
    # A chat station answers with a shorter burst than a mail one, and a repeated call is shorter too.
    for width in ('500', '2300', '2750'):
        kinds += ([answer(width, level) for level in range(1, 5)
                   for answer in (vara_frames.connect_response, vara_frames.chat_setup_response)] if calling else
                  [vara_frames.connect_request(width), vara_frames.connect_request_retry(width)])
    return CARD_RATE_HZ, [vara_mfsk.synth_burst(called, kind) for kind in kinds]


def look(audio, mode, caller, called, calling, decoded=None):
    """The score of the mark in the other station's opening, somewhere in `audio`."""
    rate, sent = bursts(mode, caller, called, calling, decoded)
    if mode == 'mercury':
        # The receiver can lock with less than the 100 ms silent lead in its window.
        return mark.look_any(np.pad(audio, rate // 5), sent, rate, rate)
    return mark.look_any(audio, sent, CARD_RATE_HZ, rate)
