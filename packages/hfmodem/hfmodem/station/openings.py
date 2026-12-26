# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The bursts a link opens with, rendered again to look for the mark of `core.mark` in what was heard."""
from hfmodem.besra import crc
from hfmodem.besra.phy import modulator
from hfmodem.core import mark
from hfmodem.core.audio import CARD_RATE_HZ
from hfmodem.kestrel.vara import vara_frames, vara_mfsk

#: A call and its repeats, the answer, and the exchange that follows before a program is told of the link.
HEARD_S = 25
MODES = 'vara', 'ardop'


def bursts(mode, caller, called, calling):
    """(rate, every burst the other station may have opened with): the answer if we were `calling`, else the call."""
    if mode == 'ardop':
        kinds = range(0x39, 0x3D) if calling else range(0x31, 0x39)
        fields = dict(timing=240) if calling else dict(caller=caller, target=called)
        return 12000, [modulator.render_frame(kind, session_id=crc.session_id(caller, called) if calling else 0xFF, **fields)
                       for kind in kinds]
    kinds = []
    # A chat station answers with a shorter burst than a mail one, and a repeated call is shorter too.
    for width in ('500', '2300', '2750'):
        kinds += ([answer(width, level) for level in range(1, 5)
                   for answer in (vara_frames.connect_response, vara_frames.chat_setup_response)] if calling else
                  [vara_frames.connect_request(width), vara_frames.connect_request_retry(width)])
    return CARD_RATE_HZ, [vara_mfsk.synth_burst(called, kind) for kind in kinds]


def look(audio, mode, caller, called, calling):
    """The score of the mark in the other station's opening, somewhere in `audio`."""
    rate, sent = bursts(mode, caller, called, calling)
    return mark.look_any(audio, sent, CARD_RATE_HZ, rate)
