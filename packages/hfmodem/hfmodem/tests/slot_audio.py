# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A whole recording as the slot watch's readers are given it."""
import numpy as np

from hfmodem.contact.slots import BLOCK, Front, Mixer


def slot_audio(x, audio_hz=1500):
    front, mixer = Front(), Mixer(audio_hz)
    padded = np.concatenate((x, np.zeros(-len(x) % BLOCK)))
    return np.concatenate([mixer(*front(block)) for block in padded.reshape(-1, BLOCK)])[:len(x)]
