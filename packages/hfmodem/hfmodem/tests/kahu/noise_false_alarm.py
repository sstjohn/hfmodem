# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ten-minute white-noise false-burst simulation."""

import numpy as np

from hfmodem.kahu import draft
from hfmodem.kahu.receiver import Receiver


if __name__ == '__main__':
    random = np.random.default_rng(0x10_0F)
    seconds = 600
    receiver = Receiver()
    reports = []
    for _ in range(seconds * 10):
        noise = random.standard_normal(draft.RATE // 10, dtype=np.float32)
        reports.extend(receiver.feed(noise))
    if reports:
        raise SystemExit(f'{len(reports)} false bursts')
    print('10 minutes, 0 false bursts')
