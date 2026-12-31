# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from typing import NamedTuple

class Header(NamedTuple):   # section 4.2
    call: str               # 'W9SSJ' or 'W9SSJ-7'
    gear: str               # 'G0'..'G7', 'G1H', 'N0'..'N5', 'N1H', 'N2H'
    rv: int
    sequence: int
    length: int             # payload bytes without the CRC-32
    blocks: int
class Beacon(NamedTuple): call: str; count: int; flags: int; dbm: int; grid: str
class Heard(NamedTuple):    # one received burst
    header: Header | Beacon | None   # None for a short acknowledgement
    payload: bytes | None   # link frame, or the 12 short-ack bytes; None when its check failed
    damaged: bytes | None   # hard-decision payload when the check failed, for parts (section 7.4)
    snr_db: float
    evm_db: float
    hz: float               # carrier heard
    start: int              # receiver sample index at 48000/s of the first symbol
    end: int
    narrow: bool
# wave provides, in aplomado/wave.py:
#   burst(call, gear, rv, sequence, payload, *, hz=1500.) -> float32 samples at 48000/s
#   beacon(call, count, flags, dbm, grid, *, narrow, hz=1500.) -> samples
#   short_ack(body9: bytes, *, robust, hz=1500.) -> samples      (adds the CRC-24)
#   seconds(gear, rv, length) -> float ; capacity(gear, blocks) -> int
# wave provides, in aplomado/receiver.py:
#   Receiver(rate=48000, *, wide=(1500.,), narrow=(1500.,)): .feed(samples) -> list[Heard]; .carrier -> bool
#   (a burst is on the channel now); .session(number, hz) / .session(None) to allow short acknowledgements
