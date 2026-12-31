# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One-hop Reticulum and LXMF mail for packet interfaces.

Install hfmodem[operator]. Store(path) holds a station's identity and mail.
Back it up with python -m hfmodem.lxmf backup SOURCE TARGET. Keep both private.

Station(store, name) listens without announcing. Call announce() to advertise,
compose() then send() to deliver, or collect() to fetch from a node. A contact
can override the station's private, open or plain mode. An open
contact announces itself, sends a notice as its first message and then gives
out the AES half of the key. Plain delivery requires two hfmodem stations.

Pass complete packets to feed(), transmit take() together and call sent(end)
when the modem finishes. Use tick() for retries and expiry. For MODEM73 use
interface.Modem73 and set both stations' bitrate to the adapter's bitrate.
Local uses KISS port zero on loopback. Monitor.feed() reads disclosed packets.
"""
from .monitor import Monitor
from .station import Mode, Station
from .store import Store

__all__ = ['Mode', 'Monitor', 'Station', 'Store']
