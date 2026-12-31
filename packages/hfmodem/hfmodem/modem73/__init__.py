# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""MODEM73 HF packet modem.

Modem("K1ABC").send(packet) produces 48 kHz mono float32 samples. Feed
successive chunks to Modem.feed to get Packet objects. Payloads are bytes.
Time and busy_until are seconds from the first sample, SNR is in dB in
3 kHz. A probe request or report sets Packet.probe and never sends a reply.

Use encode and Receiver for fixed-size PHY blocks without packet framing.
"""

from .format import MODES
from .access import signature
from .link import Modem, Packet
from .receiver import Frame, Receiver
from .wave import encode

__all__ = ["MODES", "Modem", "Packet", "Frame", "Receiver", "encode", "signature"]
