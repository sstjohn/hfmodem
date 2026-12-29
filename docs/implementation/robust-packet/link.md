<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Robust Packet link boundary

The frame layer supplies an AX.25 library and an incremental KISS codec.
`ax25.frame` encodes and validates addresses, control, PID and FCS;
`ax25.kiss` frames bytes and returns port, command and payload separately.
Both libraries are independent of the station and of individual protocols.

The modem transports the supplied frame unchanged, including non-UI frames
used as offline vectors. The KISS client owns link control when the station
selects the KISS host. Tracker and AGWPE hosts provide connected AX.25 sessions,
acknowledgements and retries; the attached application provides mail transport.
The `mail` host runs hfmodem's Winlink or RadioPost client instead, and the chat host carries
plain text for the console and the BBS.

A connection answers its own call and any aliases, and keeps the address the caller
used until the link ends. The first wait for an answer is 10 seconds, and as much
again for each digipeater in the path. A link that answers RNR for ten minutes while
data waits is closed.

The link follows AX.25 2.2 with these differences. [T: connection tests]

- A SABM from a caller that has neither sent nor acknowledged data is its call
  repeated. If nothing else comes from it within 10 seconds of our UA, and as much
  again for each digipeater, it gets UA again and what we sent goes out again under
  the same numbers. A caller that did hear the first UA shows it before then.
- A SABM after the caller has sent or acknowledged data is a new call. It ends the
  old contact, and the caller's next SABM starts a new one from the beginning. AX.25
  2.2 would reset the numbers and carry on, and neither side would know what was lost.
- A second UA on a link that is up is ignored, where 2.2 sets the link up again.

A caller that uses digipeaters should set its retry timer (FRACK) to at least 10
seconds for one and longer for two. With less, its repeated calls cross our answers,
and one that sets the link up again on a second UA can lose the contact.

KISS payloads exclude FCS. The parser handles escaped FEND and FESC across
arbitrary input chunks, bounds payloads at 2048 bytes, and resynchronizes at
FEND after malformed escapes or overflow. The [station attachment](station.md)
applies commands and maintains exclusive client ownership.
[T: 1 implementation, synthetic KISS streams, 2026-09-30]

The offline entry points are `python -m hfmodem.brubru.rx FILE...` and
`python -m hfmodem.brubru.tx SOURCE DESTINATION TEXT OUTPUT.wav`.
The transmitter accepts `--level 0|1` and `--no-limiter`; its output is a
9600 Hz mono WAV and it refuses to replace an existing output file.
