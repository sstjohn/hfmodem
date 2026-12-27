<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Mercury

Mercury carries a two-way byte stream over a half-duplex HF channel. The caller sets the
pace. Each transmission gives the answering station a time to reply. The receiver asks
for a speed and a number of frames, reports gaps and checks each recovered block before
passing it to the application.

## Set up a station

Mercury includes all speeds at 500, 2300 and 2750 Hz. The wheel includes MFSK
parity. A source checkout computes and caches it on first start.

The station checks each transmission against the bandwidth profile and the rig's
keying limit. If the 27-second MFSK500 waveform would run too long, the station
skips it and reports the `max_key_s` setting it needs.

Enable the station lane with its own pair of local ports. Leave `program` unset.

```toml
[protocols.mercury]
enabled = true
host = "mercury"
cmd_port = 8400
data_port = 8401
```

The station owns transmit permission, bandwidth checks and CW identification. Other
station settings still apply. Use different ports if another service has this pair.

## Call and answer

Open the command and data connections together. Send each command on the command
port with a carriage return. Replace both example callsigns with the stations in the
contact. Wait for the reply to each command.

```text
MYCALL N0CALL
BW2300
CONNECT N0CALL W1AW
```

The two stations use the narrower of their settings. Use `BW500` for a narrow channel
or `BW2750` for the widest one. On the answering station, set its own `MYCALL` and
width, then send `LISTEN ON`. When `CONNECTED` arrives, send and receive application
bytes on the data connection. `BUFFER 0` reports that the transmit queue has drained.
Send `DISCONNECT` and wait for `DISCONNECTED`.

The chat and mail services share this link. In chat, call the bulletin board's address
and follow its move to a working frequency if requested. Send `BBS` for the menu.
A board offering Zork accepts `PLAY zork` followed by commands such as `look`.

## Signal path

At 8,000 samples per second the transmitter sends guarded single tones, three
differential carriers or blocks of OFDM symbols. The receiver searches for delay
and frequency together, follows the sample clock and estimates signal strength.
A parity decoder combines soft bit measurements. After a bad frame the sender can
send new repair pieces so the receiver can finish a block despite missing pieces.

The 44-carrier modes DATAC17W, QAM16C2W and QAM64C2W use a transmit filter
with 48 Hz cosine shoulders. Its gain rises from zero at 84 Hz to unity at
132 Hz and falls from unity at 2808 Hz to zero at 2856 Hz. The outer carriers,
at 125 and 2812.5 Hz, are sent about 2 dB below the others. By the -26 dB measure each mode
occupies less than 2,795 Hz.

## Limits

Experimental. On the air it has sent mail to a Winlink gateway on 40 m
([status](../../STATUS.md#mercury-data2g-aether-hf-and-js8)); the 2300 and 2750 Hz
modes are tested on simulated paths.
Encryption, file broadcast and repeater beacons are unsupported.
While the called station has a long text to send, text typed at the calling station
waits, and goes out when that queue runs empty.
