<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Use your own radio

Any radio that Hamlib controls runs every mode in hfmodem: the common Icom, Kenwood,
Yaesu, Elecraft and Xiegu radios, and FlexRadio and SDR programs through their CAT.
The FTDX10, FT-891, X6100 and G90 have profiles of their own.

## Set it up

You need the radio's CAT connection and a sound connection: its own USB sound card, or
an interface.

```sh
hfmodem console setup
```

Setup asks for the maker and model, such as `Icom IC-7300`, and finds them in Hamlib's
list. It then:

- shows the menu settings the maker gives for data modes, where we have them;
- asks for the port, and with your yes reads the dial to find the CAT speed;
- asks what keys the radio;
- asks for the sound card, your callsign and licence, and writes the station file.

On Windows, choose the radio's receive and transmit devices. Setup opens
them together and saves the [sound mode](CONFIG.md#windows-sound-modes).
To repeat that check alone, run `hfmodem console setup` again.

Setup sends no key command. It holds the RTS and DTR lines of the CAT port low while it reads the
dial, and writes that in the station file, so a radio that keys from one of them stays in receive:

```toml
[rig]
cat_rts = "low"
cat_dtr = "low"
```

The lines can still rise for an instant as the port opens. If a menu on your radio keys it from
one of them, turn that menu off before setup reads the dial, or connect a dummy load.

If CAT is silent, the radio may answer only while RTS is high: many Yaesu radios do with their
CAT RTS menu on, and so may a Kenwood set to hardware handshake. Turn that off in the menu, or,
where RTS does not key the radio, set `cat_rts = "high"`. Setup offers to try that when the radio
doesn't answer, and writes what worked. An interface that takes its power from RTS or DTR needs
`"high"` on that line too.

| What keys the radio | Use it when |
|---|---|
| CAT command | the radio has CAT; the first choice, with no wiring or menu |
| RTS or DTR | a menu on the radio, or an interface, keys from a serial line. The port can be the CAT port or another |
| VOX | nothing else is there. It suits the slower modes and not PACTOR, whose cycle is too quick for it |

Some radios show two serial ports on one USB cable, and setup lists them as such. The Elecraft K4 takes CAT on
the first and can be keyed by RTS on the second, with its menu at Serial USB-PC2: RTS = PTT.

Allow up to 30 seconds for Hamlib to open the K4. If the radio does not answer,
check the CAT port and match the speed in the radio's menu to the baud rate in
the message. Close other programs using that port. Run `rigctld --version` to
check for Hamlib 4.6 or later. hfmodem needs its `get_conf` command to check
how the radio is keyed.

FlexRadio and SDR programs often give a pair of serial ports: choose the end that the
program does not hold. For a radio on the network, start Hamlib with its address, and give setup
the address of that `rigctld`:

```sh
rigctld -m 2036 -r 192.168.1.20 -t 4540
hfmodem console setup --radio 'FlexRadio 6xxx' --rigctld 127.0.0.1:4540
```

A radio with no CAT control can make mail calls. Each call asks you to set the frequency first:

```sh
hfmodem console setup --no-cat --ptt rts
```

## Time it on a dummy load

```sh
hfmodem console rig bench
```

Connect a dummy load and set the lowest power. Open the squelch and leave receiver
noise audible so the bench can check the return to receive. The bench says what it is going to do and
keys only when you type `yes`. In about a minute it measures:

- key-down to a muted receiver, and unkey to a live one;
- how long the radio takes to answer a CAT key command, and how much that varies;
- the audio your receiver passes.

A second receiver that hears the dummy load times the RF itself:
`rig bench --receiver 'USB Audio 2'`.

At the end it shows, for each mode, whether the radio's times fit, fit with less margin
or don't fit, with the numbers. With your yes it saves them, with the date and a list of
what it did not measure, in the station file. A mode that doesn't fit still runs.

## Set the transmit drive

On Windows, set a fixed `tx_drive` in `[audio]` and check ALC. Both drive
measurements need a volume reading in dB that hfmodem cannot get from WASAPI.

On macOS or Linux, run `hfmodem console rig drive` with the usual data mode and RF power.
Connect a dummy load or choose a clear frequency. Confirm before transmitting.
Watch ALC during each two-second tone and answer after it ends. With a separate
PTT line you can choose CAT readings for this step. The tones rise by 1.5 dB
until ALC moves. Save the step below it, then choose whether to replace a
fixed `tx_drive`.

Automatic drive follows the output volume between contacts. Lower RF power
lowers the target. Higher power keeps the measured target. The FTDX10 starts
at −49 dBFS at 40 W on its USB AUDIO CODEC. Measure other outputs with
`rig drive`.

If most transmissions in an FTDX10 recording exceed the target, the console
suggests a lower drive after the call. If the drive already matches the
calibration, it suggests measuring again.

To send with less than the radio's lowest power, measure
[low power](protocols/harrier/FT8-WSPR.md#power) as well.

## Share a profile

```sh
hfmodem console rig save ic-7300.toml
hfmodem console rig load ic-7300.toml
```

The file holds the radio's model, CAT speed, mode, switching times and receive filter.
It has no callsign, port or serial number. `load` uses it for a radio of the same model.

## Limits

- Until the bench has run, hfmodem uses 35 ms from key-down to audio and 65 ms back to
  receive.
- PACTOR needs the quickest radio: 42 ms or less to transmit and 95 ms or less to hear
  again when calling, 80 ms each way when answering.
- With VOX, silence is the only unkey, and the radio's VOX delay follows it. Send no other
  sound to that sound card.
- The bench hears your radio through its receiver. Where that does not mute, or is too
  quiet, use a second receiver.
