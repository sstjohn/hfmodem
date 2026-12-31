<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# creance

`creance monitor` listens to one audio input, a KiwiSDR or a recording.
It combines detections from the available [hfmodem](https://github.com/sstjohn/hfmodem)
decoders and prints a rolling summary. Live detections show the time of day.
Replay detections show the position in the recording.

Install hfmodem to get both the command and the decoders. Run
`creance monitor --help` for all options.

```sh
creance monitor --device "USB Audio Device"
creance monitor --kiwi HOST --freq 7096.5
creance monitor --wav recording.wav --fast
```

Use `--modems` to select runners by name, for example `--modems kestrel,besra`.
The other runners are `shrike`, `p4` and `lanner`. The PACTOR-4 runner
needs the collector in the development checkout. The monitor reports any
selected runner that could not start.

Each decoder runs in its own process. A slow decoder can drop live audio.
The final summary reports those losses. Replay waits for each decoder and
supports `--deep` for wideband VARA decoding.

[Passive P1/RUP acquisition, parsing and runner delivery](https://github.com/sstjohn/hfmodem/blob/main/docs/pactor-unproto.md)

To test modems against each other, use
[hfinterop](https://github.com/sstjohn/hfinterop).

## License

AGPL-3.0-only.
