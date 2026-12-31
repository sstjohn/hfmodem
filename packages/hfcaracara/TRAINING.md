<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Making the nets yourself

`python -m hfcaracara.train` makes speech nets for [RADE V2](#rade-v2), [NORA V2](#nora-v2),
[Mondrian](#mondrian) and [PACE V1](#pace-v1). All four use the same recordings. Each needs
its own reference modem.

## What you need

**The program**, with PyTorch:

```sh
python3 -m pip install 'hfcaracara[train]'
```

It runs on an Apple or NVIDIA graphics processor, or on the main processor, which is many times slower.

**Recordings of speech**, in a folder: WAV, FLAC, MP3, Ogg or AIFF, in any language, with as many voices
as you can find. Up to five minutes of each are used. Ours were 45 hours of public domain readings
from [LibriVox](https://librivox.org), five minutes from each of 544 readings. `hfcaracara/train/librivox.tsv` lists
them, so you can download the same ones, several gigabytes:

```sh
cut -f1 librivox.tsv | while read -r url; do
  curl -L --create-dirs -o "speech/$(basename "$(dirname "$url")")/$(basename "$url")" "$url"
done
```

**Radio talk**, if you like, in a folder of its own: call signs, reports and phonetics, spoken by people or
by a speech synthesizer. Ours was ten hours from a synthesizer, in 27 voices.

## RADE V2

**FreeDV's RADE V2.** The nets learn from what its sender sends, and practise sending against its
receiver. This gets the two files they come in, with their licence, from their authors'
[repository](https://github.com/drowe67/radae):

```sh
python3 -m hfcaracara.train fetch
```

If you have a copy of that repository at revision `d0ab895`, skip this and add
`--freedv DIR` to the commands below. RADE V2 is the work of David Rowe and the FreeDV project, under
the BSD 2-Clause licence, which allows this use. Our thanks to them.

**Room on the disk:** 150 MB for each hour of speech.

### Making the RADE V2 nets

```sh
python3 -m hfcaracara.train make --speech speech --radio radio
```

Leave out `--radio` if you have none. The program prepares the speech, measures how fast your computer is, says
how long the training will take, and trains. On an Apple M5 Max, preparing 60 hours of speech takes about an
hour and training four to six. Add `--length .01` for a trial of a few minutes, whose nets will not be good
enough to use.

Ctrl-C stops it. The same command goes on from there.

Everything random comes from `--seed`, 0 if you give none. The same recordings, seed and versions give the same
nets on the main processor. Graphics processors round differently from run to run, so there the
nets differ slightly.

### Using the RADE V2 nets

`caracara.npz`, in the form hfmodem loads. The nets you make are yours.

The program ends by comparing them with the ones in this package, on recordings it kept out of the training: how much
of each over was received, and how far off the voice, its pitch and the text beside it were, in steady and fading
signals of three strengths. To repeat the comparison:

```sh
python3 -m hfcaracara.train check caracara.npz --speech speech
```

To use your nets, name the file in hfmodem's configuration:

```toml
[voice]
freedv_nets = "/path/to/caracara.npz"
```

## NORA V2

Supply the NORA V2 directory containing `c/nora2` and `weights/nora2.bin`, and the waveform tables in
a separate NumPy archive. The trainer runs that program on WAV files. Allow about 145 MB per hour
of speech and 100 MB for checkpoints and the finished nets.

```sh
python3 -m hfcaracara.train make --nora v2 --tables tables.npz --speech speech
```

For a trial, add `--length .01 --work trial --out trial.npz`. This uses about one percent of the
recordings and training steps. To stop, press Ctrl-C. Run the same command to continue. Keep the
recordings, reference modem, tables and seed unchanged. The defaults are `--work nora-work`,
`--out nora.npz` and `--seed 0`. Use `--device cpu`, `mps` or `cuda` to choose a processor.

For the original training collection, point `--speech` at the folder containing `librivox`, `kokoro`
and `gaps`. When it finds `.pcm` files, the trainer uses those alone as 16 kHz mono signed 16-bit
little-endian speech and keeps the original split by recording. With other formats, it uses the
same split as RADE V2. Use `--radio` to add a folder of radio talk in those formats.

Preparation uses up to eight processes for NORA V2, Mondrian and PACE V1.

The receiver learns speech features and a 128-band spectrogram from whole 12-second overs. It
practises on noise, fading and gaps measured by the modem. The sender first learns to match
the values recovered from clean signals after peak reduction. It then practises through the
trained receiver while continuing to match those values.

### Checking the NORA V2 nets

Training ends with a check on held-out speech. To repeat it on up to eight recordings, run

```sh
python3 -m hfcaracara.train check nora.npz --nora v2 --tables tables.npz --speech speech
```

The check sends in both directions with the reference modem and between the two new nets.
It reports how much arrived, the error in voice band levels in dB and the share of voiced
moments more than 5% off in pitch. Signal over noise is measured in 3 kHz before fading.
The two fading paths are 2 ms apart with a spread of 1 Hz.

With the local speech host in `~/.cache/hfmodem-speech`, the check also reports word errors
against Whisper's transcript of the clean speech. It reads the new receiver's spectrogram
directly and the reference receiver's speech as sound. Missing words count as errors.

### Using the NORA V2 nets

Give the same file or mapping to both halves of the modem. Inference needs no PyTorch.

```python
from hfmodem.caracara.nora import Tables
from hfmodem.caracara.nora.receiver import Receiver
from hfmodem.caracara.nora.sender import Sender
from hfmodem.caracara.weights import load

tables = Tables.load("tables.npz")
nets = load("nora.npz")
sender = Sender(tables, nets)
receiver = Receiver(tables, nets)
```

`sender.send(samples, call, grid)` takes 16 kHz mono speech and returns an 8 kHz signal.
`receiver.hear(signal)` returns the same `Heard` records as RADE V2, with the call in `text`.

## Mondrian

Supply the Mondrian directory containing `c/mondrian` and `weights/mondrian.bin`. Use the
same speech folder as for [NORA V2](#nora-v2). Allow 174 MB per hour of speech and another
250 MB for working space, checkpoints and the finished nets.

```sh
python3 -m hfcaracara.train make --mondrian mondrian-vocoder --speech speech
```

For a trial, add `--length .01 --work trial --out trial.npz`. For a full run, the defaults
are `--work mondrian-work`, `--out mondrian.npz` and `--seed 0`. Press Ctrl-C to stop.
Repeat the same command with the same recordings and reference modem to continue.

The receiver reads 44 complex values and their signal-to-noise ratios every 30 ms. It learns
from 12-second transmissions with noise, fading, late starts and missing frames. It follows
changes in the 128 bands of the spectrogram every 10 ms and learns their combined power.
The sender learns to match the values after peak reduction, then practises through the
trained receiver.

### Checking the Mondrian nets

Training ends with a check on up to eight held-out recordings. To repeat it, run

```sh
python3 -m hfcaracara.train check mondrian.npz --mondrian mondrian-vocoder --speech speech
```

The check pairs each sender with each receiver. It uses steady signals at +6, 0, −4 and
−6 dB and fading signals at +6, +3 and 0 dB. It reports the [NORA V2 measures](#checking-the-nora-v2-nets)
and the RMS level of received speech in dBFS, before playback gain. Word errors need the
local speech host. The times cover sending and receiving a clean signal, through to the
spectrogram, in milliseconds per second of speech.

### Using the Mondrian nets

Load the file you made. Only training needs PyTorch.

```python
from hfmodem.caracara.mondrian.receiver import Receiver
from hfmodem.caracara.mondrian.sender import Sender
from hfmodem.caracara.weights import load

nets = load("mondrian.npz")
sender = Sender(nets)
receiver = Receiver(nets)
```

Use `sender.send(samples, call, grid)` and `receiver.hear(signal)` as for NORA V2.

## PACE V1

Supply the PACE directory containing `c/pace` and `weights/pace.bin`. Use the same speech
folder as for [NORA V2](#nora-v2). Allow 138 MB per hour of speech and another 350 MB
for temporary files, checkpoints and the finished nets.

```sh
python3 -m hfcaracara.train make --pace pace-vocoder --speech speech
```

For a trial, add `--length .01 --work trial --out trial.npz`. The defaults are
`--work pace-work`, `--out pace.npz` and `--seed 0`. Press Ctrl-C to stop. Repeat the command
with the same speech and reference modem to continue.

For training, the reference sender leaves out the callsign and catches up with its start
chirps during a pause before the speech. The program reports how many clean frames it
could place in the speech and why it skipped any others.

The receiver reads 14 complex values and their signal-to-noise ratios every 30 ms, in
both directions through 12 seconds of speech. It learns the speech features and 128 bands
of the spectrogram every 10 ms. Most signals are between −11 and 0 dB, with noise,
fading, late starts and missing frames. The sender learns the 56 phases of each 120 ms
frame. It then practises through the trained receiver while continuing to match the phases.

### Checking the PACE V1 nets

Training ends with a check on held-out speech. To repeat it on up to eight recordings, run

```sh
python3 -m hfcaracara.train check pace.npz --pace pace-vocoder --speech speech
```

The check sends callsigns and speech through all four pairings of the two senders and
two receivers. It uses steady signals at +6, 0, −5, −8 and −10 dB and fading signals
at 0, −3 and −5 dB. The fading paths are 1 ms apart at 0.5 Hz spread and 2 ms apart
at 1 Hz. Signal over noise uses average power in 3 kHz before fading.

With the [local speech host](#checking-the-nora-v2-nets), the check reports word errors
against the transcript of the clean speech. It also reports RMS speech levels in dBFS
before playback gain, file size and milliseconds per second of speech for sending and
receiving. For single-thread times set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
`MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to 1 before starting Python.

### Using the PACE V1 nets

Load the file you made. Sending and receiving use NumPy and SciPy.

```python
from hfmodem.caracara.pace.receiver import Receiver
from hfmodem.caracara.pace.sender import Sender
from hfmodem.caracara.weights import load

nets = load("pace.npz")
sender = Sender(nets)
receiver = Receiver(nets)
```

Use `sender.send(samples, call, grid)` and `receiver.hear(signal)` as for NORA V2.
