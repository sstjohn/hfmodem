<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Making the nets yourself

`python -m hfcaracara.train` makes nets for hfmodem's FreeDV voice from recordings of speech. This page says what to gather, how to run it, and what to do with the result.

## What you need

**The program**, with PyTorch:

```sh
python3 -m pip install 'hfcaracara[train]'
```

It runs on an Apple or NVIDIA graphics processor, or on the main processor, which is many times slower.

**FreeDV's RADE V2.** The nets learn from what its sender sends, and practise sending against its
receiver. This gets the two files they come in, with their licence, from their authors'
[repository](https://github.com/drowe67/radae):

```sh
python3 -m hfcaracara.train fetch
```

If you have a copy of that repository at revision `d0ab895`, skip this and add
`--freedv DIR` to the commands below. RADE V2 is the work of David Rowe and the FreeDV project, under
the BSD 2-Clause licence, which allows this use. Our thanks to them.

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

**Room on the disk:** 150 MB for each hour of speech.

## Making them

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

## What comes out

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
