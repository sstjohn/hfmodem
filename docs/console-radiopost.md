<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# RadioPost mail

RadioPost carries ordinary email between amateur stations. Its messages and
sessions are published specifications, and run over any connected link. hfmodem
follows RP-0 1.8.0, RP-1 1.3.0, RP-2 1.6.0 and RP-3 1.1.0.

## The account

Every station signs with a key of its own, and a post office vouches for that
key with a credential. Signing needs the `operator` extra:
`pip install 'hfmodem[operator]'`.

```sh
tools/console rp key
tools/console rp credential HEX
tools/console rp trust example.org KEYHEX
```

`rp key` prints the public key to give to the post office. `rp credential` keeps
what it returns, given as hexadecimal or a file. `rp trust` names a post office
whose accounts this station accepts; both stations need the other's.

To ask a post office for an account over the Internet:

```sh
tools/console rp apply n0call@radiopost.org --name 'Name On Licence' --contact EMAIL --execute
tools/console rp apply
```

Its operators check the licence and decide. The second command asks how the
application stands, and keeps the credential once it is approved.

Stations that only ever meet on the air can run a post office themselves. One of
them issues every credential:

```sh
tools/console rp issue ana@club.example N0CALL KEYHEX --days 365
```

It prints the two commands to run at the other station. The keys are in
`operator-data/radiopost/station.db`, with the mail. Keep that file private.

## Mail

```sh
tools/console rp mail new --to ana@club.example --subject 'Net tonight' --file map.png
tools/console rp mail list
tools/console rp mail inbox
tools/console rp mail read ID --save DIR
tools/console rp mail reply ID
```

These work offline, with the editor and pager of `console wl mail`. An ID may be
shortened to its first letters.

```sh
tools/console rp mail call N0CALL-5 --mode vara
tools/console rp mail call N0CALL-5 --mode vara --execute
```

The first prints the plan. `--execute` calls through the running modem that
`station.toml` names, on the frequency the station is on. Mail goes both ways in
one call. Between two stations, only messages addressed to the station called are
sent; the rest stay queued. `--gateway` calls a RadioPost gateway instead, which
takes mail for everyone. Messages over `--auto` bytes are listed, not fetched;
`--want ID` fetches them.

For a listed gateway, let the console choose the channel:

```sh
tools/console peers refresh
tools/console rp peers
tools/console rp mail call KK4ODA-1
```

Add `--band 40` to pick a band or `--execute` to tune, listen and call.
The listed scan time sets a minimum wait. Aether HF repeats unanswered
calls for at least that long. Use `--host 127.0.0.1` to stay on the running
modem's current frequency. To choose a channel by ID:

```sh
tools/console aether fly N0CALL-1-40m-7102500-2300 --radiopost --sense --dry-run
```

When a link breaks, messages already receipted are done. The next call sends the
rest of an unfinished message from where it stopped. A station keeps the pieces
for a week.

## Answering

```sh
tools/console rp mail listen --band 40
tools/console chat --radiopost
```

Both answer RadioPost callers beside chat, over VARA, ARDOP, PACTOR and Aether HF. The call
answered is the station's base call plus `-5`, or the SSID that
[`[listener.services]`](CONFIG.md) gives it. A RadioPost program that calls the
plain call is recognised by its first bytes.
A caller whose clock is more than ten minutes off signs a challenge instead.

## Aether HF

Aether HF is the waveform RadioPost's public gateways use, and it carries any
connected contact: chat, the BBS, Winlink mail between stations, and RadioPost.
hfmodem follows the draft of 2026-12-22 (revision 74ede348c, link protocol 13).

`console chat` and the answering station receive it beside the other
modes; `/call CALL aether` calls with it, and
[`console aether fly`](CONSOLE.md#mercury-data2g-aether-hf-and-ion-hf-winlink) exchanges mail with
a Winlink gateway. With `--radiopost`,
`console aether fly`, `console data2g fly`, `console mercury fly` and `console ion fly` call a RadioPost
gateway instead and exchange the queued mail. For other programs, enable
[`[protocols.aether]`](../examples/station.toml), which takes VARA's host commands.
Then `rp mail call N0CALL-5 --mode aether` uses it too.
`python -m hfmodem.kite FILE.wav` prints the frames in a recording.

A contact is 500 or 2,300 Hz wide, as the caller asks. Its speed follows the
signal, from tone frames that are read at -12 dB in 3 kHz up to 64-QAM.

Two stations connect only when their link versions agree, and the version changes
with the draft. hfmodem has the draft's tone, 500 Hz and 2,300 Hz modes with every
redundancy version.

What hfmodem sends follows the draft's text. Two sets of numbers the text only names,
the pilots and the preamble signs, are read from its published test vectors. The
sequences that mark a frame's mode are generated from the seed and limits the text
gives, and checked by measurement against frames that Aether HF's own program
(0.3.0-beta.24) sent over simulated audio. The signal levels at which the two slowest
modes are chosen are hfmodem's own measurements; the rest are the draft's.
Contacts with that program over simulated audio pass data both ways at 500 and
2,300 Hz, whichever station calls.

A slow computer that reads the audio late asks the other station for longer gaps. The
draft's longest leaves about 2.5 seconds; a contact with a station further behind than
that is slow, and may not hold.

## Limits

A form is shown by field number, without its template. Attachments held at a
post office are listed, not fetched. Zstandard messages are declined. hfmodem is
a client and an answering station; it does not run a gateway. Its Aether HF is
checked over simulated audio, and leaves out the draft's dense 2,300 Hz modes,
datagrams and fast sessions.
