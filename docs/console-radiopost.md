<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# RadioPost mail

Use [`hfmodem mail`](MAIL.md) to read and write messages. This guide
covers RadioPost accounts, signatures and calls.

To host accounts, see [Run a RadioPost post office](radiopost-post-office.md).
To answer calls for one, see [Run a RadioPost gateway](radiopost-gateway.md).

hfmodem follows RP-0 1.8.0, RP-1 1.3.0, RP-2 1.6.0 and RP-3 1.1.0.

## The account

Every station signs with a key of its own, and a post office vouches for that
key with a credential. Signing needs the `operator` extra.

```sh
hfmodem rp key
hfmodem rp credential HEX
hfmodem rp trust example.org KEYHEX
```

`rp key` prints the public key to give to the post office. `rp credential` keeps
what it returns, given as hexadecimal or a file. `rp trust` names a post office
whose accounts this station accepts; both stations need the other's.

To preview an account application, fill in your details and run

```sh
hfmodem rp apply n0call@radiopost.org --name 'Name On Licence' --contact name@example.net
```

Add `--execute` to submit it over the Internet. The office checks the
licence and decides. Run `hfmodem rp apply` to check the application
and keep the credential once approved.

Stations that only ever meet on the air can run a post office themselves. One of
them issues every credential:

```sh
hfmodem rp issue ana@club.example N0CALL KEYHEX --days 365
```

It prints the two commands to run at the other station. Keep the station database `mailroom/room.db` private. It contains
the device key and credential.

## Personal signatures

Exchange [personal signing keys](protocols/radiopost-signed-mail.md) to check
who wrote a message and whether it changed. Everyone can still read the mail.

1. Run `hfmodem rp sign` to make or show your key. This station signs all new
   mail, including replies and forwards. Mail already queued stays as written.
2. Give your contact your address and the line starting with `rp1-`. Get
   theirs in return. Check the address and all six fingerprint groups in
   person or by phone.
3. Run `hfmodem rp contact ADDRESS KEY FINGERPRINT` with their details.
   Leave the spaces between groups. Omit the fingerprint only if you got
   the key itself through a channel you trust.
4. Run `hfmodem rp contact` to list keys. To replace one, add the new key,
   then run `hfmodem rp forget ADDRESS FINGERPRINT` with the old fingerprint.

Keep `mailroom/room.private/signing.key` private and back
it up. To use another station, copy this file securely to the same location
before running `rp sign` there. Give only yourself access. Use file permissions
on Windows or `chmod 600` on macOS and Linux.

If you lose the key or someone else gets a copy, run `hfmodem rp sign --new`.
It asks you to type `replace` first. Give your contacts the new `rp1-` line
and ask them to forget the old key. Your old key stays in the same folder
with the date in its name. To use it again, rename it to `signing.key`.

The inbox checks each message against the keys you hold now.

* **Signed by** gives the address and the date you added the matching key.
* **Key you have not added** gives its fingerprint. Check it with the sender.
  A key you added for another address also gets a warning.
* **Signature does not match** means the message changed or the key holder
  did not write it.
* **Not signed** warns that you hold a key for the address and a carrier
  could have removed the signature. Other unsigned mail has no line.

Mail converted to ordinary email arrives unsigned. This sometimes happens
even between two RadioPost post offices, so a **Not signed** warning can
be harmless. Ask the sender when it matters. A carrier can still delay or
withhold mail.

## Call a station

Use `hfmodem rp mail` to list RadioPost mail by content ID. A unique
prefix works for reading and replies. The RadioPost composer also
accepts `--file` for attachments and `--priority` for sending order.

Use `hfmodem rp peers` for listed gateways or `hfmodem rp mail heard`
for [stations heard on CHAT channels](mailgate.md). For scheduled
calls, see [ALE mail](ale-mail.md).

To use a running modem, enable its host and set `cmd_port` in the
[station file](../examples/station.toml). Preview a VARA exchange
on the current frequency with

```sh
hfmodem rp mail N0CALL --mode vara --host 127.0.0.1
```

Replace N0CALL with the station call. Add `--execute` to call.
A personal station signs its answer and gets only mail addressed
to its account. Once the station knows the accounts at a call, it
lists only their waiting messages. On repeat calls the caller can send
a credential hash. A station missing the credential asks for it in the
same call.

A [gateway](radiopost-gateway.md) can answer unsigned, take your whole
queue and send its operator's mail with your office mail. The console
accepts an unsigned answer only for a call listed by `hfmodem rp peers`,
including the SSID. Use `--gateway` to trust an unlisted call with your
whole queue. Use `--direct` to require a signature even for a listed call.

Use `--auto BYTES` to list larger messages and `--want ID` to fetch one.
The longer spelling `rp mail call CALL` still works.

Without `--host` or `--direct`, the console looks for a listed channel
even when you specify a mode. Use
[`fly` or `campaign` with `--mail rp`](CONSOLE.md#which-mail-system-a-call-uses)
to choose the modem and call one channel or work through a band.

Use `--band 40` to pick a band. Aether HF repeats unanswered calls
for at least the listed scan time. On VARA, `--direction rx` on a
gateway flight collects mail without offering the queue.

A receipt from a gateway cut off from its office leaves the message
queued. `hfmodem rp mail list` shows the call and time. An online gateway
can confirm it on a later offer. After 30 days the client warns that it
may have been dropped and offers it again. See
[Forward RadioPost mail by radio](radiopost-forwarding.md).

When a link breaks, the next call sends the
rest of an unfinished message from where it stopped. A station keeps the pieces
for a week.

## Answering

```sh
hfmodem rp mail listen --band 40
hfmodem console chat --radiopost
```

Both answer personal mail beside chat on the [connected modes](radiopost-gateway.md#answer-calls).
Use the plain station call. The listener recognises RadioPost by its
first bytes. It also answers the RadioPost SSID in
[`[listener.services]`](CONFIG.md), normally `-5`. To serve an office
and your own account together, run [`hfmodem rp gateway run`](radiopost-gateway.md).
A caller whose clock is more than ten minutes off signs a challenge instead.

## Aether HF

Aether HF is the waveform RadioPost's public gateways use, and it carries any
connected contact: chat, the BBS, Winlink mail between stations, and RadioPost.
hfmodem follows the draft of 2026-12-22 (revision 74ede348c, link protocol 13).

`console chat` and the answering station receive it beside the other
modes; `/call CALL aether` calls with it, and
[`console aether fly`](CONSOLE.md#mercury-data2g-aether-hf-and-ion-hf-mail) calls
Winlink and RadioPost gateways. For other programs, enable
[`[protocols.aether]`](../examples/station.toml), which takes VARA's host commands.
Then `rp mail N0CALL --mode aether --host 127.0.0.1` uses it too.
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
post office are listed, not fetched. Zstandard messages are declined. Aether HF is
checked over simulated audio, and leaves out the draft's dense 2,300 Hz modes,
datagrams and fast sessions.
