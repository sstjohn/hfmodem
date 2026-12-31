<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Chat BBS files

CHAT over VARA, PACTOR and ARDOP can download files and serve an explicitly selected
directory, with the same commands and the same checks in each mode. The
interactive BBS accepts callers in every mode `console chat` runs: type `BBS`,
then `PLAY zork` if installed. On a calling channel, CHAT stations arrange QSY with
the shared grammar; plain terminals receive a USB dial and accept with `OK` before
a delivered countdown and in-link retune. Send any data after retuning to confirm
arrival. On a clear non-calling dial entry is direct. See [BBS.md](BBS.md) for
acceptance and recovery bounds. Restart the terminal to load code/configuration
changes.

## Download

On a non-calling dial, or after an agreed QSY off a calling channel:

```text
/bbs list
/bbs get 1
```

`get` requests the selected filename, accepts a matching supported offer, receives
the file, verifies the compressed byte count and MD5 and the GZIP stream, and
saves the original file before sending `<SFOK>`. The terminal prints its path in
the chat mailbox's `downloads/bbs-*/` directory under the operator-data root. Each
transfer has a unique directory; an existing download is never overwritten.
No file is automatically opened or executed.

The supported format is one ordinary length-prefixed `<SFB>` message containing
Base64-encoded GZIP. Limits are 32 KiB compressed, 1 MiB expanded, 64 KiB captured
transport data. A transfer lasts as long as it keeps moving, and ends after ten
minutes without a byte. Unsupported formats, corrupt or incomplete data, timeouts,
and write errors never produce a success reply.
`/stop` and `/bye` cancel the operation and close the contact.

`/bbs request 1` (also `/bbs offer 1`) requests only the file offer, without
accepting it. `/bbs capture` explicitly accepts that offer for opaque protocol
research; it retains the original 64 KiB / 120 second bounds and does not claim
or acknowledge a download. Use `/bbs get` for normal downloading.

Files grow by a third on the air, so a full 32 KiB is about 44,000 bytes. On a
clear channel that is roughly:

| Link | Time |
|---|---|
| ARDOP with Burst, 2000 Hz | 1 to 3 minutes |
| ARDOP without Burst, 2000 Hz | 8 minutes |
| ARDOP with Burst at its slowest, 170 bit/s | 35 minutes |
| PACTOR-3 at full speed | 2 to 3 minutes |
| PACTOR-1 at 200 baud | 45 minutes |
| PACTOR-1 at 100 baud | just under 2 hours |

Text files usually compress to a third of their size or less, and take that much
less time.

## Serve a directory

At startup:

```sh
tools/console vara chat --band 20 --bbs-directory /absolute/path/to/bulletins
```

`console chat` and `console pactor chat` take the same option, and `console chat`
serves the files in every mode it runs. With a board configured, the files are the
board's `export_root`.

Or add this key to the existing `[protocols.vara]` table in `station.toml`:

```toml
[protocols.vara]
bbs_directory = "bulletins"
```

The setting covers CHAT over PACTOR and ARDOP too.

Relative TOML paths are relative to the station file named by `HFMODEM_STATION`;
the console supplies that station file to the terminal. CLI paths are relative
to the current working directory and override the TOML setting. `--no-bbs`
disables hosting even when a directory is configured.

A usable export automatically adds service `B` to opening reports and the BBS bit
to advanced beacons; PACTOR and ARDOP beacons carry the same service letter. The
default VMail flag is retained. Advanced VARA beacons require a six-character
locator and the KISS connection; a plain legacy beacon cannot carry service flags. Use `/beacon` to enable the existing beacon schedule and
leave `/auto on` to accept callers. Hosting does not depend on beaconing being
scheduled. BBS list/file requests are accepted only on an established link off
the calling frequency, after the opening exchange settles.

Only safe regular files directly in the directory are exported. Hidden files,
subdirectories, symbolic links and hard-linked files are excluded. The catalog
checks root/file identity and serves an immutable snapshot of each requested
file. Snapshot bytes remain independent of later edits; exported files are not
locked against concurrent local writers. Do not put private files in the export
directory: it is public to callers.
No upload or remote write operation is implemented.

The catalog defaults to 500 files, 1 MiB per original file, 16 MiB total, and at
most 2,000 directory entries. Exceeding a catalog limit refuses the export. Files
whose compressed encoding exceeds 32 KiB are refused at download request; the
directory reports original sizes, so compressibility determines eligibility. A
sender waits two minutes for readiness and ten for receipt, both counted from the
last byte the link delivered. The peer's `<SFOK>` confirms receipt.

## Evidence and validation

The 2026-10-25 capture of a BBS gateway from this station's session contained 1,654 incoming
transport bytes [T: 1 session]:
`1649 ` followed by `<SFB>` and 1,644 Base64 characters. Decoding produced 1,232
GZIP bytes whose MD5 was `52809BA0CBC6068F3E8977F8D47D7DCC`, exactly matching the
offer, and the complete 2,516-byte welcome bulletin. Its SHA256 is
`44c36a9969d42021d608be4eee4b61db5ef7c9c8762e07405728d41ce45497b1`.

The [regression fixture](../packages/hfmodem/hfmodem/tests/contact/fixtures/n0dx-bbs-welcome.json) keeps the
received chunk boundaries and the offer's sizes, with a synthetic bulletin in place of the
gateway's. Tests cover replay at the captured framing, client/server
application round trip, arbitrary fragmentation, trailing chat, checksum/GZIP
failures, expansion bounds, cancellation, disconnect, stale readiness, export
path restrictions, configuration, and non-overwriting save behavior. In a later
contact that day the automatic receiver saved the same 2,516-byte bulletin at
21:35:04 UTC and queued `<SFOK>`. The directory sender is tested in software.
