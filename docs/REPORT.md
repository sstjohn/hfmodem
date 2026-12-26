<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->
# Contact reports

When a contact goes wrong, `hfmodem report` packs its recording, its log and
your settings into one file that you can send to the developers. It works for
every mode that hfmodem records, on macOS, Linux and Windows, and also after
hfmodem itself stopped in the middle of a contact.

## Send a report

1. Run this command in a terminal:

   ```sh
   hfmodem report
   ```

   It lists your recent contacts and picks the newest one that failed. To
   report another one, type its number.

2. Answer the question: what did you expect, and what happened? One sentence
   is enough.

3. Read the list of what the report will hold. Nothing is saved yet.

   | Type | To |
   |---|---|
   | Enter | Save the report |
   | A number | Leave that item out, or put it back |
   | `open` and a number | Look at that item first |
   | `settings` | See every setting in the report |
   | `text` | Give the log and events in full, message texts and mail addresses included |
   | `cancel` | Stop without saving |

4. The report is saved in your Downloads folder, and its full name is printed.
   Open a new issue at <https://github.com/sstjohn/hfmodem/issues> and attach
   the file.

hfmodem uploads nothing. The issue page is public, so anybody can read what you
attach there.

In a chat, type `/report`, then answer each question with `/report` and your
answer. `/report` alone presses Enter. The contact in progress is not disturbed.

An issue takes files up to 25 MB, which is about ten minutes of contact. For a
larger report, hfmodem offers a smaller one and says its size. Its only
recording is what your radio heard from the start of the contact to its end,
compressed without loss. If that is still too large, open the issue without it,
give its size, and ask how to share it.

<!-- The program says the same in LARGE_REPORTS,
     hfmodem/operator/report/dialogue.py. -->

## What is in a report

- The recording of what your radio heard and what hfmodem sent, from up to a
  minute before the contact until five seconds after it. A recording with no
  marked end is limited to its last 30 minutes.
- The log and the event record for the same time. Nothing from other contacts
  is in them.
- The hfmodem version, your computer, the names of its sound cards, and what
  the computer knows about its own clock error.
- Whether the computer kept up: lost sound samples, late transmissions, load.
- The settings that matter, as they were during the contact and as they are now.
- Your answer to the question.

If something was not recorded, the report says so. With recording off there is
no audio; `everything` or `contacts` under
[recording](CONFIG.md) keeps it for next time.

**The recording holds everything that was sent on the air**, message texts and
callsigns included. Leave the two recordings out if that matters, although they
are what helps most.

The other parts hold only what hfmodem knows to be harmless:

- callsigns of stations you heard, frequencies and times
- listed settings and measurements
- the names of known sound cards and radio interfaces; any other is "other device"
- log lines that match a listed form from the first character to the last

Everything else is replaced by its kind and length, such as
`<text, 29 characters>`. That covers message texts, mail subjects and addresses,
attachment names, whatever a log line quotes, and any log line or event that is
new to hfmodem. A locator is cut to four characters.

If you type `text`, the log and the events are given in full. Message texts,
mail addresses, attachment names and your exact locator are then in the report.

Passwords, keys and Winlink login codes are taken out either way. So are adapter
serial numbers, and the name of your home folder. What you type as an answer
goes in as written.

## Without questions

```sh
hfmodem report --list                       # recent contacts
hfmodem report 3 --what "No answer to my call" --yes
hfmodem report --yes --drop 2 --output report.zip
```

`--drop` takes an item's number and can be repeated. `--text` gives the log and
events in full. `--small` makes the smaller report.

Making or opening a report runs at the lowest priority, so that it does not take
time from a modem on the same computer.

## Open a report

```sh
hfmodem report open hfmodem-report-20261201T120000Z-vara-K1ABC.zip
```

This checks the file, unpacks it into a new folder of the same name, and plays
the received recording through that mode's [monitor](console-monitor.md). It
prints what the receiver hears now and writes `timeline.txt`, which puts that
beside the operator's log, second by second. It also prints the WAV file, its
sample rate and the samples where the contact starts and ends, for use in a
test. `--into FOLDER` chooses the folder. `--no-replay` only unpacks.

A replay uses the hfmodem you run it with. Compare its version with the one
the report names. Times in the timeline are good to about a second, because the
recorder notes its start to the second.

## The file format, version 1

A report is a zip file with a `manifest.json` and these parts. All but
`report.txt` may be missing.

| Part | Limit | Contents |
|---|---|---|
| `report.txt` | 1 MB | The report's contents, for a person to read |
| `contact.json` | 4 MB | Mode, station, frequency, times, how the contact ended |
| `settings.json` | 1 MB | Settings during the contact, and now |
| `computer.json` | 1 MB | hfmodem version and commit, system, sound cards, clock |
| `timing.json` | 4 MB | Where each recording lies in time; lost samples; load |
| `log.txt` | 8 MB | The log, with `[transcript UTC]` lines giving the time |
| `events.jsonl` | 8 MB | One JSON object an event, each with `utc` |
| `audio/received.flac` or `.wav` | 256 MB | One channel, 16 bits, as the sound card gave it |
| `audio/sent.flac` or `.wav` | 256 MB | The same, as handed to the sound card |

Audio is FLAC where the `flac` program is installed, as it is for recordings,
and WAV elsewhere.

`manifest.json` holds:

| Field | Meaning |
|---|---|
| `format` | `hfmodem-contact-report` |
| `version` | `1` |
| `created_utc`, `hfmodem` | When the report was made, and by which version |
| `mode`, `station` | The contact, as in `contact.json` |
| `said` | The operator's answer |
| `texts_included` | Whether the log and events are given in full |
| `small` | Whether this is the smaller report |
| `left_out`, `missing` | What the operator left out; what was never recorded |
| `parts` | One `{name, size, sha256}` for every part |

In `timing.json`, `audio.received` and `audio.sent` each give `rate`,
`samples`, `starts_utc` for the first sample and `utc_basis` for how that was
known. `contact_starts_at` and `contact_ends_at` are sample numbers in the file,
or null. `silence_where_audio_is_missing` lists the sample ranges filled with
silence because the recording had a gap.

A reader treats a report as untrusted. It refuses the whole file, and writes
nothing, when the version is not one it knows, when an entry has any name but
those above or appears twice, when a part is missing, unlisted or over its
limit, or when a size or checksum differs. Limits are counted on the unpacked
bytes. Audio that lasts over two hours at its own sample rate, is damaged, or is
not one channel of 16 bits is refused. What its header says is checked before
anything is unpacked, and its samples are counted as they are decoded.

In `events.jsonl`, a withheld value gives its kind and length, and `left_out`
counts the fields that are not listed. In `log.txt`, `<line, 40 characters>` stands for a withheld line.

Nothing in a report is run, and its text is printed without control characters.
The checksums find damage; the report is not signed.

A change that an older reader would get wrong takes a new version number.
