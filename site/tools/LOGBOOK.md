<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Curated station logbook

`logbook-catalogue.json` is the private curation source. Each contact has a
stable ID, original-session identity, optional `feature`,
outcome facts, selected assets, and an admission or hold reason. `candidates`
records every original run considered from the retained gateway audit, the
mail-moving P3 census and the original on-air transcript directories. Duplicate references point to the same contact.
`excluded` also records missing-mode and voice-window decisions.

Contacts are ordered by UTC, newest first. Filtering and pagination
work with or without JavaScript. There is no contact quota or audio quota in
the catalogue. The optional feature line is for a specific demonstration;
additional successful contacts need no feature line. Software attribution, if
shown in a detail view, must come from that contact’s own logs and use
`software: <version or short commit>`. Never infer it from the site’s version.

Publication requires a reviewed, original contact that moved mail: a Winlink
message sent with the far end's `FF` or a destination receipt, or received.
RadioPost counts a sent message when the online gateway confirms its content
ID and the session logs delivery. A received message needs a completed local
pickup. A gateway receipt confirms acceptance by that gateway. Delivery to
a destination mailbox needs separate evidence. A VARA chat contact qualifies
when the session record confirms a completed transfer of a VARA chat file,
VMail or email in either direction. Peer frames,
controls, a greeting and an acknowledged close alone do not qualify. A proposal, FS
acceptance, prepared body or locally printed upgrade does not establish a
completed transfer. `import_logbook.py` and `recover_logbook.py` apply this
rule. The one other admission is a call that the called station refused
in a reply whose check passed: its `outcome.link` is `refused`, and its page
says that no mail moved. Contacts published under the former peer-frame rule are retired and
forward to the logbook.

Curation keeps the original verdicts and provenance. A chat review also
selects decoded remote application text with peer ARQ acknowledgment. Bare
protocol tags, heard lists and file offers do not establish received text.
Keep local, test and unattributed chat links held.
Voice review requires proof that all W9SSJ transmissions were synthesized.
Record `tx_audio.entirely_synthesized: true` with evidence references covering
the full contact. A logbook entry, recording or machine transcript alone
does not provide that proof. The publication rule applies after these checks.

Record the waveform as `VARA`, the activity as `VARA chat`, and bind
`chat_exchange` to the original UTC contact interval and line references for
received text, known transmitted text and its ARQ receipts, or the acknowledged
close. Mark only received text `decoded`; mark peer-receipted local text
`acknowledged` and retain separate `ack_evidence` references. A fresh positive
buffer count followed by zero on the same link, before any buffer clear or
disconnect, can establish receipt in older Kestrel records. Queue clearing,
a locally keyed close and a disconnected status do not establish receipt.
Retain later unacknowledged text internally; admitting a contact does not imply
an acknowledged radio close. A missing contact end does not invalidate an
otherwise evidenced exchange.

The 2026-12-05 VARA chat review re-decides all 85 retained candidates using original
session events, host receipts, modem logs and exact native-arm provenance;
`chat_review` records each decision's references and hashes. The review covers this
station's session records, not the Windows station's VARA chat ADIF log.
The review selected 15 candidates (previously 4), from October 24 through November 8,
2026: 12 on 20 m and 3 on 40 m. The 70 holds comprise 21 local/unattributed
links, 19 without received text, 28 with only controls/lists/offers, and 2 with
remote text but no peer receipt or acknowledged close. Station report text is
identified as such on the contact page; no further conversation is claimed.

The import and recovery commands below are private curation tools; they and
their tests are excluded from the public export.

To repeat only this review, without reading or exporting recordings:

```sh
nice -n 19 python3 site/tools/recover_logbook.py \
  --source-root /path/to/original/hfmodem --vchat-only --overwrite
```

Missing headers are an identity gap, not an automatic disqualification. Join
only exact transcript references, native arm provenance, capture identities or
recording metadata; deduplicate aliases by capture/contact identity. Operator
ADIF and private destination-mail evidence can corroborate identity and
completion. A delivered message naming a gateway and session UTC confirms that
session's send, even when its local receipt was unconfirmed. Preserve the
transcript's original facts separately, including incomplete subsequent mail
and unconfirmed close. Match a unique peer/session within the subject's minute
(allow up to 90 seconds for launch clocks); an ambiguous match stays held.
When the delivered message names no gateway or session, its MID binds to the
single retained session in which the gateway accepted that MID (FS) and the
body was transmitted, provided the destination received it after that
transmission; a MID transmitted in more than one session stays held.
An outbound message to the station, an undated summary, a nearby failed attempt
or a prepared message does not establish a completed radio pickup or send.
Never publish the private Gmail evidence, its subjects, or background logs.

`recover_logbook.py` rechecks the header-only holds, joins retained metadata,
and applies the reviewed destination-mail and VARA chat evidence selections. It
does not export audio. Regenerating the catalogue requires `--overwrite`:

```sh
nice -n 19 python3 site/tools/recover_logbook.py \
  --source-root /path/to/original/hfmodem --overwrite
```

Recording and transcript coverage before 2026-10-11 is incomplete. The recovery
inventory records what is retained; missing evidence stays a gap,
without extrapolating a contact count for that period.

Retired logbook HTML routes are listed in `retired-logbook-paths.json` and use
the site's meta-refresh and `location.replace` forwarding mechanism to the
logbook index (`/`), with the destination as canonical. The six microphone
contacts from October 10, 2026 are retired, including their voice browse route
and the former eighth index page. Routes retired by the mail or peer CRC
rule include browse pages made redundant by the smaller ledger. Builds remove
their generated evidence and manifest directories before writing forwards.
The static host has no redirect mechanism for retired JSON, measurement or
external audio URLs. External object removal requires a separate audio
publication operation.
New unfiltered index pages from the eighth onward use
`/logbook/continued/page/N/`, preserving the retired eighth-page forward.

## Audio

Existing `site/examples` audio stays in place. New audio is never copied into
hfmodem's Git tree or built site. Assets with `store: "audio"` are pinned by
relative path, exact byte count and SHA-256 in the catalogue.

The publication lives in Cloudflare R2 bucket `hfmodem-audio`
(account `0eeb04549c16550c6de403e92d6447ea`), served at
`https://audio.ssj.lol/`. The durable local export is
`/path/to/media`; keep recordings and derivatives outside Git.
The Pages workflow sets this public base only for its build. Local builds with
no base continue to hide unpublished players.

`LOGBOOK_AUDIO_BASE` is the one base URL for these files. Until the operator
sets it to a published audio host, store-`"audio"` contacts have no audio player
or Listen control. Visual replay,
packets and transcripts remain available. An unset or empty value, and the
historical placeholder `https://sstjohn.github.io/hfmodem-audio/` (with or without
a trailing slash), all select this unpublished mode. Existing example audio
and contact URLs remain independent of this setting.

Set `LOGBOOK_AUDIO_BASE` to an HTTP(S) URL or site-relative path to render the
players and listening links as before. The operator is responsible for making
those pinned paths available at that base. Nothing creates a remote repository,
deploys, or provisions cloud resources.

`LOGBOOK_AUDIO_DIR` optionally verifies the external directory against every
pinned asset at build time. It does not enable listening by itself; a published
base must also be given. Without that directory a build uses the pinned manifest;
the audio does not need to be downloaded. To reproduce the
initial import from retained station transcripts and recordings:

```sh
nice -n 19 python3 site/tools/import_logbook.py \
  --source-root /path/to/original/hfmodem \
  --audio-directory /path/outside/hfmodem/logbook-audio
```

Use `--mail-date YYYY-MM-DD` to append completed mail from one UTC date
without re-curating earlier contacts. The importer follows transcript references
from native arms and resolves synced station paths under `--source-root`.
`--deliveries` accepts a private JSON object mapping contact IDs to reviewed
destination MIDs. The MID must match the original transcript. A receipt that
names no session is an object with the `mid` and the destination's
`received_utc`. The scoped import
keeps transcript text private and uses only the finalized receive lane for
indexed recordings. When that lane has multiple segments, a private staged WAV
preserves the sample clock by filling only indexed gaps with silence.

For an original VARA chat session, use `--chat-session PATH` and
`--evidence-directory PATH` with the same source and audio directories. The
source tree must retain the session events, host receipts, console and modem
logs, native contact provenance and receive recording index. Separate contacts
keep separate `varac-SESSION-N` identities. Only finalized receive segments
inside each native sample window are used; indexed gaps remain silence. The
private evidence directory receives an unshipped `evidence-map.json`; set
`HFMODEM_DATA_DIR` to it for replay and spectrum generation. A session without
host receipts uses the buffer reports in its verbose console log, and one with a
`receive.json` recording index uses the contact's own WAV after matching it
sample for sample to the session segment. The composed time of a message is
omitted with its addressing and subject. The transmit schedule comes from the
submitted-transmit lane of the station capture its transcript names. Freezing
withholds the decoded bytes of chat frames that carry mail, or may: in a contact
that moved mail, only frames of complete messages keep theirs. Every other chat
contact keeps all of them.

Email send completion requires an outbound `<SM>` envelope followed by received
`<SMR>` and `<ER>` in that contact. A complete received `<SM><FRM:...><SBJ:...><MSG:...>`
also establishes mail movement, including the retained length-warning case.
These rules are observed in `20261216T054431152323Z/events.jsonl` lines 92,
103, 108 and 194; other malformed-message warnings are unobserved. Keep that
warning in the selected radio transcript. As with earlier chat selections,
message bodies may show, but addressing and subject envelopes are omitted;
embedded addresses are marked `[address withheld]`. This does not authorize
publication of private mailbox evidence or background logs.

Existing derivatives are reused; regeneration requires `--overwrite`. Keep the
already pinned P1 listening derivatives at their catalogue paths in the audio
directory. Publish only the selected `store: "audio"` paths of admitted entries
regardless of software release. A full source WAV is never substituted for a missing
attributable recording. Where only a remote witness survives it is labelled as
such. Contacts without attributable audio show no listening control.

The December 16 Winlink Wednesday selections retain one completed send each:
WS8EOC on PACTOR-4 at 14:56:38Z, NS0A on VARA at 15:26:02Z, and W6IDS on ARDOP
at 15:30:48Z. Each has the gateway's FF after the body. PACTOR's original
CRC-valid FF and keyed FQ establish mail completion despite the interrupted
link close; FS Y alone does not. VARA's local close leaves the peer receipt
unconfirmed. ARDOP records END and the completed-close summary. No destination
receipt is claimed. The pages retain derived transaction summaries, without
address or subject envelopes.

The PACTOR receive lane is closed but its sealed WAV retains a pending name.
Its complete extent journal verifies all 8,724,352 samples at 48 kHz; the
private staged source preserves the exact WAV bytes. The catalogue pins both
the source and journal. VARA's receive recording starts at 15:26:25Z within
the selected run, and its original transcript names that recording. New audio
and spectrum derivatives remain in the durable local stores until release
publication.

The December 23 17:10:35Z K4MSU contact (PACTOR-3, dial 7101.0 kHz) sent the
check-in WH96UMDQE5OB (195 message bytes, 175 compressed in 1 block), FS Y at
17:12:30Z. The host recorded every byte of it acknowledged (`watermark=321
acknowledged=321`) before K4MSU took the turn and proposed N92UNI31LYNG; no
far-end FF was logged and no destination receipt is counted. N92UNI31LYNG (4,609
message bytes, 2,080 compressed in 9 blocks) was received at 17:13:40Z, and the
logged source bytes verify its B2F checksum (EOT 0x05) and full decompressed
message. It is a net bulletin; the page gives its subject and evidence keeps the
payload bytes. K4MSU sent FQ at 17:14:12Z and the final P3 terminal
acknowledgment confirmed the close. The receive lane has 22 segments and 116
indexed gaps, 2,664 samples of 9,145,704 at 48 kHz; the joined recording keeps
the receive sample clock and binds to its original log by the hash of its
segments.

The December 23 contacts from 19:53Z to 22:33Z each sent their mail in full: the
gateway answered FS Y and, after the last body, FF. No destination receipt is
counted. N5TW on VARA 2750 (19:53:20Z, dial 14108.5 kHz) took OZJKOSB54V5L, 193
message bytes; its close was sent and the peer receipt is unconfirmed. N5TW on
ARDOP (19:56:41Z, same dial) took two messages, K1ZTE9BRTUHI (11,191 message
bytes, 3,902 compressed in 16 blocks) and K3S5S414NNW8 (194 bytes). VE3KPG on
PACTOR-4 (20:05:47Z, dial 7089.5 kHz) took 744ZRXXJ4DRI, 197 bytes; the link
ended on close silence, so no close is counted, and the frame that spells the
gateway sysop's name keeps its timing and CRC verdict without its bytes. W7OWO
(21:34:21Z, dial 14111.0 kHz) took 0XPXKRWXRROQ, 602 message bytes and 445
compressed, over ARDOP Burst at 500 Hz. K0SI on ARDOP (22:27:17Z, dial 7100.3
kHz) took ZCJ46C44BVNJ, 4,854 bytes, and K4MSU on PACTOR-3 (22:33:51Z, dial
7101.0 kHz) took NEXETNHWDIIE, 4,853 bytes. The four ARDOP and PACTOR-3 closes
are confirmed.

December 24 01:22:43Z WS8EOC (PACTOR-4, dial 3595.0 kHz) took 8TTY0E8SN17A, 4,873
message bytes in 20 blocks, FS Y at 01:24:15Z. It acknowledged the data packets
and took the turn after the last one. No far-end FF was logged and the link was
closed from this side without a receipt, so no close is claimed; the destination
mailbox holds the message. 01:34:27Z WS8EOC (PACTOR-3, same dial) took
S1HXCX6D9J8V, 4,873 message bytes in 20 blocks, FS Y at 01:35:49Z and FF after
the body. The session ended at its time limit, so no close is claimed.

Twenty contacts of December 24 follow, from 05:56Z to 21:00Z. In each the
gateway answered FS Y and then FF after the body, or, where it had mail of its
own, its next proposal once every byte was acknowledged. No destination receipt
is counted. K4MSU on 80 m (dial 3593.5 kHz) took QWZG5CCERH9H on PACTOR-4
(05:56:13Z) and 2FDLZ67LV2CV on PACTOR-3 (06:02:06Z), 4,821 bytes each on the
air, and 9IQ92MFD1TV5, 1,653 bytes, on PACTOR-3 (06:49:47Z). Only the 06:02Z
close has a final P3 terminal acknowledgment. N0LCR-1 on ARDOP at 500 Hz
(17:57:48Z, dial 7112.0 kHz) took 30PHFPDGZFEI, 1,631 bytes. The other sixteen
ran over ARDOP Burst at 2000 Hz with N5TW, W6IDS and NS0A, and each closed with
every byte acknowledged. N5TW also sent PQEUAIESX1X9 at 14:13Z and D24E73M4OWON at 17:37Z.

The transcript of a Burst contact gives the message's length on the link and the
times of FS Y and of the gateway's answer to the whole body; the speeds on the
pages are those bytes over that time. The first transcript, 06:57:51Z, has no
such lines and its page gives no speed.

All twenty now have listening audio on their original recording clocks.

Five contacts of December 25 follow, all over ARDOP Burst at 2000 Hz through RMS
Trimode 1.4.4.15. No destination receipt is counted. N5TW on 20 m (dial 14108.5
kHz) took ZF2VJSL2M0WG, 33,860 bytes on the link, and sent R422WQPS8GSN, 970
compressed bytes (21:23:08Z); it took OE9LRTQ2O55A, 42,130 bytes, after FS Y at
21:42:37Z and FF at 22:10:18Z (21:41:03Z). The 21:30:33Z contact, which offered
the same message, carried part of it and is held; the message started again from
its first byte at 21:41Z. N5TW sent WUCPJMBQQRQI, 42,099 message bytes and 41,945
compressed, in full at 22:11:08Z and again at 22:36:10Z. The client logged the
first copy not received. Its logged source bytes verify the B2F checksum and the
full decompressed message, and are identical to the second copy's, so the entry
counts it as received; that link has no confirmed close. NS0A on 40 m (dial 7100.5
kHz, 22:59:58Z) took 00R2ZJPVDK16, 42,131 bytes on the link, with FF at 23:08:14Z.
The speed of a received message is its bytes on the link over the time from our
FS + to its last byte.

All five now have listening audio on their original recording clocks.

Nine contacts of December 26 follow, each with one message sent. All but the 18:13Z
contact closed with the gateway's confirmation. No destination receipt is counted. N5TW on 20 m (dial 14108.5 kHz) took
AYFN71DI4ZSU, 42,131 bytes on the link, over ARDOP Burst at 2000 Hz (16:42:18Z), and
X2W37KKWZ8TD, 11,118 bytes, at 500 Hz (16:52:15Z). KU0HN-10 on 40 m (dial 7101.3
kHz) took I0ZJNNCUPUI1, 4,894 bytes (17:19:09Z), and WOT4THN5O40B, 33,866 bytes
(17:21:47Z), over Data2G at 2300 Hz, the station's first mail over Data2G. The
same station took 1TQET61K30U5, 4,884 bytes (17:44:14Z), over Mercury at 500 Hz, the
station's first mail over Mercury. It then took 1UQYIDDQ0JQI, 33,874 bytes
(18:13:46Z), over Data2G; it confirmed our FQ, and no answer to our disconnect was
heard. Three more followed: 4QGKG6TDBGWG, 4,882 bytes (19:17:39Z), over Data2G;
LHFHMA2OVULV, 4,893 bytes (19:20:49Z), over Mercury at 500 Hz; and E1CLCRI5TEX5,
42,141 bytes (19:27:49Z), over Data2G. All nine contacts have listening audio. The Mercury calls to
KU0HN-10 at 17:09Z, 17:15Z, 17:32Z, 18:21Z and 19:03Z moved no message and are not listed.

Seven more contacts on December 26 in Chicago span two UTC dates. KU0HN-10
took HPRGE8EOSYDG at 19:42:14Z on December 26 (40 m) and PANDRON7UXDN at
01:55:27Z on December 27 (80 m), both on Data2G at 500 Hz. K7EK-10 took
U5L58RJFJ2Y1 at 02:14:17Z and PBQO535FIKKZ at 02:24:01Z on Data2G at
2300 Hz on 80 m. Each gateway sent FF after the body. The 01:55Z link
close was unconfirmed.

The other three used Aether HF on 80 m on December 27 UTC. At 00:08:23Z
KG9NI-2 took the logbook's first RadioPost message, kzsixa7t7hcqn26avhta
(154 bytes in air format), at 500 Hz. At 00:50:03Z KG9NI-2 sent the first
incoming RadioPost message, amo5cemtwqbam6davzaq (3,049 bytes in four MSG
packets), at 2300 Hz. KK4ODA-1 took pja4a46w5hb7n2mg25va (1,207 bytes)
at 04:58:02Z at 500 Hz. All three receipts match the content IDs computed
from the complete decoded messages. All three link closes were confirmed.
The 19:42Z, 01:55Z and 04:58Z filenames say 2300 Hz. The session headers
and decoded calls and answers agree on 500 Hz.

Eight contacts of December 27 follow, from 17:24Z to 18:19Z, over ARDOP Burst with NS0A and
W6IDS on 40 m (dials 7100.5 and 7102.3 kHz) and N5TW on 20 m (dial 14108.5 kHz). Each sent
one message, had FF after its body and closed with every byte acknowledged. No destination
receipt is counted. At 2000 Hz NS0A took VSR51NYK6XCM (17:24:03Z) and N5TW XG60KU36D3DZ
(17:38:11Z), 17,348 bytes on the link each, and W6IDS took 3J77OW5ILG0M, 17,353 bytes
(17:32:26Z). At 500 Hz NS0A took WF8V9AVDJA1R, 9,053 bytes (17:44:29Z), and W6IDS
U2R5CEDVXTRG, 9,076 bytes (17:50:23Z). At 1000 Hz, the first mail at that width, NS0A took
HW3ZPF402PJP, 17,357 bytes (18:00:54Z), W6IDS GV71L9IAOP0I, 17,359 bytes (18:07:05Z), and
N5TW 2LR9PUEQDK80, 17,370 bytes (18:12:43Z). On these eight pages the speed is the message's
bytes on the link over the time from keying its first byte to the acknowledgement of its
last. The 17:32Z recording opens with another ARDOP contact, session 0x3D; its 13 frames
keep no sender.

Eight pages of December 29 follow. N5TW on 20 m (dial 14108.5 kHz) took three messages over
ARDOP Burst: SZ7EVVEZCMJV, 9,065 bytes on the link at 2000 Hz (14:26:35Z), and at 2400 Hz,
the first mail at that width, 0H5H06CUW6IV, 9,052 bytes (18:00:10Z), and LMHJEXU2HGYG,
33,863 bytes (18:05:42Z). It answered FF to the second. After the first and third it had
acknowledged every byte and offered its own message, with no FF: AXZOP57ZU6TL, 2,068 bytes on
the link, and ZDN6LECOZW1H, 34,069 bytes, which carries 32,768 bytes of noise identical to
the original file. Both B2F checksums pass. No destination receipt is counted. The 18:05Z
recording also holds an ALE sounding by KM4BA2 at 779 s.

KU0HN-10 on 40 m (dial 7101.3 kHz) took A2H5HKF6JXOL, 501 bytes on the link (15:37:46Z), and
B9MXJG9PN1FI, 1,749 bytes (15:44:27Z), over Mercury at 500 Hz, then YOH6TWJ6LNIQ, 511 bytes
(15:51:38Z), and B5CCNIEZ1KVT, 2,808 bytes (15:54:56Z), over Data2G at 2300 Hz. Each had FF
after its body. The 15:44Z contact was stopped here with its FQ unacknowledged, so no close is
counted; its log has no closing summary, and the message sizes come from the logged proposal.

KO0OOO refused two Data2G calls on 20 m, at 2300 Hz (18:39:18Z, dial 14108.5 kHz) and at
500 Hz (18:41:43Z, dial 14094.0 kHz), both with reason 2, not listening. They share one page.
Its recording joins the two captures end to end on one sample clock, receive and transmit lanes
alike, and leaves out the 135 s between them; the second call begins at sample 493,312. The
evidence pins both original logs and recording indexes.

Eight pages of December 30 follow, all on 40 m, each with one message sent. KO0OOO
(dial 7100.0 kHz) took 9FE0NC5UTOS3, 1,707 bytes on the link, over Data2G at 2300 Hz
(01:35:26Z) and answered FF; the close is unconfirmed and not counted. WS8EOC (dial 7100.0 kHz)
took LW2OJV64BPXU, 484 bytes on the link, over PACTOR-3 (14:58:52Z) with FF, and BVV8CKVVFWBD,
483 bytes, over PACTOR-4 (15:01:38Z). The second has no FF: WS8EOC acknowledged every packet and
took the turn, and the contact was stopped here at 15:05:02Z. The message reached its destination
mailbox, so its page counts a destination receipt and no close.

VE3KPG (dial 7089.5 kHz) took 5TUDTW8Q0MKK, 211 bytes on the link, over PACTOR-4 (15:11:09Z).
NS0A took ATK8D32YT0R3, 208 bytes, over ARDOP Burst at 2000 Hz (15:19:47Z), and VAHV82XN7E7R,
207 bytes, over VARA at 2750 Hz (15:22:43Z). KU0HN-10 took V6SRTRTTC8LO, 209 bytes, over Data2G
at 500 Hz (15:43:00Z), and 3NDMZR6PTPVY, 211 bytes, over Mercury at 500 Hz (15:47:33Z). Each had
FF after its body, and all but the VARA contact have a confirmed close.

The eight digits that answer the gateway's login challenge are starred in the evidence of the
December 29 and 30 contacts, and the frames that held them carry no packet hash.

`ARDOP Burst` is a mode of its own for a contact whose transcript records
`BURST-STREAM CONNECTED`; an offer that went unanswered leaves the contact
`ARDOP`. Its manifest protocol stays `ARDOP`. `tools/logbook_view/burst_view.py`
adds the Burst frames that the receiver reads from the recording, in either
role. Each has a `summary` of what it carried: the place of its bytes in the
sender's stream, the share of the mail message, whether they are new, and which
copies were read together. A copy that was never read is named by the bytes of
another copy only when its own soft bits agree with them, and keeps its failed
CRC. Data of an encrypted link keeps its bytes and is marked with the cipher.
The page takes the link's state and progress from the `burst` fields.
A receive recording made with the rig's monitor off is silent while this station
keys; there the reader takes our frames from the capture's submitted transmit
audio, and each such frame names that origin.

`Data2G` is a mode of its own, and its manifest protocol is `Data2G`.
`tools/logbook_view/goshawk_view.py` reads both stations' bursts with goshawk's own
receiver. The link's key names the sender of every burst that was read. Each burst has
a `waveform`: its width, signal, code rate, number of data parts and length. Its
`summary` and `burst` fields follow ARDOP Burst's, and `detail` gives the signal the
station asks for next. A burst whose heading alone was read is `Burst · not read`, and
takes its sender from the transmit lane. A repeat is read alone first, then with the
earlier copies of its parts. This station's bursts are always read from the submitted
transmit audio, since the receive lane also holds them when the rig's monitor is on.

`Mercury` is another such mode, read by `tools/logbook_view/osprey_view.py` with
osprey's own receiver. An event is one transmission, which can hold up to fifteen frames
of data; its `anatomy` names each frame. The call and its answer give the check value
of every later frame, so the recording has to hold both.
Data travels in pieces of a block. A piece in the clear has its place in the sender's
stream. A repair piece has none, and the bytes it helps to restore are named by the
transmission that completes their block. A tone pattern carries no CRC and is shown as a
decoded control, as is the closing callsign in CW.

`Aether HF` is the mode and manifest protocol. The activity filter separates
`RadioPost mail` from Winlink mail and VARA chat. `tools/logbook_view/kite_view.py`
reads CRC-checked frames from the two lanes, trying a second sync grid 2 ms
later for weak tones. The call and acceptance identify the session and
negotiate compression. Each direction has its own receiver inbox. The row
that fills a gap can release several blocks at once. The byte positions
refer to the ordered, decompressed stream, including the RadioPost packet
lengths. A repeat adds no duplicate stream bytes.

The December 19 contacts each sent a message that the destination mailbox
holds; through 15:42Z no CMS FF was logged for any of them. 02:05:21Z K4MSU (PACTOR-3, dial
3593.5 kHz) sent 5SQAHFLS2H9S; 436 of the 4,654 compressed bytes of the reply
VS0JY3CA4NP3 arrived, and the P3 terminal acknowledgment confirmed the close.
02:17:56Z WS8EOC (PACTOR-3, dial 3595.0 kHz) sent 40TC0WV3Y8JY and received
VS0JY3CA4NP3 in full (EOT 0xC4) before a confirmed close. 04:52:29Z K4MSU
(PACTOR-4, dial 3593.5 kHz) sent QQYYRMG3UIWN; 499 of the 4,658 compressed bytes
of the reply UF8GU0GJ2Y72 arrived before the link dropped, and no close is
claimed. 06:15:37Z VE3KPG (PACTOR-3, dial 7089.5 kHz) sent SKD7O4VP8WOT,
answered FS !499 and received the remaining 4,159 bytes of UF8GU0GJ2Y72, a B2F
resume across two contacts. The client logged it not received; the 499 and
4,159 bytes, both reconstructed from logged source bytes, decompress to the full
12,488-byte message with its B2F checksum (EOT 0x61), MID and subject verified,
so the 06:15Z entry counts it as received. 15:42:29Z VE3KPG (PACTOR-3, dial
7089.5 kHz) sent DMC0CUGDHNP2 and received UF8GU0GJ2Y72 again and
CLHEKHZCRG7N, both reconstructed and verified from logged source bytes (EOT 0x19
and 0x3F); that UF8GU0GJ2Y72 is byte-identical to the 06:15Z reconstruction.
The session ended with transfer unconfirmed, so no close is claimed. 16:45:07Z
VE3KPG (PACTOR-4, dial 7089.5 kHz) sent PTGZVBTHTU4R (4,839 message bytes, 4,790
compressed) and 16:49:45Z VE3KPG (PACTOR-3, dial 7089.5 kHz) sent 4XO6EL1V8NEM
(17,132 message bytes, 17,144 compressed in 69 blocks); in each the gateway sent
FF after the body. The 16:45Z link dropped at 16:48:46Z with no confirmed close;
the final P3 terminal acknowledgment confirmed the 16:49Z close. On 20 m, each
over PACTOR-3 with 1,644 compressed bytes in 7 blocks, 16:56:31Z KB2PCN-8 (dial
14108.0 kHz) sent MX35E0NMHZA5 and 17:06:42Z VE1YZ (dial 14112.5 kHz) sent
PNNU2EYKSIPU, each with the gateway's FF and a confirmed close, and 17:11:38Z
N5TRS (dial 14101.7 kHz) sent UEU93PZVSR4A with no FF logged and no confirmed
close. The other nine calls from 17:01Z to 17:28Z moved no mail and are held. The 04:52Z,
06:15Z and 15:42Z sessions retain no native arm directory, and every December 19
entry pins its launcher transcript. Sessions in the same windows that moved no mail
are held in `candidates` with their reasons, including FS-accepted sends that
never reached the mailbox and two VARA chat sessions without a completed file or
VMail.

The December 18 afternoon contacts on 40 m each moved mail in both directions or
sent a long message with a destination receipt. 16:00:11Z K4MSU (PACTOR-4, dial
7101.0 kHz) is the first PACTOR-4 session to both send and receive: U9DCYXIZC5W0
was accepted with FS Y at 16:02:38Z, and DIHBEY6IC3P3 (11,751 message bytes,
4,330 compressed bytes in 18 blocks) was received in full at 16:11:35Z. No close is
claimed and no destination receipt is counted for the send. 16:49:07Z WS8EOC
(PACTOR-3, dial 7100.0 kHz) sent 3LPXYQKGR8NK, FS Y at 16:50:06Z and FQ at
16:51:04Z; the gateway also offered DIHBEY6IC3P3, which we refused as already
held. Four more robust-call PACTOR-3 contacts follow: VE3KPG 16:54:21Z, WS8EOC
17:09:28Z (one SL3 long packet arrived 11 times while our acknowledgements went
unheard), VE3KPG 17:39:38Z (VE3KPG answered one of our break-ins with CS5, so
the turn reopened at SL5, which is rare for us) and WS8EOC 17:47:01Z. Each of the five PACTOR-3 sends has a
destination receipt: the mailbox holds the message. Received messages were
reconstructed from the logged source bytes, with B2F checksum, MID, subject and
length verified. A CMS FQ without FF is recorded as delivery unconfirmed by the
CMS; only the 16:49:07Z and 17:47:01Z contacts have a final P3 terminal
acknowledgment, and the others claim no radio close. Payload bytes are retained
uncensored; spectra use the documented image publication path and audio stays local.

The December 18 07:05:44Z VE3KPG contact on 80 m (dial 3583.5 kHz,
centre 3585.0 kHz) used a robust call bridged through PACTOR-2 into
PACTOR-3, through RMS Trimode 1.4.4.9 (FN04VE). It received
HUTT7X0LATTE, `Fwd: lorem test 2`, at 07:10:14Z. Reconstruction of the
logged source stream verifies 4,323 compressed bytes in 18 B2F blocks,
EOT checksum 0xB7 (sum modulo 256 = 0), and the full 11,751-byte
message with its MID and subject. VE3KPG sent FQ at 07:10:27Z;
`session ended: the mail exchange completed in cycle 86`, and the final
P3 terminal acknowledgment confirmed the radio close. The entry counts
one received, zero sent and no destination receipt. The finalized capture
contains 12,658,816 samples at 48 kHz (263.725333 seconds). Portable
evidence retains actual payload bytes uncensored, including retries.
Original capture identity and segment metadata bind the relocated clock;
original transmit sample counters establish local transmission timing.
Listening audio stays local; the spectrum uses the documented image
publication path.

The December 18 06:55:09Z K4MSU contact on 80 m (dial 3593.5 kHz, centre 3595.0 kHz)
used a robust call bridged through PACTOR-2 into PACTOR-3. UELVVKGGW7PW was accepted
with FS Y at 06:57:06Z: 6,957 message bytes compressed to 3,632 bytes in 15 blocks. FS Y
establishes acceptance. After the body, the host recorded `acknowledged=3863` in the
`their turn` phase, and K4MSU proposed `FC EM HUTT7X0LATTE 11751 4323 0`. That
in-session evidence supports receipt of our message by K4MSU. No far-end FF or CMS
onward delivery confirmation was logged; no destination receipt is counted. At 07:04:10Z
HUTT7X0LATTE receive failed: “began 0x31, not SOH — the link delivered this message
short of its head”. The session ended with transfer unconfirmed. The client’s
body-prepared/no-FF summary is retained alongside the reviewed send evidence; no
completed receive or confirmed radio close is claimed. The entry counts one sent and
zero received. The finalized receive capture contains 25,402,496 samples at 48 kHz
(529.218667 seconds). Portable evidence retains actual payload bytes uncensored,
including retries. Listening audio stays local; the spectrum uses the documented image
publication path.

The December 18 06:27:28Z VE3KPG contact on 80 m (dial 3583.5 kHz,
centre 3585.0 kHz) used a robust call, bridged through PACTOR-2 into
PACTOR-3, and sent D4M4X9HGJKP5: 6,960 message bytes compressed to
3,637 bytes in 15 blocks. FS Y was accepted at 06:29:09Z. FS Y alone is
acceptance, not proof of body receipt. After the body transmission the host
recorded `acknowledged=3887` in the `their turn` mail phase, and CRC-valid
received frames carried VE3KPG's own proposal,
`FC EM HUTT7X0LATTE 11751 4323 0`. Together these support receipt of our
message by VE3KPG before the turn reversed; no FF or CMS onward delivery
confirmation was logged. The original client summary conservatively says
body prepared and no FF; the reviewed outcome retains that distinction.
Only 3,760 of HUTT7X0LATTE's 4,323 compressed bytes arrived. Our IRS
acknowledgements looped after an unconfirmed CS4 speed-up. The link dropped
with `session ended: operator QRT identification deadline`; no completed
receive or confirmed radio close is claimed. The entry counts one
sent, zero received and no destination receipt. The finalized receive capture
contains 22,672,000 samples at 48 kHz (472.333333 seconds). Portable evidence
retains actual payload bytes uncensored, including retries. Original capture
identity and segment metadata bind the relocated clock; original transmit
sample counters establish local transmission timing. Audio stays local.

The December 18 05:42:01Z contact with VE3KPG (FN04VE), on 80 m
(dial 3583.5 kHz, centre 3585.0 kHz), sent one message through RMS Trimode
1.4.4.9 over PACTOR-4: `PACTOR long test`, MID EX4DKMF7YHBJ, 6,951 message
bytes compressed to 3,633 bytes in 15 blocks. FS Y was logged at 05:43:44Z;
VE3KPG later sent FF after the whole message and we sent FQ. CMS onward
delivery is unconfirmed in-session. The log records the sender climbing the
P4 long ladder as VE3KPG asked up with T27: long payloads went
40 → 69 → 141 → 203 → 513 → 1,031 bytes, then the final 566-byte packet.
The link ended on our close deadline (`LINK DOWN: close deadline`), not a
confirmed radio close. The entry counts one sent, zero received and no destination receipt.
The finalized receive capture contains 9,174,784 samples at 48 kHz
(191.141333 seconds). Portable evidence retains actual decoded and transmitted
payload bytes uncensored, including retries. Unchanged FLAC bytes are staged
privately; capture UUID and original segment metadata bind the relocated clock.
Original transmit sample counters and exact received P4 payload/status/time
matches establish sender attribution; no automatic whole-lane comparison is claimed.

The December 18 02:24:55Z contact with VE3KPG (FN04VE), on 40 m,
received two messages through RMS Trimode 1.4.4.9 over mostly PACTOR-4 normal
shorts with some longs. The public bulletin `Winlink Wednesday Roster Published
(16 December 2026, Episode #536)` (MID 8I2XNWW9SZ6E) contains 1,358 message
bytes, compressed to 722 bytes; the client logged receiving at 02:27:17.934Z
and received at 02:27:48.844Z (30.910 seconds). `Fwd: lorem test 2`
(MID EUV420OFY3VP) contains 11,750 message bytes, compressed to 4,325 bytes;
receiving at 02:27:52.586Z and received at 02:30:31.349Z (158.763 seconds).
Reconstruction of both logged source streams verifies the B2F checksums and
full decompressed message lengths, MIDs and subjects. The finalized receive
capture contains 16,883,072 samples at 48 kHz (351.730667 seconds). The
operator ended the link with Ctrl-G: `closed cleanly`, `operator QRT complete`.
The roster is a public bulletin. The entry counts two received messages and
a clean close. Portable evidence retains actual decoded bytes uncensored.
Unchanged FLAC bytes are staged privately; the capture UUID, original root
name and segment metadata bind the relocated sample clock. Original transmit
sample counters and exact received P4 payload/status/time matches establish
sender attribution; no automatic whole-lane comparison is claimed.

The December 18 01:52:00Z contact with VE3KPG (FN04VE), on 40 m, received the full `Fwd:
lorem test 2` (MID 22LUY016EUUJ) through RMS Trimode 1.4.4.9 over PACTOR-4 normal
shorts. Reconstructing the logged source bytes verifies the B2F checksum and
decompresses 4,322 bytes to the full 11,751-byte message, matching its MID and subject.
The client logged receiving at 01:54:27Z and received at 01:57:07Z: 160 seconds. The
finalized receive capture contains 16,374,912 samples at 48 kHz (341.144 seconds).
VE3KPG keyed its close (v37) at 313.96 s, and the link ended with local QRT (Ctrl-G):
`QRT not confirmed in 30 s; stopped locally`. The entry counts one received message and
claims no confirmed radio close. Portable evidence retains actual decoded bytes
uncensored. The supplied capture is relocated: unchanged FLAC bytes are staged
privately, and the capture UUID, original root name and segment metadata bind its sample
clock. Original transmit sample counters and exact received P4 payload/status/time
matches establish sender attribution; the automatic whole-lane comparison is not
claimed.

The December 17 18:42:44Z contact with WS8EOC (EN72QQ), on 40 m,
connected in PACTOR-1 and upgraded to PACTOR-3 through RMS Trimode 1.4.4.0.
The send is logged on review: the original mail client recorded
`9K9HOU16JJ6Q: sent (FS Y)` at 18:44:32Z after the gateway answered FS Y.
It then started receiving `Fwd: lorem test 2` at 18:47:26Z, but that receive
did not complete before WS8EOC ended the link. The entry counts one sent,
zero received and a partial receive; it claims neither a destination receipt
nor a confirmed radio close. This records the reviewed client verdict, without
changing the importer's general rule that FS acceptance alone is insufficient.
The closed receive lane retains a pending WAV name; its complete extent journal
verifies all 27,693,056 samples at 48 kHz. The private staged WAV preserves the
original bytes, and portable evidence retains actual decoded bytes uncensored.

The December 17 15:46:09Z contact with K4MSU (EM56UO), on 40 m,
connected in PACTOR-1 and upgraded to PACTOR-3, receiving at SL1 through SL2.
It received two CMS messages through RMS Trimode 1.4.4.0:
PPON2H0WWBHY (Winlink Wednesday Net Confirmation (Episode #536)) and
2Y04QA3BZQIX (Welcome to Winlink Wednesday!). The gateway sent
FQ and the final P3 terminal acknowledgment confirmed the radio close.
The finalized receive capture supplies the listening and spectrum derivatives;
portable evidence retains the actual decoded bytes without censorship.

The December 17 15:18:42Z contact with WS8EOC (EN72QQ), on 40 m,
connected in PACTOR-1 and upgraded to PACTOR-3, receiving at SL1 through SL4.
It received CMS message V11CX5FTG5JQ (lorem test 2) through RMS Trimode
1.4.4.0. The gateway sent FQ and the final P3 terminal acknowledgment
confirmed the radio close. The finalized receive capture supplies the listening
and spectrum derivatives; portable evidence retains the actual decoded bytes.

The December 16 20:42:53Z PACTOR-4 contact with VE3KPG (FN04VE), on
40 m, received CMS message 6PA3SJ2KVYOH (lorem test) through RMS Trimode
1.4.4.9. The gateway sent FQ and the original session ended with peer closed.
The finalized receive capture supplies the listening and spectrum derivatives;
the portable evidence retains decoded frame bytes without substituting text.

### Matched transmit audio

When freezing new replays, `freeze_logbook_evidence.py` checks the original
rig receive recording and its capture index after decoding. When W9SSJ is
more than 10 dB quieter than the peer, it substitutes the submitted waveform
inside each local transmission. A reviewed `audio_selection.tx_lane` of
`submitted-tx` selects that lane even with a louder monitor, as for the
02:14Z K7EK-10 contact. It uses the indexed waveform spans, or the
sounding runs between digital silences on a continuous DAC lane. The receive
sample clock, selected window and unkeyed samples stay intact. One gain per
contact matches the median RMS of aligned peer decodes, capped at full scale.
The fallback uses the loudest tenth of unkeyed 100 ms blocks. Each join fades
over 4 ms inside the transmission.

The recording manifest keeps its original receive hash. Its `transmit_mix`
records the receive, submitted segment and index hashes, linear gain, sample
rate, capture start and half-open sample intervals relative to the player.
The recipe also records the fade length and `pcm_sha256`, the SHA-256 of the
mixed mono signed 16-bit little-endian samples without a file header. Both
spectrum views use this lossless mix and the original receive image scales.
The detailed renderer rebuilds the mix from the pinned lanes and verifies
the sample hash. Frame evidence comes from the original lanes.

The curator encodes the mix as mono 64 kbit/s MP3 with libmp3lame on the
receive clock. The separate `listening_sha256` pins `listen-SHA256.mp3`.
Check decoded length and waveform alignment against the mix within the
50 ms listening-copy tolerance. Check exact sample counts and unchanged
unkeyed samples on the lossless mix.

Use the same private evidence map for replay and freezing. With `--replays`,
the capture tree defaults to this checkout. Pass `--media-source-root` for
a different tree. The listening store defaults to `LOGBOOK_AUDIO_DIR` or
`~/radio/logbook-audio`. Freezing writes the updated catalogue alongside the
usual snapshot changes. A custom `--output PATH` writes the catalogue to
`PATH-catalogue.json` instead. To refresh one frozen contact without
redecoding, run the following commands with the durable stores.

```sh
nice -n 19 python3 site/tools/freeze_logbook_evidence.py \
  --snapshot site/logbook-evidence --entry CONTACT-ID --overwrite \
  --media-source-root /path/to/original/hfmodem --audio-directory /path/to/media
LOGBOOK_AUDIO_DIR=/path/to/media \
nice -n 19 python3 site/tools/render_logbook_spectra.py render \
  --source-root /path/to/original/hfmodem --entry CONTACT-ID --overwrite
```

Review the new spectrum pin as described below. Repacking with `--snapshot`
alone leaves the listening selection intact.

### Restoring listening copies

To fill missing pinned whole-recording MP3 derivatives without rerunning curation:

```sh
nice -n 19 python3 site/tools/import_logbook.py \
  --source-root "$PWD" \
  --audio-directory /path/to/media --export-selected-audio
```

This verifies existing derivatives and requires each new derivative to match
the catalogue. For matched contacts it rebuilds the pinned mix from the
original lanes using the frozen recipe and the same private evidence map.
For other contacts it verifies the original source hash and refuses a full
recording when a reviewed contact window is required. Restore those windows
from their reviewed export.

With Wrangler OAuth already logged in, upload new selected assets idempotently:

```sh
python3 site/tools/publish_logbook_audio.py \
  --audio-directory /path/to/media --workers 4
```

The release commit step runs this publisher automatically against the staged
catalogue, using the durable local export. Keep all pinned derivatives there.
It blocks the commit unless every admitted audio asset verifies at the public
base with HEAD 200 and its pinned size (plus the metadata checks below).
Builds and qualification do not publish or access the audio host. Uploading before
the push puts new audio in place before site deployment; no routine purge is
needed. Previously cached 404s must expire or be purged for the affected audio
URLs before retrying; no site-wide purge is needed.

The command validates all admitted `store: "audio"` files, then skips public
objects whose ETag (local MD5), size, Content-Type and cache header match. Other
selected keys are uploaded with `npx -y wrangler@4 r2 object put --remote` at
exactly their catalogue paths, with explicit audio MIME types and
`Cache-Control: public, max-age=31536000, immutable`, then checked again by HEAD.
It creates no resources and deletes no objects. CORS permits GET/HEAD and Range
from `https://hfmodem.ssj.lol` and `http://127.0.0.1:8790`.

For a local build and preview, use the same origin and one external directory:

```sh
LOGBOOK_AUDIO_BASE=http://127.0.0.1:59069/audio/ \
LOGBOOK_AUDIO_DIR=/path/to/scratchpad/logbook-audio \
nice -n 19 python3 site/tools/build.py --output /path/to/scratchpad/logbook-site
python3 site/tools/preview.py --directory /path/to/scratchpad/logbook-site \
  --audio-directory /path/to/scratchpad/logbook-audio --port 59069
```

The preview serves byte ranges from that directory, without putting the audio
under the main site's output. It rejects traversal outside the audio root.
`logbook-build.json` reports site bytes, existing site audio, selected external
audio. Its file count and byte count describe the built site;
external audio is reported separately.

GitHub's [Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)
apply to the main site; external audio is served separately from R2.
An estimated number of future recordings from today's mean is a capacity
estimate, not a catalogue limit. Longer recordings change that estimate; the
base URL can change without changing entry identities or existing example URLs.

PSK31 and digital voice are not shipped operator modes in this checkout.
PACTOR-2 bridge openings followed by P3 mail remain P3 contacts. Mail whose
proposal was keyed on the PACTOR-4 link is a PACTOR-4 contact. The retained
P4 greetings and probes do not establish a completed payload contact. WC9P's
later audit correction and the original transcript both leave its transfer
unconfirmed; it remains held.

## Whole-contact spectrum images

Contact pages can load a detailed spectrum from the same base as listening
audio. The image covers 0–3 kHz in 250 rows with at least ten columns per
second and a minimum width of 1440 pixels. It uses the recording clock and
fills the same time extent as the keying and receive rails. The compact
spectrum stays visible until the detail image has decoded and also supplies
the ledger thumbnails.

Render offline with the local Python environment, with Pillow for lossless
WebP or the built-in palette PNG fallback. The renderer checks the original
recording pins and uses the exact reviewed windows. It can also use a pinned
listening copy or a retained full-resolution waterfall if the original is
unavailable. Image files and their index belong in the durable spectrum store
outside Git. Rendering defaults to that store; `LOGBOOK_SPECTRA_DIR` overrides
it for both rendering and the release gate, and `--output` selects a one-off
rendering or manual publication directory.

```sh
LOGBOOK_AUDIO_DIR=/path/to/media \
nice -n 19 python3 site/tools/render_logbook_spectra.py render \
  --source-root /path/to/original/hfmodem
```

Existing images on the same recording clock are verified and reused.
Use `--overwrite` to regenerate them. Copy the generated
`logbook-spectra.json` to `site/tools/logbook-spectra.json` to build and
preview the selected images. The preview's configured audio base must serve
the image keys as well as any listening audio used for review.

`render` and `publish` accept repeated `--entry ID` to touch only those contacts;
the other indexed images are kept as they are. Seed a new store with the committed
`logbook-spectra.json` first. Some older images exist only remotely. Use `--entry ID` for new contacts instead of
rerendering that history. Use `--entry ID --overwrite` to restore a missing local
image, then review its generated pin before updating the committed index.

After reviewing the local build, stage the generated index. The release commit
step publishes any missing images automatically. Manual publication of selected
local images remains available using the audio publisher's verified R2 path:

```sh
nice -n 19 python3 site/tools/render_logbook_spectra.py publish \
  --entry CONTACT-ID --workers 4
```

The index binds image keys to the recording clock. It contains no image payloads
or recording paths.
The release commit step skips already valid live objects, uploads missing or
mismatched objects from the durable store after verifying their pinned SHA-256
and size, then verifies every image in the frozen index at the public
audio base, requiring HEAD 200, its pinned byte size, the format's Content-Type
and `Cache-Control: public, max-age=31536000, immutable`. Any failure blocks the
commit. Already live images need no local copy. An image missing both remotely
and locally blocks the commit with the render command to run; the gate never
renders. Keep new images durably, including any reviewed one-off output. Builds
and qualification stay offline.

## Full recorded-exchange pages

### Reproducible public evidence

Ordinary builds read the committed `site/logbook-evidence/index.json` and its
per-contact archives before considering an implicit private replay cache. The
index binds every admitted contact to its session, selected recording and
transcript hashes. Archive hashes detect damaged or stale snapshots. No private
decoder, transcript, recording, audio host or staging directory is needed by
GitHub Pages. An explicit `LOGBOOK_REPLAY_DIR` remains a local inspection override.

Regenerate locally from the private original inputs, then freeze the selected
derived measurements (both commands require explicit replacement):

```sh
LOGBOOK_REPLAY_DIR=/absolute/private-replays \
nice -n 19 python3 site/tools/recorded_exchange.py \
  --source-root /absolute/original-hfmodem --overwrite
nice -n 19 python3 site/tools/freeze_logbook_evidence.py \
  --replays /absolute/private-replays --overwrite
nice -n 19 python3 site/tools/build.py --output /absolute/public-site
```

`freeze_logbook_evidence.py --replays` keeps any contact whose staged replay is
absent but whose existing archive still matches its binding, so a few new
contacts can be staged and frozen alone.

Use the station's heavy-job wrapper and numerical thread caps for generation.
`recorded_exchange.py --refresh-pactor-live --overwrite` can refresh original
receiver decisions in an existing `--output` cache without decoding PCM again;
it preserves the replay observations and their independent bytes and symbols.
For a full regeneration use the first command above. The freeze command is a
private curation tool and is excluded from the public distribution.

To refresh only sender attribution in an existing portable snapshot, without
decoding PCM or replacing the recorded identities, CRC verdicts and bytes:

```sh
HEAVY_TREE="$PWD" HEAVY_LANE=logbook \
ACCELERATE_NUM_THREADS=1 \
  "$HOME/.cache/hfmodem-conductor/heavy-int.sh" 19 \
  /path/to/python site/tools/freeze_logbook_evidence.py \
  --snapshot site/logbook-evidence --pactor-source-root "$PWD" \
  --entry CONTACT-ID --overwrite
```

Repeat `--entry` for each selected contact. Other bound archives remain byte
identical. To refresh every protocol, including VARA chat and ARDOP, use
`--two-party-source-root "$PWD"` in place of `--pactor-source-root "$PWD"`.
Both refreshes preserve decode identities, CRC verdicts, bytes and timestamps;
no PCM decode is needed. Reference replacement requires `--overwrite`.

For a two-party contact, a decoded frame overlapping a retained local keyed
interval is local TX; a decoded contact frame clear of those intervals is peer
RX. Full containment and a second live decode are not prerequisites. Original
calls, control words, payload bytes and received decisions corroborate the
station assignment independently of the replay's CRC verdict. Retained PTT
observations folded into decoded events supply their original burst bounds,
not the decoded frame's bounds. Existing original live decisions retain their
explicit direction and evidence.

Original live records and controls reacquired from retained audio keep their
own sender. The pactor3-send export left its 111–134 s keyed rails on an
obsolete session grid, about 0.6 s from their frames, so those rails never
override the reviewed excerpt.

The Dec 18 normal calls in the 01:52Z and 05:42Z records have end timestamps
2.875 ms and 1.667 ms after keyed end, respectively. Allow 3 ms decoder end
latency for timestamp-only detections plus 5 ms for the original receiver
prose's 10 ms rounding. Finite frame spans require positive overlap; an RX window beginning exactly
at unkey is clear of TX. Do not extend a preceding peer frame into the next local key.
The detector timestamps and frame geometry stay unchanged; these allowances
apply only to attribution and are host-clock tolerances, not measured RF.

An absent TX schedule is not a silent schedule. Without recording-clock PTT/TX
intervals, use the pinned live log's sent and received records where a match
is established, retaining its hash and line references. Missing original logs
and missing recording alignment remain explicit gaps; never assign a decoded
frame to the peer merely because no keyed intervals were retained. Audio
without a decoded contact-protocol identity is labelled “No decoded PACTOR
frame” (or VARA/ARDOP), with no station assignment. This includes noise,
undecoded activity and other protocols; it does not assert that every undecoded
signal is noise or positively identify RTTY without decoding it.

For relocated recordings, the verified live-clock binding maps the original
log's exact stream name and sample offset; basename or UTC matching is never
used to recover a missing transmit schedule. The session/tx-id waveform join
remains scoped to both IDs. The whole-catalogue Dec 18 audit and before/after
counts are in `logbook-attribution-20261218.md` and its JSON reference.

The continuation in `logbook-attribution-recovery-20261218.md` recovers original
logs through the same unshipped evidence map. A longer append-only session log
can supply its retained prefix only when that prefix matches the original pin.
Native contact provenance binds VARA chat first/last samples; capture UUID,
segment container hashes or the importer's indexed-WAV identity bind PACTOR.
Original capture-index submitted-transmit spans also retain ARDOP host TX.
Recovered `local_keyed_intervals` and `keyed_schedule_evidence` stay in the
manifest, preserving every original event and its independent decode fields.
Witness offsets retain their entire independently established range: a sender
must agree across that range. Uncertain boundaries and conflicting original
calls remain observed. Refresh only selected entries with the command above;
no recording is decoded or regenerated by this schedule recovery.

The archives contain selected manifests, timed frame observations, CRC
verdicts, labels, payload bytes/bits, scalar measurements and spectrum strips.
Receiver-specific frame evidence is retained as `receiver_evidence`; links to
omitted decision-symbol arrays and per-frame signal arrays are removed. Detailed
waterfall, tone-map and constellation panels are absent when their data is not
retained. Private replay staging can still supply those views through the
explicit local override above.

Spectrum strips retain their displayed 24 rows and one column per recording
second, including all original 32-level pixel values. They use lossless byte
packing, optional preceding-row prediction and zlib compression. No float
measurement, payload bit, event count or display-strip pixel is quantized during
freezing. ZIP output is deterministic. Home/index builds need no signal
processing or original recordings. Generation refuses snapshots over 40,000,000
bytes total or 5,000,000 bytes per file, before replacing the existing snapshot.
An existing derived snapshot can be compacted without private source inputs:

```sh
nice -n 19 python3 site/tools/freeze_logbook_evidence.py \
  --snapshot site/logbook-evidence --overwrite
```

Freezing rejects private paths and nonpublic prose using the publication
denylist. It never traverses or copies raw replay diagnostics, source recordings,
session transcripts, private correspondence notes or original mail-object files.
Mail contacts without recordings or frame events show their session facts and
the existing public summary or selected transcript lines directly on the page.
Original received-object panels appear only when their bytes are retained;
pinned sizes/hashes stay in the curation source. Audio publication uses the
configured base; no new audio is included in the built site.

`recorded_exchange.py` calls `tools/logbook_view/vara_view.py:build` for all
recorded data contacts. That builder dispatches to PACTOR and ARDOP adapters;
it owns acquisition, frame timing, decision symbols, bytes and measured signal
views. `exchange-template.html` renders both the canonical example routes and
every catalogue entry. There is no separate ledger recording player.

Generate staged artifacts from the pinned original PCM before the site build:

```sh
LOGBOOK_AUDIO_BASE=http://127.0.0.1:59069/audio/ \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ACCELERATE_NUM_THREADS=1 \
nice -n 19 \
  .venv/bin/python site/tools/recorded_exchange.py \
  --source-root "$PWD" --site-output /path/to/logbook-site
```

The worker processes a representative with PCM from each mode first, then the
remaining entries in recording-length order, serially with a 30 minute timeout
per entry. Completed artifacts are reused; `--overwrite` explicitly regenerates
them. `--entry ID` selects an entry. `LOGBOOK_REPLAY_DIR` relocates the default
ignored `_site-media/replays` staging directory. Raw artifacts and diagnostic
logs remain private. Only the example-format JSON measurements and existing
pinned listening URLs enter the site output; no original PCM or raw logs are
copied there. The listening base can change without decoding again.

Public pages show what each contact demonstrates: positive transfer counts,
verified frames, peer receipts and acknowledged closes, only as established by
the evidence. Omit unknown outcomes, missing panels and absent audio without
placeholders or disclosures. Never infer decoding or delivery. Keep the
verified/control rails and measured frame marks; label CRC mismatches as
measurements. Unreviewed spoken transcripts stay internal.

`logbook-build.json` retains each entry's original `renderState` and
panel-specific `renderGaps`; the catalogue and replay manifests retain the
underlying limitations and outcome evidence. `logbook.json` carries only the
public presentation. Reference regeneration still requires explicit overwrite.

Measurement files use lossless gzip JSON transport, decoded by the same viewer.
Inflation preserves every original JSON byte, including all floating-point
values; event counts and integer rasters are unchanged. Existing staged exports
can be compacted without rehearing with `--compact --overwrite` through the
same heavy lane. Canonical example source assets remain unchanged.

The adapter reuses the logbook's recording discovery and artifact validation
for witnesses named in the bound original transcript and monitor taps in its
capture's native arm. These recordings enter the same builder's independent
replay and alignment checks. Secondary listening URLs stay absent unless a
listening asset is pinned; primary audio is never reused on a secondary clock.
Unaligned or unreadable recordings remain internal comparison diagnostics.

## VARA live frame evidence

VARA labels use the original session's emitted-frame and receive-decision
records first. The catalogue's evidence references and capture identity lead to
the original logs; hashes and one-based line references bind each public live
record. Raw prose and paths stay private. Sample counters bound local waveform
spans and receive decisions between successive key transitions. A witness clock
requires at least three matching transmissions across multiple frame families,
a ten-second baseline, and no competing offset. Receive windows are explicitly
approximate; they are not claimed to be exact frame boundaries.

Replay supplies identities where no aligned live decision covers the burst.
Its bytes, CRC results and decision symbols retain separate provenance even
when the live record supplies the primary identity. A transmitted frame does
not imply a peer CRC verdict. Mail completion does not classify pre-contact
signals, ambiguous windows, or unaligned recordings. Those remain **not
identified**, with the reason. Missing logs, missing clock anchors, and missing
recordings are separate conditions in each manifest's `live_evidence`.

For an otherwise unattributed SDR witness, frame identity remains on the
witness clock. Caller and called control forms establish their own roles. A
confirmed handover constrains neighbouring data and answers only across short,
unbroken gaps. Named host TX waveforms and bounded RX decisions constrain the
witness offset independently. A clock match needs at least three distinct
frames, multiple frame families, a ten-second baseline and a separated lead
over competing offsets. Where the evidence conflicts or remains ambiguous, the
event stays observed. Event attribution includes the basis and available log
line references. CRC verdicts, timing, and payload evidence stay on the replay.

Refresh sender evidence from the pinned original logs without decoding audio:

```sh
nice -n 19 python3 site/tools/freeze_logbook_evidence.py \
  --snapshot site/logbook-evidence --vara-source-root /absolute/original-hfmodem --overwrite
```

ARDOP and PACTOR rig-receive contacts can also use the capture's submitted-TX
lane to recover their original transmit schedule. The all-protocol two-party
refresh above consumes retained keyed intervals, including folded intervals;
it does not open that lane or any audio. If original lane recovery is needed,
`--capture-source-root` retains its separate capture verification workflow.

Regenerate all VARA contacts (including the two canonical examples) with
`recorded_exchange.py --mode VARA`, a fresh scratch `LOGBOOK_REPLAY_DIR`, and
the same source root and heavy lane described above. The site build consumes
that directory. Existing artifacts require `--overwrite` to regenerate.
`audit_vara_replays.py --before BEFORE --after AFTER --output REPORT` reports
live, replay and not-identified event counts per contact and in aggregate;
replacing a report requires `--overwrite`. These are observation counts, not
mail messages or unique protocol frames: a gate can split a logged over.

## PACTOR live receive evidence

PACTOR frame identities use the original receiver's `RX` decisions first.
Explicit transcript references, the original-session UUID and capture-root
provenance locate the logs. An exact session-stream path or matching capture
identity plus segment sample offset binds the receiver clock. The adapter never
aligns different attempts by callsign, date or a common recording basename.

Each live frame carries its frame/control type, reported speed level (or null),
CRC verdict, peer-to-us direction, original log hash and one-based line number.
The adjacent traffic description enriches the same observation; it is not a
second frame. Repeated transmissions at different times remain separate.
Sample positions take precedence over rounded receiver timestamps. Older
receive-window bounds are explicitly approximate. Candidates, predictions,
application messages and local TX levels cannot establish a peer decode.

Current-receiver replay supplies uncovered identities and retains separate
provenance for its bytes, symbols and CRC decisions. Unidentified observations
keep a reason. Original PTT intervals remain local transmission evidence even
when the listening recording is muted there. The page reports received frames,
including control words, separately from mail messages. If no recording was
retained, logged frames remain available on the explicitly labelled original
receiver clock, with no recording alignment or replay claim.

Use `recorded_exchange.py --mode PACTOR-3` (and `--mode PACTOR-1`) with a fresh
`--output` directory. An optional `--catalogue PATH` reads a frozen curation
snapshot without changing the catalogue; build the site separately against
that same snapshot (`--site-output` is not accepted with `--catalogue`).
As with VARA, run serially through
the heavy-job wrapper at nice 19 and keep all numerical thread caps at one.
`audit_pactor_replays.py` compares a frozen contact-to-events JSON or replay
directory with the resulting directory; replacing its report requires
`--overwrite`. Counts distinguish peer observations, identified frames,
recording-aligned live frames and live records without a retained recording.

## Optional application objects

Selected application objects in `_site-media` are private per-worktree staging.
A build without them retains the catalogue byte counts and SHA-256 pins and
shows an availability note without a download link. Present objects must still
match their pins and pass the complete-body check before rendering. Missing
assets from the shipped site remain errors.

## Phone layouts

The home contact sheet uses the original 1104-pixel PNG above 600 CSS pixels,
with the same desktop geometry. At 600 pixels and below, `<picture>` selects
`logbook-sheet-narrow.png`, laid out at 336 pixels. Both use 24-pixel spectra,
a 27-pixel line pitch and four-pixel contact gaps, retaining every time cell in
chronological order. Only wrapping changes. Both are generated from the same
available strips; `_site-media` remains optional.

Each picture source carries its exact dimensions and selection areas. The
browser uses the matching media query's geometry for hit testing and selection
outlines, clears outlines on source changes, and ignores line gutters and the
unused end of a line. Source dimensions also reserve the right aspect ratio
before the PNG loads. The idle selection caption has no reserved phone height.

Phone rulers use larger labels and readout facts stay together. The UTC contact
field retains measured coordinates in its own horizontal scroller, with a swipe
hint; the ledger and exchange evidence tables also scroll within their sections.
Playback controls wrap and filter options expand in the form’s flow instead of
overlapping each other. These phone rules leave the desktop layout unchanged.

Run the site checks on macOS at low priority:

```sh
nice -n 19 python -m pytest site/tools -q
```

`test_mobile_sheet.py` checks exact cell coverage, generated PNG pixels and
picture metadata, plus JavaScript hit testing and selection boxes at phone and
desktop scales (Node required for that check). Visual review should include the
whole home and an exchange page at 375×812, 390×844, 430×932 and 1440×900; check
source changes on resize, click targets and local scrolling as well as the
initial viewport.
