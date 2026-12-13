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
message sent with the far end's `FF` or a destination receipt, or received. A
VARA chat contact must move a file: a VARA chat file or VMail completed in either
direction and confirmed in the session record. Peer frames, controls, a
greeting and an acknowledged close alone do not qualify. A proposal, FS
acceptance, prepared body or locally printed upgrade does not establish a
completed transfer. `import_logbook.py` and `recover_logbook.py` apply this
rule. Contacts published under the former peer-frame rule are retired and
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
`chat_review` records each decision's references and hashes. The Windows station's
VARA chat ADIF log **has not been cross-checked yet because that
machine is unreachable**. No missing Windows record is inferred from this review.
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

The 2026-10-11 data loss leaves incomplete recording and transcript coverage.
The recovery inventory records what survives; missing evidence stays a gap,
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

The operator-approved publication lives in Cloudflare R2 bucket `hfmodem-audio`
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
curation from retained station transcripts and recordings:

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

Existing derivatives are reused; regeneration requires `--overwrite`. Keep the
already pinned P1 listening derivatives at their catalogue paths in the audio
directory. Publish only the selected `store: "audio"` paths of admitted entries
regardless of software release. A full source WAV is never substituted for a missing
attributable recording. Where only a remote witness survives it is labelled as
such. Contacts without attributable audio show no listening control.

To fill missing pinned whole-recording derivatives without rerunning curation:

```sh
nice -n 19 python3 site/tools/import_logbook.py \
  --source-root "$PWD" \
  --audio-directory /path/to/media --export-selected-audio
```

This verifies existing derivatives and the original source hash, requires the
new derivative to match the catalogue, and refuses a full recording when a
reviewed contact window is required. Restore such selected derivatives from
their reviewed export instead.

With Wrangler OAuth already logged in, upload new selected assets idempotently:

```sh
python3 site/tools/publish_logbook_audio.py \
  --audio-directory /path/to/media --workers 4
```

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
unavailable. Image files and their staging index belong outside Git.

```sh
LOGBOOK_AUDIO_DIR=/path/to/media \
nice -n 19 python3 site/tools/render_logbook_spectra.py render \
  --source-root /path/to/original/hfmodem --output /path/to/staged-spectra
```

Existing images on the same recording clock are verified and reused.
Use `--overwrite` to regenerate them. Copy the generated
`logbook-spectra.json` to `site/tools/logbook-spectra.json` to build and
preview the selected images. The preview's configured audio base must serve
the staged image keys as well as any listening audio used for review.

`render` and `publish` accept repeated `--entry ID` to touch only those contacts;
the other indexed images are kept as they are. Seed the staging directory with
the committed `logbook-spectra.json` first.

After reviewing the local build, upload the staged, content-addressed images
using the same verified R2 object path as the audio publisher.

```sh
nice -n 19 python3 site/tools/render_logbook_spectra.py publish \
  --output /path/to/staged-spectra --workers 4
```

Commit the index once the uploaded objects verify. The index binds image
keys to the recording clock. It contains no image payloads or recording paths.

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

ARDOP and PACTOR contacts recorded from the rig receiver take their frame senders
from the capture's submitted-transmit lane, the audio the modem handed to the
sound card on the receive clock. A decoded frame inside that audio is ours; a
verified decode wholly outside it is the peer's; partial overlaps, unverified
decodes and other sessions stay observed. A contact whose frames straddle the
transmit audio is left untouched. ARDOP contacts also gain a transmit interval
per submitted burst, named from the transcript's TX lines where the times agree.
Refresh a snapshot with `freeze_logbook_evidence.py --snapshot site/logbook-evidence
--capture-source-root /absolute/original-hfmodem --overwrite`. Contacts without a
retained transmit lane keep their current attribution.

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
