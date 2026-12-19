<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Logbook station attribution audit, December 18, 2026

**Continuation:** [Original-log recovery](logbook-attribution-recovery-20261218.md) supersedes the missing-log status below: all 34 audited original recordings/transcripts are verified, and unresolved decoded observations fall from 411 to 138. The following sections retain the original b0e88841b audit history.

The recording-clock rule is applied to every archived contact, including all seven Dec 17–18 PACTOR entries, VARA mail, VARA chat and ARDOP. The catalogue-wide request remains incomplete: 411 decoded observations in 32 entries lack an aligned local TX schedule. Missing or insufficiently timed original live logs prevent truthful complete attribution in this checkout. Eight of the nine specifically listed zero-RX entries still have zero RX; the Sep 9 K0SI original log was recovered by its exact pinned SHA-256 and supplies 21 RX records. The report does not count missing evidence as peer silence.

Baseline: `036a5b7ec72c1a7c9c767b026e8b75b219fa28d6`, including `f83cf7e7f` and the later Dec 18 PACTOR-3 entry. There are 209 catalogue rows, 185 portable archives and 24 entries without a portable archive. Twenty-four entries initially had observed > RX + TX. 71 entries change portable direction counts.

## Cause and rule

The prior PACTOR join required full containment inside PTT and matching local content before assigning TX, and another matching live receiver decision before assigning RX. VARA witness attribution additionally required a named-frame clock/turn join; rig-recorded VARA chat could miss both the witness-only path and its relocated transmit schedule. Those are attribution gaps, independent of whether the replay decoded the frame.

The concrete 05:42Z connect detections at 1.02, 2.27, 3.52 seconds are already TX in the baseline after f83cf7e7f; this change preserves them as ours. Their timestamps trail keyed end by 1.667 ms, while the 01:52Z normal calls trail keyed end by 2.875 ms. The rule allows 3 ms end-timestamp latency plus 5 ms for half of the receiver prose’s 10 ms rounding. Finite spans require positive overlap; an RX window beginning exactly at unkey remains peer RX. It never grows a preceding peer frame into the next local key. Stored timestamps and frame geometry are unchanged. These are host-clock allowances, not measured RF accuracy.

A decoded contact frame that overlaps a local keyed interval is ours; a decoded contact frame clear of those intervals is the peer’s. Calls, words, original TX payloads and live RX decisions independently corroborate the result. Folded PTT observations and original burst bounds count as retained transmit records; decoder bounds do not create a transmit schedule. Original live decisions keep their explicit direction.

Undecoded observations remain outside station assignment and display “No decoded PACTOR frame”, “No decoded VARA frame” or “No decoded ARDOP frame”. Their attribution text says noise, undecoded activity or another protocol. This labels the absence of a decoded contact frame, without falsely claiming that every failed decode is noise or that a decoder identified RTTY. The 01:52Z flight retains 81 such observations.

Without a recording-clock PTT/TX record, an absent schedule does not prove silence. Use original live sent/received records only where they support a match, recording hashes and line numbers. No UTC/basename guess transfers timestamps between recordings. The Sep 9 K0SI fallback improves 0/1/105 to 21/2/83, but 28 of its remaining observations are decoded frames still lacking sender evidence. Other missing-log cases remain explicit gaps. The two all-undecoded VARA snapshots (Sep 20 13:35Z N0LCR and 19:28Z KD0SFY) cannot gain RX events by relabelling noise; their original logs are also unavailable.

## Validation

All 185 archives were compared to the baseline Git objects: 766 individual portable direction changes; event lengths, every event field except direction/role/sender evidence/attribution/display label, every spectrum-strip byte, and original outcome summaries remain exact. No catalogue, audio or delivery fact changed. A second freeze produced byte-identical archives and index. The committed reference pins whole-catalogue before/after integer counts, integer/bit/decode evidence and tolerant timing sums; it contains no exact floating sample regression hash. Archive hashes are transport integrity hashes.

On macOS (Darwin arm64), all three requested files were run at nice 19 with OMP, MKL, OPENBLAS, VECLIB, NUMEXPR and ACCELERATE thread caps set to 1:

```sh
nice -n 19 /path/to/python -m pytest -q \
  site/tools/test_build.py \
  site/tools/test_logbook_catalogue.py \
  site/tools/test_logbook_evidence.py
```

Final result: **126 passed, 1 skipped, 861 subtests passed** in 393.92 seconds. The skip is the retained complete-message body-length check: private application objects are absent in this checkout; its skip reason was confirmed separately at nice 19. The focused attribution/evidence/curated-timeline checks passed **58 tests and 192 subtests**; the two JavaScript display-label tests passed at nice 19. The strict finite-window/unkey regression preserves peer receive data. Git whitespace checks passed. The initial build-test failure exposed the finite-window edge case; the complete requested run above was repeated after correcting it.

## Whole catalogue

Counts are RX / TX / observed **events**, including retained PTT rails and duplicate/live/replay observations; they are not unique frames, messages or delivery counts. The “Schedule / remaining decoded” column distinguishes nondecodes from genuinely missing sender evidence. A dash for an archive means no archived event evidence, not a zero-frame assertion about the radio contact.

| Entry | Before RX/TX/O | After RX/TX/O | Schedule / remaining decoded |
|---|---:|---:|---|
| 2026-08-19-051456-ww2mi-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-03-064823-ve3kpg-vara | — | — | No portable archive |
| 2026-09-03-065227-ve3kpg-vara | — | — | No portable archive |
| 2026-09-04-194552-w0lon-vara | — | — | No portable archive |
| 2026-09-04-195626-w0lon-vara | — | — | No portable archive |
| 2026-09-04-222300-w0lon-vara | — | — | No portable archive |
| 2026-09-06-202444-ke8lva-vara | — | — | No portable archive |
| 2026-09-07-023906-k0si-vara | — | — | No portable archive |
| 2026-09-08-024218-kf0oic-vara | — | — | No portable archive |
| 2026-09-08-030004-k7uni-vara | — | — | No portable archive |
| 2026-09-08-031301-kf0oic-vara | — | — | No portable archive |
| 2026-09-08-160005-w0lon-vara | — | — | No portable archive |
| 2026-09-09-004741-ke8lva-vara | — | — | No portable archive |
| 2026-09-09-005402-ke8lva-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-09-135147-ke8lva-vara | — | — | No portable archive |
| 2026-09-09-232929-w0lon-vara | — | — | No portable archive |
| 2026-09-09-233347-k0si-vara | 0/1/105 | 21/2/83 | No aligned PTT/TX; pinned live-log fallback; 28 unresolved decoded |
| 2026-09-09-235431-k0si-vara | — | — | No portable archive |
| 2026-09-10-005314-n9hqc-vara | — | — | No portable archive |
| 2026-09-10-052701-kb5lzk-vara | — | — | No portable archive |
| 2026-09-10-053025-kf0oic-vara | — | — | No portable archive |
| 2026-09-10-143559-kb5lzk-pactor-1 | 331/501/496 | 226/606/496 | 495 retained keyed spans; 0 unresolved decoded |
| 2026-09-11-kb5lzk-pactor1-e08 | 189/198/56 | 46/341/56 | 196 retained keyed spans; 0 unresolved decoded |
| 2026-09-12-133836-kb5lzk-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-17-151858-n0lcr-1-vara | 0/4/11 | 0/4/11 | No aligned PTT/TX; original live log unavailable; 7 unresolved decoded |
| 2026-09-17-152133-ns0a-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-17-153139-kb8ay-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-18-154839-kb8ay-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-18-193813-kb2pcn-8-vara | 0/0/17 | 0/0/17 | No aligned PTT/TX; original live log unavailable; 5 unresolved decoded |
| 2026-09-18-195339-kd7uhr-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-20-000834-ve3kpg-pactor-3 | — | — | No portable archive |
| 2026-09-20-011424-k0si-vara | 9/22/28 | 9/22/28 | No aligned PTT/TX; original live log unavailable; 7 unresolved decoded |
| 2026-09-20-013544-k0si-vara | 8/16/21 | 8/16/21 | No aligned PTT/TX; original live log unavailable; 9 unresolved decoded |
| 2026-09-20-133530-n0lcr-1-vara | 0/0/31 | 0/0/31 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-09-20-134535-ve3wlr-vara | 13/25/9 | 13/25/9 | No aligned PTT/TX; original live log unavailable; 6 unresolved decoded |
| 2026-09-20-141025-ns0a-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-20-150523-k0si-vara | 15/22/10 | 15/22/10 | No aligned PTT/TX; original live log unavailable; 5 unresolved decoded |
| 2026-09-20-161926-ws8eoc-pactor-3 | 181/199/2 | 180/200/2 | 172 retained keyed spans; 0 unresolved decoded |
| 2026-09-20-173249-ws8eoc-pactor-3 | 160/182/2 | 157/185/2 | 164 retained keyed spans; 0 unresolved decoded |
| 2026-09-20-180516-n5tw-vara | 15/0/25 | 15/0/25 | No aligned PTT/TX; original live log unavailable; 9 unresolved decoded |
| 2026-09-20-183923-kb2pcn-8-vara | 1/0/31 | 1/0/31 | No aligned PTT/TX; original live log unavailable; 15 unresolved decoded |
| 2026-09-20-192854-kd0sfy-vara | 1/0/39 | 1/0/39 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-09-20-194259-n5tw-vara | 12/0/34 | 12/0/34 | No aligned PTT/TX; original live log unavailable; 7 unresolved decoded |
| 2026-09-20-233619-ws8eoc-pactor-3 | 184/197/5 | 183/198/5 | 177 retained keyed spans; 0 unresolved decoded |
| 2026-09-20-234449-ws8eoc-pactor-3 | 174/200/2 | 172/202/2 | 179 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-001249-ws8eoc-pactor-3 | 180/188/1 | 178/190/1 | 188 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-002604-ve3kpg-pactor-3 | 359/418/3 | 355/422/3 | 388 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-010819-ws8eoc-pactor-3 | 98/110/3 | 92/116/3 | 109 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-012028-k0nts-pactor-3 | 168/190/1 | 167/191/1 | 169 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-025055-ws8eoc-pactor-3 | 55/57/1 | 54/58/1 | 52 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-031719-ws8eoc-pactor-3 | 51/64/2 | 51/64/2 | 57 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-033331-ws8eoc-pactor-3 | 90/98/1 | 88/100/1 | 92 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-035913-ws8eoc-pactor-3 | 114/140/1 | 113/141/1 | 138 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-050049-ve3kpg-pactor-3 | 77/82/1 | 76/83/1 | 78 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-051645-k0nts-pactor-3 | 164/158/0 | 162/160/0 | 158 retained keyed spans; 0 unresolved decoded |
| 2026-09-21-053921-ve1yz-pactor-3 | 167/159/2 | 165/161/2 | 159 retained keyed spans; 0 unresolved decoded |
| 2026-09-23-182555-kd0sfy-vara | 7/0/36 | 7/0/36 | No aligned PTT/TX; original live log unavailable; 5 unresolved decoded |
| 2026-09-23-234153-kd7uhr-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-23-234526-ns0a-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-002852-ve1yz-pactor-3 | — | — | No portable archive |
| 2026-09-24-035704-aa5af-vara | 0/0/111 | 0/0/111 | No aligned PTT/TX; original live log unavailable; 16 unresolved decoded |
| 2026-09-24-045937-k5fit-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-051300-k0si-vara | 5/3/59 | 5/3/59 | No aligned PTT/TX; original live log unavailable; 4 unresolved decoded |
| 2026-09-24-054006-k5fit-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-065857-ve1yz-pactor-3 | 173/190/4 | 170/193/4 | 186 retained keyed spans; 0 unresolved decoded |
| 2026-09-24-070659-k5fit-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-072615-aa5af-vara | 3/0/67 | 3/0/67 | No aligned PTT/TX; original live log unavailable; 12 unresolved decoded |
| 2026-09-24-073159-k5fit-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-075936-ws8eoc-pactor-3 | 64/65/1 | 62/68/0 | 62 retained keyed spans; 0 unresolved decoded |
| 2026-09-24-080829-aa5af-vara | 4/0/101 | 4/0/101 | No aligned PTT/TX; original live log unavailable; 23 unresolved decoded |
| 2026-09-24-083403-k0si-vara | 21/50/99 | 21/50/99 | No aligned PTT/TX; original live log unavailable; 10 unresolved decoded |
| 2026-09-24-084344-aa5af-vara | 2/0/59 | 2/0/59 | No aligned PTT/TX; original live log unavailable; 11 unresolved decoded |
| 2026-09-24-084811-aa5af-vara | 5/0/32 | 5/0/32 | No aligned PTT/TX; original live log unavailable; 9 unresolved decoded |
| 2026-09-24-091345-k0si-vara | 7/7/64 | 7/7/64 | No aligned PTT/TX; original live log unavailable; 1 unresolved decoded |
| 2026-09-24-093230-ve1yz-pactor-3 | 84/86/1 | 82/88/1 | 81 retained keyed spans; 0 unresolved decoded |
| 2026-09-24-111225-aa5af-vara | 5/0/53 | 5/0/53 | No aligned PTT/TX; original live log unavailable; 8 unresolved decoded |
| 2026-09-24-135318-w6ids-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-135734-ke8lva-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-141957-w6ids-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-142347-ke8lva-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-143217-ww2mi-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-144512-w6ids-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-145920-ww2mi-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-150641-w6ids-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-151150-ke8lva-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-151936-ww2mi-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-24-153808-w6ids-ardop | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-26-204432-kb8ay-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-26-212555-n9vc-pactor-3 | — | — | No portable archive |
| 2026-09-27-054347-ws8eoc-pactor-3 | 202/243/1 | 200/245/1 | 215 retained keyed spans; 0 unresolved decoded |
| 2026-09-27-072827-kd7uhr-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-27-073140-ve3kpg-pactor-3 | 181/251/2 | 180/252/2 | 223 retained keyed spans; 0 unresolved decoded |
| 2026-09-27-073947-k0si-vara | 17/24/18 | 17/24/18 | No aligned PTT/TX; original live log unavailable; 8 unresolved decoded |
| 2026-09-27-074230-k5dat-13-vara | 21/30/37 | 21/30/37 | No aligned PTT/TX; original live log unavailable; 9 unresolved decoded |
| 2026-09-27-091752-kd7uhr-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-27-211056-ww2mi-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-28-051648-kd7uhr-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-28-052006-k9kdj-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-28-052238-kc9ghz-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-28-052516-ve3wlr-vara | 16/27/29 | 16/27/29 | No aligned PTT/TX; original live log unavailable; 12 unresolved decoded |
| 2026-09-28-135715-k7ek-10-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-28-234857-k5dat-13-vara | 20/41/65 | 20/41/65 | No aligned PTT/TX; original live log unavailable; 23 unresolved decoded |
| 2026-09-28-235416-ns0a-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-28-235636-kb8ay-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-29-001427-n0lcr-1-vara | 12/25/20 | 12/25/20 | No aligned PTT/TX; original live log unavailable; 3 unresolved decoded |
| 2026-09-29-001654-k9kdj-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-29-011107-k5fit-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-29-012001-ky4ry-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-30-052356-kc9ghz-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-30-052646-kc9ghz-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-30-053934-k5dat-13-vara | 2/1/20 | 2/1/20 | No aligned PTT/TX; original live log unavailable; 4 unresolved decoded |
| 2026-09-30-054206-ns0a-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-09-30-054524-kb8ay-vara | 0/0/0 | 0/0/0 | No retained frame events |
| 2026-10-02-163715-ws8eoc-pactor-3 | 177/177/1 | 168/186/1 | 177 retained keyed spans; 0 unresolved decoded |
| 2026-10-02-170605-ve3wlr-pactor-3 | 194/203/1 | 182/216/0 | 203 retained keyed spans; 0 unresolved decoded |
| 2026-10-02-171250-ws8eoc-pactor-3 | 141/143/0 | 134/150/0 | 143 retained keyed spans; 0 unresolved decoded |
| 2026-10-03-053303-k4msu-pactor-3 | 313/319/0 | 313/319/0 | 318 retained keyed spans; 0 unresolved decoded |
| 2026-10-05-001200-k4msu-pactor-3 | 293/340/0 | 293/340/0 | 340 retained keyed spans; 0 unresolved decoded |
| 2026-10-05-022419-kb5lzk-pactor-3 | 236/275/1 | 236/275/1 | 275 retained keyed spans; 0 unresolved decoded |
| 2026-10-05-025529-k4nwx-pactor-3 | — | — | No portable archive |
| 2026-10-05-041635-n5tw-pactor-3 | 225/268/4 | 225/268/4 | 268 retained keyed spans; 0 unresolved decoded |
| 2026-10-25-202245-n5yyf-vara-chat | 44/59/0 | 39/64/0 | 59 retained keyed spans; 0 unresolved decoded |
| 2026-10-25-212940-kq4qwh-vara-chat | 152/161/0 | 118/195/0 | 161 retained keyed spans; 0 unresolved decoded |
| 2026-10-25-220410-kl7qr-vara-chat | 188/189/0 | 157/220/0 | 189 retained keyed spans; 0 unresolved decoded |
| 2026-10-26-002838-kq4qwh-vara-chat | 26/29/0 | 18/37/0 | 29 retained keyed spans; 0 unresolved decoded |
| 2026-10-27-044541-k4msu-pactor-3 | 177/176/2 | 176/178/1 | 176 retained keyed spans; 0 unresolved decoded |
| 2026-10-27-052009-ws8eoc-pactor-3 | 194/194/3 | 185/203/3 | 194 retained keyed spans; 0 unresolved decoded |
| 2026-10-27-061137-ws8eoc-pactor-3 | 104/113/2 | 96/122/1 | 113 retained keyed spans; 0 unresolved decoded |
| 2026-10-27-062014-k4msu-pactor-3 | 82/78/3 | 81/80/2 | 78 retained keyed spans; 0 unresolved decoded |
| 2026-11-06-053140-k4msu-pactor-3 | — | — | No portable archive |
| 2026-11-07-154521-k4msu-pactor-3 | 134/9/5 | 134/9/5 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-11-07-174400-ws8eoc-pactor-3 | 36/56/5 | 28/64/5 | 56 retained keyed spans; 0 unresolved decoded |
| 2026-11-08-211743-ve2ims-vara-chat | 27/29/0 | 13/43/0 | 29 retained keyed spans; 0 unresolved decoded |
| 2026-11-14-054208-ws8eoc-pactor-3 | 66/23/10 | 66/23/10 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-11-14-152707-k4msu-pactor-3 | 50/105/4 | 37/118/4 | 105 retained keyed spans; 0 unresolved decoded |
| 2026-11-14-153036-k4msu-pactor-3 | 54/254/11 | 46/262/11 | 254 retained keyed spans; 0 unresolved decoded |
| 2026-11-14-155747-ws8eoc-pactor-3 | 47/188/3 | 47/188/3 | 188 retained keyed spans; 0 unresolved decoded |
| 2026-11-16-223432-ws8eoc-pactor-3 | 40/77/4 | 32/85/4 | 77 retained keyed spans; 0 unresolved decoded |
| 2026-11-17-041534-ws8eoc-pactor-3 | 51/85/2 | 42/94/2 | 85 retained keyed spans; 0 unresolved decoded |
| 2026-11-17-051315-k4msu-pactor-3 | 73/27/20 | 73/27/20 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-11-17-063717-k4msu-pactor-3 | 70/23/6 | 70/23/6 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-11-17-081341-w0mac-pactor-3 | — | — | No portable archive |
| 2026-11-21-044431-k4msu-pactor-3 | 86/2/8 | 86/2/8 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-11-21-045645-k4msu-pactor-3 | 13/90/6 | 10/93/6 | 90 retained keyed spans; 0 unresolved decoded |
| 2026-11-21-051110-k4msu-pactor-3 | 19/42/1 | 14/47/1 | 42 retained keyed spans; 0 unresolved decoded |
| 2026-11-21-051746-k4msu-pactor-3 | 19/50/2 | 17/52/2 | 50 retained keyed spans; 0 unresolved decoded |
| 2026-11-21-052640-k4msu-pactor-3 | 20/60/3 | 12/68/3 | 60 retained keyed spans; 0 unresolved decoded |
| 2026-11-21-053034-k4msu-pactor-3 | 13/58/2 | 13/58/2 | 58 retained keyed spans; 0 unresolved decoded |
| 2026-11-21-154425-ws8eoc-pactor-3 | 48/79/5 | 43/84/5 | 79 retained keyed spans; 0 unresolved decoded |
| 2026-11-25-131838-ws8eoc-pactor-1 | 54/107/3 | 47/114/3 | 107 retained keyed spans; 0 unresolved decoded |
| 2026-11-25-133239-k4msu-pactor-3 | 108/44/5 | 108/44/5 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-11-25-141137-k4msu-pactor-3 | 65/132/7 | 48/149/7 | 132 retained keyed spans; 0 unresolved decoded |
| 2026-11-26-141621-ws8eoc-pactor-3 | 20/50/3 | 17/53/3 | 50 retained keyed spans; 0 unresolved decoded |
| 2026-11-26-202925-ws8eoc-pactor-3 | 13/62/1 | 12/63/1 | 55 retained keyed spans; 0 unresolved decoded |
| 2026-11-26-204242-k4msu-pactor-3 | 15/66/1 | 10/71/1 | 65 retained keyed spans; 0 unresolved decoded |
| 2026-11-27-061259-ws8eoc-pactor-3 | 13/91/2 | 10/94/2 | 91 retained keyed spans; 0 unresolved decoded |
| 2026-11-27-180614-wm4rb-pactor-3 | 15/63/3 | 15/63/3 | 63 retained keyed spans; 0 unresolved decoded |
| 2026-11-27-214013-k4shp-pactor-3 | 25/81/1 | 18/88/1 | 81 retained keyed spans; 0 unresolved decoded |
| 2026-12-03-044137-ve3kpg-pactor-3 | 14/49/2 | 14/49/2 | 49 retained keyed spans; 0 unresolved decoded |
| 2026-12-03-050749-k4msu-pactor-3 | 23/60/1 | 18/65/1 | 60 retained keyed spans; 0 unresolved decoded |
| 2026-12-03-051106-k4msu-pactor-3 | 35/91/1 | 35/91/1 | 90 retained keyed spans; 0 unresolved decoded |
| 2026-12-03-051957-ve3kpg-pactor-3 | 43/115/0 | 38/120/0 | 111 retained keyed spans; 0 unresolved decoded |
| 2026-12-03-140059-wm4rb-pactor-3 | 5/88/0 | 5/88/0 | 88 retained keyed spans; 0 unresolved decoded |
| 2026-12-04-045806-k4msu-pactor-3 | 12/96/1 | 10/98/1 | 93 retained keyed spans; 0 unresolved decoded |
| 2026-12-05-051806-ve3kpg-pactor-3 | 29/72/1 | 25/76/1 | 72 retained keyed spans; 0 unresolved decoded |
| 2026-12-05-053014-ws8eoc-pactor-3 | 23/63/5 | 21/65/5 | 63 retained keyed spans; 0 unresolved decoded |
| 2026-12-05-183519-ve3kpg-pactor-3 | 16/71/2 | 9/78/2 | 71 retained keyed spans; 0 unresolved decoded |
| 2026-12-05-191438-kb5lzk-pactor-3 | 96/42/15 | 96/42/15 | No aligned PTT/TX; original live log unavailable; 1 unresolved decoded |
| 2026-12-06-053236-ws8eoc-pactor-3 | 113/120/2 | 109/124/2 | 119 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-050804-k4msu-pactor-3 | 30/63/9 | 30/63/9 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-12-07-051208-ws8eoc-pactor-3 | 158/158/5 | 150/166/5 | 158 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-052039-k4msu-pactor-3 | 107/23/7 | 107/23/7 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-12-07-053456-k4msu-pactor-3 | 91/96/0 | 91/96/0 | 96 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-053945-k4msu-pactor-3 | 47/47/1 | 47/47/1 | 47 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-181929-w6ids-ardop | 6/37/0 | 6/37/0 | 37 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-183048-w6ids-ardop | 17/61/1 | 18/61/0 | 61 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-190616-w6ids-ardop | 6/57/0 | 6/57/0 | 57 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-210516-n5trs-pactor-3 | 91/103/1 | 91/103/1 | 102 retained keyed spans; 0 unresolved decoded |
| 2026-12-07-234145-ws8eoc-pactor-3 | 18/0/8 | 18/0/8 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| 2026-12-08-033246-k0si-ardop | 51/65/0 | 51/65/0 | 65 retained keyed spans; 0 unresolved decoded |
| 2026-12-08-151425-kb2pcn-8-pactor-3 | 97/119/1 | 97/119/1 | 119 retained keyed spans; 0 unresolved decoded |
| 2026-12-08-212213-kb2pcn-8-pactor-3 | 72/83/0 | 72/83/0 | 83 retained keyed spans; 0 unresolved decoded |
| 2026-12-08-212541-k4msu-pactor-3 | 60/61/1 | 60/61/1 | 61 retained keyed spans; 0 unresolved decoded |
| 2026-12-08-222705-k4shp-pactor-3 | 0/0/20 | 0/0/20 | No aligned PTT/TX; original live log unavailable; 13 unresolved decoded |
| 2026-12-09-013543-k4msu-pactor-3 | 63/68/0 | 63/68/0 | 68 retained keyed spans; 0 unresolved decoded |
| 2026-12-09-022945-kb5lzk-pactor-3 | 99/121/2 | 99/121/2 | 121 retained keyed spans; 0 unresolved decoded |
| 2026-12-09-033014-kb5lzk-pactor-1 | 356/409/54 | 356/409/54 | 409 retained keyed spans; 0 unresolved decoded |
| 2026-12-13-002111-ws8eoc-pactor-4 | 84/156/16 | 72/168/16 | 156 retained keyed spans; 0 unresolved decoded |
| 2026-12-15-152957-ws8eoc-pactor-4 | 0/0/100 | 0/0/100 | No aligned PTT/TX; original live log unavailable; 81 unresolved decoded |
| 2026-12-16-005315-k4msu-pactor-4 | 127/150/5 | 123/154/5 | 150 retained keyed spans; 0 unresolved decoded |
| 2026-12-16-054605-k9ajc-vara-chat | 0/0/41 | 0/0/41 | No aligned PTT/TX; original live log unavailable; 34 unresolved decoded |
| 2026-12-16-055454-k9ajc-vara-chat | 0/0/33 | 0/0/33 | No aligned PTT/TX; original live log unavailable; 20 unresolved decoded |
| 2026-12-16-145638-ws8eoc-pactor-4 | 87/163/10 | 87/163/10 | 104 retained keyed spans; 0 unresolved decoded |
| 2026-12-16-152602-ns0a-vara | 7/26/0 | 6/27/0 | 21 retained keyed spans; 0 unresolved decoded |
| 2026-12-16-153048-w6ids-ardop | 37/34/6 | 37/34/6 | No aligned PTT/TX; original live log unavailable; 6 unresolved decoded |
| 2026-12-16-204253-ve3kpg-pactor-4 | 62/118/35 | 62/118/35 | 84 retained keyed spans; 0 unresolved decoded |
| 2026-12-17-151842-ws8eoc-pactor-3 | 72/10/20 | 72/10/20 | No aligned PTT/TX; pinned live-log fallback; 0 unresolved decoded |
| 2026-12-17-154609-k4msu-pactor-3 | 95/21/16 | 95/21/16 | No aligned PTT/TX; pinned live-log fallback; 0 unresolved decoded |
| 2026-12-17-184244-ws8eoc-pactor-3 | 124/51/7 | 124/51/7 | No aligned PTT/TX; pinned live-log fallback; 0 unresolved decoded |
| 2026-12-18-015200-ve3kpg-pactor-4 | 115/331/84 | 117/332/81 | 241 retained keyed spans; 0 unresolved decoded |
| 2026-12-18-022455-ve3kpg-pactor-4 | 78/335/100 | 80/335/98 | 231 retained keyed spans; 0 unresolved decoded |
| 2026-12-18-054201-ve3kpg-pactor-4 | 73/161/29 | 81/161/21 | 88 retained keyed spans; 0 unresolved decoded |
| 2026-12-18-062728-ve3kpg-pactor-3 | 128/265/17 | 134/269/7 | 149 retained keyed spans; 0 unresolved decoded |
| ardop-receive | 50/80/0 | 50/80/0 | No aligned PTT/TX; original live log unavailable; 0 unresolved decoded |
| pactor3-long | 65/97/0 | 51/111/0 | 91 retained keyed spans; 0 unresolved decoded |
| pactor3-receive | 84/128/0 | 84/128/0 | 128 retained keyed spans; 0 unresolved decoded |
| pactor3-send | 124/236/0 | 41/319/0 | 218 retained keyed spans; 0 unresolved decoded |
| vara-receive | 40/57/0 | 32/65/0 | 38 retained keyed spans; 0 unresolved decoded |
| vara-send | 28/36/1 | 27/37/1 | 28 retained keyed spans; 0 unresolved decoded |

## Curated full-resolution timelines

The six curated logbook entries serve their full-resolution example datasets. Their own attribution is refreshed too; additional live records in the portable snapshots make some event totals differ. All original detailed arrays, timing, verdicts and payloads are preserved.

| Entry | Native before RX/TX/O | Native after RX/TX/O |
|---|---:|---:|
| ardop-receive | 50/80/0 | 50/80/0 |
| pactor3-long | 65/97/0 | 51/111/0 |
| pactor3-receive | 84/128/0 | 84/128/0 |
| pactor3-send | 124/236/0 | 41/319/0 |
| vara-receive | 36/38/0 | 26/48/0 |
| vara-send | 24/28/0 | 24/28/0 |

## Hashes

Full before/after archive SHA-256 values for every entry are in [`logbook-attribution-20261218.json`](logbook-attribution-20261218.json). The seven refreshed Dec 17–18 PACTOR archives are:

| Archive | SHA-256 |
|---|---|
| 2026-12-17-151842-ws8eoc-pactor-3 | `a60c01defef1b0d59f96fe09f849fb7812258b0cbdbf8002e0ddebfc2ad41bf8` |
| 2026-12-17-154609-k4msu-pactor-3 | `ae183cfc3955f8fdd46dc36d0eee4d9a0711a1ecffe8f4e4ae26b1cb77fa031f` |
| 2026-12-17-184244-ws8eoc-pactor-3 | `45152e8b02400092de2e943c8d6a550b655da662d05e2abc7cd2cb17a2b9ae6c` |
| 2026-12-18-015200-ve3kpg-pactor-4 | `f7fd30f61caa99043bb62510a31f9f52ce0aaffc62dea9844fe8f65ea5e7f071` |
| 2026-12-18-022455-ve3kpg-pactor-4 | `94809a09287bed655d9ccab27520986406552b9d4b9f77cb067c0509b0d86039` |
| 2026-12-18-054201-ve3kpg-pactor-4 | `c33fa3a817d6daea509fcfdf66862433d0539a8d509aba93537821a68e905e0a` |
| 2026-12-18-062728-ve3kpg-pactor-3 | `1749216530b9544cad46f075b97d99882bc23cfeb4d794b6352db4c8bcfc6dd6` |

Evidence index SHA-256: `2dc4682fc3112375430465d53549fc70ce659aa752ca0d3db55ef60203b92995`.

## Local preview

Local preview rebuilt at `http://127.0.0.1:59069` and restarted on port 59069 (PID 84562). Curl checked all 185 public entry pages, their 185 event/manifest pairs, per-entry served counts, and an existing local listening asset's 16-byte HTTP range (206). The 24 nonpublic catalogue rows have no entry routes. Both portable and native curated counts are shown above.

Build with the preceding job’s same-origin local media configuration:

```sh
LOGBOOK_AUDIO_BASE=http://127.0.0.1:59069/audio/ \
LOGBOOK_AUDIO_DIR="$PWD/_site-media/audio" \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 ACCELERATE_NUM_THREADS=1 \
nice -n 19 /path/to/python site/tools/build.py --output "$PWD/_site-media/logbook-site"
python site/tools/preview.py --directory "$PWD/_site-media/logbook-site" \
  --audio-directory "$PWD/_site-media/audio" --port 59069
```

The refresh reads only derived JSON and pinned local logs. No audio was regenerated, uploaded or published. No push, tag or publication was performed.

## Later admitted K4MSU contact

The 06:55:09Z K4MSU PACTOR-3 contact was added after the audit baseline.
Its reference row is marked `added_after_baseline`; the zero before counts
mean no baseline archive existed. All earlier reference rows and baseline
totals remain unchanged. The catalogue now has 210 rows and 186 portable
archives. The new archive retains 631 observations (169 RX, 449 TX,
13 unidentified), 170 CRC-pass observations and 177 keyed spans, with zero
unresolved decoded observations. Original payload bytes, including retries,
remain uncensored. No completed HUTT7X0LATTE receive or destination receipt
is counted.

Archive SHA-256: `87e3322b042fdfa43c28ec6a792269ecba2b47689f78644a07b6c3ee824a4107`.

Updated evidence index SHA-256: `eedcfa8f5bed6476e2308ccca6d62be7b2ac8d5307fe3dbc6c7fde9b885f0aab`.

The local preview was rebuilt with the same-origin media configuration above
and restarted on port 59069. All 186 public pages and their event/manifest
pairs passed HTTP checks; served direction counts match the references.
The new local listening asset and spectrum both passed 16-byte HTTP range
checks (206). The reviewed 5,300 × 250 spectrum image (579,898 bytes) was
uploaded and verified through the documented R2 publisher. No audio was
uploaded and no site publication, push or tag was performed.

Validation on macOS at nice 19: `test_build.py` and
`test_logbook_catalogue.py` passed, with the existing private-application-object
skip. After adding the new archive’s 631 observations and 170 CRC-pass
observations to the exact catalogue totals, `test_logbook_evidence.py`
passed its full rerun: 24 tests and 193 subtests.
