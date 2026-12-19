<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ) -->

# Original-log attribution recovery, December 18, 2026

Continuation of b0e88841b, against 381a3896f (including both later December 18 entry commits). All 34 audited recordings and their original transcripts now match their catalogue SHA-256 values through the documented private evidence map. The 34 comprise the 32 entries with unresolved decoded observations and the two all-undecoded September witnesses. None of these originals is missing. The prior report's “original live log unavailable” diagnosis is superseded.

Unresolved decoded observations fall from **411 in 32 entries to 138 in 22 entries**: 273 gain sender evidence. There are **309 individual direction changes**, including corrections of earlier assignments. The catalogue remains 211 rows / 187 portable archives / 27,986 retained events. Whole-catalogue RX/TX/observed counts change from 10259/15133/2594 to 10336/15329/2321. Outcome facts, delivery counts and every original event field except direction, role, sender evidence, attribution prose and display labels remain exact. All spectrum-strip bytes remain exact. No audio was regenerated, uploaded or published.

The source-log map stays local and unshipped. September originals were resolved through their durable neutral citations to the retained legacy store; exact transcript and witness SHA-256 values were checked. December PACTOR identities follow the capture UUID's transcript/native/capture roots. WS8EOC binds by its exact segment container hash; K4SHP binds by the original importer's indexed-WAV identity (rate, origin and exact segment extent/container-hash list), including its 164-sample gap. KB5LZK binds by its segment hash. K9AJC's longer session retains the exact pinned arm.log prefix (113,016 bytes); events.jsonl, host.jsonl and console.log prefixes also match their original hashes (39,609 / 33,053 / 47,243 bytes). Each native contact provenance still matches its pin, contact number, peer, recording source and first/last samples. No timestamps were transferred by basename or UTC.

Recovered schedules live in each manifest's `local_keyed_intervals`, with `keyed_schedule_evidence` hashes and original TX line numbers. This preserves the original event array and independent decode evidence. Key overlap means local TX; a decoded contact frame clear of the schedule means peer RX. Original control/call/payload records corroborate matches through the existing sender join: refreshed events retain 171 original live line matches and 14 keyed-content matches (overlapping evidence classes). All 10 recovered September witness schedules retain the full clock-offset range established by independent named frames. Clock anchors include already assigned replay frames, while log-only observations are excluded to prevent circular timing proof. Sender assignment must hold throughout that range; 7 boundary observations remain observed. The WS8EOC P4 call naming WS8EOC at detector timestamp zero precedes the first local key (0.011270833 s); its content conflicts with a peer assignment, so it remains observed. No timing tolerance was enlarged to force that join.

The other September gaps retain original logs but lack an unambiguous transfer of their host capture clock to the witness clock. Pinned live sent/received records establish only the supported matches. Missing alignment never proves peer silence. The N0LCR 13:35 and KD0SFY 19:28 witnesses contain no unresolved decoded frames; their undecoded observations cannot become RX evidence by relabelling.

## Per-entry result

RX / TX / O are retained observations, not unique frames or delivered messages. “Decoded left” excludes undecoded activity. Every row has its exact original transcript and recording hash verified.

| Entry | Before RX/TX/O | After RX/TX/O | Decoded left | Evidence / remaining reason |
|---|---:|---:|---:|---|
| 2026-09-09-233347-k0si-vara | 21/2/83 | 21/2/83 | 28 | Session log has no usable sample-clock boundaries. Unmatched decoded frames remain observed. |
| 2026-09-17-151858-n0lcr-1-vara | 0/4/11 | 0/4/11 | 7 | No compatible named frame timing in the session log. Unmatched decoded frames remain observed. |
| 2026-09-18-193813-kb2pcn-8-vara | 0/0/17 | 0/0/17 | 5 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-20-011424-k0si-vara | 9/22/28 | 9/23/27 | 6 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-20-013544-k0si-vara | 8/16/21 | 13/17/15 | 3 | No compatible named frame timing in the session log. Unmatched decoded frames remain observed. |
| 2026-09-20-133530-n0lcr-1-vara | 0/0/31 | 0/0/31 | 0 | All remaining observations are undecoded; no RX invented. |
| 2026-09-20-134535-ve3wlr-vara | 13/25/9 | 13/26/8 | 5 | No compatible named frame timing in the session log. Unmatched decoded frames remain observed. |
| 2026-09-20-150523-k0si-vara | 15/22/10 | 16/23/8 | 3 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-20-180516-n5tw-vara | 15/0/25 | 16/7/17 | 1 | 36 recovered TX intervals. Witness clock uncertainty crosses decoded frame boundaries. |
| 2026-09-20-183923-kb2pcn-8-vara | 1/0/31 | 13/1/18 | 2 | 28 recovered TX intervals. Witness clock uncertainty crosses decoded frame boundaries. |
| 2026-09-20-192854-kd0sfy-vara | 1/0/39 | 1/0/39 | 0 | All remaining observations are undecoded; no RX invented. |
| 2026-09-20-194259-n5tw-vara | 12/0/34 | 12/5/29 | 2 | 23 recovered TX intervals. Witness clock uncertainty crosses decoded frame boundaries. |
| 2026-09-23-182555-kd0sfy-vara | 7/0/36 | 8/3/32 | 1 | 33 recovered TX intervals. Witness clock uncertainty crosses decoded frame boundaries. |
| 2026-09-24-035704-aa5af-vara | 0/0/111 | 0/0/111 | 16 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-24-051300-k0si-vara | 5/3/59 | 5/6/56 | 1 | 21 recovered TX intervals. Witness clock uncertainty crosses decoded frame boundaries. |
| 2026-09-24-072615-aa5af-vara | 3/0/67 | 3/0/67 | 12 | No compatible named frame timing in the session log. Unmatched decoded frames remain observed. |
| 2026-09-24-080829-aa5af-vara | 4/0/101 | 3/24/78 | 0 | 49 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-09-24-083403-k0si-vara | 21/50/99 | 24/57/89 | 0 | 31 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-09-24-084344-aa5af-vara | 2/0/59 | 2/0/59 | 11 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-24-084811-aa5af-vara | 5/0/32 | 5/0/32 | 9 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-24-091345-k0si-vara | 7/7/64 | 2/13/63 | 0 | 20 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-09-24-111225-aa5af-vara | 5/0/53 | 5/8/45 | 0 | 21 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-09-27-073947-k0si-vara | 17/24/18 | 18/26/15 | 5 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-27-074230-k5dat-13-vara | 21/30/37 | 24/31/33 | 5 | No compatible named frame timing in the session log. Unmatched decoded frames remain observed. |
| 2026-09-28-052516-ve3wlr-vara | 16/27/29 | 17/29/26 | 9 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-09-28-234857-k5dat-13-vara | 20/41/65 | 21/63/42 | 0 | 45 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-09-29-001427-n0lcr-1-vara | 12/25/20 | 12/26/19 | 2 | No compatible named frame timing in the session log. Unmatched decoded frames remain observed. |
| 2026-09-30-053934-k5dat-13-vara | 2/1/20 | 2/1/20 | 4 | Session log alignment is ambiguous or has too few independent anchors. Unmatched decoded frames remain observed. |
| 2026-12-05-191438-kb5lzk-pactor-3 | 96/42/15 | 75/64/14 | 0 | 133 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-12-08-222705-k4shp-pactor-3 | 0/0/20 | 13/0/7 | 0 | 69 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-12-15-152957-ws8eoc-pactor-4 | 0/0/100 | 44/36/20 | 1 | 48 recovered TX intervals. Peer-addressed call at zero has no local key overlap; original callsign conflicts with peer assignment. |
| 2026-12-16-054605-k9ajc-vara-chat | 0/0/41 | 13/21/7 | 0 | 42 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-12-16-055454-k9ajc-vara-chat | 0/0/33 | 6/14/13 | 0 | 29 recovered TX intervals. No decoded observations remain unresolved. |
| 2026-12-16-153048-w6ids-ardop | 37/34/6 | 36/41/0 | 0 | 52 recovered TX intervals. No decoded observations remain unresolved. |

## Hashes

The existing [machine-readable reference](logbook-attribution-20261218.json) preserves the first audit's baseline and adds each row's `continuation` with this run's before/after counts, before/after archive SHA-256, original transcript SHA-256, recording SHA-256, remaining reason and schedule metadata hashes. Float measurements remain tolerant references; hashes here identify transport/source integrity, not floating sample regressions.

Evidence index before: `978b3edca0a5d0efd8d1dca4902d35170bc0d0da0a8bbf220391105504966e10`.

Evidence index after: `3f8e417ae6a737c85fb80e855ce778dce8aa9594c07270ba08d6a021a7214810`.

| Entry | Original transcript SHA-256 | Updated archive SHA-256 |
|---|---|---|
| 2026-09-09-233347-k0si-vara | `a209f451fae5a12e0a93c8bf46d51d1548fdc4c8fe963ecfefbfb7d9e1bf99ed` | `861620f067dad41bcbdd31a09e8effcf6d257ad7f3871c8d9fc07f6de3312347` |
| 2026-09-17-151858-n0lcr-1-vara | `76b0aaa94e8f5a19ac26d98694932f3feffdd706b33b38c885438a259ee89306` | `1d99b7d71c2e2265d54f2ef2d2e5f6fde48d37802a66f1d706ef58119f9d0409` |
| 2026-09-18-193813-kb2pcn-8-vara | `60440163928a31febf72e7f2ea3c1872be60fd2bec0e7fd938c50426ed5435ae` | `3dedea157556f374407ddd72ab901d814c2bf2dc25ed5a612ec2d92776597f04` |
| 2026-09-20-011424-k0si-vara | `8471d5388fb826477336345816bcff271e782d612474bfcd83120fb85fb62953` | `3ac9a1f4df146276afe640260a2f091d05648151cbf5abca878c06fdf1f41bb5` |
| 2026-09-20-013544-k0si-vara | `a37463385304e54fd747acb7043ca950e202f4a20ffe1a455fcc2a18f094bbc3` | `b8cba48057e55f5204a8fcb496e1f7cad1c35de8767f834689ffa5e30ba0344b` |
| 2026-09-20-133530-n0lcr-1-vara | `7715f05dcadd42147bba109a8299332cd46be8dd32622902ae9b0c77e4660bee` | `5cb56c2c6ae9585886edb7c1a91776dda8d0358c35e9103eae60b8f7c18b6cfd` |
| 2026-09-20-134535-ve3wlr-vara | `256f9efb095de41b58d4d2719db3eb50e385c98c52b29159c04d88a18960e6e3` | `3f40b257562b038c086b209c3140b673ef4bc6ae351cd430ef876a5a1cef258a` |
| 2026-09-20-150523-k0si-vara | `bd44b97ad66e21d41657fa26e9b7b12d25bcf0dc33ae118e233d476a6d32e3fd` | `4b208624e89d7a64ddfca7dba6ce437a60c87e9674172e4322bb0ba44d252a41` |
| 2026-09-20-180516-n5tw-vara | `1b66137b9f942b43e8cf02cb2fad616bd949c1c3a3d55c589314126f48108635` | `e8c3c51e56751a2dafcd80a2fc22ccd1d58a89a38b429e059e29de983afb393e` |
| 2026-09-20-183923-kb2pcn-8-vara | `b01d2ab22bed5f1f8c50c124d36fbcb7334c883ddb582772739d0ab861f90302` | `48ed590a3f8f9373218d65dc74efc9b72b3b303a57aad9347652f185d2e081b2` |
| 2026-09-20-192854-kd0sfy-vara | `efcc4b1a6b97e9b715e06d8248eb1fdba93514a14bf96bb47c8b768ea06f690e` | `c5627862013c6ef0060982db482246e80e1130c2d7dc4cbb66b597e144559a1a` |
| 2026-09-20-194259-n5tw-vara | `5e0260f6934e3335ee77f97343b38baaaf67176e857792146b420ba23612c4c0` | `12ebde805f07d2b651b3494426ec5aa12a0247dc78d38fc69e8fb86f0d01e739` |
| 2026-09-23-182555-kd0sfy-vara | `4e91f8b24cf08b1a9a48dc86b8b5bb39b40ea857de68eff10e867b3ac812389a` | `85fb6ae3d7998879ec64bbc15b1a29d693a63db786ff9778968376c1908c7da5` |
| 2026-09-24-035704-aa5af-vara | `d0a84578b0993eb9770fe46c9ed7059e5d369ee7ce9b2cde3faeb283807f56e3` | `92e0349750dcaa6a6074f8fa7fc14d1da13381468ce76686b20cf683799dfe53` |
| 2026-09-24-051300-k0si-vara | `84dcad7302bfa7fdc33185535eb924626e4c73041b31180262841d0a96cf4a1b` | `326c5fbc0e29bc440f629c1ed328d9a5791db823f93eb8bed77c87944804cdc3` |
| 2026-09-24-072615-aa5af-vara | `152a3bea2c61346ba7bed00dd9eae62b7d9802f8af6b081a371616f15f1e5afa` | `b7e7de5bc9903ec79855699a872a8de5b8535d6d385191d60e9433f771a8ac12` |
| 2026-09-24-080829-aa5af-vara | `de0690fea8b2a8ba2fd7b7201c59ecc8885ad82b02b144ff3d4550f2f2fae0d4` | `a8bf5b71a8b478d9a07dbe81ebffdcd46ccbeb65ef197f2144fd224979841ee0` |
| 2026-09-24-083403-k0si-vara | `eff35701fa330c14b86bc282f013209cd8867da5b93abddab00166bb093691ef` | `f0ae6572b3c8a614aa9231efbd95467e156425f2bd7ad566a0b281c0f3c10636` |
| 2026-09-24-084344-aa5af-vara | `34005299bec9d813a2f0c6964889ede09e300f5cc2b4f282de79d0155badf79a` | `333edffdaf6fb4186b122f52b68f89cf93ccc8f2cf1297ee4dd5096ebcec17a8` |
| 2026-09-24-084811-aa5af-vara | `63a7d8a47475b339951de35c61480d0ece2ef73351c00b78e90ac483fdb53bed` | `2dd07f73f1e5fa55ee24bcff38ab3afd50d72a22e3cb3182bbba1f4d9cb614b4` |
| 2026-09-24-091345-k0si-vara | `4bfae8f0bb2d513d9d070dfff38039e80349fa81e9aaa3a38d9d52427c49b2cd` | `d0e0bfea60f313975dea23eb6194762b37ca56b9f41f9441db2e11b9e187967c` |
| 2026-09-24-111225-aa5af-vara | `fe9f62966c78825f56494bf9b4d87a82796b846f9febefd0222cbf41a53aa341` | `0086d70796e22c77d41bbb7c83db1faa06e604cf737f7d2cbb763192fa8e5e9a` |
| 2026-09-27-073947-k0si-vara | `066bb74e315b0bb326349ec37f6556d0337ef7694f94d59786cd3082fc395084` | `c9f3ec69affc5156a712557efb1491fccc374007ba955cdd9183e6d8d4228672` |
| 2026-09-27-074230-k5dat-13-vara | `47c875bb86397a8e2ebaef675b586b7c8eafa36e03c938cf6cdaea5e0ca4dc74` | `527087f01ac3f3a8d35e5e4ee9106080dce2802c5b3c5bd702cc9265e227fea1` |
| 2026-09-28-052516-ve3wlr-vara | `c20cf71e5d3712333780ad9f2267678afd444b4414914d29ebd6704c42089543` | `5f07858341b82c956a740ba90f23caa6f7cb171a0a435411496bc0bc767d6899` |
| 2026-09-28-234857-k5dat-13-vara | `c767259e37d09d76b3349b8ae4249e568d974ed38f2b57d8efb319a45336fd8d` | `ca2c892271f81a866516ca97f1db63ad8cd8f057458b8c440c1a28c20f88645e` |
| 2026-09-29-001427-n0lcr-1-vara | `76916a7eee4a655ad6e27a1aa809b998b6374745524181a25112efd845b5c588` | `a5313850a86374387241b3d9c13f3cfb1d82e79938b4e393ae0a4ae9e7874163` |
| 2026-09-30-053934-k5dat-13-vara | `4ad73ed7c4554292382b227aee30838a8593864612813fccdd8ea9b48f87940a` | `2e12d50784a6d9b6670c70d635a8d008c3dfa0e761ba599168d381cb1f2d860e` |
| 2026-12-05-191438-kb5lzk-pactor-3 | `3e05e34757251c4804ce21c92d572fabea99a83ec38160ce817a4e2665768921` | `938134bf70eaa78e614921c607418bd908e4f9d45f57ce6134087f30fde50f5e` |
| 2026-12-08-222705-k4shp-pactor-3 | `12866fab8e7282a164e4b6f4a32b0262d85e85baf6765876d011218157177054` | `adf4de43353da98e599ac2143194ab465f6f221e8b42b4ef5f186c7f7eee6b80` |
| 2026-12-15-152957-ws8eoc-pactor-4 | `1f12de3096b22e3826f975eefe1c8d0ed8b5a9ead60635d0e1161aadaa0de9e0` | `f7b0b748102407718033d92e6e4c93a43064112dc5f017a70d2153761ad854cf` |
| 2026-12-16-054605-k9ajc-vara-chat | `3706dc6f3a3b560ad6d5577ba41095e779cfc768242a36f560c4e6b3d7fe2a54` | `3ccb919a0b090c735e3cf751d0d6d19bdec44333d2fa1accfdeac0567b10dc01` |
| 2026-12-16-055454-k9ajc-vara-chat | `3706dc6f3a3b560ad6d5577ba41095e779cfc768242a36f560c4e6b3d7fe2a54` | `b627851429744f879db5e5dc497b82c1bb83fc879b190db1c5a4bb75585bfc93` |
| 2026-12-16-153048-w6ids-ardop | `6f67d567fb0df66afaa5c3fb9a3221d99f87c49b2f087b28b742edcf67955b45` | `07e490669a442631a56bf1d90d691c60664298e66ff21bd7be9dbef9d967e438` |

## Validation and local preview

A second freeze is byte-identical across every archive and the index. All unchanged entries remain byte-identical to the continuation baseline. The recovered source locations and verified append-only prefixes are available through this checkout's unshipped `operator-data/evidence-map.json`. To repeat this exact selected refresh without changing the reference, use the IDs carrying a `continuation` row and require explicit overwrite:

```python
import json, subprocess, sys
from pathlib import Path
reference = json.loads(Path('site/tools/logbook-attribution-20261218.json').read_text())
command = [sys.executable, 'site/tools/freeze_logbook_evidence.py',
           '--snapshot', 'site/logbook-evidence', '--two-party-source-root', str(Path.cwd()),
           '--output', '_site-media/recovered-refreeze', '--overwrite']
for entry_id, row in reference['entries'].items():
    if 'continuation' in row:
        command += ['--entry', entry_id]
subprocess.run(command, check=True)
```

Run that Python under the documented heavy-job wrapper at nice 19 with all six numerical thread caps at 1. Original source paths never enter public artifacts. Replacing the count reference is a separate explicit `--overwrite` operation; the continuation pinning script in local audit staging rejects invocation without it.

The complete requested run on Darwin 25.6.0 arm64 at nice 19 passed: **134 tests, 1 skipped, 872 subtests** in **424.99 seconds**. The retained skip is the complete-message body-length check: private application objects are absent in this checkout. All six numerical thread caps were 1.

```sh
HEAVY_TREE="$PWD" HEAVY_LANE=logbook ACCELERATE_NUM_THREADS=1 \
  "$HOME/.cache/hfmodem-conductor/heavy-int.sh" 19 \
  /path/to/python -m pytest -q \
  site/tools/test_build.py site/tools/test_logbook_catalogue.py \
  site/tools/test_logbook_evidence.py
```

Focused macOS checks at nice 19: **29 evidence tests and 201 subtests passed**, and **36 sender tests passed**. New regressions cover pinned native clocks, capture UUID/segment identity, inclusion of already assigned replay anchors, exclusion of log-only anchors, bounded witness edges and the conflicting zero-timestamp call. All six numerical thread caps were 1.

The same-origin local-media preview was rebuilt with `LOGBOOK_AUDIO_BASE=http://127.0.0.1:59069/audio/` and `LOGBOOK_AUDIO_DIR` pointing to the existing local listening store. `preview.py` restarted on port 59069, PID 67968. Curl verified all **187 public pages**, all **187 event/manifest pairs**, and their pinned direction counts. An existing listening asset returned HTTP 206 for `bytes=0-15`; the two classes of retained attribution gap are present in the served manifests.

No push, publication, audio upload, tag, version bump or release qualification was performed.
