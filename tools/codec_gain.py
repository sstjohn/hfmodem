#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Read/set the input gain of a named CoreAudio device (the rig codec).

AppleScript's ``set volume input volume`` only touches the *default* input, which
here is the built-in microphone — the rig codec has to be addressed directly. The
high speed levels carry data in the amplitude of a QAM constellation, so a
clipped capture is undecodable; this is what keeps the recording in range.

    python3 tools/codec_gain.py                     # show
    python3 tools/codec_gain.py --set 0.4           # set scalar gain 0..1
"""
from __future__ import annotations

import argparse
import json

from hfmodem.core.coreaudio import (SCOPE_INPUT, SCOPE_OUTPUT, capability, devices, find,
                                    get_gain, set_gain)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=None)
    ap.add_argument("--set", type=float, help="gain scalar 0..1")
    ap.add_argument("--scope", choices=("input", "output"), default="input",
                    help="input = RX capture level; output = TX drive into the rig "
                         "(set output low enough that the rig's ALC barely moves)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", action="store_true", help="structured capability and optional write result")
    from hfmodem.core.rigs import RIGS
    ap.add_argument("--rig", choices=tuple(RIGS))
    return ap


def main() -> int:
    from hfmodem.core.rigs import launcher_defaults
    ap = build_parser()
    args = ap.parse_args()

    if args.list:
        for did, name in devices():
            print(f"  {did:5d}  {name}")
        return 0

    launcher_defaults(args, audio_fields={"device": args.scope},
                      legacy={"device": "USB Audio Device"})

    if args.json:
        result = capability(args.device, args.scope, args.set)
        print(json.dumps(result))
        return 0 if result['status'] == 'supported' else 1

    scope = SCOPE_INPUT if args.scope == "input" else SCOPE_OUTPUT
    did = find(args.device, scope)
    elem, cur = get_gain(did, scope)
    if cur is None:
        print(f"{args.device}: device exposes NO settable {args.scope} volume "
              f"(set it on the radio instead)")
        return 1
    print(f"{args.device}: {args.scope} gain = {cur:.3f} (element {elem})")
    if args.set is not None:
        if not set_gain(did, args.set, scope):
            print("  set FAILED — device rejected the write")
            return 1
        _, now = get_gain(did, scope)
        print(f"  set -> {now:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
