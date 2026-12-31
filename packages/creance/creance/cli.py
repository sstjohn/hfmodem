# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

import argparse
import signal
import sys
import threading

from hfhost.client import ModemError
from hfhost.config import ConfigError


def cmd_monitor(args) -> int:
    from hfhost.audio import AudioError, KiwiSource, WavReplaySource
    from .monitor import default_specs, device_source, run as run_monitor

    if args.wav:
        source = WavReplaySource(args.wav, realtime=not args.fast)
    elif args.kiwi:
        host, _, port = args.kiwi.partition(":")
        if args.freq is None:
            raise ConfigError("--kiwi needs --freq (dial kHz)")
        source = KiwiSource(host, args.freq, port=int(port or 8073),
                            mode="usb", span=3000)
    else:
        source = device_source(args.device)

    if args.deep and not args.wav:
        raise ConfigError("--deep is offline only: a wideband decode costs seconds "
                          "per burst and would back up a live stream. Use it with --wav.")
    specs = default_specs(args.base, deep=args.deep)
    if args.modems:
        want = {m.strip() for m in args.modems.split(",") if m.strip()}
        specs = [s for s in specs if s.name in want]
    # Let a timed pass print its final capture summary on SIGTERM.
    stop = threading.Event()
    try:
        signal.signal(signal.SIGTERM, lambda signum, frame: stop.set())
    except ValueError:
        pass  # Outside the main thread the caller owns shutdown.
    try:
        with source:
            run_monitor(source, specs, window_s=args.window,
                        summary_every_s=args.summary_every, stop=stop)
    except AudioError as exc:
        print(f"creance: {exc}", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    # SUPPRESS so a subparser's default cannot clobber the global flag
    common.add_argument("-v", "--verbose", action="store_true",
                        default=argparse.SUPPRESS, help="more detail on stderr")

    p = argparse.ArgumentParser(
        prog="creance", parents=[common],
        description="Monitor HF signals from a live source or recording.")
    sub = p.add_subparsers(dest="command", metavar="COMMAND", required=True)
    description = ("Listen to one live audio source (rig input, KiwiSDR, "
                   "or WAV replay), fan it to every modem's receive-only "
                   "monitor in real time, and print a merged, "
                   "confidence-graded view of what is on the frequency.")
    sp = sub.add_parser("monitor", help=description, description=description,
                        parents=[common])
    where = sp.add_mutually_exclusive_group()
    where.add_argument("--device", default="USB Audio Device", metavar="NAME",
                       help="live rig audio input, by name (default "
                            "'USB Audio Device')")
    where.add_argument("--kiwi", metavar="HOST[:PORT]",
                       help="stream a remote KiwiSDR instead of a local rig")
    where.add_argument("--wav", metavar="FILE",
                       help="replay a recording (test/dev source only)")
    sp.add_argument("--freq", type=float, metavar="KHZ",
                    help="KiwiSDR dial frequency in kHz (with --kiwi)")
    sp.add_argument("--fast", action="store_true",
                    help="replay a --wav as fast as possible, not at real time")
    sp.add_argument("--deep", action="store_true",
                    help="run each modem's expensive decode too (kestrel's wideband "
                         "over). Offline only — requires --wav")
    sp.add_argument("--modems", metavar="A,B",
                    help="restrict to these monitors (default: all available)")
    sp.add_argument("--base", metavar="DIR",
                    help="source tree the runners resolve against "
                         "(default: the one creance is installed from)")
    sp.add_argument("--window", type=float, default=20.0, metavar="S",
                    help="activity window for the rolling summary (default 20)")
    sp.add_argument("--summary-every", type=float, default=10.0, metavar="S",
                    help="seconds of audio between summaries (default 10)")
    sp.set_defaults(func=cmd_monitor)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ModemError, OSError) as exc:
        print(f"creance: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("creance: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
