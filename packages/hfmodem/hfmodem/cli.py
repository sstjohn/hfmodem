# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""One command, several verbs.

    hfmodem inbox   [ID] [--save DIR]  list received mail or open a message
    hfmodem wl mail  [pactor|vara|ardop|rpr|data2g|mercury|aether|ion|ohf2800|modem73|sabir] [PEER]
                                        guided Winlink mail call; `wl mail list`
                                        and the other mail commands work here too
    hfmodem rp mail  [CALL|COMMAND]     show the RadioPost inbox and queue, or
                                        plan a call for personal and office mail
    hfmodem console  ...                the operator console
    hfmodem report   [NUMBER]           pack a contact that went wrong into one
                                        file for the developers; `report open
                                        FILE` checks and replays one
    hfmodem devices                     what sound cards this machine has
    hfmodem config   FILE               load a station file and print what it means
    hfmodem rig      FILE [--arm]       talk to the radio; --arm proves the PTT line
    hfmodem rig      FILE --preflight   measure the station before a session
    hfmodem rig      --wav FILE         estimate passband from recorded band noise
    hfmodem station  FILE               run the station; `station stop FILE` ends it
    hfmodem down     [FILE]             stop rig users and prove cleanup
    hfmodem mail                       read, write, plan and call for station mail
    hfmodem mail rehearse ...          a Winlink exchange over a station modem
    hfmodem pat      MODE GATEWAY       Winlink mail with Pat over one station modem
    hfmodem ale-list [ACTION ...]       the ALE monitoring list: who an address
                                        is, who uses a frequency, an agency's
                                        channels (fetched, and kept)
    hfmodem clock    [FILE] [--set]     check this computer's clock against WWV,
                                        and set it when told to
    hfmodem wwv      [FILE] [--wav F]   send a WWV-style time signal, or write
                                        it to a file
    hfmodem harrier  encode|decode      FT8, WSPR, JS8 and OHFD messages to WAV files and back
    hfmodem version
    hfmodem bbs serve --config FILE     share a board on macOS or Linux
    hfmodem bbs keys --config FILE      approve or remove SSH keys
    hfmodem bbs local --config FILE     open the shared BBS without a radio; `bbs doors`
                                        installs games, `bbs messages` manages mail

Every verb that can key a transmitter refuses unless the station file says
`transmit = true`.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from hfhost.config import ConfigError

from hfmodem import __version__
from hfmodem.core import ending


def _config(path: str):
    from hfmodem.core import config
    return config.load(path)


def cmd_devices(args) -> int:
    from hfmodem.core import devices
    try:
        devices.list_devices()
    except Exception as exc:                        # noqa: BLE001
        print(f"cannot enumerate audio devices: {exc}", file=sys.stderr)
        return 1
    return 0


def _ptt_verdict(port: str) -> str:
    """What a stat can prove about the keying line, without opening it —
    opening an RTS keying line asserts RTS, which is a key-down. Report
    rather than refuse: the refusal lives at the arm gate."""
    from hfmodem.core.ptt import PttError, require_char_device
    try:
        require_char_device(port)
    except PttError as exc:
        return str(exc).removeprefix(f"PTT port {port}").lstrip(" :") or str(exc)
    return "a character device"


def cmd_down(args) -> int:
    from hfmodem.core import down
    from hfmodem.station import client
    return down.run(args.file, client, prove_only=args.prove_only)


def cmd_clock(args) -> int:
    from hfmodem.melierax import clock
    return clock.run(args)


def cmd_wwv(args) -> int:
    from hfmodem.melierax import station_runtime
    return station_runtime.run(args)


def cmd_harrier(args) -> int:
    from hfmodem.harrier import command
    return command.run(args)


def cmd_config(args) -> int:
    from hfmodem.winlink import sid_line

    cfg = _config(args.file)
    st, rig, audio = cfg.station, cfg.rig, cfg.audio
    print(f"station    {st.mycall or '(no callsign)'} {st.grid}")
    print(f"winlink    announcing as {sid_line(st.client_sid)}")
    print(f"control    {cfg.control.value}")
    print(f"rules      {cfg.profile.name}"
          + (f" ({cfg.profile.licence.value})" if hasattr(cfg.profile, "licence") else "")
          + (f" — {cfg.profile.because}" if hasattr(cfg.profile, "because") else ""))
    print(f"transmit   {'enabled' if st.transmit else 'DISABLED'}")
    print(f"rig        {rig.model} via {rig.cat} at {rig.host}:{rig.port}")
    print(f"centre     {rig.centre_hz / 1e6:.6f} MHz  ->  dial {rig.dial_hz / 1e6:.6f} MHz")
    where = (f"{rig.ptt.port} ({_ptt_verdict(rig.ptt.port)})" if rig.ptt.port
             else "(unset)")
    print(f"ptt        {rig.ptt.backend} on {where}, settle {rig.ptt.settle_s} s")
    print(f"audio      in {audio.input or '(unset)'} / out {audio.output or '(unset)'}"
          f" @ {audio.rate} Hz, gain {audio.input_gain}, tx drive {audio.tx_drive}")
    enabled = [n for n, p in cfg.protocols.items() if p.enabled]
    print(f"protocols  {', '.join(enabled) if enabled else '(none enabled)'}")
    print(f"listens    {'yes — this station is automatically controlled' if cfg.listens else 'no'}")
    return 0


def cmd_rig(args) -> int:
    if getattr(args, 'wav', None):
        from hfmodem.core.passband import measure
        if args.arm or args.preflight:
            raise ConfigError('--wav is offline. Omit --arm and --preflight.')
        try:
            for drop, (lo, hi) in measure(args.wav).items():
                print(f'-{drop} dB  {lo:.0f}–{hi:.0f} Hz  width {hi-lo:.0f} Hz  centre {(lo+hi)/2:.0f} Hz')
        except (OSError, ValueError, EOFError) as error:
            raise ConfigError(f'{args.wav}: {error}') from error
        return 0

    from hfmodem.core import claim
    from hfmodem.core.rigs import CAT_BACKENDS

    cfg = _config(args.file)
    if (args.arm or args.preflight) and not cfg.station.transmit:
        what = ("proving the PTT line" if args.arm
                else "measuring what the rig does when it is keyed")
        print(f"transmit = false in this station file: {what} would "
              "key the radio, so it is refused. Set it deliberately.",
              file=sys.stderr)
        return 2

    if (args.arm or args.preflight) and cfg.rig.ptt.backend == "rts" and not cfg.rig.ptt.port:
        print("[rig.ptt] port is unset; nothing to key.", file=sys.stderr)
        return 2

    if os.environ.get("RIG_CLAIMED"):
        # A launcher's claim_run (onair.sh preflight): the claim is its, on fd 9.
        claim.received(launch=True).opened()
        return _claimed_rig(args, cfg)

    descriptor = claim.acquire("tool", "rig-preflight" if args.preflight else "rig",
        devices=claim.Devices(cat_port=cfg.resolved_profile.get("cat_port"),
            ptt_port=cfg.rig.ptt.port if cfg.rig.ptt.backend == "rts" and (args.arm or args.preflight) else None,
            capture=cfg.audio.input if args.preflight else None,
            playback=cfg.audio.output if args.preflight else None, cat=CAT_BACKENDS[cfg.rig.cat]))
    args._rig_claim = descriptor
    try:
        result = _claimed_rig(args, cfg)
    except BaseException:
        claim.close(descriptor)
        raise
    else:
        claim.release(descriptor)
        return result


def _claimed_rig(args, cfg) -> int:
    from hfmodem.core import keying
    from hfmodem.core.ptt import PttError
    from hfmodem.core.rig import Rig, RigError, unkey_on_signal
    from hfmodem.station.process import cat_driver

    if args.preflight:
        from hfmodem.station import preflight
        return preflight.run(cfg, **({"claim_fd": getattr(args, "_rig_claim", 9)}
                                    if cfg.rig.ptt.backend == "cat" else {}))

    cat = cat_driver(cfg)
    if cfg.rig.ptt.backend == "cat":
        cat.claim_fd = getattr(args, "_rig_claim", 9)
    line = (cat.keying_line() if cfg.rig.ptt.backend == "cat" else
            keying.line(cfg)) if args.arm else None

    rig = Rig(model=cfg.rig.model, cat=cat, ptt=line, profile=cfg.profile,
              control=cfg.control, mycall=cfg.station.mycall,
              transmit=cfg.station.transmit if args.arm else False, max_key_s=cfg.rig.max_key_s)
    with unkey_on_signal(lambda: rig):
        try:
            if line is not None:
                line.open()
            print(rig.arm(prove_ptt=args.arm and cfg.rig.ptt.backend != "vox"))
        except (RigError, PttError) as exc:
            print(f"arm failed: {exc}", file=sys.stderr)
            return 1
        finally:
            rig.close()
    return 0


def cmd_station(args) -> int:
    from hfmodem.station.process import Station
    from hfmodem.station.service import BindConflict, Service
    from hfmodem.station import wire
    from hfmodem.core.rig import RigError
    from hfmodem.core.audio import AudioError
    from hfmodem.core.config import STATION_ENV, with_recognition

    args.file = args.file or Path(os.environ.get(STATION_ENV, "station.toml"))
    if str(args.file) == "stop":
        from hfmodem.station.client import ClientError, connect
        path = args.target or os.environ.get(STATION_ENV, "station.toml")
        try:
            client = connect(path)
            client.command("shutdown", wait=True, timeout=45)
            return 0
        except ClientError as exc:
            print(str(exc), file=sys.stderr)
            return exc.exit_code
    if args.target is not None:
        raise ConfigError("station accepts one file; use station stop [FILE]")
    try:
        service = Service(args.file)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{args.file}: {exc}") from exc
    try:
        service.bind()
    except BindConflict as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    reports = None
    try:
        cfg = with_recognition(_config(service.station_file), args)
        from hfmodem.kestrel.host import table_bank
        table_bank.start(path=service.station_file, cfg=cfg)
        from hfmodem.core.recording import resolve_recording
        selected = resolve_recording(args.recording, config=cfg,
                                     no_record=args.no_record, record=args.record)
        print(f'Recording: {selected.policy} ({selected.source})')
        if args.record is not None:
            from dataclasses import replace
            cfg = replace(cfg, audio=replace(cfg.audio, capture_dir=str(args.record)))
        from hfmodem.operator import bootstrap
        desk = bootstrap.face()
        if desk is not None:
            # What the page reads, and the commands it starts, are for this station's file and data.
            os.environ[STATION_ENV] = str(service.station_file)
            bootstrap.environment(desk.source_root, desk.installed)
            desk.mount(service, desk.data_root, cfg)
        station = Station(cfg, station_file=service.station_file, recording_selection=selected)
        if not args.preflight and any(p.enabled for name, p in cfg.protocols.items() if name in ('vara', 'pactor')):
            from hfmodem.station.pskreporter import reporter
            reports = reporter(cfg, args.pskreporter)
        if reports is not None:
            from hfmodem.station.overheard import Overheard
            station.overheard = Overheard(reports.offer)
        station.rx_width_choice = getattr(args, "rx_width", None)
        station.rf_gain_choice = getattr(args, 'rf_gain', None)
        station.service = service
        service.station = station
        return station.run(detach=args.detach, preflight=args.preflight)
    except (RigError, AudioError) as exc:
        print(f"the radio is not usable: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return wire.EXIT_LAUNCH_FAILED
    finally:
        service.close()
        if reports is not None:
            reports.close()


def cmd_mail(args) -> int:
    from hfmodem.station import mail
    return mail.run(args)


def cmd_ale_list(args) -> int:
    from hfmodem.bateleur.ale import directory as D
    try:
        d = D.load(args.source or None, refresh=args.refresh or args.action == "fetch")
    except OSError as exc:
        print(f"cannot load the ALE list from {args.source or D.DEFAULT_URL}: {exc}",
              file=sys.stderr)
        return 1
    what = " ".join(args.args)
    if args.action in ("summary", "fetch"):
        print(d.summary())
        return 0
    if args.action == "who":
        if not args.args:
            print("ale-list who ADDRESS ...", file=sys.stderr)
            return 2
        for a in args.args:
            hits = d.who(a)
            print(f"{a.upper()}: " + ("not listed" if not hits else ""))
            for e in hits:
                print(f"  {e}" + (f"  [{e.source}]" if len(set(x.source for x in hits)) > 1 else ""))
        return 0
    if args.action == "freq":
        for f in args.args:
            k = float(f)
            k = k / 1000 if k > 100_000 else k            # Hz or kHz
            hits = d.at(k, args.tolerance)
            print(f"{k:.1f} kHz: " + ("not listed" if not hits else ""))
            for ag, fk, note in hits:
                print(f"  {fk:.1f}  {ag.name}" + (f"  ({note})" if note else ""))
        return 0
    if args.action == "agency":
        for ag in d.agency(what):
            print(f"{ag.name}: {len(ag.freqs)} frequencies")
            for n in ag.notes:
                print(f"  {n}")
        for e in d.stations_of(what)[:200]:
            print(f"  station {e}")
        return 0
    if args.action == "channels":
        # As [protocols.ale] channels takes them: dial frequencies in Hz.
        ags = d.agency(what)
        if not ags:
            print(f"no agency matches {what!r}", file=sys.stderr)
            return 1
        for ag in ags:
            hz = sorted({int(round(f * 1000)) for f, _ in ag.freqs})
            print(f"# {ag.name}")
            print(f"channels = [{', '.join(str(h) for h in hz)}]")
        return 0
    if args.action == "acronym":
        for a in args.args:
            print(f"{a}: {d.expand(a) or 'not listed'}")
        return 0
    print(f"unknown action {args.action!r}", file=sys.stderr)
    return 2


def cmd_version(args) -> int:
    from importlib.util import find_spec
    print(__version__)
    # The kernel is admitted against NumPy on first use; `version` imports no numerics.
    print('native: built (admitted against NumPy on first use)' if find_spec('hfmodem.core._dsp')
          else 'native: no (extension not built)')
    return 0


def cmd_bbs(argv: list[str]) -> int:
    """Keep the offline BBS entrance independent of station/hardware claims."""
    if argv and argv[0] in ('serve', 'keys'):
        from hfmodem.bbs.shared import main as shared_main
        return shared_main(argv)
    if argv[:1] == ['local']:
        from hfmodem.bbs.frontends.local import main as local_main
        return local_main(argv[1:])
    if argv[:1] == ['doors']:
        from hfmodem.bbs.install import main as install_main
        return install_main(argv[1:])
    if argv[:1] == ['messages']:
        from hfmodem.bbs.message_admin import main as messages_main
        return messages_main(argv[1:])
    parser = argparse.ArgumentParser(prog='hfmodem bbs')
    parser.add_argument('command', choices=['local', 'doors', 'messages', 'serve', 'keys'], help='local terminal or BBS administration')
    parser.parse_args(argv)
    return 2


def cmd_report(argv: list[str]) -> int:
    from hfmodem.operator.report.command import main as report_main
    return report_main(argv)


def _console(argv):
    from hfmodem.operator import bootstrap
    return bootstrap.console(argv)


MAIL_ACTIONS = ('read', 'new', 'out', 'book', 'box', 'reply', 'forward', 'save', 'retry', 'withdraw', 'held', 'internet', 'lx', 'plan', 'call')


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hfmodem", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="verb", required=True)

    bbs = sub.add_parser('bbs', help='shared BBS: local terminal and door administration', add_help=False)
    bbs.add_argument('args', nargs=argparse.REMAINDER)
    bbs.set_defaults(fn=lambda args: cmd_bbs(args.args))

    console = sub.add_parser('console', help='operator console: setup, peers, calls and monitors', add_help=False)
    console.add_argument('args', nargs=argparse.REMAINDER)
    console.set_defaults(fn=lambda args: _console(args.args))
    for short, text in (('inbox', 'list received mail or read a message from either system'),
                        ('wl', 'Winlink mail: a guided call, and the commands that write and read it'),
                        ('rp', 'RadioPost mail, gateways and account')):
        system = sub.add_parser(short, help=text, add_help=False)
        system.add_argument('args', nargs=argparse.REMAINDER)
        system.set_defaults(fn=lambda args: _console([args.verb, *args.args]))

    report = sub.add_parser('report', help='pack a contact that went wrong into one file for the developers',
                            add_help=False)
    report.add_argument('args', nargs=argparse.REMAINDER)
    report.set_defaults(fn=lambda args: cmd_report(args.args))

    pat = sub.add_parser('pat', help='Winlink mail with Pat over one owned station modem')
    pat.add_argument('protocol', choices=('pactor', 'vara', 'ardop', 'mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73'))
    pat.add_argument('gateway')
    pat.add_argument('--station', type=Path)
    pat.add_argument('--mbox', type=Path, required=True)
    pat.add_argument('--pat-bin', type=Path, default=Path('pat'))
    pat.set_defaults(fn=lambda args: __import__('hfmodem.operator.pat', fromlist=['run']).run(args))

    sub.add_parser("devices", help="list sound cards").set_defaults(fn=cmd_devices)

    d = sub.add_parser("down", help="stop rig users and prove cleanup")
    d.add_argument("file", type=Path, nargs="?")
    d.add_argument("--prove-only", action="store_true",
                   help="stop nothing: take the free rig claim, unkey and read the transmitter back")
    d.set_defaults(fn=cmd_down)

    k = sub.add_parser("clock", help="check or set this computer's clock from WWV or WWVH")
    k.add_argument("file", type=Path, nargs="?",
                   help="station file, for its audio input and grid (default: $HFMODEM_STATION)")
    k.add_argument("--set", action="store_true", help="set the clock; without it, only report")
    k.add_argument("--rtc", metavar="DEVICE",
                   help="battery clock to save the time in (default on the X6100 itself: /dev/rtc1)")
    k.add_argument("--device", help="audio input, by name, in place of the station file's")
    k.add_argument("--channels", type=int, help="input channels to open; the first is read")
    k.add_argument("--grid", help="your locator, to take off the signal's travel time")
    k.add_argument("--delay-ms", type=float, default=0.0,
                   help="how late the radio's audio reaches the computer")
    k.add_argument("--minutes", type=float, default=15.0, help="give up after this long")
    k.add_argument("--wav", type=Path, help="read a recording and print what it says; sets nothing")
    k.set_defaults(fn=cmd_clock)

    w = sub.add_parser("wwv", help="send a WWV-style time signal, set by this computer's clock")
    w.add_argument("file", nargs="?", type=Path, help="station file (default $HFMODEM_STATION)")
    w.add_argument("--freq", type=float, metavar="KHZ",
                   help="USB dial frequency; the carrier is 1.5 kHz above it (default: where the dial is)")
    w.add_argument("--minutes", type=float, default=5.0, help="how long to send")
    w.add_argument("--wav", type=Path, help="write the audio here and key nothing")
    w.set_defaults(fn=cmd_wwv)

    h = sub.add_parser("harrier", help="FT8, WSPR, JS8 and OHFD messages to WAV files and back")
    verbs = h.add_subparsers(dest="action", required=True)
    enc = verbs.add_parser("encode", help="write one slot with a message in it, and a JSON beside it")
    enc.add_argument("--mode", choices=("ft8", "wspr", "js8", "ohfd"), required=True)
    enc.add_argument("--message", metavar="TEXT", help="the message to pack")
    enc.add_argument("--bits", metavar="HEX",
                     help="the packed message as a number; with --message, they must agree")
    enc.add_argument("--freq", type=float, metavar="HZ",
                     help="audio frequency: the lowest tone, or the middle of WSPR's four "
                          "(default 1500, or 2600 for OHFD)")
    enc.add_argument("--start-offset", type=float, default=0.0, metavar="S",
                     help="seconds the transmission starts after its usual place in the slot")
    enc.add_argument("--rate", type=int, default=12000)
    enc.add_argument("--call", default="", help="JS8: the callsign that sends it")
    enc.add_argument("--grid", default="", help="JS8: that station's locator")
    enc.add_argument("--out", type=Path, required=True, metavar="WAV")
    dec = verbs.add_parser("decode", help="read a slot from a WAV and list what was heard")
    dec.add_argument("--mode", choices=("ft8", "wspr", "js8", "ohfd"), required=True)
    dec.add_argument("wav", type=Path)
    dec.add_argument("--slot-start", type=float, default=0.0, metavar="S",
                     help="where the slot begins in the file, in seconds")
    dec.add_argument("--out", type=Path, metavar="JSON", help="default: standard output")
    for verb in (enc, dec):
        verb.add_argument("--speed", choices=("slow", "normal", "fast", "turbo", "ultra", "30", "60", "120"),
                          help="JS8: how fast, slow to ultra (default normal); OHFD: 30, 60 or 120 "
                               "seconds (default 60), and decoding reads all three")
    h.set_defaults(fn=cmd_harrier)

    c = sub.add_parser("config", help="load a station file and print what it means")
    c.add_argument("file", type=Path)
    c.set_defaults(fn=cmd_config)

    r = sub.add_parser("rig", help="talk to the radio")
    source = r.add_mutually_exclusive_group(required=True)
    source.add_argument("file", type=Path, nargs="?")
    source.add_argument("--wav", type=Path, help="estimate passband from recorded band noise offline")
    r.add_argument("--arm", action="store_true",
                   help="prove the PTT line — keys the radio for ~0.2 s with no "
                        "modulation, so nothing identifiable (or audible) goes out")
    r.add_argument("--preflight", action="store_true",
                   help="measure the station: capture levels, lost samples, the ADC/DAC "
                        "offset, PTT actuation and T/R recovery. Keys with no "
                        "modulation, so nothing goes into the antenna")
    r.set_defaults(fn=cmd_rig)

    s = sub.add_parser("station", help="run the station")
    s.add_argument("file", type=Path, nargs="?")
    s.add_argument("target", type=Path, nargs="?")
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(s)
    s.add_argument('--record', type=Path, help='select everything and its destination')
    s.add_argument('--no-record', action='store_true', help='select off')
    mode = s.add_mutually_exclusive_group()
    mode.add_argument("--detach", action="store_true", help="serve in observing mode")
    mode.add_argument("--preflight", action="store_true", help="own, measure and release the station")
    from hfmodem.station.pskreporter import add_choice
    add_choice(s)
    from hfmodem.core.config import add_recognition
    add_recognition(s, upgrade=False)
    from hfmodem.core import rfgain
    rfgain.add_choice(s)
    from hfmodem.core import rxwidth
    rxwidth.add_choice(s)
    s.set_defaults(fn=cmd_station)

    mail = sub.add_parser('mail', help='station mail and Winlink rehearsal')
    actions = mail.add_subparsers(dest='action')
    mail.set_defaults(fn=lambda args: _console(['mail']))
    for verb in MAIL_ACTIONS:
        command = actions.add_parser(verb, add_help=False)
        command.add_argument('args', nargs=argparse.REMAINDER)
        command.set_defaults(fn=lambda args: _console(['mail', args.action, *args.args]))
    m = actions.add_parser(
        "rehearse",
        help="run a Winlink B2F exchange over one of this station's modems",
        description="Rehearse a mail exchange over the chosen modem's own "
                    "byte path — everything but the RF — and print the "
                    "on-air command that carries the same exchange to the "
                    "rig. This verb itself cannot key a transmitter.")
    m.add_argument("--gateway", required=True, help="the RMS callsign to work")
    m.add_argument("--protocol", required=True,
                   choices=["pactor", "ardop", "vara"])
    m.add_argument("--mycall", required=True)
    m.add_argument("--freq", type=int, default=0,
                   help="published channel centre Hz (Winlink lists centres; "
                        "the dial is 1500 below)")
    m.add_argument("--bandwidth", type=int, default=500,
                   help="ARDOP channel bandwidth Hz — it belongs to the channel "
                        "like the centre does, and the printed on-air command "
                        "carries it (default 500)")
    m.add_argument("--send", action="append", metavar="FILE",
                   help="a message to send: a rendered .b2f message, or a "
                        "body file with --to (repeatable)")
    m.add_argument("--to", default="", help="recipient for a --send body file")
    m.add_argument("--subject", default="", help="subject for a --send body file")
    m.add_argument("--fetch", action="store_true",
                   help="collect waiting mail (the rehearsal gateway holds one)")
    m.add_argument("--password", default="",
                   help="Winlink secure-login password for the ;PQ: challenge. "
                        "Spelled out here it is in this process's argv, which "
                        "every `ps` can read: prefer --password-file or "
                        "$WINLINK_PASSWORD")
    m.add_argument("--password-file", default="",
                   help="read the ;PQ: password from this file instead, so it "
                        "never reaches argv (default: $WINLINK_PASSWORD)")
    m.add_argument("--sid", default="",
                   help="the client type this station announces: the name and "
                        "version half of the B2F SID, no brackets and no "
                        "capability letters. Defaults to [station] client_sid")
    m.add_argument("--out", default="logs/mail",
                   help="where received messages are written")
    add_recognition(m, upgrade=False)
    m.set_defaults(fn=cmd_mail)

    al = sub.add_parser(
        "ale-list", help="the ALE monitoring list: addresses, frequencies, agencies",
        description="Read the ALE monitoring community's list (by default "
                    "ominous-valve.com/ale-list.txt, fetched and kept in "
                    "~/.cache/hfmodem) and answer from it.")
    al.add_argument("action", nargs="?", default="summary",
                    choices=["summary", "fetch", "who", "freq", "agency", "channels", "acronym"],
                    help="summary; fetch (again); who ADDRESS...; freq KHZ...; agency TEXT; "
                         "channels AGENCY (as [protocols.ale] channels); acronym WORD...")
    al.add_argument("args", nargs="*")
    al.add_argument("--source", action="append", default=None,
                    help="a URL or file to read instead of the default list; "
                         "repeat it to merge several (the ale-list text, or CSV "
                         "rows kind,key,agency,description)")
    al.add_argument("--refresh", action="store_true", help="fetch it again")
    al.add_argument("--tolerance", type=float, default=0.5, help="kHz, for freq")
    al.set_defaults(fn=cmd_ale_list)

    sub.add_parser("version").set_defaults(fn=cmd_version)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == "nt":
        from hfmodem.core.winconsole import utf8_console
        utf8_console()
    if argv == ['version']:
        return cmd_version(None)
    if argv[:1] == ['bbs']:
        return cmd_bbs(argv[1:])
    if argv[:1] == ['report']:
        return cmd_report(argv[1:])
    argv = ending.respelled(argv)
    if argv and argv[0] in ('console', 'inbox', 'wl', 'rp', 'pat', 'station', 'mail'):
        from hfmodem.core.childproc import load_single_threaded
        load_single_threaded()
    if argv[:1] == ['console']:
        return _console(argv[1:])
    if argv[:1] == ['mail'] and argv[1:]:
        if argv[1].startswith('-') and argv[1] not in ('--help', '-h'):
            argv.insert(1, 'rehearse')
        elif argv[1] in MAIL_ACTIONS:
            return _console(argv)
    if argv and argv[0] in ('inbox', 'wl', 'rp'):
        return _console(argv)
    from hfmodem.core.claim import ClaimBusy, ClaimError

    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except ConfigError as exc:
        # The station file is the operator's, and every one of these errors names
        # the key it is about. A traceback over the top of that says the tool
        # broke rather than the file.
        print(exc, file=sys.stderr)
        return 2
    except ClaimError as exc:
        from hfmodem.station.wire import EXIT_CLAIMED
        print(f"hfmodem {argv[0]}: {exc}", file=sys.stderr)
        return EXIT_CLAIMED if isinstance(exc, ClaimBusy) else 1


if __name__ == "__main__":
    raise SystemExit(main())
