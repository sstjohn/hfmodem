# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Entry point for besra's ARDOP host server (``besra-modem``).

Runs the two-socket host interface over a `ModemCore`:

  * ``--modem loopback`` (default) — the dialect face, no waveform;
  * ``--modem besra`` — the real PHY+ARQ `BesraModem` joined to a radioless echo
    peer, so a client (Pat, Winlink Express) can dial it end to end with no radio;
  * ``--radio ft891 --serial … --audio-in … --audio-out …`` — the real modem on a
    real rig: PTT/CAT over hamlib and audio over the sound card, so a client can
    connect to a live ARDOP station or RMS gateway.

With ``--call GATEWAY`` and mail flags it is the whole station instead: no host
ports, the modem's own observer feeds a Winlink B2F session (`station.mail`'s
`ArdopMail`), and the process connects, runs the exchange, disconnects and
exits. Same flags as ``shrike.onair`` — one shape for mail on the air.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
import sys
from pathlib import Path

from . import protocol as P
from ...core.dialcheck import hold_dial
from ...core.rigs import RIGS
from .modem_core import LoopbackModem
from .server import HostServer
from ...core import band, config, console, cwid, goodbye, identification, levels, posix, rates
from ...core.ptt import arming_refusal
from ...core.paths import installed_data
from ...winlink import CLIENT_SID, MAIL_LIMIT_HELP, MAIL_LIMIT_S, mail_seconds

log = logging.getLogger(__name__)

#: What a mail run says beside the host's terse Burst lines. No mail moves until
#: the offer is settled, which looks like a stall to someone watching.
BURST_SELECTION = {
    "BURST-SELECTION PROBING": "Waiting to learn whether the gateway has Burst, the faster "
                               "ARDOP mode. The first two offers take about 20 seconds.",
    "BURST-SELECTION NOT ANSWERED": "Continuing with standard ARDOP.",
    "BURST-SELECTION BURST": "The gateway has Burst; mail will use it.",
}
KNOWN_BURST = "This gateway has used Burst with us before; offering it now."


def record_dir() -> Path:
    return Path(os.environ.get("HFMODEM_DATA_DIR") or installed_data()) / "logs" / "onair"


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="besra ARDOP host server", allow_abbrev=False)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default loopback; ardopcf defaults to 0.0.0.0)")
    ap.add_argument("--control-port", type=int, default=P.DEFAULT_CONTROL_PORT,
                    help=f"command port (default {P.DEFAULT_CONTROL_PORT}; data port is +1)")
    ap.add_argument("--data-port", type=int, default=None,
                    help="data port (default: control-port + 1)")
    ap.add_argument("--bandwidth", type=int, default=500,
                    choices=(200, 500, 1000, 2000, 2400),
                    help="session bandwidth (Hz); 2400 is 2000 with wider Burst")
    config.add_recognition(ap, upgrade=False)
    ap.add_argument("--burst", action=argparse.BooleanOptionalAction, default=True,
                    help="offer and answer ARDOP Burst (default: on)")
    ap.add_argument("--modem", choices=("loopback", "besra"), default="loopback",
                    help="loopback: the dialect face, no waveform. besra: the real "
                         "PHY+ARQ modem + a radioless echo peer.")
    ap.add_argument("--peer-call", default="BESRA-1",
                    help="the echo peer's callsign to ARQCALL (--modem besra)")

    rg = ap.add_argument_group("real radio (overrides --modem)")
    rg.add_argument("--radio", choices=tuple(RIGS),
                    help="drive this rig: audio over the sound card, PTT/CAT over hamlib")
    rg.add_argument("--serial", help="rig CAT serial device (e.g. /dev/ttyUSB0)")
    rg.add_argument("--rigctl", default="rigctl",
                    help="hamlib rigctl to drive (default: on PATH; pass a full path "
                         "for a from-source build)")
    rg.add_argument("--ptt-device", metavar="DEV",
                    help="serial line whose RTS is the PTT")
    rg.add_argument("--line-ptt", action="store_true",
                    help="required with --radio: key --ptt-device directly and "
                         "leave hamlib to tune, with daemon ptt_type=None")
    rg.add_argument("--rigctld", metavar="HOST:PORT",
                    help="drive a shared rigctld (netrigctl) instead of opening the CAT "
                         "port directly — the station rule; e.g. localhost:4532")
    rg.add_argument("--audio-in", help="capture (receiver) audio device")
    rg.add_argument("--audio-out", help="playback (transmit) audio device")
    rg.add_argument("--tx-drive", type=float, default=None,
                    help="soundcard peak for TX (0..1); the audio level sets RF "
                         "power on a data interface. Raise against a watched "
                         "meter. Defaults to [audio] tx_drive from the station "
                         f"file named by {config.STATION_ENV}, else "
                         f"{levels.TX_DRIVE}")
    rg.add_argument("--dial", type=int, help="set the rig dial frequency (Hz) at startup")
    rg.add_argument("--channel", type=int,
                    help="tune to this channel CENTRE (Hz); dial = centre − 1500")
    rg.add_argument("--list-audio", action="store_true", help="list audio devices and exit")
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(rg)
    rg.add_argument('--run-dir', type=Path, default=record_dir(), help='audio and transcript destination')
    rg.add_argument('--record', type=Path, default=None, help='select everything and its destination')
    rg.add_argument('--no-record', action='store_true', help='select off')


    mg = ap.add_argument_group(
        "winlink mail (one exchange over the live link, then exit)")
    mg.add_argument("--call", metavar="CALLSIGN",
                    help="connect to this gateway and run the attached mail "
                         "exchange instead of serving the host ports")
    mg.add_argument("--burst-only", action="store_true",
                    help="exchange mail only over Burst. Close the link if Burst is unavailable.")
    mg.add_argument("--burst-call", action="store_true",
                    help="open with a Burst call and no legacy ARDOP connection. Default: the usual call, "
                         "with Burst offered once linked")
    mg.add_argument("--try-burst-more", action="store_true",
                    help="offer Burst up to five times on this call")
    mg.add_argument("--transmit", action="store_true",
                    help="ARM the rig for a --call mail run (licensed op only); "
                         "without it a --radio mail run refuses to start. The "
                         "server modes are unaffected — there a host client "
                         "initiates, not this process.")
    mg.add_argument("--mycall", help="our digital callsign (required with --call)")
    mg.add_argument("--idcall", help="CW station callsign for --call, independent of --mycall; "
                    "default: IDCALL, [station] idcall, then --mycall")
    mg.add_argument("--cwid-optional", action="store_true",
                    help="skip the closing CW ID only when digital and CW callsigns are equal")
    mg.add_argument("--mail-send", action="append", metavar="FILE",
                    help="Winlink mail: a rendered .b2f message, or a body file "
                         "with --mail-to (repeatable)")
    from hfmodem.winlink.receive import add_receive_argument
    add_receive_argument(mg)
    mg.add_argument("--mail-fetch", action="store_true",
                    help="Winlink mail: collect whatever the gateway holds")
    mg.add_argument("--mail-to", default="",
                    help="recipient for a --mail-send body file")
    mg.add_argument("--mail-subject", default="")
    mg.add_argument("--mail-password", default="",
                    help=f"secure-login answer to the gateway's ;PQ: challenge. "
                         f"Spelled out here it is in this process's argv, which "
                         f"every `ps` can read: prefer --mail-password-file or "
                         f"${config.PASSWORD_ENV}")
    mg.add_argument("--mail-password-file", default="",
                    help="read the ;PQ: answer from this file instead, so it "
                         "never reaches argv (default: "
                         f"${config.PASSWORD_ENV})")
    mg.add_argument("--mail-sid", default="",
                    help="the client type this station announces: the name and "
                         "version half of the B2F SID, no brackets and no "
                         "capability letters. Defaults to [station] client_sid "
                         f"from the station file named by {config.STATION_ENV}, "
                         f"else {CLIENT_SID}")
    mg.add_argument("--mail-out", default="logs/mail",
                    help="where received messages are written")
    mg.add_argument("--mail-timeout", type=mail_seconds, default=MAIL_LIMIT_S,
                    help=MAIL_LIMIT_HELP)

    ap.add_argument("--quiet", action="store_true")
    return ap


@console.off_thread
def main() -> int:
    if os.name == 'nt':
        from ...core.winconsole import utf8_console
        utf8_console()
    ap = parser()
    args = ap.parse_args()
    if args.try_burst_more and not (args.call and args.burst and args.bandwidth >= 500
                               and (args.radio or args.modem == "besra")):
        print("--try-burst-more needs --call, Burst enabled, 500 Hz or wider and --radio or --modem besra",
              file=sys.stderr)
        return 2
    if args.burst_only and not (args.call and args.burst and args.bandwidth >= 500
                                and (args.radio or args.modem == "besra")):
        ap.error("--burst-only needs --call, Burst enabled, 500 Hz or wider and --radio or --modem besra")
    if args.burst_call and not (args.call and args.burst and args.bandwidth >= 500
                                and (args.radio or args.modem == "besra")):
        ap.error("--burst-call needs --call, Burst enabled, 500 Hz or wider and --radio or --modem besra")
    if args.burst_call and (args.burst_only or args.try_burst_more):
        ap.error("--burst-call sends no offers; leave out --burst-only and --try-burst-more")
    if args.bandwidth == 2400 and not (args.burst and (args.radio or args.modem == "besra")):
        ap.error("--bandwidth 2400 requires a besra modem with Burst on")
    from hfmodem.core.recording import resolve_recording
    try:
        selected = resolve_recording(args.recording, no_record=args.no_record, record=args.record,
                                     report=lambda message: print(message, file=sys.stderr))
    except ValueError as exc:
        ap.error(str(exc))
    print(f'Recording: {selected.policy} ({selected.source})', file=sys.stderr)
    args.recording_selection = selected
    args.run_dir = args.record if args.record is not None else args.run_dir
    args.mail_password = config.mail_password(args.mail_password, args.mail_password_file)

    if args.list_audio:
        from ...core.devices import list_devices
        list_devices()
        return 0

    if (args.mail_send or args.mail_fetch) and not args.call:
        ap.error("--mail-send/--mail-fetch need --call GATEWAY")
    if args.line_ptt and not args.ptt_device:
        ap.error("--line-ptt needs --ptt-device DEV — the line to key")
    if args.call:
        if not args.mycall:
            ap.error("--call needs --mycall")
        try:
            identity = identification.resolve(args.mycall, args.idcall)
        except ValueError as exc:
            ap.error(str(exc))
        identity.announce(optional=args.cwid_optional)
        if not args.mail_send and not args.mail_fetch:
            ap.error("--call: nothing to do — give --mail-send FILE, "
                     "--mail-fetch, or both")
        # A --call run initiates on its own — unlike the server modes, where a
        # host client keys through us — so arming it is an explicit act, the
        # same rule every other keying tool at this station follows.
        if args.radio and not args.transmit:
            ap.error("--call with --radio keys the transmitter; pass --transmit")
        # Load every outbound message now, while a bad path or a body file with
        # no --mail-to costs a usage line — not after the radio link is up,
        # where the same mistake used to come back as a traceback with the rig
        # already tuned.
        from ...winlink import load_outbound
        from ...winlink.message import MessageError
        for p in args.mail_send or []:
            try:
                load_outbound(p, args.mycall, to=args.mail_to,
                              subject=args.mail_subject)
            except (OSError, MessageError) as e:
                ap.error(f"--mail-send {p}: {e}")

    if args.radio and (args.serial or args.rigctld) and (
            refusal := arming_refusal(args.ptt_device)):
        ap.error(refusal)

    if args.radio and (args.serial or args.rigctld) and not args.line_ptt:
        ap.error("--radio requires --line-ptt: hamlib may tune but may not key")

    if not args.call:
        return _serve(args)
    # A Burst transmission can last 23 s, and the link closes behind it.
    seconds = goodbye.LONGEST_S if args.burst else goodbye.SECONDS
    with goodbye.flight(seconds, goodbye.CLEANUP_S + cwid.duration(identity.cw_call)) as args.leaving:
        return _serve(args, identity)


def _serve(args, identity=None) -> int:
    link = None
    if args.radio:
        from ...core.claim import ClaimError, received
        try:
            admission = received(launch=True)
        except ClaimError as exc:
            print(f"CLAIM NOT ADMITTED: {exc}", flush=True)
            return 2
        try:
            modem, link = _radio_modem(args, descriptor=admission.claim)
            admission.opened()
        finally:
            admission.failed()
    elif args.modem == "besra":
        from ..sim.echo import besra_with_echo_peer
        modem = besra_with_echo_peer(args.peer_call, bandwidth=args.bandwidth, burst=args.burst)
        _burst_settings(modem, args)
    else:
        modem = LoopbackModem(bandwidth=args.bandwidth)

    identified = False
    id_owed = (args.call and args.transmit and link is not None
               and identity.closing_required("ardop", optional=args.cwid_optional))
    try:
        rig = getattr(link, 'rig', None)
        if (asked := getattr(rig, 'asked_hz', None)) is not None:
            hold_dial(asked, rig.get_freq, rig.qsy, error=SystemExit)
        if args.call:
            if not args.radio:
                # kestrel_connect prints the same banner for its --dry-run: a
                # radioless mail run's log is otherwise line-for-line what a
                # real on-air failure prints, and that log is what an
                # operator carries back as the finding.
                print(f"  DRY RUN — no radio attached (--modem {args.modem}), "
                      "nothing keyed", flush=True)
            code = _run_mail(args, modem)
            identified = True
            named = getattr(modem, 'ended_calling', False) and not identity.separate
            if id_owed and link.key_attempted and not named:
                _identify(link, identity.cw_call, args.bandwidth)
            return code
        server = HostServer(
            modem, host=args.host, control_port=args.control_port,
            data_port=args.data_port, quiet=args.quiet,
        )
        server.serve_forever()
        return 0
    finally:
        unwinding = sys.exc_info()[1]
        try:
            if link is not None:
                # Count the session's threads before teardown, but print only
                # after the transmitter has come down and the audio is closed.
                report = None
                try:
                    report = rates.host_report()
                finally:
                    try:
                        link.close()
                    finally:
                        if report is not None:
                            print(report, flush=True)
        except BaseException:
            if unwinding is not None and not isinstance(unwinding, Exception):
                raise unwinding
            raise
        finally:
            if not identified and id_owed and link.key_attempted:
                cwid.unsent(identity.cw_call, "the attempt ended before its closing ID"
                            if unwinding is None else repr(unwinding))


def _identify(link, mycall: str, bandwidth: int) -> None:
    """Our callsign in CW once the modem has stopped, whatever ARDOP's frames
    carried: the tail of our own transmission, so it senses no channel."""
    from ...core.occupied import occupied_hz
    from ..phy.demodulator import SAMPLE_RATE
    with cwid.confirming(mycall):
        if link.burst_level is None:
            raise ValueError("no completed data burst for identification level")
        audio = cwid.audio(mycall.upper(), fs=SAMPLE_RATE,
                           tone_hz=sum(occupied_hz("ardop", str(bandwidth))) / 2)
        drive = levels.drive_for_rms(audio, *link.burst_level)
        before = link.bursts_sent
        # One token, as each frame's own `TX` line, so narrators count it as a burst.
        log.info("TX ID-%s %.2fs", mycall.upper(), len(audio) / SAMPLE_RATE)
        link._transmit(audio, drive, identification=True)
        if link.bursts_sent == before:
            raise RuntimeError("the transmitter refused identification")


def _mail_observer(*, burst_only=False, known=False):
    """The live link's observer for a mail run: `station.mail.ArdopMail`'s
    routing — only ARQ payload feeds the session — with the link edges said out
    loud and remembered, because an unattended mail run is diagnosed from its
    stdout. Built by a factory so the `station` import stays out of module load
    (station.mail imports this package's `modem_core`)."""
    from ...station.mail import ArdopMail

    class _MailSession(ArdopMail):
        def __init__(self, client):
            super().__init__(client)
            self.no_link = threading.Event()
            self.no_burst = threading.Event()

        def modem_newstate(self, state: str) -> None:
            print(f"  [{state}]", flush=True)

        def modem_connected(self, remote: str, bw: int) -> None:
            print(f"  CONNECTED {remote} @ {bw} Hz", flush=True)
            if not burst_only:
                super().modem_connected(remote, bw)

        def modem_width(self, hz: int) -> None:
            print(f"  ARDOP Burst at {hz} Hz", flush=True)

        def modem_disconnected(self) -> None:
            print("  link down", flush=True)

        def modem_status(self, text: str) -> None:
            # The session's own connect verdict, relayed verbatim on the host
            # protocol; "FAILED!" is how it says the retry budget is spent.
            print(f"  {text}", flush=True)
            if burst_only:
                if text == "BURST-SELECTION NOT ANSWERED":
                    return
                if text == "BURST-SELECTION REQUIRED":
                    print("  Burst unavailable. Closing the link without exchanging mail.", flush=True)
                    self.no_burst.set()
                if text.startswith("BURST-STREAM CONNECTED "):
                    self.client.link_up()
            if text.startswith(("BURST-SELECTION RETRY ", "BURST-SELECTION RETRY-UNLISTED ")):
                _, retry, peer, attempt, total = text.split()
                message = (f"{peer} has Burst; asking again" if retry == "RETRY"
                           else f"Asking {peer} for Burst again")
                print(f"  {message} ({attempt} of {total})", flush=True)
            for selection, meaning in BURST_SELECTION.items():
                if text.startswith(selection):
                    offered = known and selection == "BURST-SELECTION PROBING"
                    print(f"  {KNOWN_BURST if offered else meaning}", flush=True)
            if "FAILED" in text:
                self.no_link.set()

        def modem_fault(self, text: str) -> None:
            print(f"  FAULT {text}", flush=True)

    return _MailSession


def _run_mail(args, modem) -> int:
    """One Winlink B2F exchange over the live ARQ link, then exit.

    The observer starts mail on connection, or on Burst agreement when required.
    Delivered ARQ payload feeds the session in arrival order, and
    everything the session answers goes out through `modem.transmit`, chunked
    and acknowledged by the link's own law. ARDOP's turn law needs no help from
    here — an IRS with data queued BREAKs — so this loop only watches the clock
    and tears the link down when the exchange is over.
    """
    from ...winlink import (B2FSession, MailClient, MailLimit, MailMeter, MailScreen, load_outbound, say_written,
                            summarize, write_inbox)

    from hfmodem.winlink.receive import session_options
    outbox = [load_outbound(p, args.mycall, to=args.mail_to,
                            subject=args.mail_subject)
              for p in (args.mail_send or [])]
    session = B2FSession(args.mycall, role="calling", target=args.call,
                         password=args.mail_password, outbox=outbox,
                         client_sid=config.client_sid(args.mail_sid),
                         **session_options(args))
    client = MailClient(session, modem.transmit, modem.purge_buffer)
    screen = MailScreen(client, lambda: modem.confirmed, lambda: modem.in_flight,
                        ahead=lambda: modem.ahead).start()
    burst_only = getattr(args, 'burst_only', False)
    known = getattr(modem, 'burst_known', None)
    obs = _mail_observer(burst_only=burst_only, known=known is not None and args.call in known)(client)
    modem.set_mycall(args.mycall.upper())
    modem.start(obs)
    limit = MailLimit(MailMeter(client, lambda: getattr(modem, "confirmed", 0)),
                      args.mail_timeout, heard=lambda: getattr(modem, "heard", 0))
    leaving = getattr(args, 'leaving', goodbye.STAY)
    # What became of the LINK, in the vocabulary shrike's session summary
    # already uses; `summarize` below says what became of the exchange.
    ended = "the run was cut short before the link was decided"
    try:
        print(f"mail: {args.mycall.upper()} -> {args.call.upper()} — connecting "
              f"as {session.sid}", flush=True)
        if not leaving.requested:
            options = {name: True for name in ('burst_only', 'try_burst_more') if getattr(args, name, False)}
            if getattr(args, 'burst_call', False):
                modem.burst_connect(args.call.upper())
            else:
                if getattr(args, 'burst', True) and args.bandwidth >= 500:
                    print(f"  Calling {args.call.upper()}; Burst will be offered once linked", flush=True)
                modem.connect(args.call.upper(), **options)
        while (limit.left() > 0 and not modem.connected
               and not obs.no_link.is_set() and not obs.no_burst.is_set() and not leaving.requested):
            time.sleep(0.2)
        if not modem.connected and not obs.no_burst.is_set():
            if leaving.requested:
                leaving.outcome = goodbye.NOT_LINKED
            ended = ("no link — the operator stopped the call" if leaving.requested else
                     "no link — nothing answered the connect request"
                     if obs.no_link.is_set() else
                     "no link — nothing answered before the mail limit")
            print("mail: NO LINK", flush=True)
            # The session may still be mid-attempt, keying connect-requests on
            # its own timers; abort ends that before the pump is torn down, so
            # the last PTT edge is the session's own down rather than whatever
            # state the teardown caught it in.
            modem.abort()
            return 1
        limit.restart()
        while (limit.left() > 0 and not client.done and modem.connected
               and not obs.no_burst.is_set() and not leaving.requested):
            time.sleep(0.2)
        complete = session.done and not session.failure
        closed = " and the link was closed"
        if obs.no_burst.is_set():
            ended = "Burst unavailable, no mail exchanged"
            closed = ""
        elif session.failure:
            ended = "the exchange failed"
            print(limit.report("exchange failed — closing the link"), flush=True)
        elif complete:
            ended = "the exchange finished"
            print("mail: exchange complete — closing", flush=True)
        elif leaving.requested and modem.connected:
            ended = "the operator closed the link before the exchange finished"
            print("mail: operator QRT — closing the link", flush=True)
            # Only the frame on the air is waited for. What the gateway has not
            # taken whole stays in the outbox.
            client.leave()
            modem.purge_buffer()
            closed = ""
        elif modem.connected:
            ended = limit.reason
            print(limit.report(), flush=True)
        elif getattr(modem, 'ended', None) == 'peer_abort':
            ended = f"{args.call.upper()} ended the link mid-exchange"
        else:
            ended = "the link went down mid-exchange"
        closing = modem.connected and not obs.no_burst.is_set()
        if closing:
            if complete:
                modem.disconnect()
            else:
                modem.disconnect(discard=True)
        # The protocol owns the repeat budget. An answer to a peer's close
        # also leaves an ID due after the peer has had time to identify.
        while ((modem.connected or getattr(modem, "identification_holds_channel", False))
               and not leaving.overdue):
            time.sleep(0.2)
        if leaving.requested and not modem.connected and getattr(modem, 'ended', 'disconnect') == 'disconnect':
            leaving.outcome = goodbye.CLOSED
        if getattr(modem, "close_acknowledged", False):
            ended += closed
        elif closing:
            ended += f" and {args.call.upper()} did not answer the disconnect"
        clean = client.linked and complete and len(session.sent_mids) == len(outbox)
        return 0 if clean else 1
    finally:
        unwinding = sys.exc_info()[1]
        try:
            modem.stop()
            print(f"session ended: {ended}", flush=True)
            screen.finish()
            print(summarize(session), flush=True)
            say_written(write_inbox(session, args.mail_out))
        except BaseException:
            if unwinding is not None and not isinstance(unwinding, Exception):
                raise unwinding
            raise


def _burst_settings(modem, args, dial=None):
    path = os.environ.get(config.STATION_ENV)
    if path:
        cfg = config.with_recognition(config.load(path, rig_name=getattr(args, 'radio', None)), args)
        if getattr(args, 'radio', None):
            modem.burst_limits(cfg, lambda: dial)
        modem.marked = cfg.station.recognize and 'ardop' in cfg.station.mark
        modem.wide = getattr(cfg.protocols.get('ardop'), 'wide', False)
    else:
        modem.marked = bool(getattr(args, 'recognize', False))
        modem.wide = bool(getattr(args, 'wide', False))


def _radio_modem(args, *, descriptor=None):
    """A threaded BesraModem bound to a real rig via RadioLink. Tunes the rig if a
    dial/channel is given and starts the receive stream."""
    from ..arq.modem import BesraModem
    from ..burst.known import Known
    from ...core.occupied import FILTER_HZ
    from ...core.rigs import RIGS, mode_passband
    from ..radio import Rig, RadioLink, center_to_dial

    import signal

    # On a real rig, surface what besra decodes and its PTT/watchdog diagnostics —
    # the first on-air sessions were undiagnosable because the log was silent.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    modem = BesraModem(bandwidth=args.bandwidth, threaded=True,
                       burst=args.burst)
    modem.burst_known = Known.for_station()
    dial = center_to_dial(args.channel) if args.channel is not None else args.dial
    _burst_settings(modem, args, dial)
    rig = (Rig.named(args.radio, args.serial, rigctl=args.rigctl,
                     rigctld=args.rigctld, ptt_device=args.ptt_device,
                     line_ptt=args.line_ptt, descriptor=descriptor)
           if (args.serial or args.rigctld) else None)
    if rig is not None:
        # Positive identification before arming — keying the wrong radio is the
        # expensive mistake — and a SIGTERM/SIGHUP unkey, since atexit does not
        # run on either and every other unkey here hangs off a `finally`, which
        # a signal never reaches. A session killed mid-over without them stays
        # keyed, and the ordinary ways an unattended run is stopped (timeout(1),
        # a supervisor, a dropped terminal) are all signals.
        # Through rigctld the daemon is already bound to a specific rig and \dump_caps
        # reports the netrigctl backend, not the model, so identify returns "?" — that
        # is not a mismatch, only an unreadable model, and must not raise a false alarm.
        # It verifies nothing either: on 2026-08-13 this branch said "ok" and keyed,
        # four times, on whatever dial the previous run left. The QSY gate below is
        # what decides whether this process may key.
        model = rig.identify()
        digits = "".join(c for c in args.radio if c.isdigit())    # ft891 -> 891
        if model == "?":
            print(f"besra on {args.radio}: model via rigctld not readable "
                  f"(daemon owns the rig) — unverified; the dial readback "
                  f"decides", flush=True)
        elif digits and digits not in model:
            # For the server, a warning: the host client decides whether to key.
            # A --call mail run initiates by itself the moment it starts, so
            # there a mismatch is a refusal — keying the wrong radio is the
            # expensive mistake, and nobody is watching an unattended run.
            if getattr(args, "call", None):
                raise SystemExit(
                    f"REFUSING TO START: rig reports {model!r}, not the "
                    f"--radio {args.radio} this mail run would key")
            print(f"!! WARNING: connected rig {model!r} does not match --radio {args.radio}",
                  flush=True)
        else:
            print(f"besra on {args.radio}: rig reports {model!r}", flush=True)

        def _unkey_and_exit(signum, _frame):
            # Retire before unkeying, so a racing transmit thread cannot put
            # the line back up in the window before the interpreter exits; and
            # exit nonzero, because a run killed mid-over did not succeed.
            rig.retire()
            rig.unkey(signal.Signals(signum).name)
            raise SystemExit(1)
        for sig in (signal.SIGTERM, posix.SIGHUP):
            signal.signal(sig, _unkey_and_exit)

        # A rig with no dial named is the 2026-08-13 failure with the gate
        # removed: nothing to ask for, so nothing to verify, and the modem keys
        # on whatever the last run left. `tools/onair.sh` passes --channel on
        # both ARDOP verbs, so naming it is what the working configuration
        # already does.
        if dial is None:
            raise SystemExit(
                f"NOT KEYING: --radio {args.radio} with no --channel or --dial "
                f"-- the dial would be whatever the rig was last left on")
        # The QSY gate, in shrike's shape: set the dial, read it back, and
        # refuse to key when the rig does not report the frequency that was
        # asked for. On 2026-08-13 four attempts went out on whatever dial
        # the previous run left — across the PACTOR channels — while the log
        # printed the dial besra *wanted*; it was caught at the rig,
        # twice, and nothing in any log would have. An unreadable
        # answer refuses too, where shrike proceeds unverified: an
        # unreadable rig is not a verified dial, and unlike the model read
        # above — which netrigctl legitimately hides — the frequency read
        # passes through the daemon, so "nothing" here means nobody is
        # talking to the radio. Transmitting on an unintended frequency is
        # outside the operator's requested placement, so this refusal is
        # unconditional: there is no flag past it.
        got = rig.qsy(dial)
        if got is None or abs(got - dial) > band.QSY_TOLERANCE_HZ:
            raise SystemExit(
                f"QSY FAILED: asked {dial} Hz, rig reports "
                f"{got if got is not None else 'nothing readable'} "
                f"-- not keying")
        rig.asked_hz = dial
        # Mode AFTER frequency: the FT-891 keeps a mode per band, so a band
        # jump can restore whatever the new band was last left in.
        rig.set_mode(RIGS[args.radio]["mode"], mode_passband(RIGS[args.radio], FILTER_HZ))
    from hfmodem.core.recording import resolve_recording
    selected = getattr(args, 'recording_selection', None) or resolve_recording(
        args.recording, no_record=args.no_record, record=args.record)
    wav = recording_path(args.record if args.record is not None else args.run_dir, dial)
    # Resolved here rather than in `main`, because this is where the transmitter
    # is built and `main` is not its only caller.
    drive = config.tx_drive(args.tx_drive)
    link = RadioLink(modem, in_device=args.audio_in, out_device=args.audio_out, rig=rig,
                     record=wav, drive=drive, resolved=selected)
    link.start()
    if not args.quiet:
        print(f"besra on {args.radio}: dial {dial or 'unset'}, audio in={args.audio_in} "
              f"out={args.audio_out}, TX drive {drive:.2f} peak", flush=True)
        print(f'  recording {link.recording.policy}: {link.recording.directory}', flush=True)
    return modem, link


def recording_path(directory: Path, dial: int | None) -> Path:
    """A timestamped WAV naming the frequency it was heard on. UTC, because the
    only reason to open one of these is to line it up against a log."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return Path(directory) / f"{stamp}-besra-{dial or 'nodial'}.wav"


if __name__ == "__main__":
    raise SystemExit(main())
