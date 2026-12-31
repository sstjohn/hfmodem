# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""External host endpoints for the station's protocol lanes.

Binding completes before a host is reported as served. A failed host is
reported while its lane continues receiving. ``Served.keys`` distinguishes
ports attached to a radio lane from standalone loopback modems.
"""
from __future__ import annotations

from dataclasses import dataclass
import sys
import threading
import time

from hfmodem.core.config import WMHI_PROTOCOLS
from hfmodem.core.operations import LeaseTimeout
from hfhost.waits import join

#: The name `build` serves the WMHI port over several modes by.
TOGETHER = "wmhi"


@dataclass
class Served:
    name: str
    server: object
    port_attrs: tuple[str, ...]
    keys: bool
    """Can an application attached here put anything on the air?

    False is the loopback: the dialect is whole, the ports are real, and the far
    end of every connection is this process. It travels with the server because
    the moment a real modem is wired in it has to move with it — a lane that
    says it keys and does not is the failure this field exists to prevent.
    """
    endpoint_attrs: tuple[str, ...] = ()
    wmhi: object = None
    """The modem's second interface, where it has one."""

    @property
    def ports(self) -> tuple[int, ...]:
        """Read off the server, so a config that asked for 0 reports what it got."""
        return tuple(getattr(self.server, a) for a in self.port_attrs)

    @property
    def endpoints(self) -> tuple[str, ...]:
        return tuple(str(port) for port in self.ports) + tuple(
            str(getattr(self.server, attr)) for attr in self.endpoint_attrs) + (
            (f"WMHI {self.wmhi.port}",) if self.wmhi else ())

    def start(self) -> None:
        _start(self.server)
        if self.wmhi:
            self.wmhi.start()
            if hasattr(self.server, "wmhi_port"):
                self.server.wmhi_port = self.wmhi.port

    def stop(self, timeout=5.0) -> bool:
        deadline = time.monotonic() + timeout
        try:
            if self.wmhi:
                self.wmhi.stop(timeout=timeout)
        finally:
            stopped = self.server.stop(timeout=max(1., deadline - time.monotonic()))
        return stopped


def _start(server) -> None:
    """Bind and accept, on whichever of the two names this server uses.

    Both bind before returning, so a port already taken raises here and the lane
    never reaches `served`. A server the station cannot stop is one it does not
    start: the alternative is a lane that outlives every reference to it.
    """
    if not callable(getattr(server, "stop", None)):
        raise TypeError(f"{type(server).__name__} offers no way to stop it")
    for method in ("start_background", "start"):
        fn = getattr(server, method, None)
        if callable(fn):
            fn()
            return
    raise TypeError(f"{type(server).__name__} offers no way to start it")


def build(cfg, *, station=None, log=print, failed=None, retain=None) -> dict[str, Served]:
    """Start a host server for every enabled protocol that has one.

    Returns what actually came up, which is not necessarily what was asked for.

    `station` is optional because the ports are worth testing on their own, and a
    dialect that can be served without one says so by not needing it. sabir needs
    one: its session runs here rather than elsewhere.
    """
    out: dict[str, Served] = {} if retain is None else retain
    for name, p in cfg.protocols.items():
        if not p.enabled:
            continue
        if station is not None and name not in station.enabled:
            continue
        if getattr(p, 'host', None) == '':
            # A console's own lane, attached in process; no application reaches it.
            continue
        try:
            served = _build(name, p, station)
        except Exception as exc:            # noqa: BLE001
            log(f"{name}: host dialect not served ({exc})")
            if failed is not None:
                failed.append({"name": name, "why": str(exc)})
            continue
        out[name] = served
        try:
            served.start()
        except Exception as exc:            # noqa: BLE001
            log(f"{name}: host dialect would not start ({exc})")
            stop_all({name: served})
            del out[name]
            if failed is not None:
                failed.append({"name": name, "why": str(exc)})
            continue
        out[name] = served
        radio = "" if served.keys else \
            "  -- NO RADIO: an application attaching here does not reach the air"
        endpoint = f" on {', '.join(served.endpoints)}" if served.endpoints else ' in process'
        log(f"{name}: {p.host}{endpoint}{radio}")
    together = getattr(getattr(cfg, "wmhi", None), "port", 0)
    # A chat or a mail session runs its own modes alone, which may be none of these.
    if together and (names := [name for name in cfg.wmhi.modes or WMHI_PROTOCOLS if name in out]):
        try:
            served = _build_together(cfg.wmhi, names, out, station)
            served.start()
        except Exception as exc:            # noqa: BLE001
            log(f"WMHI: not served on {together} ({exc})")
            if failed is not None:
                failed.append({"name": TOGETHER, "why": str(exc)})
        else:
            out[TOGETHER] = served
            log(f"WMHI: {served.server.profile.name} on {', '.join(served.endpoints)}")
    return out


def restart(station, name: str) -> Served:
    """Serve `name` again after its owner failed: a fresh owner on the same lane
    behind a fresh endpoint, while the rig, the audio and every other lane carry on."""
    old = station.hosts.pop(name, None)
    if old is not None:
        stop_all({name: old})
    station.lanes[name].restart()
    served = _build(name, station.cfg.protocols[name], station)
    served.start()
    station.hosts[name] = served
    return served


def _build(name: str, p, station=None) -> Served:
    served = _build_one(name, p, station)
    if port := getattr(p, "wmhi_port", 0):
        from .wmhi import WmhiServer
        served.wmhi = WmhiServer(served.server, *_wmhi_front(name, served, station), port=port)
    return served


def _wmhi_front(name, served, station):
    """How a WMHI host is put in front of this mode's modem, and what the modem offers."""
    from .wmhi import profile, serve_with
    link = station.lanes.get(name) if station is not None else None
    if name == "ardop":
        from hfmodem.station.ardop_link import ArdopLink
        serve = serve_with(lambda: ArdopLink(served.server))
    elif name == "vara" and link is not None:
        from .chat_attachment import serve_pair

        def serve(make):
            serve_pair(link.runtime, None, None, lambda _command, _data, modem: make(modem))
    elif name == "pactor":
        from hfmodem.station.ptc_link import PactorLink
        serve = serve_with(lambda: PactorLink(served.server.runtime))
    else:
        serve = serve_with(served.server.modem_factory)
    extra = ({"burst": served.server.modem.burst} if name == "ardop"
             else {"mylevel": served.server.runtime.mylevel} if name == "pactor" else {})
    return serve, profile(name, **extra)


def _build_together(cfg, names, out, station) -> Served:
    """One WMHI port over several modes, which are looked up as each host attaches:
    `restart` can have put another server in a mode's place."""
    from . import every_mode
    from .wmhi import WmhiServer

    def fronts():
        return {name: _wmhi_front(name, out[name], station) for name in names if name in out}
    server = WmhiServer(every_mode.Servers(lambda: [out[name].server for name in names if name in out]),
                        every_mode.serve_all(fronts, cfg.calls_in or names[0]),
                        every_mode.profile(profile for _, profile in fronts().values()), port=cfg.port)
    return Served(TOGETHER, server, ("port", "data_port"), keys=all(out[name].keys for name in names))


def _build_one(name: str, p, station=None) -> Served:
    from hfmodem.core.recording import inherit_boundaries
    recording = dict(recording_boundaries=getattr(station, "recording_boundaries", None),
                     recording_positions=getattr(station, "recording_positions", None))
    if name in ("rpr", "packet"):
        if p.host not in ("kiss", "tracker", "tracker-managed", "agwpe", "mail"):
            raise NotImplementedError(f"{name} host {p.host} is not implemented")
        from hfmodem.brubru.host.server import KissServer
        link = station.lanes.get(name) if station is not None else None
        if link is None:
            raise ValueError(f"{name} KISS needs a station receive lane")
        if p.host in ("tracker", "tracker-managed", "agwpe", "mail"):
            from hfmodem.brubru.host.connected_server import TrackerServer, AgwServer
            from hfmodem.station.contact import ContactOwner
            arbiter = getattr(getattr(link, 'station', None), 'arbiter', None)
            runtime = link.runtime(
                mycall=station.cfg.station.mycall or 'NOCALL',
                full_scale_mv=p.options.get('drive_reference_mv', 3000),
                contact=ContactOwner(arbiter, name) if arbiter is not None else None, **recording)
            if p.host == 'mail':
                return Served(name, runtime, (),
                              keys=station.rig is not None and station.arbiter is not None)
            if p.host == 'tracker-managed':
                from hfmodem.brubru.host.managed_tracker import tracker_broker
                server = tracker_broker(runtime, secret=_managed_secret(p), port=p.port)
                return Served(name, server, ('port',),
                              keys=station.rig is not None and station.arbiter is not None)
            if p.host == 'tracker':
                server = TrackerServer(runtime, endpoint=p.pty)
                return Served(name, server, (),
                              keys=station.rig is not None and station.arbiter is not None,
                              endpoint_attrs=('endpoint',))
            server = AgwServer(runtime, port=p.port)
        else:
            inherit_boundaries(link, station)
            server = KissServer(link, port=p.port)
        return Served(name, server, ("port",),
                      keys=station.rig is not None and station.arbiter is not None)
    if name == "vara":
        from hfmodem.kestrel.host.server import HostSession, VaraServer
        from hfmodem.kestrel.host.modem_core import LoopbackModem
        from hfmodem.core.identification import check_vara_call
        if station is not None and station.cfg.station.mycall:
            check_vara_call(station.cfg.station.mycall, '[station] mycall')
        link = station.lanes.get('vara') if station is not None else None
        kwargs = {'modem_factory': link.runtime.modem_factory} if link is not None else {}
        if link is not None:
            link.runtime.owner.high_speed = p.high_speed
        if p.host == 'vara-managed':
            from hfmodem.core.managed_host import ManagedHost
            factory = kwargs.get('modem_factory', LoopbackModem)
            def serve_pair(command, data):
                if link is not None:
                    from hfmodem.station.chat_attachment import serve_pair as serve_owned
                    return serve_owned(link.runtime, command, data, HostSession)
                session = HostSession(command, data, factory())
                try:
                    session.run()
                finally:
                    session.close()
                    session.ensure_retired()
            s = ManagedHost(serve_pair, secret=_managed_secret(p), port=p.port)
            return Served(name, s, ('port',), keys=link is not None
                          and station.rig is not None and station.arbiter is not None)
        server_class = VaraServer
        if link is not None:
            class StationVaraServer(VaraServer):
                def _serve_pair(self, command, data):
                    from hfmodem.station.chat_attachment import serve_pair as serve_owned
                    def session_factory(command, data, modem):
                        return self.session_class(command, data, modem,
                            iamalive_interval=self.iamalive_interval, log=self._log,
                            kiss=self._kiss)
                    self._log('server', 'application attached')
                    try:
                        return serve_owned(link.runtime, command, data, session_factory,
                            publish=lambda session: setattr(self, '_session', session))
                    finally:
                        self._log('server', 'application detached')
            server_class = StationVaraServer
        s = server_class(cmd_port=p.cmd_port, data_port=p.data_port,
                       kiss_port=getattr(p, 'kiss_port', 0) or None, **kwargs)
        return Served(name, s, ("cmd_port", "data_port"),
                      keys=link is not None and station.rig is not None
                      and station.arbiter is not None)
    if name == "mercury":
        from hfmodem.kestrel.host.server import HostSession, VaraServer
        link = station.lanes.get('mercury') if station is not None else None
        if link is None:
            raise ValueError('mercury needs its station lane: the modem runs there')

        class MercurySession(HostSession):
            def _dispatch_live(self, cmd):
                if cmd.lstrip('\n') != 'VERSION':
                    return super()._dispatch_live(cmd)
                from hfmodem.osprey.profile import VERSION
                self._send_cmd(f'VERSION MERCURY HF v4.9.0 (Mercury v{VERSION})')

        class MercuryServer(VaraServer):
            session_class = MercurySession

        s = MercuryServer(cmd_port=p.cmd_port or 8400, data_port=p.data_port or 8401,
                          modem_factory=link.modem_factory)
        return Served(name, s, ("cmd_port", "data_port"),
                      keys=station.rig is not None and station.arbiter is not None)
    if name == "data2g":
        from hfmodem.kestrel.host.server import VaraServer
        link = station.lanes.get('data2g') if station is not None else None
        if link is None:
            raise ValueError("Data2G needs a station receive lane")
        return Served(name, VaraServer(cmd_port=p.cmd_port, data_port=p.data_port, modem_factory=link.modem_factory),
                      ("cmd_port", "data_port"), keys=station.rig is not None and station.arbiter is not None)
    if name == "ardop":
        from hfmodem.besra.host.server import HostServer
        link = station.lanes.get('ardop') if station is not None else None
        s = HostServer(control_port=p.cmd_port, data_port=p.data_port, quiet=True,
                       modem=link.modem if link is not None else None)
        if link is not None:
            # The production core begins with listening disabled. Report that
            # effective value rather than the standalone loopback's default.
            s._cfg['LISTEN'] = 'FALSE'
            if getattr(p, 'bandwidth', ''):
                s._cfg['ARQBW'] = p.arqbw
        if p.host == 'ardop-managed':
            from hfmodem.core.managed_host import ManagedHost
            broker = ManagedHost(s.serve_attached, secret=_managed_secret(p), port=p.port,
                                 start_owner=s.start_attached, stop_owner=s.stop)
            return Served(name, broker, ('port',), keys=link is not None
                          and station.rig is not None and station.arbiter is not None)
        return Served(name, s, ("control_port", "data_port"),
                      keys=link is not None and station.rig is not None
                      and station.arbiter is not None)
    if name in ("aether", "ion", "ohf2800", "modem73"):
        from hfmodem.kestrel.host.server import VaraServer
        link = station.lanes.get(name) if station is not None else None
        if link is None:
            raise ValueError(f"{name} needs a station receive lane")
        return Served(name, VaraServer(cmd_port=p.cmd_port, data_port=p.data_port,
                                       modem_factory=link.runtime.modem_factory),
                      ("cmd_port", "data_port"), keys=station.rig is not None and station.arbiter is not None)
    if name == "sabir":
        # A fresh session core attaches to the station's one Sabir audio lane.
        air = getattr(station.lanes.get("sabir"), "air", None) if station else None

        def _factory(*_a, **_kw):
            if air is None:
                raise RuntimeError(
                    "sabir needs a station: its session runs on the air rather "
                    "than being fed frames, so there is nothing to mount without "
                    "a lane and an arbiter.")
            from hfmodem.sabir.arq import ArqConfig
            from hfmodem.sabir.arq.profiles import EXTENDED
            from hfmodem.sabir.host import SabirModem
            from hfmodem.core.recording import inherit_boundaries
            from hfmodem.station.arbiter import longest_burst_s
            rig = station.cfg.rig
            # a narrow over the arbiter would refuse is never composed
            cfg = ArqConfig(advertise_gears=EXTENDED,
                            max_over_s=longest_burst_s(rig.max_key_s, rig.ptt.settle_s))
            modem = inherit_boundaries(SabirModem(air, cfg), station)
            inherit_boundaries(modem.link, modem)
            inherit_boundaries(modem.fsm, modem)
            return modem

        from hfmodem.sabir.host.hostlink import HostLinkServer
        s = HostLinkServer(_factory, port=p.port)
        return Served(name, s, ("port",), keys=air is not None)
    if name in ("bateleur", "ale", "selcall", "dsc", "flsu", "hfdl", "air-selcal", "sitor"):
        link = station.lanes.get(name) if station else None
        if link is None:
            raise RuntimeError(f"{name} needs its lane: the modem runs there")
        keys = getattr(station, "arbiter", None) is not None
        ports = ("port",)
        if name == "bateleur" and p.host == "s5066":
            from hfmodem.bateleur.s5066.server import NodeService
            from hfmodem.bateleur.config import DEFAULT_MODE
            server = NodeService(link.modem, p.addresses[0], p.mode or DEFAULT_MODE,
                                 port=p.port, log=lambda m: print(m, file=sys.stderr), **recording)
        elif name == "bateleur":
            from hfmodem.bateleur.host import BateleurHost
            server = BateleurHost(link.modem, cmd_port=p.cmd_port, data_port=p.data_port)
            ports = ("cmd_port", "data_port")
        elif name == "ale":
            from hfmodem.bateleur.ale.host import AleHost
            server = AleHost(link.modem, port=p.port)
        elif name == "dsc":
            from hfmodem.bateleur.dsc.host import DscHost
            server = DscHost(link.modem, port=p.port)
        elif name == "flsu":
            from hfmodem.bateleur.flsu.host import FlsuHost
            server = FlsuHost(link.modem, port=p.port)
        elif name == "hfdl":
            from hfmodem.peregrine.host import HfdlHost
            server = HfdlHost(link.modem, port=p.port, channel_names=link.names)
        elif name == "air-selcal":
            from hfmodem.peregrine.selcal_station import SelcalHost
            server = SelcalHost(link.modem, port=p.port)
        elif name == "sitor":
            from hfmodem.lanner.arqhost import SitorHost
            server = SitorHost(link.modem, port=p.port)
        else:
            from hfmodem.bateleur.selcall.host import SelcallHost
            server = SelcallHost(link.modem, port=p.port, emergency=p.emergency)
        return Served(name, server, ports, keys=keys)
    if name == "pactor":
        if p.host not in ('ptc', 'ptc-managed'):
            raise ValueError('PACTOR station host must be ptc')
        from hfmodem.shrike.station_runtime import PtcServer
        link = station.lanes.get('pactor') if station is not None else None
        runtime = getattr(link, 'runtime', None)
        if runtime is None:
            raise ValueError('PTC requires the station native PACTOR owner')
        if p.host == 'ptc-managed':
            from hfmodem.core.managed_host import ManagedHost
            broker = ManagedHost(runtime.serve_stream, secret=_managed_secret(p), port=p.port,
                                 stream_roles=(3,),
                                 start_owner=lambda: runtime.start_host(managed=True),
                                 stop_owner=runtime.stop)
            return Served(name, broker, ('port',),
                          keys=station.rig is not None and station.arbiter is not None)
        return Served(name, PtcServer(runtime, endpoint=p.pty), (),
                      keys=station.rig is not None and station.arbiter is not None,
                      endpoint_attrs=('endpoint',))
    raise LookupError(f"no host dialect is implemented for {name}")


def _managed_secret(p):
    from pathlib import Path
    try:
        encoded = Path(p.auth_token_file).read_text(encoding='ascii').strip()
        secret = bytes.fromhex(encoded)
    except (OSError, ValueError, UnicodeError):
        raise ValueError('managed host token file must contain a 32-byte hex secret') from None
    if len(encoded) != 64 or len(secret) != 32:
        raise ValueError('managed host token file must contain a 32-byte hex secret')
    return secret


def stop_all(served: dict[str, Served], timeout=5.0) -> None:
    pending, failures = [], []

    def stop(server, result):
        try:
            result.append(server.stop(timeout=timeout))
        except BaseException as exc:
            result.append(exc)

    # Its host lets go of the modes before they stop.
    together = served.get(TOGETHER)
    if together is not None:
        try:
            if together.server.stop(timeout=timeout) is not True:
                failures.append(TOGETHER)
        except Exception:                   # noqa: BLE001
            failures.append(TOGETHER)
    for name, item in served.items():
        if item is together:
            continue
        result = []
        thread = threading.Thread(target=stop, args=(item, result),
                                  name=f"stop-{name}", daemon=True)
        deadline = time.monotonic() + timeout + 0.25
        thread.start()
        pending.append((name, thread, deadline, result))
    for name, thread, deadline, result in pending:
        joined = join(thread, deadline)
        if not joined or not result or result[0] is not True:
            failures.append(name)
    if failures:
        raise LeaseTimeout(", ".join(failures))
