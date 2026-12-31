# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from .mercury import profile

PROFILE = profile('modem73')


def contact_parser(name):
    import argparse
    kiss = name == 'kiss'
    description = ('Connect one local KISS client to MODEM73.' if kiss else
                   'Receive Reticulum mail and answer callers on MODEM73.')
    parser = argparse.ArgumentParser(prog='hfmodem console modem73 ' + name,
                                     description=description + ' Set dial_hz under [mail.lx].'
                                     + ('' if kiss else ' Its mode makes contacts private, open or plain.'))
    if kiss:
        parser.add_argument('--port', type=int, default=8001, help='TCP port on 127.0.0.1')
    parser.set_defaults(operation='kiss' if kiss else 'listen')
    parser.add_argument('--dry-run', action='store_true', help='show the channel without transmitting')
    parser.add_argument('--yes', action='store_true', help='allow transmission without asking')
    return parser


def command(room, args):
    from .mail import confirm_call
    if not room.mail.lx:
        raise ValueError('Set up [mail.lx] in the station file first.')
    action = args.operation
    if hasattr(args, 'value'):
        if args.value and action not in ('backup', 'add') or args.name and action != 'add':
            raise ValueError('Use a file with backup or an address and optional name with add.')
        if (args.dry_run or args.yes) and action not in ('listen', 'announce', 'collect'):
            raise ValueError('Use --dry-run or --yes with listen, announce or collect.')
    if action == 'backup':
        from hfmodem.lxmf.store import backup
        if not args.value:
            raise ValueError('Give a new file for the private backup.')
        backup(room.path.with_name('reticulum.db'), args.value)
        print('Saved the private Reticulum database.')
        return 0
    if action == 'add':
        room.lx.add(args.value or '', args.name)
        return 0
    if action in ('status', 'heard'):
        from hfmodem.mailroom.reticulum import spell
        info = room.lx.listing()
        if action == 'status':
            print(info['name'], info['address'])
            print(spell(info['answers']))
            if info['node']:
                print('Post office', info['node'])
            for entry in info['held']:
                print(entry['address'], entry['count'], 'sealed copies')
        for entry in info['heard']:
            print(entry['address'], 'Node' if entry['node'] else 'Mailbox', entry['name'],
                  *(['Open'] if entry['open'] else []))
        return 0
    dial = room.mail.lx.dial_hz
    if not dial:
        raise ValueError('Set dial_hz under [mail.lx].')
    if action == 'collect' and not room.mail.lx.via:
        raise ValueError('Set via under [mail.lx] to a Reticulum post office.')
    if action == 'kiss':
        if not 1 <= args.port <= 65535:
            raise ValueError('Give a TCP port from 1 to 65535.')
        print(f'KISS on 127.0.0.1:{args.port}. A local client can transmit.')
    print(f'Reticulum {action} on MODEM73 O17 at {dial} Hz USB.')
    if action != 'kiss':
        from hfmodem.mailroom.reticulum import spell
        print(spell(room.lx.mode))
        if action == 'collect' and room.lx.mode == 'open':
            print('Collected mail stays private. Its writers have not been told.')
    if args.dry_run or not confirm_call(args):
        return 0
    return contact(room, action, port=getattr(args, 'port', None))


def contact(room, action, *, number=None, port=None):
    from contextlib import ExitStack
    from hfmodem.core import config
    from hfmodem.core.audio import StreamLane
    from hfmodem.core.rig import unkey_on_signal
    from hfmodem.lxmf.interface import Local, Modem73
    from hfmodem.station.link import ProtocolLink, Modem73Link
    from hfmodem.station.process import Station, chat_config
    from . import claim, operator

    class Packets(ProtocolLink):
        waveform = Modem73Link.waveform

        def make_lane(self, depth):
            return StreamLane(48000, depth=depth)

        def poll(self):
            # The contact consumes this lane on its own thread.
            return []

    class Channel(Station):
        def _build_lane(self, name):
            link = Packets(self)
            self.lanes[name] = link
            self.audio.subscribe(link.lane)

    path = operator.station_file()
    cfg = config.load(path)
    if cfg.mail.lx != room.mail.lx:
        raise ValueError('Reticulum settings changed. Check the plan again.')
    if not cfg.station.transmit:
        raise ValueError('Station transmit is disabled.')
    adapter = Modem73(room.mycall, passthrough=action == 'kiss')
    with ExitStack() as stack:
        local = None
        if action == 'kiss':
            local = Local(port)
            stack.callback(local.close)
            print('Waiting for a local KISS client.', flush=True)
            local.accept()
        claim.hardware.reserve()
        station = Channel(chat_config(cfg, cfg.mail.lx.dial_hz, protocols=('modem73',)), station_file=path)
        station.starts_rigctld = True
        stack.enter_context(unkey_on_signal(lambda: station.rig))
        stack.callback(station.shutdown)
        station.own()
        return exchange(room, station, adapter, action, number, local)


def exchange(room, station, adapter, action, number=None, local=None):
    import time
    from hfmodem.lxmf import wire
    from hfmodem.lxmf.interface import AX25
    from hfmodem.mailroom.address import parse

    lane = station.lanes['modem73']
    lx = None if local else room.lx

    def advertise():
        lx.announce()
        if lx.node:
            lx.announce(wire.NODE)

    if lx:
        lx.bitrate = adapter.bitrate
        if action == 'send':
            lx.begin(number)
        elif action == 'collect':
            lx.collect(bytes.fromhex(parse(room.mail.lx.via).name))
        elif action == 'announce':
            advertise()
    forms = [None, AX25] if action == 'announce' and lx.framed() else [None]
    pending = []
    result = None
    try:
        while not station._stop.is_set():
            for chunk in lane.listen():
                end = (chunk.at + len(chunk.samples)) / 48000
                if chunk.at / 48000 < adapter.ready:
                    continue
                packets = adapter.feed(chunk.samples, end)
                if local:
                    if packets:
                        local.send(packets)
                else:
                    lx.ax25 = adapter.ui is not None
                    for raw in packets:
                        lx.feed(raw)
            if local:
                if not pending:
                    try:
                        pending.extend(local.receive(.05))
                    except TimeoutError:
                        pass
                    except EOFError:
                        return 0
            else:
                lx.tick()
                pending.extend(lx.take())
            now = station.audio.sample_now() / 48000
            if pending and now >= max(adapter.turn_at, adapter.ready) and not adapter.modem.busy:
                if lx:
                    lx.progress()
                    if action == 'announce' and forms:
                        adapter.ui = forms.pop(0)
                    elif lx.status == 'path':
                        # Nothing says yet how an unheard station frames its packets.
                        adapter.ui = AX25 if lx.attempts % 2 else None
                    elif action != 'listen' and result is None:
                        adapter.ui = AX25 if lx.framed(lx.via or lx.message.dest) else None
                for burst in adapter.send(pending, now):
                    end = lane.transmit(burst, why='MODEM73 packet', identifies=True)
                    if end is None:
                        raise ValueError('MODEM73 transmission refused.')
                    adapter.ready = end / 48000
                pending.clear()
                if lx:
                    lx.sent(lx.clock())
            if lx and action != 'listen':
                if result is None:
                    if action == 'announce':
                        if not pending and forms:
                            advertise()
                        elif not pending:
                            result = 0
                    elif lx.status in ('delivered', 'sent', 'collected'):
                        result = 0
                    elif lx.status in ('failed', 'refused', 'timeout', 'closed', 'incomplete', 'cancelled'):
                        print('Reticulum contact ended.', lx.status)
                        result = 1
                    if result is not None:
                        lx.settle()
                        if lx.lingering:
                            print('Delivered. Listening a moment for a reply.', flush=True)
                if result is not None and not lx.busy and not lx.lingering:
                    if lx.link:
                        lx.finish()
                    if not pending and not lx.queue:
                        return result
            time.sleep(.02)
        return 1
    finally:
        if lx:
            lx.settle()
