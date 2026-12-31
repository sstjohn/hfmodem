# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One board owner. Each socket carries one entrance and at most one caller at a time."""
import argparse
from dataclasses import asdict
import json
import os
import signal
import socket
import stat
import struct
import sys
import time

from ..core import posix
from ..core.paths import unix_address
from .config import load
from .keys import identity, manage, read_keys
from .model import Presentation
from .policy import ConnectionLease
from .presentation import plain
from .service import Service
from .store import OwnerLock

pwd = posix.module('pwd')


def peer_uid(sock):
    if sys.platform == 'darwin':
        # LOCAL_PEERCRED returns xucred, beginning with cr_version and cr_uid.
        return struct.unpack_from('II', sock.getsockopt(0, socket.LOCAL_PEERCRED, 128))[1]
    return struct.unpack('iII', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


def packet(data):
    return json.dumps(data, separators=(',', ':')).encode() + b'\n'


class Peer:
    def __init__(self, sock, uid, server):
        self.sock, self.uid, self.server = sock, uid, server
        sock.setblocking(False)
        self.incoming = self.outgoing = b''
        self.role = self.name = self.key = self.core = self.sid = self.last = None
        self.sequence = 0
        self.deadline = time.monotonic() + 5

    def send(self, **fields):
        self.outgoing += packet(fields)
        if len(self.outgoing) > 262144:
            raise ConnectionError('slow reader')

    def join(self, request):
        config = self.server.config
        if self.uid == self.server.ssh_uid:
            key = self.server.keys.get(request['token'])
            if not key or key.name != request['name'] or key.role != request['role']:
                raise ValueError()
            role, name = key.role, key.name
            self.key = key
        elif self.uid == os.geteuid():
            role = request['role']
            if role not in ('radio', 'local'):
                raise ValueError()
            name = identity(request['name'], True) if role == 'radio' else 'local'
        else:
            raise ValueError()
        peers = self.server.peers
        if role == 'person':
            people = [p for p in peers if p.role == 'person']
            if any(config.resolve(p.name) == config.resolve(name) for p in people):
                return 'This callsign is already on the board over SSH.'
            if len(people) >= config.ssh_limit:
                return 'All SSH places are full. Try again later.'
        if role in ('radio', 'station'):
            if any(p.role in ('radio', 'station') and p.name == name for p in peers):
                return 'That radio entrance is already connected.'
        self.role, self.name = role, name
        policy = {}
        if role in ('radio', 'station'):
            policy = dict(title=plain(config.title), limits=asdict(config.limits), aliases=config.aliases,
                          callsigns={k: asdict(v) for k, v in config.callsigns.items()},
                          games=self.server.service.core._available())
        self.send(joined=role, name=name, **policy)

    def leave(self):
        if self.core:
            self.server.service.drop(self.core)
            self.core = self.sid = self.last = None

    def handle(self, req):
        if not self.role:
            return self.join(req)
        op = req['op']
        if op == 'ping':
            self.send(pong=True)
            return
        self.sequence = req['seq']
        if type(self.sequence) is not int:
            raise ValueError()
        if op == 'open':
            if self.core:
                raise ValueError()
            peer = req['peer']
            if self.role == 'person' and peer != self.name:
                raise ValueError()
            if not isinstance(peer, str) or not peer.isascii() or peer.strip() != peer:
                raise ValueError()
            self.sid = req['sid']
            if not isinstance(self.sid, str) or len(self.sid) > 64:
                raise ValueError()
            radio = self.role in ('radio', 'station')
            mode = req['mode'] if radio else 'ssh' if self.role == 'person' else 'local'
            if not isinstance(mode, str) or len(mode) > 32 or not mode.isprintable():
                raise ValueError()
            if radio and mode.lower() in ('ssh', 'local'):
                mode = 'radio'
            config = self.server.config
            lease = ConnectionLease.start(config.effective_limits(peer), time.monotonic())
            if radio:
                age = req['age']
                if type(age) not in (int, float) or not 0 <= age < lease.limits.connection_seconds:
                    raise ValueError()
                lease.started -= age
            self.core = self.server.service.caller('SSH' if self.role == 'person' else self.name)
            self.core.open(peer, Presentation(**req['screen']), connection=lease, mode=mode)
            return
        if not self.core or req['sid'] != self.sid:
            raise ValueError()
        s = self.core.session
        if op == 'leave':
            self.leave()
        elif op == 'input':
            self.core.input(s.id, str(self.sequence), req['text'])
        elif op == 'done':
            self.core.output_done(s.id, req['id'])
        elif op == 'room' and self.role in ('radio', 'station'):
            self.core.poll(s.id, room_turn=True)
        elif op == 'notice' and self.role in ('radio', 'station'):
            self.core._notice(plain(req['text'])[:256])
        else:
            raise ValueError()

    def update(self):
        core = self.core
        s = core.session
        core.poll(s.id)
        event = s.outstanding
        state = dict(sid=self.sid, seq=self.sequence, state=s.state, ready=s.ready, paused=s.paused,
                     door_pause=s.door_pause, run_id=s.run_id, turn_id=s.turn_id, input_mode=s.input_mode,
                     waiting_save=s.waiting_save, player=s.player.id if s.player else None,
                     drafting=core.message_ui.drafting, busy=core.message_ui.busy,
                     mail_busy=core.mail.busy, mail_draft=core.mail.drafting,
                     busy_link=s.connection.busy, room_waiting=core.board.room.waiting(core),
                     event=event.output_id if event else None)
        if state != self.last:
            self.last = state
            output = None
            if event:
                text = plain(event.text) if self.role == 'person' else event.text
                output = dict(kind=event.kind, text=text, output_id=event.output_id,
                              more=event.more, farewell=event.farewell)
            self.send(state=state, output=output)

    def tick(self, now):
        if now >= self.deadline:
            return 'BBS connection timed out.'
        if self.key and self.server.keys.get(self.key.token) != self.key:
            return 'This key is no longer approved. Goodbye.'
        try:
            data = self.sock.recv(4096)
            if not data:
                raise ConnectionError()
            self.incoming += data
        except BlockingIOError:
            pass
        if len(self.incoming) > 16384:
            raise ValueError()
        if b'\n' in self.incoming:
            raw, _, self.incoming = self.incoming.partition(b'\n')
            if reason := self.handle(json.loads(raw)):
                return reason
            self.deadline = now + 15
        if self.core:
            self.update()
        if self.outgoing:
            try:
                self.outgoing = self.outgoing[self.sock.send(self.outgoing):]
            except BlockingIOError:
                pass

    def close(self, reason):
        try:
            if reason:
                self.sock.send(self.outgoing + packet(dict(error=reason)))
        except OSError:
            pass
        self.sock.close()
        self.leave()


class Server:
    def __init__(self, service):
        self.service, self.config = service, service.config
        self.peers = set()
        self.keys = {}
        self.ssh_uid = None
        if self.config.ssh_user:
            self.ssh_uid = pwd.getpwnam(self.config.ssh_user).pw_uid
            if self.ssh_uid in (0, os.geteuid()):
                raise ValueError('use a separate unprivileged SSH account')
            if self.config.state_root.stat().st_mode & 0o077:
                raise ValueError('make the board state directory private (0700)')
        self.stopping = False

    def refresh(self):
        try:
            self.keys = read_keys(self.config)
        except (ValueError, OSError):
            self.keys = {}

    def serve(self):
        path = self.config.address
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder = path.parent.stat()
        if folder.st_uid != os.geteuid() or folder.st_mode & 0o022:
            raise ValueError('socket directory must belong to the board owner and only they may write it')
        with OwnerLock(str(path) + '.lock'), socket.socket(socket.AF_UNIX) as listener:
            if path.exists() or path.is_symlink():
                if not stat.S_ISSOCK(path.lstat().st_mode):
                    raise ValueError('not a socket')
                with socket.socket(socket.AF_UNIX) as probe, unix_address(path) as address:
                    probe.settimeout(.25)
                    try:
                        probe.connect(address)
                    except ConnectionRefusedError:
                        path.unlink()
                    else:
                        raise ValueError('socket already in use')
            with unix_address(path) as address:
                listener.bind(address)
            try:
                if self.ssh_uid is not None and path.stat().st_gid != folder.st_gid:
                    os.chown(path, -1, folder.st_gid)
                path.chmod(0o660 if self.ssh_uid is not None else 0o600)
                listener.listen(32)
                listener.setblocking(False)
                self.loop(listener)
            finally:
                path.unlink(missing_ok=True)
                for peer in self.peers:
                    peer.close('Board shutting down. Goodbye.')

    def loop(self, listener):
        refresh = 0
        while not self.stopping:
            now = time.monotonic()
            if self.ssh_uid is not None and now >= refresh:
                self.refresh()
                refresh = now + .5
            try:
                sock, _ = listener.accept()
            except BlockingIOError:
                pass
            else:
                try:
                    uid = peer_uid(sock)
                    if uid not in (os.geteuid(), self.ssh_uid) or len(self.peers) >= 128:
                        sock.close()
                    else:
                        self.peers.add(Peer(sock, uid, self))
                except OSError:
                    sock.close()
            for peer in tuple(self.peers):
                try:
                    reason = peer.tick(now)
                except Exception:
                    reason = 'BBS connection refused.'
                if reason:
                    peer.close(reason)
                    self.peers.remove(peer)
            self.service.reap()
            time.sleep(.01)


def build_parser():
    parser = argparse.ArgumentParser(prog='hfmodem bbs')
    commands = parser.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('serve', help='run a shared board')
    serve.add_argument('--config', required=True)
    keys = commands.add_parser('keys', help='manage approved SSH keys')
    keys.add_argument('--config', required=True)
    actions = keys.add_subparsers(dest='action', required=True)
    add = actions.add_parser('add')
    add.add_argument('--station', action='store_true', help='approve a radio entrance instead of a person')
    add.add_argument('name', help='callsign or station entrance name')
    add.add_argument('file', help='Ed25519 public key')
    actions.add_parser('list')
    actions.add_parser('remove').add_argument('id')
    return parser


def main(argv):
    args = build_parser().parse_args(argv)
    try:
        if sys.platform not in ('darwin', 'linux'):
            raise ValueError('BBS sharing requires macOS or Linux')
        config = load(args.config)
        if args.command == 'keys':
            manage(config, args)
        else:
            if config.ssh_host:
                raise ValueError('ssh_host selects a remote board')
            config.state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with Service(config, config_path=args.config) as service:
                server = Server(service)

                def stop(*_):
                    server.stopping = True

                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(sig, stop)
                server.serve()
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'BBS: {plain(str(error))}', file=sys.stderr)
        return 2
