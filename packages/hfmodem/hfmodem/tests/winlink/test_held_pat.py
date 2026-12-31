# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two real Pat stations and one that holds mail between them, on localhost."""
from dataclasses import replace
from pathlib import Path
import random
import select
import sys
import tempfile
import time

import pytest

from hfmodem.core.config import HeldMail as Rules
from hfmodem.station.listener import MODES, TYPED, VARA_HOSTS
from hfmodem.station.listener_mail import MailAnswer
from hfmodem.tests.station.test_listener import listener as listener
from hfmodem.winlink.client import write_inbox
from hfmodem.winlink.held import HeldMail
from hfmodem.winlink.message import Message
from hfmodem.winlink.telnet import TelnetP2P, listen
from .pat_peer import CACHE, PAT, PatPeer
from .test_pat_interop import content_equal

pytestmark = [pytest.mark.pat,
              pytest.mark.skipif(not PAT.is_file(), reason='run tools/pat_interop.py to install Pat'),
              pytest.mark.skipif(sys.platform != 'darwin', reason='Pat harness uses macOS localhost sandbox')]


class Holder:
    """The station's mail service, with a Pat process in place of each caller's radio."""

    def __init__(self, listener, root):
        self.listener, self.root = listener, root
        self.held = HeldMail(root / 'held', Rules(calls=['K1ABC']), 'W9SSJ')
        self.mail = MailAnswer(listener, client_sid='LOCAL-1', directory=root / 'mail',
                               held=self.held, prepare=lambda peer: ([], lambda session: write_inbox(session, root / 'mail')))

    def called_by(self, pat, mode, *, cut=None):
        """One call. `cut` drops the link after that many bytes from the caller."""
        listener, caller = self.listener, pat.call
        with listen() as server:
            host, port = server.getsockname()
            with pat.process('connect', f'telnet://{caller}@{host}:{port}/W9SSJ-10') as process:
                pipe = TelnetP2P.accept(server, expected_call=caller).socket
                try:
                    listener.hosts[mode] = replace(listener.hosts[mode], write=pipe.sendall)
                    listener.events[mode] += (
                        [('line', f'CONNECTED {caller} W9SSJ-10 500')] if mode in VARA_HOSTS or mode == 'sabir' else
                        [('line', 'TARGET W9SSJ-10'), ('line', f'CONNECTED {caller} 500')] if mode == 'ardop' else
                        [('line', f'(4) CONNECTED to {caller} via W9SSJ-10')])
                    listener.poll()
                    heard, limit = 0, time.monotonic() + 30
                    while mode in self.mail.exchanges:
                        assert time.monotonic() < limit
                        if select.select([pipe], [], [], .02)[0]:
                            data = pipe.recv(64)
                            heard += len(data)
                            if cut is not None and heard >= cut or not data:
                                break
                            listener.events[mode].append(('data', data))
                        listener.poll()
                finally:
                    pipe.close()
                listener.events[mode].append(
                    ('line', '(4) DISCONNECTED fm X' if mode == 'pactor' else 'DISCONNECTED'))
                listener.poll()
                process.wait(timeout=15)
        self.held._writer.submit(lambda: None).result()

    def states(self):
        return [row['state'] for row in self.held.listing(('held', 'delivered'))]


@pytest.fixture
def post(request, listener, record_property):
    runs = CACHE / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=request.node.name + '-', dir=runs))
    record_property('pat_evidence', str(root))
    holder = Holder(listener, root / 'station')
    yield holder, PatPeer(root / 'sender'), PatPeer(root / 'addressee', 'K1ABC')
    holder.mail.close()


@pytest.mark.parametrize('mode', [mode for mode in MODES if mode not in TYPED])
def test_pat_leaves_mail_and_the_addressees_pat_collects_it(post, mode):
    holder, sender, addressee = post
    message = sender.compose('By way of W9SSJ', to=['K1ABC'], attachment=bytes(range(256)) * 13)
    other = sender.compose('For a call not served', to=['K9ZZZ'])
    holder.called_by(sender, mode)
    assert holder.states() == ['held']
    assert (sender.mailbox / 'sent' / f'{message.mid}.b2f').exists()
    assert (sender.mailbox / 'out' / f'{other.mid}.b2f').exists()

    holder.called_by(addressee, mode)
    assert holder.states() == ['delivered']
    received = Message.parse((addressee.mailbox / 'in' / f'{message.mid}.b2f').read_bytes())
    content_equal(received, message)
    (addressee.mailbox / 'in' / f'{message.mid}.b2f').unlink()
    holder.called_by(addressee, mode)
    assert not list((addressee.mailbox / 'in').glob('*.b2f'))


def test_pat_dropped_mid_message_leaves_it_on_the_next_call(post):
    holder, sender, addressee = post
    message = sender.compose('Cut short', to=['K1ABC'], attachment=random.Random(1).randbytes(3000))
    holder.called_by(sender, 'vara', cut=1500)
    assert holder.states() == []
    assert (sender.mailbox / 'out' / f'{message.mid}.b2f').exists()
    partial = holder.held.room.partial(sender.call, message.mid)
    assert 0 < len(partial) < 1500
    holder.called_by(sender, 'vara')
    assert holder.states() == ['held']
    assert not holder.held.room.partial(sender.call, message.mid)
    assert holder.held.room.held_rows()[0]['raw'].startswith(partial)
    holder.called_by(addressee, 'ardop')
    content_equal(Message.parse((addressee.mailbox / 'in' / f'{message.mid}.b2f').read_bytes()), message)
