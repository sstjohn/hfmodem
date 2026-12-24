# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A receive that fails is never acknowledged, and what arrived is resumed.

`Gateway` files a message as sent on the rule wl2k-go v1.0.1 applies in
`handleOutbound` (fbb/b2f.go): the first byte after its bodies is `F` or `;`,
or our `FS` answered `-`. Nothing else tells it that a message arrived.
"""
from contextlib import contextmanager
import errno
import os
import re
import subprocess
import sys
import threading
import time

import pytest

from hfmodem.tests.winlink.test_b2_repairs import message
from hfmodem.tests.winlink.test_session import _connected, _proposal_block
from hfmodem.winlink import MailClient, compress, store, write_inbox
from hfmodem.winlink.store import InboxStore

SOH_LEN = 6                     # SOH, length, 't', NUL, one offset digit, NUL


def whole(wire):
    return wire


def body(blob, offset):
    """RMS Trimode's form: a restart leads with the blob's CRC and length."""
    digits = str(offset).encode()
    head = blob[:6] if offset else b''
    data = blob[offset:]
    wire = bytes((1, len(digits) + 3)) + b't\0' + digits + b'\0'
    for block in [head] * bool(head) + [data[i:i + 250] for i in range(0, len(data), 250)]:
        wire += bytes((2, len(block))) + block
    return wire + bytes((4, -sum(head + data) & 0xFF))


def answer_saved(session):
    """What the session says once the disk is done."""
    said, limit = b'', time.monotonic() + 30
    while session.stage == 'saving':
        assert time.monotonic() < limit
        said += session.feed(b'')
        time.sleep(.001)
    return said


class SlowDisk:
    """A disk whose sync takes `seconds` of the clock `tick` is given."""

    def __init__(self, monkeypatch, seconds):
        self.seconds, self.due, self.spend = seconds, None, None
        self.monkeypatch = monkeypatch
        self.started, self.ready = threading.Event(), threading.Event()
        real = os.fsync

        def fsync(fd):
            if threading.current_thread().name.startswith('save '):
                self.started.set()
                assert self.ready.wait(60)
            elif self.spend is not None:
                self.spend(self.seconds)
            real(fd)

        monkeypatch.setattr(store.os, 'fsync', fsync)

    @contextmanager
    def charging(self, spend):
        """`spend(s)` is called for every wait this thread makes and the disk
        does not end, so a wait costs the link's own clock what it would cost."""
        me, real = threading.current_thread(), threading.Condition.wait

        def wait(condition, timeout=None):
            got = real(condition, .5 if timeout is None else timeout)
            if not got and threading.current_thread() is me:
                spend(self.seconds if timeout is None else timeout)
            return got

        with self.monkeypatch.context() as patch:
            patch.setattr(threading.Condition, 'wait', wait)
            self.spend = spend
            try:
                yield
            finally:
                self.spend = None

    def tick(self, client, now):
        """Poll as the link's own loop does. True once the save is over."""
        if client.session.stage == 'saving' and self.due is None:
            assert self.started.wait(10)
            self.due = now + self.seconds
        if self.due is not None and now >= self.due:
            self.ready.set()
            for *_, save in client.session._saves:
                save.exception(10)
        client.poll()
        return self.ready.is_set()


def last_bytes_pending(box, send, clear=lambda: None, tail=2):
    """A client that lacks the last `tail` bytes of a mail, and those bytes."""
    msg = message()
    blob = compress(msg.render())
    client = MailClient(_connected(inbox_store=InboxStore([box], save_to=box)), send, clear)
    client.on_link_data(_proposal_block(f'FC EM {msg.mid} {len(msg.render())} {len(blob)} 0'))
    wire = body(blob, 0)
    client.on_link_data(wire[:-tail])
    return client, wire[-tail:], box / f'{msg.mid}.b2f'


class Gateway:
    def __init__(self, *messages):
        self.pending = {m.mid: (len(m.render()), compress(m.render())) for m in messages}
        self.answers = []

    def call(self, inbox, link=whole, *, reply_lost=False):
        """One connection: our session, with `link` standing for the radio."""
        s = _connected(inbox_store=InboxStore([inbox], save_to=inbox))
        offered = list(self.pending)
        said = s.feed(_proposal_block(*(f'FC EM {mid} {u} {len(blob)} 0'
                                        for mid, (u, blob) in self.pending.items())))
        answers = re.findall(rb'!\d+|[+=-]', said.split(b'\r')[0][3:])
        self.answers.append(said.split(b'\r')[0].decode())
        wire = b''
        for mid, answer in zip(offered, answers):
            if answer == b'-':
                del self.pending[mid]
            elif answer != b'=':
                wire += body(self.pending[mid][1], int(answer[1:] or 0))
        if wire:
            said = s.feed(link(wire)) + answer_saved(s)
            if said[:1] in (b'F', b';') and not reply_lost:
                self.pending = {m: v for m, v in self.pending.items() if m not in offered}
        write_inbox(s, inbox)
        return s


def cut(at):
    return lambda wire: wire[:at]


LOST = lambda wire: wire[:SOH_LEN + 2 * 252 + 60] + wire[SOH_LEN + 2 * 252 + 91:]
REPEATED = lambda wire: wire[:SOH_LEN + 2 * 252 + 60] + wire[SOH_LEN + 2 * 252 + 29:]
BAD_CHECKSUM = lambda wire: wire[:-1] + bytes((wire[-1] ^ 1,))


@pytest.mark.parametrize('link,reply_lost,failed,resumed', [
    (cut(SOH_LEN + 252 + 40), False, False, 'FS !288'),
    (cut(SOH_LEN + 2 * 252), False, False, 'FS !500'),
    (cut(-1), False, False, 'FS !{size}'),
    (whole, True, False, 'FS -'),
    (LOST, False, True, 'FS !500'),
    (REPEATED, False, True, 'FS !500'),
    (BAD_CHECKSUM, False, True, 'FS +'),
], ids=['mid-block', 'between-blocks', 'before-checksum', 'after-checksum',
        'bytes-lost', 'bytes-repeated', 'bad-checksum'])
def test_every_failure_point_leaves_one_copy_after_the_next_call(
        tmp_path, link, reply_lost, failed, resumed):
    msg = message()
    gateway = Gateway(msg)
    size = len(gateway.pending[msg.mid][1])
    first = gateway.call(tmp_path, link, reply_lost=reply_lost)
    assert bool(first.failure) == first.receive_failed == failed
    assert msg.mid in gateway.pending
    assert first.feed(b'FF\r') == b'' or not first.failure

    second = gateway.call(tmp_path)
    assert gateway.answers == ['FS +', resumed.format(size=size)]
    assert not second.failure and not gateway.pending
    assert [m.render() for m in first.inbox + second.inbox] == [msg.render()]
    assert [p.name for p in tmp_path.glob('*.b2f')] == [f'{msg.mid}.b2f']
    assert not list(tmp_path.glob('*.partial.lzh'))


def test_a_batch_whose_second_message_breaks_acknowledges_neither(tmp_path):
    messages = [message(f'BATCH{i:07}') for i in range(2)]
    gateway = Gateway(*messages)
    first_len = len(body(gateway.pending[messages[0].mid][1], 0))
    first = gateway.call(tmp_path, lambda wire: wire[:first_len] + LOST(wire[first_len:]))
    assert first.receive_failed and [m.mid for m in first.inbox] == [messages[0].mid]
    assert len(gateway.pending) == 2
    second = gateway.call(tmp_path)
    assert gateway.answers == ['FS ++', 'FS -!500'] and not gateway.pending
    assert [m.mid for m in second.inbox] == [messages[1].mid]


def test_a_partial_the_restart_head_contradicts_is_discarded_not_joined(tmp_path):
    msg = message()
    gateway = Gateway(msg)
    usize, blob = gateway.pending[msg.mid]
    path = tmp_path / f'{msg.mid}.partial.lzh'
    path.write_bytes(bytes((blob[0] ^ 1,)) + blob[1:500])
    first = gateway.call(tmp_path)
    assert 'restart head' in first.failure and not first.received_blocks
    assert not path.exists() and gateway.pending
    second = gateway.call(tmp_path)
    assert gateway.answers == ['FS !500', 'FS +']
    assert [m.render() for m in second.inbox] == [msg.render()]


def test_a_restart_from_zero_replaces_the_offset_asked_for(tmp_path):
    msg = message()
    gateway = Gateway(msg)
    usize, blob = gateway.pending[msg.mid]
    path = tmp_path / f'{msg.mid}.partial.lzh'
    path.write_bytes(blob[:500])
    short = gateway.call(tmp_path, lambda wire: body(blob, 0)[:SOH_LEN + 252])
    assert not short.failure and path.read_bytes() == blob[:500]
    done = gateway.call(tmp_path, lambda wire: body(blob, 0))
    assert [m.render() for m in done.inbox] == [msg.render()] and not gateway.pending


def test_k4msu_0655_keeps_the_3760_bytes_a_repeated_proposal_packet_broke(tmp_path):
    # K4MSU-80 12-18 07:04:10Z: the packet `1751 ` came up twice, the second
    # time where the SOH was due.
    path = tmp_path / 'HUTT7X0LATTE.partial.lzh'
    before = b'\0\0' + (11751).to_bytes(4, 'little') + bytes(3754)
    path.write_bytes(before)
    s = _connected(inbox_store=InboxStore([tmp_path]))
    assert s.feed(b'FC EM HUTT7X0LATTE 11751 4323 0\rF> BF\r') == b'FS !3760\r'
    assert s.feed(b'1751 ') == b''
    assert s.receive_failed and 'began 0x31, not SOH' in s.failure
    write_inbox(s, tmp_path)
    assert path.read_bytes() == before
    again = _connected(inbox_store=InboxStore([tmp_path]))
    assert again.feed(b'FC EM HUTT7X0LATTE 11751 4323 0\rF> BF\r') == b'FS !3760\r'


def test_ve3kpg_0615_keeps_the_499_bytes_when_the_restart_overruns(tmp_path):
    # VE3KPG-40 12-19 06:17Z: FS !499, a head of 7e0c c8300000, then more
    # than the 4159 bytes owed. The saved prefix is not what overran.
    path = tmp_path / 'UF8GU0GJ2Y72.partial.lzh'
    before = bytes.fromhex('7e0cc8300000') + bytes(493)
    path.write_bytes(before)
    s = _connected(inbox_store=InboxStore([tmp_path]))
    assert s.feed(b'FC EM UF8GU0GJ2Y72 12488 4658 0\rF> 06\r') == b'FS !499\r'
    assert s.feed(b'\x01\x06t\x00499\x00\x02\x06' + before[:6]
                  + (b'\x02\xfa' + bytes(250)) * 17) == b''
    assert 'more than the proposed 4658 bytes' in s.failure and s.receive_failed
    write_inbox(s, tmp_path)
    assert path.read_bytes() == before


def test_ve3kpg_0405_repeated_head_leaves_nothing_saved_and_says_nothing(tmp_path):
    # VE3KPG-80 12-20 04:23:39Z: the 31-byte body, then the long that repeated
    # it from byte 0.
    head = bytes.fromhex('013852653a20573953534a20504143544f52206c6f6e672074657374207669')
    long = bytes.fromhex('013852653a20573953534a20504143544f52206c6f6e67207465737420766961'
                         '204b344d535520323032362d31322d313920303435327a00300002fae2b3d130'
                         '0000ecf57a')
    s = _connected(inbox_store=InboxStore([tmp_path]))
    assert s.feed(b'FC EM 9O97ZIN2BCAF 12497 4669 0\rF> 01\r') == b'FS +\r'
    assert s.feed(head) + s.feed(long) == b''
    assert s.receive_failed and 'unreadable SOH header' in s.failure
    assert write_inbox(s, tmp_path) == []


def test_a_link_that_ends_mid_block_keeps_every_byte_before_it(tmp_path):
    from types import SimpleNamespace
    from hfmodem.shrike.p3progress import MailProgress
    msg = message()
    blob = compress(msg.render())
    s = _connected(inbox_store=InboxStore([tmp_path]))
    s.feed(_proposal_block(f'FC EM {msg.mid} {len(msg.render())} {len(blob)} 0'))
    s.feed(body(blob, 0)[:SOH_LEN + 252 + 40])
    MailProgress(SimpleNamespace(session=s, _watch=lambda: None),
                 SimpleNamespace(_link_generation=1)).link_down()
    assert 'link ended' in s.failure and s.partial_block == blob[:288]


def drop_after(size):
    return lambda wire: wire[:SOH_LEN + size // 250 * 252]


def refuse(wire):
    return b'*** Unexpected response to proposal\r'


def overrun(wire):
    block = 8 + 8                 # past a three-digit offset's SOH and head
    return wire[:block + 252] + wire[block:]


def quit_instead(wire):
    return b'FQ\r'


def nothing(wire):
    return b''


def broken_framing(wire):
    return wire[:20] + wire[50:]


NEVER_HONOURED = [refuse, quit_instead, overrun, nothing, broken_framing, cut(5), cut(8 + 8 + 2)]


@pytest.mark.parametrize('broken', NEVER_HONOURED)
def test_a_gateway_that_never_honours_a_resume_still_delivers(tmp_path, broken):
    msg = message()
    gateway = Gateway(msg)
    path = tmp_path / f'{msg.mid}.partial.lzh'

    def link(wire):
        return broken(wire) if gateway.answers[-1].startswith('FS !') else cuts.pop(0)(wire)

    # The whole copies stop short of, then past, the saved 500 bytes.
    cuts = [drop_after(500), drop_after(250), drop_after(750), whole]
    sizes = []
    for _ in range(10):
        gateway.call(tmp_path, link)
        sizes.append(path.stat().st_size if path.exists() else None)
    assert gateway.answers == ['FS +', *['FS !500'] * 2, 'FS +', *['FS !500'] * 2, 'FS +',
                               *['FS !750'] * 2, 'FS +']
    assert sizes == [500] * 6 + [750] * 3 + [None]
    assert not gateway.pending
    assert (tmp_path / f'{msg.mid}.b2f').read_bytes() == msg.render()
    assert not list(tmp_path.glob('*.partial.*'))


@pytest.mark.parametrize('failures', [1, 2, 3])
@pytest.mark.parametrize('broken', NEVER_HONOURED)
def test_links_of_300_bytes_deliver_whatever_broke_the_first_resumes(tmp_path, broken, failures):
    gateway = Gateway(message())
    size, = (len(blob) for _, blob in gateway.pending.values())
    gateway.call(tmp_path, drop_after(500))
    for _ in range(failures):
        gateway.call(tmp_path, broken)
    links = 0
    while gateway.pending:
        gateway.call(tmp_path, cut(310))
        links += 1
        assert links <= size // 250 + 2


def test_a_resume_that_advances_starts_the_count_again(tmp_path):
    msg = message()
    gateway = Gateway(msg)
    for link in (drop_after(500), nothing, cut(8 + 8 + 252), refuse, nothing, whole):
        done = gateway.call(tmp_path, link)
    assert gateway.answers == ['FS +', 'FS !500', 'FS !500', 'FS !750', 'FS !750', 'FS +']
    assert [m.render() for m in done.inbox] == [msg.render()] and not gateway.pending


def test_the_count_follows_copies_of_a_partial_kept_in_several_directories(tmp_path):
    msg = message()
    gateway = Gateway(msg)
    usize, blob = gateway.pending[msg.mid]
    flights = [tmp_path / name for name in 'abc']
    for flight in flights[1:]:
        flight.mkdir()
        (flight / f'{msg.mid}.partial.lzh').write_bytes(blob[:500])
    answers = []
    for _ in range(4):
        s = _connected(inbox_store=InboxStore(flights))
        answers.append(s.feed(_proposal_block(f'FC EM {msg.mid} {usize} {len(blob)} 0')))
        s.feed(body(blob, 500 if b'!' in answers[-1] else 0)[:8])
        write_inbox(s, flights[0])
    assert answers == [b'FS !500\r', b'FS !500\r', b'FS +\r', b'FS !500\r']


def test_a_corrupt_whole_copy_leaves_the_saved_partial_alone(tmp_path):
    msg = message()
    gateway = Gateway(msg)
    for link in (drop_after(500), refuse, refuse, BAD_CHECKSUM):
        gateway.call(tmp_path, link)
    assert (tmp_path / f'{msg.mid}.partial.lzh').stat().st_size == 500
    gateway.call(tmp_path)
    assert gateway.answers == ['FS +', *['FS !500'] * 2, 'FS +', 'FS !500']
    assert not gateway.pending


def test_a_message_that_cannot_be_saved_is_not_acknowledged(tmp_path, monkeypatch):
    messages = [message(f'BATCH{i:07}') for i in range(2)]
    gateway = Gateway(*messages)
    replace, full = store.os.replace, True

    def no_room(source, target):
        if full and str(target).endswith(f'{messages[1].mid}.b2f'):
            raise OSError(errno.ENOSPC, 'No space left on device')
        replace(source, target)

    monkeypatch.setattr(store.os, 'replace', no_room)
    first = gateway.call(tmp_path)
    assert first.receive_failed and 'No space left on device' in first.failure
    assert messages[1].mid in first.failure and len(gateway.pending) == 2
    assert [p.name for p in tmp_path.glob('*.b2f')] == [f'{messages[0].mid}.b2f']
    assert not list(tmp_path.glob('.*.tmp'))
    full = False
    second = gateway.call(tmp_path)
    assert not second.failure and not gateway.pending
    assert gateway.answers[1].startswith('FS -!')
    assert sorted(p.read_bytes() for p in tmp_path.iterdir()) == sorted(m.render() for m in messages)


def test_the_message_is_on_disk_before_the_reply_is_returned(tmp_path):
    msg = message()
    blob = compress(msg.render())
    s = _connected(inbox_store=InboxStore(save_to=tmp_path / 'new' / 'mail'))
    s.feed(_proposal_block(f'FC EM {msg.mid} {len(msg.render())} {len(blob)} 0'))
    assert s.feed(body(blob, 0)) + answer_saved(s) == b'FF\r'
    path = tmp_path / 'new' / 'mail' / f'{msg.mid}.b2f'
    assert path.read_bytes() == msg.render()
    assert write_inbox(s, path.parent) == [path]


def test_a_full_disk_leaves_the_saved_partial_whole(tmp_path, monkeypatch, capsys):
    msg = message()
    gateway = Gateway(msg)
    gateway.call(tmp_path, drop_after(500))
    before = (tmp_path / f'{msg.mid}.partial.lzh').read_bytes()

    def no_room(fd):
        raise OSError(errno.ENOSPC, 'No space left on device')

    monkeypatch.setattr(store.os, 'fsync', no_room)
    gateway.call(tmp_path, cut(8 + 8 + 252))
    assert (tmp_path / f'{msg.mid}.partial.lzh').read_bytes() == before
    assert 'could not be saved' in capsys.readouterr().out


def test_a_failed_receive_clears_what_is_still_queued():
    sent = []
    client = MailClient(_connected(), sent.append, lambda: sent.append('cleared'))
    client.on_link_data(_proposal_block('FC EM 9O97ZIN2BCAF 12497 4669 0'))
    client._pending.append(b'FS +\r')
    client.on_link_data(b'1751 ')
    client.on_link_data(b'more')
    assert client.session.receive_failed and sent == [b'FS +\r', 'cleared']


def test_a_slow_disk_holds_the_reply_and_not_the_receive_thread(tmp_path, monkeypatch):
    disk, sent = SlowDisk(monkeypatch, 3), []
    client, tail, path = last_bytes_pending(tmp_path, sent.append)
    sent.clear()
    client.on_link_data(tail)
    assert not disk.tick(client, 0) and not disk.tick(client, 2.9)
    assert client.session.stage == 'saving' and not sent and not path.exists()
    assert disk.tick(client, 3) and sent == [b'FF\r'] and path.exists()


def test_a_link_that_ends_during_the_save_still_keeps_the_message(tmp_path, monkeypatch):
    msg = message()
    disk, sent = SlowDisk(monkeypatch, 3), []
    client, tail, path = last_bytes_pending(tmp_path, sent.append)
    sent.clear()
    client.on_link_data(tail)
    client.session._fail('link ended')
    threading.Timer(.05, disk.ready.set).start()
    assert write_inbox(client.session, tmp_path) == [path]
    assert path.read_bytes() == msg.render() and not sent
    assert [m.mid for m in client.session.inbox] == [msg.mid]
    gateway = Gateway(msg)
    gateway.call(tmp_path)
    assert gateway.answers == ['FS -']


def test_ids_that_differ_only_in_case_are_kept_apart(tmp_path):
    upper, lower = message('CASEFOLD0001'), message('casefold0001')
    gateway = Gateway(upper, lower)
    gateway.call(tmp_path, drop_after(500))
    gateway.call(tmp_path)
    assert not gateway.pending
    assert (tmp_path / 'CASEFOLD0001.b2f').read_bytes() == upper.render()
    assert sorted(p.read_bytes() for p in tmp_path.iterdir()) == sorted(
        m.render() for m in (upper, lower))
    again = Gateway(upper, lower)
    again.call(tmp_path)
    assert again.answers == ['FS --']


def test_files_under_the_plain_name_of_a_lowercase_id_are_still_found(tmp_path):
    upper, lower = message('CASEFOLD0001'), message('casefold0001')
    (tmp_path / 'casefold0001.b2f').write_bytes(lower.render())
    gateway = Gateway(upper, lower)
    gateway.call(tmp_path)
    assert gateway.answers == ['FS +-'] and not gateway.pending
    assert sorted(p.read_bytes() for p in tmp_path.iterdir()) == sorted(
        m.render() for m in (upper, lower))

    other = message('lowercase001')
    gateway = Gateway(other)
    blob = gateway.pending[other.mid][1]
    (tmp_path / 'lowercase001.partial.lzh').write_bytes(blob[:500])
    gateway.call(tmp_path)
    assert gateway.answers == ['FS !500'] and not gateway.pending
    assert not list(tmp_path.glob('*.partial.*'))


def test_opening_the_store_clears_only_what_a_dead_process_left(tmp_path):
    ended = subprocess.Popen([sys.executable, '-c', ''])
    ended.wait()
    dead = [tmp_path / f'.{name}.{ended.pid}{thread}.tmp' for name, thread in (
        ('HELLO0000001.b2f', ''), ('HELLO0000001.partial.lzh', '-7'),
        ('HELLO0000001.partial.resumes', '-7'))]
    kept = [tmp_path / f'.HELLO0000001.b2f.{os.getppid()}-7.tmp',
            tmp_path / f'.HELLO0000001.b2f.{os.getpid()}.tmp',
            tmp_path / f'.notes.txt.{ended.pid}.tmp']
    for path in dead + kept:
        path.write_bytes(b'')
    InboxStore([tmp_path])
    assert sorted(tmp_path.iterdir()) == sorted(kept)
