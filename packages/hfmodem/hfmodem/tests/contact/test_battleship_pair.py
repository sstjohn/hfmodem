# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Battleship between two chats joined by the real VARA modem code, across a lost link."""
from types import SimpleNamespace

from hfmodem.contact import vchat as v
from hfmodem.contact.battleship_play import battle
from hfmodem.contact.bbs import HostCatalog
from hfmodem.kestrel.vara import vara_arq as arq
from hfmodem.tests.contact.test_battleship_play import FLEET
from hfmodem.tests.contact.test_kestrel_pair import Channel, Peer


def test_a_game_goes_on_after_the_link_and_a_shot_are_lost(tmp_path, monkeypatch):
    def connect():
        """Both chats as they start, linked over a clear channel."""
        channel = Channel(None, 65536)
        monkeypatch.setattr(arq, 'time', SimpleNamespace(monotonic=channel.clock))
        a, b = (Peer(channel, call, 500, tmp_path / call, HostCatalog()) for call in ('N0CALL', 'N1CALL'))
        b.command('/cq 11')
        channel.until(lambda: b.flow.state == v.State.WAITING and not channel.air, 'CQ slot wait')
        a.command('/call N1CALL 11')
        channel.until(lambda: all(p.client.connected and p.session.steps is None for p in (a, b)), 'connect')
        return channel, a, b

    def game(peer):
        return peer.session.games.store.all()[0]

    def shoot(shooter, target, square):
        count = len(battle(game(shooter)).moves) + 2
        shooter.command(f'/battleship {square}')
        channel.until(lambda: all(len(battle(game(p)).moves) == count for p in (shooter, target)), f'the answer to {square}')

    channel, a, b = connect()
    a.command('/game invite battleship')
    channel.until(lambda: any('invites you' in str(line) for line in b.said), 'invitation')
    b.command('/game accept')
    channel.until(lambda: game(a).status == 'playing', 'acceptance')
    for peer in (a, b):
        for start, length, way in FLEET:
            peer.command(f'/battleship place {start} {length} {way}')
    shoot(a, b, 'a1')
    shoot(b, a, 'a2')
    a.command('/battleship b1')
    # Neither chat steps again: the shot is lost with the link, and both programs start afresh.
    channel, a, b = connect()
    a.command('/game resume')
    channel.until(lambda: any('/game resume battleship answers' in str(line) for line in b.said), 'their resume')
    b.command('/game resume')
    channel.until(lambda: any('has not got your b1' in str(line) for line in a.said), 'resume')
    a.command('/battleship again')
    channel.until(lambda: all(len(battle(game(p)).moves) == 6 for p in (a, b)), 'the lost shot')
    shoot(b, a, 'a3')
    assert battle(game(a)).moves == battle(game(b)).moves == ['a1', 'H', 'a2', 'M', 'b1', 'H', 'a3', 'H']
    assert not [detail for p in (a, b) for kind, detail in p.notices if kind == 'error']
