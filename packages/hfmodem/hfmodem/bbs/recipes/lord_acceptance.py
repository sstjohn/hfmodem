# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Real LORD acceptance, shared by opt-in tests and the standalone proof.

Native Node execution belongs outside the armed pytest hermetic guard.
"""
import json
from pathlib import Path
import time
import re

from .lord_smoke import Realm


class StreamWriter:
    """In-memory transport with controllable delivery for the idle proof."""
    def __init__(self):
        self.sent = bytearray()
        self.data = bytearray()
        self.limit = 4096
        self.sequence = 0

    def begin(self, token, output_id, size):
        self.data.clear()

    def write(self, token, output_id, data):
        count = min(self.limit, len(data))
        self.data.extend(data[:count])
        self.sent.extend(data[:count])
        return count

    def drain(self, token, output_id):
        from ..frontends.stream import Drain
        self.sequence += 1
        return Drain(token, output_id, len(self.data), len(self.data), self.sequence)

    def abort(self, token, reason):
        pass


class LordStream:
    def __init__(self,installation,state, *, utf8=False, fixture=False):
        from hfmodem.bbs.config import BBSConfig, Limits
        from hfmodem.bbs.frontends.stream import StreamPump
        from hfmodem.bbs.games.lord import LordFactory
        from .lord_smoke import SmokeLordFactory
        from hfmodem.bbs.service import Service
        self.state=Path(state)
        self.inputs=[]
        self.world=self.state/'games/lord/world'
        config=BBSConfig(state_root=state,limits=Limits(idle_seconds=60,connection_seconds=900,door_seconds_per_day=900))
        factory = SmokeLordFactory if fixture else LordFactory
        self.service=Service(config,games={'lord':factory(installation,self.world)})
        self.utf8 = utf8
        self.encoding = 'utf-8' if utf8 else 'ascii'
        self.writer=StreamWriter()
        self.writer.limit=4096
        self.pump=StreamPump(self.service.core,self.writer)

    @property
    def session(self):
        return self.service.core.session

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        try:
            self.hangup()
        finally:
            try:
                self.service.close()
            finally:
                (self.state/'stream.txt').write_text(self.writer.sent.decode(self.encoding))
                (self.state/'inputs.json').write_text(json.dumps(self.inputs,ensure_ascii=False,indent=2)+'\n')

    def settle(self):
        import time
        deadline=time.monotonic()+20
        while time.monotonic()<deadline:
            self.pump.tick()
            s=self.session
            if s.state=='closed': raise AssertionError('LORD closed before boundary')
            if not self.pump.event and not self.pump.lines and not s.outstanding and (s.paused or s.door_pause and not s.pending):
                self.pump.receive(self.pump.token,b'BBS MORE\r')
            if (s.ready and not s.pending and not s.outstanding and not self.service.core._jobs
                    and not self.pump.lines and not self.pump.event):
                return
            time.sleep(.005)
        raise AssertionError('LORD stream input boundary timed out')

    def send(self,line):
        self.inputs.append(line)
        baseline=len(self.writer.sent)
        self.pump.receive(self.pump.token,(line+'\r').encode())
        self.settle()
        return self.writer.sent[baseline:].decode(self.encoding)

    def enter(self,peer,name):
        self.pump.up('ptc',1,peer,{'page_bytes':512, 'utf8':self.utf8})
        self.settle()
        text=self.send('PLAY lord')
        if self.session.state != 'playing':
            raise AssertionError('LORD failed to start through stream: '+text[-1000:])
        for _ in range(80):
            if 'Your choice, warrior?' in text: text=self.send('E')
            elif self.session.input_mode=='line' and 'Name:' in text: text=self.send(name)
            elif 'want to join' in text or f'{name}? [Y]' in text: text=self.send('Y')
            elif 'gender?' in text: text=self.send('M')
            elif 'Pick one.' in text: text=self.send('K')
            elif '(C)ontinue' in text: text=self.send('C')
            elif 'The Town Square' in text and self.session.input_mode=='key': return
            else: raise AssertionError('unexpected LORD stream request: '+text[-500:])
        raise AssertionError('LORD stream creation did not reach town')

    def run_for(self,seconds):
        import time
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            self.pump.tick()
            time.sleep(.01)

    def hangup(self):
        import time
        if self.pump.token: self.pump.down(self.pump.token,'acceptance hangup')
        deadline=time.monotonic()+5
        while not self.service.core.quiescent and time.monotonic()<deadline:
            self.service.core.tick()
            time.sleep(.005)
        assert self.service.core.quiescent


def check_shared_realm_a_b_a_and_kill_a_enter_b(realm):
    realm.enter('a'*32,'Alpha')
    realm.fight()
    first=realm.stats()
    realm.quit()
    realm.enter('b'*32,'Bravo')
    second=realm.stats()
    assert second['name']=='Bravo' and first['name']=='Alpha'
    assert second['exp'] < first['exp']
    realm.quit()
    realm.enter('a'*32,'Alpha')
    assert realm.stats()==first
    realm.kill()
    realm.enter('b'*32,'Bravo')
    assert realm.stats()==second
    realm.bank(10,5)
    committed=realm.stats()
    realm.quit()
    realm.enter('a'*32,'Alpha')
    assert realm.stats()==first
    realm.quit()
    realm.enter('b'*32,'Bravo')
    assert realm.stats()==committed


def check_nonexpert_shop_progression_and_reentry(realm,shop):
    realm.enter('a'*32,'Alpha')
    before=realm.stats()
    shown=realm.progress(shop)
    after=realm.stats()
    if shop in ('armour','weapons'):
        assert all(f'{i}.' in shown for i in range(1,16))
        field='arm' if shop=='armour' else 'weapon'
        assert after[field] == before[field] and after['gold'] < before['gold']
        assert 'takes' in shown.lower()
        assert ('Wonderful!' if shop=='armour' else 'Great!') in shown
    elif shop=='healer':
        assert after['hp']==after['hp_max']
    else:
        assert after['bank']==before['bank']+5
        assert after['gold']==before['gold']-5
    realm.quit()
    realm.enter('a'*32,'Alpha')
    assert realm.stats()==after


def check_mail_logical_lines_projection_wrapping_and_blank(realm):
    realm.enter('b'*32,'Bravo')
    realm.quit()
    realm.enter('a'*32,'Alpha')
    realm.mail(['Hello','café 😀','x'*76,'word '*25,'   ',''],recipient='Bravo')
    body=realm.mail_body()
    assert 'Hello' in body and 'cafe ?' in body
    assert 'x'*75 in body and 'x' in body
    assert realm.mode=='key'


def check_no_local_idle_timer_and_deadline_wins(realm):
    realm.enter('a'*32,'Alpha')
    realm.wait_alive(61)
    realm.wait_alive(61)
    assert realm.adapter.alive
    realm.adapter.close('idle proof complete')
    realm.wait_exit(5)
    cutoff=time.monotonic()+6
    realm.enter('a'*32,'Alpha',deadline=cutoff)
    realm.wait_exit(6)
    assert time.monotonic()<cutoff
    assert not realm.adapter.alive


def check_mail_hello_blank_and_projection_through_stream(installation,tmp_path):
    with LordStream(installation,tmp_path) as game:
        game.enter('K2ABC','MORE')
        game.hangup()
        game.enter('K1ABC','Alpha')
        game.send('W')
        assert game.session.input_mode=='line'
        game.send('MORE')
        if game.session.input_mode=='key': game.send('Y')
        assert game.session.input_mode=='line'
        game.send('Hello')
        game.send('MORE')
        assert game.session.input_mode=='line'
        shown=game.send('café 😀')
        assert 'cafe ?' in shown
        assert game.session.input_mode=='line'
        game.send('')
        assert game.session.input_mode=='key'
        assert not game.pump.lines and not game.pump.partial
        import sqlite3
        with sqlite3.connect(game.world/'lord.db') as db:
            body='\n'.join(row[0] for row in db.execute('SELECT line FROM mail ORDER BY id'))
        assert 'Hello' in body and 'MORE' in body and 'cafe ?' in body


def check_bbs_idle_authority_during_delivery_paging_then_idle(installation,tmp_path):
    with LordStream(installation,tmp_path) as game:
        game.enter('K1ABC','Alpha')
        game.writer.limit=0
        game.pump.receive(game.pump.token,b'V\r')
        end=time.monotonic()+10
        while not game.session.outstanding and time.monotonic()<end:
            game.pump.tick();time.sleep(.005)
        assert game.session.outstanding
        game.run_for(61)
        assert game.session.state=='playing' and game.session.adapter.alive
        game.writer.limit=4096
        game.settle()
        for _ in range(3):
            game.run_for(21)
            game.send('BBS REPEAT')
        assert game.session.adapter.alive
        game.run_for(59)
        assert game.session.state=='playing'
        end=time.monotonic()+3
        while game.session.state!='closed' and time.monotonic()<end:
            game.pump.tick();time.sleep(.005)
        assert game.session.state=='closed'


def check_blackjack_page(text, *, utf8, stage):
    """Assert actual projected card rows, including a positioned hit redraw."""
    suit = ('♠', '♥', '♣', '♦') if utf8 else ('S', 'H', 'C', 'D')
    assert '\x1b' not in text, 'raw terminal control on Blackjack wire'
    if stage == 'deal':
        for rank, symbol in (('A', suit[0]), ('K', suit[1]), ('10', suit[2])):
            assert re.search(r'\|'+rank+re.escape(symbol)+r'\s*\|', text), 'missing card '+rank+symbol
        assert re.search(r'Dealer:\s*\?', text), 'hidden dealer total exposed'
        assert '7'+suit[3] not in text, 'hidden dealer card exposed'
        assert re.search(r'You:\s*20\b', text), 'wrong initial player total'
    elif stage == 'hit':
        assert re.search(r'\|K'+re.escape(suit[1])+r'\s*\|\s*\|A'+re.escape(suit[1])+r'\s*\|', text), 'positioned hit overwrote an existing card'
        assert re.search(r'Dealer:\s*\?', text), 'hit exposed hidden dealer total'
        assert re.search(r'You:\s*21\b', text), 'positioned total did not update'
        assert '7'+suit[3] not in text, 'hit exposed hidden dealer card'
    else:
        assert stage == 'stay'
        assert re.search(r'\|7'+re.escape(suit[3])+r'\s*\|', text), 'dealer reveal missing after stay'
        assert re.search(r'Dealer:\s*18\b', text), 'dealer redraw total missing'


def check_blackjack_ranks_hidden_card_and_redraw_through_stream(installation, tmp_path, *, utf8):
    from .lord_smoke import seed_blackjack
    with LordStream(installation, tmp_path, utf8=utf8, fixture=True) as game:
        game.enter('K1ABC', 'Alpha')
        game.hangup()
        seed_blackjack(game.world)
        game.enter('K1ABC', 'Alpha')
        game.send('F')
        assert 'DarkCloak Tavern' in game.send('T')
        assert '(G)ive the game a chance' in game.send('R')
        assert game.session.input_mode == 'key'
        shown = game.send('G')
        assert game.session.input_mode == 'line', shown
        check_blackjack_page(game.send(''), utf8=utf8, stage='deal')
        check_blackjack_page(game.send('H'), utf8=utf8, stage='hit')
        check_blackjack_page(game.send('S'), utf8=utf8, stage='stay')


def prove(installation, root):
    """Run each acceptance in fresh state; publish evidence only after success."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root/'receipt.json').unlink(missing_ok=True)
    checks = {}
    realm_checks = [
        ('shared_realm_a_b_a_kill_a_enter_b', check_shared_realm_a_b_a_and_kill_a_enter_b),
        *((shop, lambda realm, shop=shop: check_nonexpert_shop_progression_and_reentry(realm, shop))
          for shop in ('armour', 'weapons', 'healer', 'bank')),
        ('mail_lines_projection_wrapping_blank', check_mail_logical_lines_projection_wrapping_and_blank),
        ('no_local_idle_and_deadline', check_no_local_idle_timer_and_deadline_wins),
    ]
    for name, check in realm_checks:
        print('LORD acceptance: '+name, flush=True)
        with Realm(Path(installation), root/name) as realm:
            try:
                check(realm)
            finally:
                (root/(name+'.txt')).write_text(''.join(realm.transcript))
        checks[name] = 'passed'
    for name, check in (
        ('stream_mail_hello_blank_projection', check_mail_hello_blank_and_projection_through_stream),
        ('bbs_idle_delivery_paging', check_bbs_idle_authority_during_delivery_paging_then_idle),
        *((f'stream_blackjack_{encoding}', lambda installation, state, utf8=utf8:
           check_blackjack_ranks_hidden_card_and_redraw_through_stream(installation, state, utf8=utf8))
          for encoding, utf8 in (('ascii', False), ('utf8', True))),
    ):
        print('LORD acceptance: '+name, flush=True)
        check(Path(installation), root/name)
        checks[name] = 'passed'
    (root/'receipt.json').write_text(json.dumps(checks, indent=2)+'\n')
    return checks
