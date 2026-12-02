# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Disposable-realm operator acceptance for the pinned LORD door profile."""
import json
from contextlib import closing
from pathlib import Path
import signal
import os
import sqlite3
import time

from ..games.lord import NODE, LordAdapter as RuntimeLordAdapter, LordContext, LordFactory
from ..model import Presentation
from ..install import InstallError
from ..store import WorldLock


def random_fixture():
    # Fisher-Yates draws for dealer AS / player KH / hidden 7D / player 10C,
    # then AH on hit. All other cards remain a complete, unique deck.
    prefix = [0, 25, 45, 35, 13]
    desired = prefix + [card for card in range(52) if card not in prefix]
    deck = list(range(52))
    draws = []
    for size in range(52, 1, -1):
        index = deck.index(desired[size-1], 0, size)
        draws.append((index+.25)/size)
        deck[size-1], deck[index] = deck[index], deck[size-1]
    return ('const draws = '+json.dumps(draws)+';\nlet draw = 0;\n'
            'Math.random = () => {\n'
            ' const stack = new Error().stack;\n'
            " if (stack.includes('Blackjack.shuffle')) return draws[draw++ % draws.length];\n"
            " if (stack.split('\\n')[3]?.includes('DarkhorseTavern.run')) return 17.25/25;\n"
            ' return 0;\n};\n')


def seed_blackjack(world):
    """Give disposable proof players a horse and a legal minimum wager."""
    with WorldLock(Path(world)/'.world.lock'), closing(sqlite3.connect(Path(world)/'lord.db')) as db, db:
        records = list(db.execute('SELECT idx, data FROM players'))
        assert records, 'Blackjack fixture has no player'
        for idx, data in records:
            record = json.loads(data)
            record.update(horse=True, gold=2000)
            db.execute('UPDATE players SET data=? WHERE idx=?', (json.dumps(record), idx))


class LordAdapter(RuntimeLordAdapter):
    """Smoke/proof fixture; the installed game and caller adapter stay untouched.

    Zero selects the first monster, skips forest events and power moves, and gives
    fixed half-strength attacks. A new character wins in two attacks and
    takes two damage, so persistence and healer checks exercise real combat
    without depending on a lucky monster or damage roll. The Blackjack draws
    fix its hand and the tavern encounter; no installed assets are modified.
    """
    def _prepare(self):
        super()._prepare()
        fixture = self.directory/'smoke-random.mjs'
        fixture.write_text(random_fixture())
        self.argv = (self.argv[0], '--import', fixture.as_uri(), *self.argv[1:])


class SmokeLordFactory(LordFactory):
    def for_session(self, context):
        return LordAdapter(self.folder, self.world, context, node=self.node)


class Realm:
    def __init__(self, installation: Path, state: Path, *, node: Path = NODE):
        self.installation = installation
        self.state = state
        self.world = state/'world'
        self.adapter = None
        self.mode = None
        self.text = ''
        self.transcript = []
        self.player_id = None
        self.node = node

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        if self.adapter is not None and self.adapter.alive:
            self.adapter.close('acceptance cleanup')
            self.wait_exit(5)

    def boundary(self,timeout=10):
        deadline = time.monotonic()+timeout
        text = []
        while time.monotonic()<deadline:
            for event in self.adapter.poll():
                if event.kind in ('text','notice'):
                    text.append(event.text)
                    self.transcript.append(event.text)
                elif event.kind=='prompt':
                    self.mode = event.mode
                    self.text = ''.join(text)
                    return self.text
                elif event.kind=='exited':
                    raise InstallError('LORD exited before input boundary: '+event.outcome+'; '+''.join(text or self.transcript)[-500:]+'; '+self.adapter.diagnostics)
            time.sleep(.005)
        raise InstallError('LORD input boundary timed out; '+''.join(text)[-500:]+'; '+self.adapter.diagnostics)

    def send(self,text,*,pauses=True):
        if not self.adapter.submit(text):
            raise InstallError('LORD rejected acceptance input in '+str(self.mode))
        output = self.boundary()
        if pauses:
            for _ in range(100):
                if self.mode!='pause':
                    return output
                if not self.adapter.submit('','pause'):
                    raise InstallError('LORD rejected pause continuation')
                output += self.boundary()
            raise InstallError('LORD pause loop')
        return output

    def enter(self,player_id,name,*,deadline=None):
        if self.adapter is not None and self.adapter.alive:
            raise InstallError('previous LORD writer still alive')
        self.player_id = player_id
        context = LordContext(player_id,'local',60,time.monotonic()+900,False,Presentation(),True)
        self.adapter = LordAdapter(self.installation,self.world,context,node=self.node)
        if deadline is not None:
            prepare = self.adapter._prepare
            def short_deadline():
                prepare()
                self.adapter.deadline = deadline
            self.adapter._prepare = short_deadline
        self.adapter.start(player_id,self.state/'players'/player_id)
        text = self.boundary()
        for _ in range(80):
            if self.mode=='pause':
                text = self.send('')
            elif self.mode=='line' and 'Name:' in text:
                text = self.send(name)
            elif 'Your choice, warrior?' in text:
                text = self.send('E')
            elif 'want to join' in text or f'{name}? [Y]' in text:
                text = self.send('Y')
            elif 'gender?' in text:
                text = self.send('M')
            elif 'Pick one.' in text:
                text = self.send('K')
            elif '(C)ontinue' in text:
                text = self.send('C')
            elif 'The Town Square' in text and self.mode=='key':
                return text
            else:
                raise InstallError('unexpected LORD entry request: '+repr(text[-500:])+'; mode='+str(self.mode)+'; '+self.adapter.diagnostics)
        raise InstallError('LORD creation/re-entry did not reach town')

    def fight(self):
        self.send('F')
        text = self.send('L')
        killed = 'You have killed' in text
        for _ in range(60):
            if 'The Forest' in text:
                if killed:
                    self.send('R')
                    return
                # Looking can produce a noncombat forest event. Keep looking
                # within the proof's bound until an actual fight is completed.
                text = self.send('L')
            elif 'Hitpoints' in text or '(A)ttack' in text:
                text = self.send('A')
            else:
                raise InstallError('unexpected LORD fight request: '+repr(text[-500:]))
            killed = killed or 'You have killed' in text
        raise InstallError('LORD fight did not finish')

    def stats(self):
        self.send('V')
        records = self._records()
        record = next((record for record in records if record.get('real_name')==self.player_id),None)
        if record is None:
            raise InstallError('canonical LORD identity missing')
        return {key:record[key] for key in ('name','gold','exp','forest_fights','arm','weapon','hp','hp_max','bank') if key in record}

    def _records(self):
        with sqlite3.connect(self.world/'lord.db') as db:
            return [json.loads(row[0]) for row in db.execute('SELECT data FROM players ORDER BY idx')]

    def quit(self):
        self.send('Q')
        if not self.adapter.submit('Y'):
            raise InstallError('LORD rejected quit confirmation')
        self.wait_exit(5)

    def wait_exit(self,timeout):
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            for event in self.adapter.poll():
                if event.kind=='exited':
                    if event.outcome=='cleanup_uncertain':
                        raise InstallError('LORD retained world ownership')
                    self.adapter._thread.join(max(0,deadline-time.monotonic()))
                    if self.adapter.alive:
                        raise InstallError('LORD worker survived cleanup')
                    with WorldLock(self.world/'.world.lock'):
                        pass
                    return
            time.sleep(.005)
        raise InstallError('LORD cleanup timed out')

    def kill(self):
        os.killpg(self.adapter.pid,signal.SIGKILL)
        self.wait_exit(5)

    def wait_alive(self,seconds):
        deadline = time.monotonic()+seconds
        while time.monotonic()<deadline:
            if not self.adapter.alive:
                raise InstallError('LORD exited on a local idle timer')
            if any(event.kind=='exited' for event in self.adapter.poll()):
                raise InstallError('LORD exited on a local idle timer')
            time.sleep(.05)

    def bank(self,deposit,withdraw):
        output = self.send('Y')
        output += self.send('D')
        if self.mode!='line': raise InstallError('bank deposit did not request a line')
        output += self.send(str(deposit))
        output += self.send('W')
        if self.mode!='line': raise InstallError('bank withdrawal did not request a line')
        output += self.send(str(withdraw))
        output += self.send('R')
        return output

    def progress(self,shop):
        if shop=='bank':
            return self.bank(10,5)
        if shop=='healer':
            self.fight()
            output = self.send('H')
            if 'look fine' in output:
                return output
            output += self.send('H')
            if 'The Town Square' not in output:
                output += self.send('R')
            return output
        output = self.send('A' if shop=='armour' else 'K')
        output += self.send('S')
        output += self.send('Y')
        output += self.send('B')
        if self.mode!='line': raise InstallError('shop item number did not request a line')
        output += self.send('1')
        output += self.send('Y')
        output += self.send('R')
        return output

    def mail(self,lines,*,recipient):
        self.send('W')
        if self.mode!='line': raise InstallError('mail recipient did not request a line')
        self.send(recipient)
        if self.mode=='key': self.send('Y')
        for line in lines:
            if self.mode!='line': raise InstallError('mail editor lost line ownership')
            self.send(line,pauses=False)
        if self.mode=='pause':
            self.send('')

    def mail_body(self):
        with sqlite3.connect(self.world/'lord.db') as db:
            return '\n'.join(row[0] for row in db.execute('SELECT line FROM mail ORDER BY id'))
