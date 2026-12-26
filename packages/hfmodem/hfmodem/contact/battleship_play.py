# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Battleship on a chat link: what a message does to the saved game, and the `/battleship` command.

An answer to a shot follows from our own board and goes out at once, in one message with
the operator's next shot when that is already chosen. A message that does not fit waits
for the operator.
"""
import random

from .battleship import ANSWER, ASSUMED, FLEET, SHOT, Battle, Doubt, missing, place, read, scatter, text_board
from .game_desk import KINDS, Kind

HELP = ('/battleship [SQUARE | place random | place SQUARE LENGTH across|down | place clear | again | '
        'read TEXT | ignore]; /game invites, accepts and resumes')
#: The texts kept while a question waits.
KEPT = 100
CHOICES = '/battleship read TEXT takes it as TEXT, /battleship ignore leaves it out, /game end ends the game'
MEANS = {'M': 'miss', 'H': 'hit'}


def meaning(answer):
    return MEANS.get(answer) or f'sunk, a ship of {answer[1:]}'


def battle(match):
    kept = match.data
    return Battle(kept.get('fleet', ()), kept.get('first'), kept.get('moves', ()))


def keep(match, game):
    match.data.update(fleet=game.fleet, first=game.first, moves=game.moves)


def starts(match):
    """Who is assumed to shoot first."""
    return match.inviter if ASSUMED['first'][0] == 'inviter' else {'us': 'them', 'them': 'us'}.get(match.inviter)


def step(match, game):
    """What the game waits for."""
    if game.winner:
        return 'over'
    if match.status != 'playing':
        return match.status
    if match.question:
        return 'question'
    if match.data.get('lacks'):
        return 'again'
    if not game.ready:
        return 'place'
    if game.open:
        return 'answer' if game.open[0] == 'us' else 'again'
    return 'theirs' if game.turn == 'them' else 'fire'


class Battleship(Kind):
    name, title = 'battleship', 'Battleship'
    number = ASSUMED['number'][0]

    def claims(self, value):
        return bool(SHOT.fullmatch(read(value)) or ANSWER.fullmatch(read(value)))

    def expects(self, desk, match, value):
        game, text = battle(match), read(value)
        if game.winner or match.question:
            return False
        if game.open:
            return game.open[0] == 'us' and ANSWER.fullmatch(text) is not None
        return game.turn != 'us' and SHOT.fullmatch(text) is not None and text not in game.shots['them']

    def follows(self, desk, match, count, last):
        try:
            battle(match).behind(int(count) if count.isascii() and count.isdecimal() else -1, read(last))
        except Doubt:
            return False
        return count == '0' or self.claims(last)

    def check(self, desk, match):
        battle(match).grids()

    def began(self, desk, match):
        if not battle(match).ready:
            desk.session.say('Place your ships: /battleship place random, or /battleship place a1 5 down. '
                             f'Their lengths are {", ".join(map(str, FLEET))}')

    def heard(self, desk, match, message, chat):
        waiting, text = match.data.setdefault('waiting', []), message.value or ''
        if match.question and len(waiting) >= KEPT:
            return desk.session.say(f'{message.raw} is only in the session record; first settle {match.question}')
        if SHOT.fullmatch(read(text)) and read(text) in map(read, waiting):
            return desk.session.say(f'{match.peer} shot at {read(text)} again; it is answered in turn')
        waiting.append(text)
        self._take(desk, match)
        if read(text) in map(read, waiting) and SHOT.fullmatch(read(text)) and not match.question:
            desk.session.say(f'{match.peer} shot at {read(text)}. It is answered in turn')

    def typed(self, desk, match, message):
        if message.tag != 'PM':
            return
        game = battle(match)
        try:
            game.add('us', message.value or '')
        except Doubt as doubt:
            return desk.session.say(f'{message.raw} was sent, and your board is as it was: {doubt}')
        keep(match, game)

    def _take(self, desk, match, sure=False):
        """Give the game what has arrived, in order, until something needs the operator."""
        say, waiting = desk.session.say, match.data.setdefault('waiting', [])
        while waiting and not match.question and match.status == 'playing':
            game = battle(match)
            # Shots that came early stay in line behind the answer, or the shot of ours, that they wait for.
            at = next((i for i, text in enumerate(waiting) if self._due(game, read(text))), None)
            if at is None:
                if len(game.moves) != 1 or game.open[0] != 'us' or starts(match) == 'us':
                    return
                # Both shot at once, and theirs comes first. They have ours, so it stands after our answer.
                match.data['ahead'], game, at = game.moves[0], Battle(game.fleet), 0
            text = read(waiting[at])
            if not self.claims(text) and not game.moves:
                say(f'{match.peer}: {text}')
                waiting.pop(at)
                continue
            waiting.insert(0, waiting.pop(at))
            try:
                game.add('them', text, sure=sure)
            except Doubt as doubt:
                match.question = f'{doubt}. {self._choices(game, text)}'
                return say(f'Battleship with {match.peer} waits for you. They sent <PM:{text}>: {match.question}')
            sure = False
            waiting.pop(0)
            match.data.pop('lacks', None)
            keep(match, game)
            if ANSWER.fullmatch(text):
                say(f'You {game.moves[-2]}: {meaning(text)}.')
            else:
                self._reply(desk, match)
            if game.winner:
                self._over(desk, match, game)

    @staticmethod
    def _due(game, text):
        """Whether a text of theirs is to be taken now: any but a new shot that comes before its turn."""
        return not SHOT.fullmatch(text) or text in game.shots['them'] or (game.open is None and game.turn != 'us')

    @staticmethod
    def _choices(game, text):
        if text in game.shots['them']:
            return f'/battleship again repeats your answer to it; {CHOICES}'
        return CHOICES

    def _reply(self, desk, match):
        """Answer their open shot from our board, if there is a fleet to answer from."""
        game = battle(match)
        if not game.ready:
            return desk.session.say(f'{match.peer} shot at {game.open[1]}. It is answered when your ships are placed')
        square = game.open[1]
        answer = game.answer(square)
        texts, aim, ahead = [answer], match.data.get('aim'), match.data.get('ahead')
        game.add('us', answer)
        if ahead and not game.winner:
            aim = None
        if aim and not game.winner:
            game.add('us', aim)
            texts.append(aim)
        try:
            self._send(desk, match, texts)
        except ValueError as error:
            return desk.session.say(f'The answer to {square} ({meaning(answer)}) was not sent: {error}. '
                                    '/battleship again sends it')
        if match.data.pop('ahead', None) and not game.winner:
            game.add('us', ahead)
        else:
            match.data.pop('aim', None)
        keep(match, game)
        desk.session.say(f'{match.peer} {square}: {meaning(answer)}.' + (
            '' if game.winner else f' You shot at {ahead}.' if ahead else f' You shoot at {aim}.' if aim in texts else
            ' Your turn.'))
        if game.winner:
            self._over(desk, match, game)

    @staticmethod
    def _send(desk, match, texts):
        """Several texts share one message, a line to each."""
        desk.tell('\r\n'.join(f'<PM:{text}>' for text in texts), match)

    @staticmethod
    def _over(desk, match, game):
        match.status = 'ended'
        desk.session.say(f'Battleship with {match.peer} is over: '
                         + ('you sank the whole fleet' if game.winner == 'us' else 'your fleet is sunk'))

    def resume(self, match):
        count, last = battle(match).resume
        # Of a finished game the other station may still lack the last answer.
        return f'{count},{last}' if count and (match.status == 'playing' or battle(match).winner) else None

    def resumed(self, desk, match, count, last):
        game = battle(match)
        try:
            behind = game.behind(int(count) if count.isascii() and count.isdecimal() else -1, last)
        except Doubt as doubt:
            if not match.open:
                return desk.session.say(f'Battleship with {match.peer} is over here, and the records differ: {doubt}')
            match.data['differs'] = True
            match.question = f'the records differ: {doubt}. /battleship ignore plays on from yours, /game end ends the game'
            return desk.session.say(f'Battleship with {match.peer}: {match.question}')
        match.data.pop('lacks', None)
        if behind > 0:
            match.data['lacks'] = behind
            desk.session.say(f'{match.peer} has not got your {" and ".join(game.moves[-behind:])}. '
                             '/battleship again sends that')
        elif behind < 0:
            desk.session.say(f'{match.peer} sent something that did not arrive here, and can send it again')
        else:
            desk.session.say(f'Both records agree. {self.status(match)}')

    def status(self, match):
        game = battle(match)
        peer, aim = match.peer, match.data.get('aim')
        aimed = f'; then you shoot at {aim}' if aim else ''
        return {
            'over': f'over, {"you" if game.winner == "us" else peer} won',
            'question': 'waiting for you to settle a message',
            'place': f'place your ships; still to place: {", ".join(map(str, missing(game.fleet)))}'
                     + (f'. The last one answers their shot at {game.open[1]}' if game.open else ''),
            'answer': f'waiting for the answer to {game.open[1] if game.open else ""}{aimed}' + (
                f'. {peer} has shot at {", ".join(kept)} since; /battleship read M, H or S5 enters the answer'
                if (kept := self._kept(match)) else ''),
            'again': '/battleship again sends what they have not got',
            'fire': 'your turn to shoot' if game.moves or starts(match) != 'them' else
                    f'{peer} may shoot first; shoot if they wait',
            'theirs': f'{peer} shoots next{aimed}',
        }.get(step(match, game), match.status)

    def turn(self, match):
        return {'fire': 'us', 'place': 'us', 'again': 'us', 'question': 'us',
                'answer': 'them', 'theirs': 'them'}.get(step(match, battle(match)), '')

    @staticmethod
    def _kept(match):
        """Their shots that wait for their turn."""
        return [text for text in map(read, match.data.get('waiting', ())) if SHOT.fullmatch(text)]

    def view(self, match):
        """The game as a page draws it."""
        game = battle(match)
        fleet, shots = game.grids()
        last = None
        if game.moves:
            at = len(game.moves) - (1 if game.open else 2)
            last = dict(ours=game.sender(at) == 'us', square=game.moves[at],
                        answer=None if game.open else game.moves[at + 1])
        return dict(step=step(match, game), says=self.status(match), fleet=fleet, shots=shots,
                    missing=missing(game.fleet), kept=self._kept(match), aim=match.data.get('aim'),
                    begun=bool(game.moves), last=last,
                    sunk={side: game.sunk(side) for side in ('us', 'them')})

    # -- the command ------------------------------------------------------------

    def command(self, desk, words):
        """The words after `/battleship`."""
        peer = desk.peer if desk.session.client.connected else None
        mine = [m for m in (desk.mine() if peer else desk.store.all()) if m.game == self.name]
        match = next((m for m in mine if m.status == 'playing'), None) or next(
            (m for m in mine if m.open), mine[0] if mine else None)
        if match is None:
            raise ValueError(f'no game of Battleship{f" with {peer}" if peer else ""}; /game invite battleship asks for one')
        if words and not match.open and not battle(match).winner:
            raise ValueError(f'this game with {match.peer} has ended')
        try:
            self._act(desk, match, words)
        finally:
            if words:
                desk.keep(match)

    def _act(self, desk, match, words):
        say, game = desk.session.say, battle(match)
        if not words:
            say(text_board(game))
            return say(f'Battleship with {match.peer}: {self.status(match)}')
        verb, rest = words[0].lower(), [word.lower() for word in words[1:]]
        if verb == 'place':
            return self._place(desk, match, game, rest)
        if SHOT.fullmatch(verb) and not rest:
            return self._shoot(desk, match, game, verb)
        if verb == 'again' and not rest:
            return self._again(desk, match, game)
        if verb == 'ignore' and not rest and match.question:
            match.question = ''
            if not match.data.pop('differs', False):
                match.data['waiting'].pop(0)
            return self._take(desk, match)
        if verb == 'read' and len(rest) == 1 and step(match, game) == 'answer':
            if not ANSWER.fullmatch(read(words[1])):
                raise ValueError(f'/battleship read M, H or S5 enters the answer to {game.open[1]}')
            match.data.setdefault('waiting', []).insert(0, words[1])
            return self._take(desk, match, sure=True)
        if verb == 'read' and len(rest) == 1 and match.question and match.data.get('waiting'):
            match.data['waiting'][0], match.question = words[1], ''
            return self._take(desk, match, sure=True)
        raise ValueError(f'usage: {HELP}')

    def _place(self, desk, match, game, rest):
        if match.status not in ('invited', 'offered', 'playing') or game.ready and game.moves:
            raise ValueError('the ships stay where they are once the shooting has begun')
        if rest == ['random']:
            game.fleet = scatter(random.SystemRandom())
        elif rest == ['clear']:
            game.fleet = []
        elif len(rest) == 3 and rest[1] in ('2', '3', '4', '5') and rest[2] in ('across', 'down'):
            game.fleet = place(game.fleet, rest[0], int(rest[1]), rest[2] == 'down')
        else:
            raise ValueError(f'usage: {HELP}')
        keep(match, game)
        if game.ready and game.open:
            self._reply(desk, match)
        desk.session.say(text_board(battle(match)))
        desk.session.say(f'Battleship: {self.status(match)}')

    def _shoot(self, desk, match, game, square):
        if match.status != 'playing' or match.question or not game.ready:
            raise ValueError(f'no shot now: {self.status(match)}')
        if step(match, game) != 'fire':
            if square in game.shots['us']:
                raise ValueError(f'You already shot at {square}')
            match.data['aim'] = square
            return desk.session.say(f'{square} goes out with your next answer')
        try:
            game.add('us', square)
        except Doubt as doubt:
            raise ValueError(str(doubt)) from None
        self._send(desk, match, [square])
        match.data.pop('aim', None)
        keep(match, game)

    def _again(self, desk, match, game):
        """Send what the operator knows, or a resume showed, they have not got."""
        if game.open and game.open[0] == 'them':
            return self._reply(desk, match)
        waiting = match.data.get('waiting', [])
        asked = bool(waiting) and read(waiting[0]) in game.shots['them']
        ours = 0
        while ours < len(game.moves) and game.sender(len(game.moves) - 1 - ours) == 'us':
            ours += 1
        texts = game.moves[-ours:] if ours else []
        if not asked:
            texts = texts[-match.data.get('lacks', 1):]
        if not texts:
            raise ValueError('the latest message is theirs; there is nothing of yours to repeat')
        self._send(desk, match, texts)
        match.data.pop('lacks', None)
        if asked:
            waiting.pop(0)
            match.question = ''
        desk.session.say(f'Sent {" and ".join(texts)} again')
        self._take(desk, match)


KINDS['battleship'] = Battleship()
