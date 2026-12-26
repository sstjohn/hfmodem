# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Games on a chat link: what the other station's messages mean for a saved game, and what the operator sends.

A message from the other station changes the saved game and is shown. Nothing here answers one: an invitation,
acceptance, resume or end goes out when the operator asks. A kind may answer a move, in a game the operator has
accepted and nobody has ended.
"""
from dataclasses import dataclass

from . import games
from .game_store import Match, Store

#: The game messages acted on in one text. A station sends two or three.
MOST = 20

HELP = ('/game [invite GAME [NUMBER] | accept [GAME] | is GAME | decline [GAME] | resume [GAME] | rematch | end [GAME]]; '
        '/exact TEXT sends TEXT as it is, with no line end')


class Kind:
    """A game two stations can play, in `KINDS` under its name. A `match` it is given is saved when it returns."""
    name = title = ''
    #: The other program's number for it, until a station's own game shows another.
    number = None

    def claims(self, value):
        """Whether a move with this text shows that the game is this one."""
        return False

    def fits(self, value):
        """Whether a move with this text has the form of one of this game's."""
        return self.claims(value)

    def opens(self, value):
        """Whether a game of this kind could begin with this move."""
        return self.claims(value)

    def expects(self, desk, match, value):
        """Whether `match` waits for the other station, and this move is one it may send now."""
        return False

    def follows(self, desk, match, count, last):
        """Whether a resume with this count and last move can be of `match`."""
        return False

    def check(self, desk, match):
        """Raise if what `match` keeps for this kind does not hold together."""

    def heard(self, desk, match, message, chat):
        """One move of the other station's, in a game that is on. `chat` is what stood beside it."""

    def typed(self, desk, match, message):
        """The operator wrote a message of this game by hand, and it has gone."""

    def began(self, desk, match):
        """The game has been accepted, by either side."""

    def resume(self, match):
        """'count,last' for a resume, or None when there is nothing to go on with or to tell."""

    def resumed(self, desk, match, count, last):
        """The other station said where it is, in its own words."""

    def command(self, desk, words):
        """The words after the game's own chat command, where it has one."""
        raise ValueError(f'{self.title} is played on the station page')

    def turn(self, match):
        """'us', 'them' or ''."""
        return ''

    def view(self, match):
        """What a page shows of it."""
        return {}

    def status(self, match):
        """Where the game is, in a phrase."""
        return match.status


KINDS = {}


@dataclass(frozen=True)
class Sent:
    accepted: bool
    why: str = ''


def kind_called(name):
    try:
        return KINDS[name.lower()]
    except KeyError:
        raise ValueError(f'no game called {name}; there is {", ".join(sorted(KINDS))}') from None


def title(match):
    return KINDS[match.game].title if match.game in KINDS else games.LISTED.get(match.number) or (
        f'game number {match.number}' if match.number else 'a game')


def named(kinds):
    return ' and '.join(kind.title for kind in kinds)


class GameDesk:
    def __init__(self, session, root):
        self.session = session
        self.store = Store(root, say=lambda text: session.say(text), check=self._check)
        #: The link the operator has been told of a game on.
        self._told = None
        #: The link, the games that are going on over it, and those the other station asked to resume on it.
        self._link, self._active, self._asked = None, set(), set()
        #: Messages that could be of either game, and those that followed, for each station, in order.
        self._held = {}
        self._sending = False

    def _check(self, match):
        if match.game in KINDS:
            KINDS[match.game].check(self, match)

    @property
    def peer(self):
        return (self.session.peer or '').upper()

    @property
    def mycall(self):
        return (self.session.client.mycall or '').upper()

    def _new(self, **about):
        return Match(self.peer, mycall=self.mycall, **about)

    def mine(self):
        """The games of the two stations on the link, the latest first."""
        return [m for m in self.store.all() if m.peer == self.peer and m.mycall in ('', self.mycall)]

    def current(self, game=''):
        """The game of this kind that is on with the linked station, else the invitation, else None."""
        return next((m for status in ('playing', 'invited', 'offered') for m in self.mine()
                     if m.status == status and game in ('', m.game)), None)

    def _where(self):
        return dict(dial_hz=self.session.flow.dial, protocol=self.session.link.profile.protocol)

    def _fresh(self):
        if self._link != self.session.client.link_generation:
            self._link, self._active, self._asked = self.session.client.link_generation, set(), set()

    def _note(self, match, raw, *, ours):
        match.note(raw, ours=ours, **self._where())
        self._fresh()
        if ours or '<PM' in raw:
            self._active.add(match.id)
        if ours:
            self._asked.discard(match.id)

    def under_way(self, match):
        """Whether this game is going on over the link there is now."""
        self._fresh()
        return match.id in self._active

    def _resumes(self, match):
        """Whether a resume is ours to send."""
        return (match.id in self._asked or match.open and not self.under_way(match)) and self.where(match) is not None

    def keep(self, match):
        self.store.save(match)
        # With one game fewer, what was held may have only one place to go.
        held = self._held.pop(self.peer, ()) if not match.open else ()
        self.show(match)
        if held:
            for other in self.mine():
                if other.open:
                    self.show(other)
        for message, _, chat in held:
            self._hear(message, chat)

    def show(self, match):
        kind = KINDS.get(match.game)
        held = self._held.get(match.peer)
        self.session.emit('game', id=match.id, game=match.game, peer=match.peer, status=match.status,
                          question=match.question, next=match.next, resumes=self._resumes(match),
                          asked=match.id in self._asked,
                          choice=dict(text=held[0][0].raw, games=held[0][1]) if held else None,
                          turn=kind.turn(match) if kind else '', view=kind.view(match) if kind else {})

    # -- what arrives -----------------------------------------------------------

    def heard(self, text):
        """The game messages in a text the linked station sent, given in order to the games they belong to."""
        link, found = self.session.client.link_generation, games.read(text)
        if not found:
            return
        self.session.emit('game_message', peer=self.peer, first=self._told != link,
                          messages=[games.row(m) for m in found[:MOST]], **self._where())
        self._told = link
        chat = games.chat(text)
        for message in found[:MOST]:
            self._hear(message, chat)
            chat = ''
        if found[MOST:]:
            self.session.say(f'{len(found) - MOST} more game messages in this text are only in the session record')

    def linked(self):
        """A station has connected: show the game that waits with it."""
        waiting = [m for m in self.mine() if m.open]
        for match in waiting:
            self.show(match)
            if match.status == 'playing':
                self.session.say(f'{title(match)} with {match.peer} is not finished. '
                                 f'/game resume{f" {match.game}" if len(waiting) > 1 else ""} goes on with it')

    def _hear(self, message, chat):
        try:
            if held := self._held.get(self.peer):
                if len(held) >= 5 * MOST:
                    return self.session.say(f'{message.raw} is only in the session record; first say which game '
                                            f'{held[0][0].raw} is of')
                return held.append((message, [], chat))
            match = self._match_for(message, chat)
            if match is not None:
                self._take(match, message, chat)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.session.say(f'{message.raw} from {self.peer} is in the session record, '
                             f'but its saved game was not changed: {error}')

    def _hold(self, message, chat, kinds):
        """Two games could have sent this, so the operator says which."""
        kinds = sorted(kinds, key=lambda kind: kind.name)
        self._held[self.peer] = [(message, [kind.name for kind in kinds], chat)]
        self.session.say(f'{self.peer} sent {message.raw}, which could be of {named(kinds)}. '
                         + ' or '.join(f'/game is {kind.name}' for kind in kinds))
        for match in self.mine():
            if match.open:
                self.show(match)

    def _match_for(self, message, chat):
        """The game a message belongs to, or None when it has none or is held for the operator."""
        mine, tag = self.mine(), message.tag
        if tag in ('P', 'PE'):
            return self._invitation(message, mine)
        if tag == 'PU':
            number, count, last = (*message.fields, '', '', '')[:3]
            on = [m for m in mine if m.status == 'playing']
            going = next((m for m in on if number.lower() in (m.number, m.game)), None)
            if going is None:
                # Another value than ours: the count and the last move show which game it is.
                fitting = [m for m in on if m.game in KINDS and KINDS[m.game].follows(self, m, count, last)]
                if len(fitting) > 1:
                    return self._hold(message, chat, {KINDS[m.game] for m in fitting})
                going = fitting[0] if fitting else on[0] if len(on) == 1 and not number else None
            # The last answer of a finished game may be what the other station did not get.
            match = going or next((m for m in mine if m.status == 'ended' and m.number == number and self.where(m)), None)
            if match is None:
                self.session.say(f'{self.peer} would go on with a game that is not saved here. '
                                 '/game invite GAME begins a new one')
            return match
        if tag in ('PR', 'PJ'):
            # Invitations that crossed: theirs stands here, and they may still take ours.
            among = [m for m in mine if m.status == 'invited' or m.status == 'offered' and any(
                row['ours'] for row in m.log)]
        else:
            among = [m for m in mine if m.open]
        if tag == 'PM':
            return self._match_for_move(message, chat, mine, among)
        if len(among) > 1 and len({m.game for m in among}) > 1 and all(m.game in KINDS for m in among):
            return self._hold(message, chat, {KINDS[m.game] for m in among})
        if not among and tag in ('PR', 'PJ'):
            self.session.say(f'{self.peer} {"accepted" if tag == "PR" else "declined"}, and no invitation of yours is '
                             'open here. /game invite GAME sends one')
        # Of a game and an offer to begin it again, the offer is the later.
        return among[0] if among else None

    def _match_for_move(self, message, chat, mine, among):
        value, say = message.value or '', self.session.say
        if not among:
            say(f'{self.peer} sent {message.raw}, and no game is on')
            return None
        on = [m for m in among if m.status != 'offered']
        for rows in (on, [m for m in among if m.status == 'offered']):
            if len(among) == 1 or not rows:
                continue
            fitting = [m for m in rows if m.game in KINDS and KINDS[m.game].expects(self, m, value)]
            if len(fitting) > 1:
                return self._hold(message, chat, {KINDS[m.game] for m in fitting})
            if fitting:
                return fitting[0]
        if len(among) > 1:
            rows = on or among
            shaped = [m for m in rows if m.game in KINDS and KINDS[m.game].fits(value)]
            unnamed = [m for m in rows if m.game not in KINDS]
            rows = shaped or unnamed or rows
            if len(rows) > 1:
                return self._hold(message, chat, {KINDS[m.game] for m in rows if m.game in KINDS})
            return rows[0]
        match, = among
        if match.sure or match.status == 'offered':
            return match
        meant = KINDS.get(match.game)
        # A game that a station has shown under another number is not this one.
        others = [kind for kind in KINDS.values() if kind is not meant and kind.opens(value)
                  and self.store.number(kind.name) in (None, match.number)]
        if meant and (meant.opens(value) or meant.expects(self, match, value)):
            return self._hold(message, chat, {meant, *others}) if others else match
        if len(others) > 1:
            return self._hold(message, chat, others)
        if len(others) == 1:
            say(f'{self.peer} is playing {others[0].title}')
            self._name(match, others[0])
        elif meant and value.isdecimal():
            self._ask_next(match, meant)
        return match

    def _invitation(self, message, mine):
        """An invitation of theirs: one for each game, whatever number of times it is sent."""
        if message.tag == 'P':
            number = message.value
            game = next((kind.name for kind in KINDS.values() if self._number(kind) == number), '')
        else:
            last = next((m for m in mine if m.status == 'ended'), None)
            number, game = (last.number, last.game) if last else (None, '')
        standing = next((m for m in mine if m.game == game and m.status in ('offered', 'invited')), None)
        match = standing or self._new(game=game)
        match.number, match.sure = number, bool(game) and self.store.number(game) == number
        return match

    def _take(self, match, message, chat):
        say, peer, tag, kind = self.session.say, self.peer, message.tag, KINDS.get(match.game)
        self._note(match, message.raw, ours=False)
        if tag in ('P', 'PE'):
            match.status, match.inviter, match.early, match.next = 'offered', 'them', [], ''
            again = self.current(match.game) if match.game else None
            say(f'{peer} ' + (f'invites you to {title(match)}' if tag == 'P' else f'would like another game: {title(match)}')
                + ('. Accepting it ends the one that is saved' if again and again.status == 'playing' else '')
                + '. /game accept or /game decline')
        elif tag == 'PR':
            match.inviter = 'us'
            say(f'{peer} accepted: {title(match)}')
            self._begin(match)
        elif tag == 'PJ':
            match.status = 'declined'
            say(f'{peer} declined: {title(match)}')
            self._ask_next(match)
        elif tag == 'PA':
            match.status = 'ended'
            say(f'{peer} ended {title(match)}')
        elif tag == 'PU':
            self._asked.add(match.id)
            count, last = (*message.fields[1:3], '', '')[:2]
            say(f'{peer} would go on with {title(match)}: move count {count or "not given"}, '
                f'last move {last or "not given"}. /game resume {match.game} answers')
            if kind:
                kind.resumed(self, match, count, last)
        elif match.status == 'offered':
            if len(match.early) < MOST:
                match.early.append(message.raw)
            say(f'{peer} sent {message.raw}. It is played when you accept')
        else:
            if match.status == 'invited':
                self._begin(match)
            if kind and kind.claims(message.value or ''):
                match.sure = True
            if match.sure:
                self.store.learn(match)
            if kind:
                kind.heard(self, match, message, chat)
            else:
                say(f'{peer} sent {message.raw}. /game is GAME says which game it is')
        self.keep(match)

    def _begin(self, match):
        """Both stations have agreed to play."""
        if match.game:
            for old in self.mine():
                if old.id != match.id and old.game == match.game and old.status == 'playing':
                    old.status = 'ended'
                    self.keep(old)
        match.status = 'playing'
        if match.game in KINDS:
            KINDS[match.game].began(self, match)

    def _number(self, kind):
        """The number to invite to this game with: the one a station showed, else the likeliest that is free."""
        others = {self.store.number(other) for other in KINDS if other != kind.name}
        return self.store.number(kind.name) or next((n for n in self._likely(kind) if n not in others), kind.number)

    @staticmethod
    def _likely(kind):
        return [kind.number, *(n for n in ('3', '4', '5', '6') if n != kind.number)]

    def _ask_next(self, match, kind=None):
        """Offer the next number for the game that was meant."""
        kind = kind or KINDS.get(match.game)
        if kind is None or match.inviter != 'us':
            return
        likely = self._likely(kind)
        after = likely[likely.index(match.number) + 1:] if match.number in likely else likely
        if after:
            match.next = f'/game invite {kind.name} {after[0]}'
            self.session.say(f'{match.next} asks for {kind.title} another way')

    def _name(self, match, kind):
        """Take `match` for a game of `kind`, with the moves heard in it so far."""
        meant = KINDS.get(match.game)
        match.game, match.sure = kind.name, True
        if meant is kind:
            return
        if meant:
            # What `match` held was a board of the game that was meant.
            match.data = {}
            self._ask_next(match, meant)
        if match.status == 'playing':
            kind.began(self, match)
            for row in match.log:
                for message in () if row['ours'] else games.read(row['raw']):
                    if message.tag == 'PM':
                        kind.heard(self, match, message, '')

    # -- what the operator sends ------------------------------------------------

    def send(self, raw):
        """Give the link exactly `raw`. The answer says whether the modem took it, not whether it arrived."""
        from .vchat import HostError
        session = self.session
        if session.client.unmarked:
            return Sent(False, f'{session.client.peer.call} has shown no chat program; {raw} was not sent')
        self._sending = True
        try:
            if session.client.connected and session.on_calling_channel():
                from .chat_services import warn
                warn(session, 'games belong off the calling frequency; /qsy SLOT moves')
            session.client.send_exact(raw)
        except (HostError, ValueError, OSError) as error:
            return Sent(False, str(error))
        finally:
            self._sending = False
        return Sent(True)

    def tell(self, raw, match):
        """Send `raw` as part of `match`, or raise with the reason it did not go."""
        sent = self.send(raw)
        if not sent.accepted:
            raise ValueError(sent.why)
        self._note(match, raw, ours=True)

    def typed(self, text):
        """Game messages the operator wrote by hand, which count as if a command had sent them."""
        if self._sending:
            return
        for message in games.read(text)[:MOST]:
            try:
                match = self._typed_match(message)
                if match is None:
                    continue
                self._note(match, message.raw, ours=True)
                early = []
                if message.tag in ('P', 'PE'):
                    match.inviter = 'us'
                if message.tag == 'PR':
                    early = self._accepted(match)
                match.status = {'P': 'invited', 'PE': 'invited', 'PJ': 'declined',
                                'PA': 'ended'}.get(message.tag, match.status)
                if match.game in KINDS and match.status == 'playing':
                    KINDS[match.game].typed(self, match, message)
                self.keep(match)
                for move in early:
                    self._hear(move, '')
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.session.say(f'{message.raw} was sent, but its saved game was not changed: {error}')

    def _typed_match(self, message):
        """The game a message the operator wrote by hand belongs to."""
        if message.tag == 'P':
            game = next((kind.name for kind in KINDS.values() if self._number(kind) == message.value), '')
            return self._new(game=game, number=message.value)
        mine = self.mine()
        if message.tag == 'PE':
            last = next((m for m in mine if m.status == 'ended'), None)
            return last and self._new(game=last.game, number=last.number)
        if message.tag in ('PR', 'PJ'):
            return next((m for m in mine if m.status == 'offered'), None)
        if message.fields:
            mine = [m for m in mine if m.number == message.fields[0]]
        on = [m for m in mine if m.status == 'playing']
        if message.tag == 'PM':
            shaped = [m for m in on if m.game in KINDS and KINDS[m.game].fits(message.value or '')]
            on = [m for m in shaped if KINDS[m.game].turn(m) == 'us'] or shaped or on
        elif message.tag == 'PA':
            on = on or [m for m in mine if m.open]
        return on[0] if on else None

    def play(self, game, words):
        """A game's own command, given without its name."""
        kind_called(game).command(self, words)

    def command(self, words):
        """The words after `/game`."""
        verb, rest = (words[0], words[1:]) if words else ('', [])
        acts = {('invite', 1): self.invite, ('invite', 2): self.invite, ('accept', 0): self.accept,
                ('accept', 1): self.accept, ('is', 1): self.name, ('decline', 0): self.decline, ('decline', 1): self.decline,
                ('resume', 0): self.resume, ('rematch', 0): self.rematch, ('end', 0): self.end,
                ('resume', 1): self.resume, ('end', 1): self.end}
        if not words:
            return self._list()
        if (verb, len(rest)) not in acts:
            raise ValueError(f'usage: {HELP}')
        if not self.session.client.connected:
            raise ValueError('/game needs a connected station; /game alone lists the saved games')
        acts[verb, len(rest)](*rest)

    def _list(self):
        shown = [m for m in self.store.all() if m.open]
        for match in shown:
            kind = KINDS.get(match.game)
            self.session.say(f'{match.peer}: {title(match)}, {kind.status(match) if kind else match.status}'
                             + (f'. {match.question}' if match.question else ''))
        if not shown:
            self.session.say(f'no unfinished games. {HELP}')

    def _one(self, game=''):
        """The unfinished game with the linked station that a command is about."""
        found = [m for m in self.mine() if m.open and game in ('', m.game)]
        if not found:
            raise ValueError(f'no unfinished game with {self.peer}')
        if len({m.game for m in found}) > 1:
            raise ValueError(f'say which game: {" or ".join(sorted(m.game or "its name" for m in found))}')
        return self.current(game)

    def invite(self, game, number=None):
        """Invite the linked station. A `number` named here is for this invitation alone."""
        kind = kind_called(game)
        number = str(number or self._number(kind))
        if not number.isdecimal():
            raise ValueError('a game number is digits')
        mine = self.mine()
        # The other station still has the game open that the last number got.
        wrong = next((m for m in mine if m.open and m.next), None)
        if going := next((m for m in mine if m.open and m.game == kind.name and m is not wrong), None):
            raise ValueError(f'{self.peer} has invited you to {kind.title}; /game accept' if going.status == 'offered' else
                             f'{title(going)} with {self.peer} is not finished yet; /game end {kind.name} ends it')
        match = self._new(game=kind.name, number=number, status='invited', inviter='us',
                          sure=self.store.number(kind.name) == number)
        parts = ['<PA>', f'<P:{number}>'] if wrong else [f'<P:{number}>']
        self.tell('\r\n'.join(parts), match)
        for old in mine:
            if old.next:
                old.next = ''
                if old is wrong:
                    old.status = 'ended'
                self.keep(old)
        self.keep(match)
        self.session.say(f'invited {match.peer} to {kind.title}')
        return match

    def _offered(self, game=''):
        offers = [m for m in self.mine() if m.status == 'offered']
        match = next((m for m in offers if m.game == game), None) or next(
            (m for m in offers if not (game and m.game)), offers[0] if offers else None)
        if match is None:
            raise ValueError(f'{self.peer} has not invited you to a game')
        return match

    def accept(self, game=''):
        kind = kind_called(game) if game else None
        match = self._offered(kind.name if kind else '')
        self.tell('<PR>', match)
        if kind is not None and match.game != kind.name:
            self._name(match, kind)
        self.session.say(f'{title(match)} with {match.peer}: accepted')
        early = self._accepted(match)
        self.keep(match)
        for message in early:
            self._hear(message, '')
        return match

    def _accepted(self, match):
        """Begin a game they offered. Returns the moves that came before it was accepted."""
        self._begin(match)
        early, match.early = [m for raw in match.early for m in games.read(raw)], []
        return early

    def name(self, game):
        """The operator says which game a message is of, or which one the open game is."""
        kind = kind_called(game)
        held = self._held.get(self.peer)
        mine = [m for m in self.mine() if m.open]
        there = next((m for status in ('playing', 'invited', 'offered') for m in mine
                      if m.status == status and m.game == kind.name), None)
        if held and kind.name not in held[0][1]:
            raise ValueError(f'{held[0][0].raw} is of {" or ".join(held[0][1])}')
        match = there or next((m for m in mine if not m.game), mine[0] if len(mine) == 1 else None)
        if match is None:
            raise ValueError(f'no open game with {self.peer} to name')
        if match.game not in ('', kind.name) and any(row['ours'] and '<PM' in row['raw'] for row in match.log):
            # Our moves are on that board, so it stays, and the message begins a game of its own.
            self.session.say(f'{title(match)} with {match.peer} stays as it is. /game end {match.game} ends it')
            match = self._new(game=kind.name, number=match.number, inviter=match.inviter, status='playing', sure=True)
            kind.began(self, match)
        else:
            self._name(match, kind)
        if match.number:
            self.store.learn(match)
        if held:
            self._held.pop(self.peer)
            message, _, chat = held.pop(0)
            self._take(match, message, chat)
            for later, _, chat in held:
                self._hear(later, chat)
            for other in mine:
                if other.id != match.id:
                    self.show(self.store.load(other.id))
        else:
            self.keep(match)
            self.session.say(f'the game with {match.peer} is {kind.title}')
        return match

    def decline(self, game=''):
        match = self._offered(game)
        self.tell('<PJ>', match)
        match.status = 'declined'
        self.keep(match)
        self.session.say(f'{title(match)} with {match.peer}: declined')

    def resume(self, game=''):
        """Tell the other station where this one is."""
        self._fresh()
        match = next((m for m in self.mine() if m.id in self._asked and game in ('', m.game)), None) or self._one(game)
        if (where := self.where(match)) is None:
            raise ValueError(f'{title(match)} has nothing to resume yet')
        self.tell(where, match)
        self.keep(match)
        self.session.say(f'told {match.peer} where you are in {title(match)}')

    @staticmethod
    def where(match):
        """The resume message of `match`, or None."""
        where = KINDS[match.game].resume(match) if match.game in KINDS and match.number else None
        return where and f'<PU:{match.number},{where}>'

    def rematch(self):
        mine = self.mine()
        last = next((m for m in mine if m.status == 'ended'), None)
        if last is None or any(m.open and m.game == last.game for m in mine):
            raise ValueError(f'no finished game with {self.peer} to follow')
        match = self._new(game=last.game, number=last.number, status='invited', inviter='us', sure=last.sure)
        self.tell('<PE>', match)
        self.keep(match)
        self.session.say(f'asked {match.peer} for another game of {title(match)}')

    def end(self, game=''):
        match = self._one(game)
        self.tell('<PA>', match)
        match.status = 'ended'
        self.keep(match)
        self.session.say(f'{title(match)} with {match.peer} ended')
