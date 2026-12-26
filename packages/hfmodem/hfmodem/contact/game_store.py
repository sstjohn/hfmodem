# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Games with other stations: whom with, which game, and how far it has come.

A game has a JSON file from the moment it begins. Until then ours are in one file, `invitations`, and an invitation
from another station is held in memory.
"""
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from uuid import uuid4

from .chat_channels import atomic_json

#: `invited` is ours, waiting for an answer; `offered` is theirs, waiting for the operator's.
STATUSES = ('invited', 'offered', 'playing', 'declined', 'ended')
OPEN = ('invited', 'offered', 'playing')
#: The game messages kept with one game. A whole game of either kind has a few hundred.
LOGGED = 1000


class Changed(ValueError):
    """The saved game is newer than the one in hand."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


@dataclass
class Match:
    peer: str
    #: The name of its kind in `game_desk.KINDS`; '' while nothing has shown which game it is.
    game: str = ''
    #: Our own call sign in it.
    mycall: str = ''
    #: What the other program calls this game, as it was sent.
    number: str | None = None
    status: str = 'playing'
    #: 'us' or 'them'; '' when the invitation was not heard.
    inviter: str = ''
    #: Whether a move or the operator has shown which game it is, not just the number.
    sure: bool = False
    #: What the other station sent before the operator accepted, in order.
    early: list = field(default_factory=list)
    #: Belongs to the kind of game.
    data: dict = field(default_factory=dict)
    #: What the operator has to settle before the game goes on, or ''.
    question: str = ''
    #: The chat line that asks again for the game that was meant, when this number got another one or a refusal.
    next: str = ''
    #: Every game message either side sent, whole, with its time.
    log: list = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid4().hex[:12])
    created: str = field(default_factory=now)
    rev: int = 0

    @property
    def open(self):
        return self.status in OPEN

    def note(self, raw, *, ours, **where):
        self.log = [*self.log[1 - LOGGED:], dict(utc=now(), ours=ours, raw=raw, **where)]

    def is_same(self, other):
        """Whether the two are one game: the same two stations and kind, or the same number while the kind is unknown."""
        return ((self.mycall, self.peer, self.game) == (other.mycall, other.peer, other.game)
                and (bool(self.game) or self.number == other.number))


class Store:
    """The games under `root`. With `say`, a file that is no game is set aside and `say` hears of it; without, it is
    passed over. `check` raises for a game whose own record does not hold together."""

    def __init__(self, root, say=None, check=None):
        self.root, self.say, self.check = Path(root), say, check
        #: The games that have not begun, by id.
        self._unbegun = self._invitations() if say else {}
        self._checked, self._unread = set(), set()

    def _path(self, ident):
        if not re.fullmatch('[0-9a-f]{12}', ident):
            raise ValueError('no such game')
        return self.root / f'{ident}.json'

    def _invitations(self):
        """Our invitations that nobody has answered yet."""
        with suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            rows = json.loads((self.root / 'invitations').read_text(encoding='utf-8'))
            return {row['id']: self._match(row) for row in rows}
        return {}

    def _keep_invitations(self, before):
        was, now = ({ident: m for ident, m in rows.items() if m.status == 'invited'} for rows in (before, self._unbegun))
        if was != now:
            # Another chat may have invitations of its own in the file.
            others = {ident: m for ident, m in self._invitations().items() if ident not in was}
            atomic_json(self.root / 'invitations', [asdict(m) for m in {**others, **now}.values()])

    def load(self, ident):
        if ident in self._unbegun:
            return deepcopy(self._unbegun[ident])
        try:
            return self._read(self._path(ident))
        except FileNotFoundError:
            raise ValueError('no such game') from None

    @classmethod
    def _read(cls, path):
        saved = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(saved, dict) or saved.pop('version', None) != 1:
            raise ValueError(f'{path.name} is not a saved game')
        return cls._match(saved)

    @staticmethod
    def _match(saved):
        match = Match(**saved)
        blank = Match('')
        if any(not isinstance(value, type(getattr(blank, name))) for name, value in vars(match).items()
               if name != 'number') or match.status not in STATUSES or not all(isinstance(row, dict) for row in match.log):
            raise ValueError('not a saved game')
        return match

    def _sound(self, path):
        """The game in `path`, or None once a damaged one is out of the way."""
        try:
            match = self._read(path)
            if self.check and match.id not in self._checked:
                self.check(match)
                self._checked.add(match.id)
            return match
        except FileNotFoundError:
            return None
        except OSError as error:
            # The file may be sound: it stays where it is and is read again next time.
            if self.say and path not in self._unread:
                self._unread.add(path)
                self.say(f'the saved game {path.name} cannot be read now: {error.strerror or error}')
            return None
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            pass
        if self.say:
            aside = path.with_suffix('.damaged')
            with suppress(OSError):
                path.replace(aside)
            self.say(f'a saved game could not be read. It is kept as {aside.name}, and the others are as they were')
        return None

    def all(self):
        """Every game, the latest first."""
        filed = filter(None, map(self._sound, self.root.glob('*.json')))
        return sorted((*filed, *map(deepcopy, self._unbegun.values())), key=lambda m: m.created, reverse=True)

    def save(self, match):
        """Keep `match`. Two stations have one unfinished match of a game, so a second is refused."""
        match.peer = match.peer.upper()
        path = self._path(match.id)
        filed = path.exists()
        before = self._read(path) if filed else self._unbegun.get(match.id)
        if (before.rev if before else 0) != match.rev:
            raise Changed('the game has changed since it was shown')
        # An offer may stand beside the game it would replace.
        if match.open and match.status != 'offered' and any(
                m.id != match.id and m.open and m.status != 'offered' and m.is_same(match) for m in self.all()):
            raise ValueError(f'a game with {match.peer} is not finished yet; end that one first')
        match.rev += 1
        invitations = self._unbegun
        if filed or match.status == 'playing':
            atomic_json(path, dict(asdict(match), version=1))
            self._unbegun = {ident: m for ident, m in self._unbegun.items() if ident != match.id}
        else:
            self._unbegun = {ident: m for ident, m in self._unbegun.items()
                             if (m.mycall, m.peer, m.game) != (match.mycall, match.peer, match.game)}
            self._unbegun = {**self._unbegun, match.id: deepcopy(match)}
        self._keep_invitations(invitations)
        return match

    # -- what the other program calls each game ---------------------------------

    def _numbers(self):
        try:
            known = json.loads((self.root / 'numbers').read_text(encoding='utf-8'))
            return {game: kept for game, kept in known.items() if isinstance(kept['number'], str)}
        except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    def number(self, game):
        """The number a station's own game showed for this one, or None."""
        return self._numbers().get(game, {}).get('number')

    def learn(self, match):
        """Keep the number of a game whose moves have shown which game it is. The latest one counts."""
        known = self._numbers()
        if not match.number or known.get(match.game, {}).get('number') == match.number:
            return
        # A number stands for one game.
        known = {game: kept for game, kept in known.items() if kept['number'] != match.number}
        known[match.game] = dict(number=match.number, peer=match.peer, utc=now())
        atomic_json(self.root / 'numbers', known)
