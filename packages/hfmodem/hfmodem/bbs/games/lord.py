# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Single-node LORD in an unmodified LORD.ts door, with shared, continuously saved state.

The door talks to a terminal and never says when it wants input, so readiness is
read from the screen: output has stopped, sooner where the cursor stands behind a
known form of prompt. Nothing on the screen says whether a prompt takes one key or a
line, so a first character that is only echoed is followed by the rest, and by Enter
unless the door has already ended the line at its own width.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import re
import time

from .base import GameEvent
from .door import InputProfile, ProcessAdapter
from .terminal import Projection, ascii_text
from ..model import Presentation

PROFILE = 'lordts-hfmodem-v1'
NODE = Path('/opt/homebrew/Cellar/node/26.8.1/bin/node')

PROMPTED, SETTLED, SILENT = .15, .8, 3.0  # LORD.ts pauses up to .6 s within a scene
PAUSE = re.compile(r'<(?:MORE|CLICK)>\s*\Z')
KEY = re.compile(r'(?:\[(?:[A-Z?]|\d+:\d\d)\]\s*:?|\([A-Z](?:,[A-Z])+\)\s*:)\s*\Z')
MENU = 'Your choice, warrior?'
SGR = re.compile(r'\x1b\[[0-9;]*m')
RIP_QUERY, CURSOR_QUERY = '\x1b[!', '\x1b[6n'
PARTIAL_QUERY = re.compile(r'\x1b(?:\[6?)?\Z')


@dataclass(frozen=True)
class LordContext:
    player_id: str
    entrance: str
    deadline: float
    utf8: bool
    presentation: Presentation
    pause: bool


def minutes(remaining: float, cleanup: float) -> int:
    margin = 10+10+1+2*cleanup+1
    result = math.floor((remaining-margin)/60)
    if result<1:
        raise ValueError('insufficient remaining time for LORD')
    return result


def project_input(text: str) -> str:
    if not isinstance(text,str) or any(not c.isprintable() for c in text):
        raise ValueError('editor accepts printable text only')
    return ascii_text(text)


class LordAdapter(ProcessAdapter):
    capabilities = frozenset({'structured_prompts','door_pauses','continuous_save'})

    def __init__(self, folder: Path, world: Path, context: LordContext, *, node: Path = NODE):
        self.folder = Path(folder).absolute()
        self.context = context
        self.projection = Projection(utf8=context.utf8)
        self._retained_bytes = 0
        self._stdout_prefix = b''
        self._stderr_tail = b''
        tree = self.folder/'tree'
        super().__init__([str(node),'--import',(tree/'node_modules/tsx/dist/loader.mjs').as_uri(),
                          str(tree/'door.ts'),'-d','door32.sys','--node','1'],
            profile=InputProfile(structured=True,terminator=b'\r'), world=Path(world).absolute(),
            deadline=context.deadline, env={'LORD_RUNTIME_DIR':str(Path(world).absolute()),
                'LORD_STORAGE_BACKEND':'sqlite',
                'LORD_NO_IGMS_ALLOWED':'true','LORD_CLEAN_MODE':'false', 'TSX_DISABLE_CACHE':'1',
                'NODE_OPTIONS':'--no-deprecation'})
        self._received = ''
        self._partial = ''
        self._typing: str | None = None
        self._home = ''
        self._waiting = self._opened = False
        self._changed = 0.0

    def start(self, player, directory):
        if player != self.context.player_id:
            raise ValueError('LORD session identity changed')
        super().start(player,directory)

    def _prepare(self):
        m = minutes(self.deadline-time.monotonic(),self.profile.cleanup_seconds)
        player = self.context.player_id
        if len(player)!=32 or any(c not in '0123456789abcdef' for c in player):
            raise ValueError('invalid canonical player identity')
        # The board times idle callers, counting from when a page has reached them.
        # The door ends a session with less time left than its own idle limit, so
        # that limit is the whole visit and the drop file allows it twice.
        self.env['LORD_TIMEOUT'] = str(60*m)
        data = '\r\n'.join(('2','0','0','hfmodem BBS','1',player,player,'10',str(2*m),'1','1',''))
        path = self.directory/'door32.sys'
        path.unlink(missing_ok=True)
        with path.open('xb') as handle:
            path.chmod(0o600)
            handle.write(data.encode('ascii'))

    @property
    def retained_bytes(self):
        return self._retained_bytes

    def _retention(self):
        screen = self.projection.screen
        self._retained_bytes = (sum(len(screen._line(row).encode()) for row in range(screen.rows))
                                + sum(len(text.encode())+1 for _,text in screen.queued)
                                + sum(len(line.encode()) for menu in self.projection.menus for line in menu)
                                + sum(len(text.encode()) for _,text in (self.projection.echo or {}).values()))
        if self._retained_bytes>32768:
            raise ValueError('LORD retention limit')

    def _input_sent(self, data):
        self._received = ''
        self._waiting, self._changed = True, time.monotonic()

    def _capture_output(self, stream, data):
        with self._mutex:
            if stream == 'out':
                self._stdout_prefix += data[:1024-len(self._stdout_prefix)]
            else:
                self._stderr_tail = (self._stderr_tail+data)[-4096:]

    @property
    def diagnostics(self):
        with self._mutex:
            stderr = b''.join(self._stderr_tail.splitlines(keepends=True)[-40:])
            return f'LORD stdout first bytes: {self._stdout_prefix!r}; stderr tail: {stderr!r}'

    def _output(self,text,*,final=False):
        text = self._partial+text
        self._partial = ''
        if not final and (partial := PARTIAL_QUERY.search(text)):
            text, self._partial = text[:partial.start()], partial[0]
        if CURSOR_QUERY in text:
            # Any key answers the query; without one the door waits five seconds.
            self._commands.put_nowait(b'\r')
        text = text.replace(RIP_QUERY,'').replace(CURSOR_QUERY,'')
        if text:
            self._received = (self._received+text)[-256:]
            self._waiting, self._changed = True, time.monotonic()
            self.projection.feed(text)
        if final:
            output = self.projection.flush(final=True)
            if output: self._emit(GameEvent('text',output))
        self._retention()

    def _idle(self):
        if not self._waiting:
            return
        screen = self.projection.screen
        line = screen._line(screen.row if screen.column else max(0,screen.row-1))
        mode = 'pause' if PAUSE.search(line) else 'key' if screen.column and KEY.search(line) else 'line'
        settle = SILENT if not self._received else PROMPTED if mode!='line' or self._typing=='' else SETTLED
        if time.monotonic()-self._changed<settle:
            return
        self._waiting = False
        if self._typing is not None and (keys := self._next_keys()):
            self._commands.put_nowait(keys)
            return
        if not self._opened:
            self._opened = any(MENU in screen._line(row) for row in range(screen.rows))
            if not self._opened:
                self.projection.flush()  # the title pictures
                self._commands.put_nowait(self.profile.terminator)
                return
        text = self.projection.flush()
        self._retention()
        if text: self._emit(GameEvent('text',text))
        self._prompt(mode)

    def _before_cursor(self):
        screen = self.projection.screen
        return ''.join(cell or '' for cell in screen.grid[screen.row][:screen.column])

    def _next_keys(self):
        """What is still to type of a line, or nothing once the door has taken it."""
        typing, self._typing = self._typing, None
        if typing:
            if SGR.sub('',self._received)!=typing[0]:
                if len(typing)>1:
                    self._emit(GameEvent('notice','LORD took one key only: '+typing[0]))
                return b''
            if typing[1:]:
                self._typing = ''
                return typing[1:].encode()
        shown = self._before_cursor()
        return self.profile.terminator if shown.startswith(self._home) and shown!=self._home else b''

    def submit(self,text,mode='default'):
        """Take one key, a line, or an empty line; an explicit mode skips the echo test."""
        if mode not in {'default','line','key','pause'}:
            return False
        try:
            projected = project_input(text)
        except ValueError:
            return False
        actual = self._mode if mode=='default' else mode
        if len(projected)>self.profile.max_input_bytes or actual=='key' and len(text)>1:
            return False
        if actual=='pause' and text:
            return False
        with self._mutex:
            if not self._ready or self._stop.is_set():
                return False
            self._ready = False
            self._home = self._before_cursor()
            self.projection.submitted(projected)
            if not projected:
                data = self.profile.terminator
            elif mode=='line':
                self._typing, data = '', projected.encode()
            else:
                self._typing, data = projected if actual!='key' else None, projected[0].encode()
            self._commands.put_nowait(data)
        if projected!=text:
            self._emit(GameEvent('notice','LORD editor substitution: '+projected))
        return True


@dataclass(frozen=True)
class LordFactory:
    folder: Path
    world: Path
    title: str = 'LORD'
    available: bool = True
    node: Path = NODE

    def for_session(self, context: LordContext):
        return LordAdapter(self.folder,self.world,context,node=self.node)
