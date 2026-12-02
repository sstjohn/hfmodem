# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Single-node LORD pipe profile with shared, continuously committed state."""
from dataclasses import dataclass
import math
from pathlib import Path
import time

from .base import GameEvent
from .door import InputProfile, ProcessAdapter
from .terminal import Projection, ascii_text
from ..model import Presentation

PROFILE = 'lordts-hfmodem-v1'
NODE = Path('/opt/homebrew/Cellar/node/26.8.1/bin/node')


@dataclass(frozen=True)
class LordContext:
    player_id: str
    entrance: str
    idle_seconds: int
    deadline: float
    utf8: bool
    presentation: Presentation
    pause: bool


def minutes(remaining: float, idle: int, cleanup: float) -> int:
    margin = 10+10+1+2*cleanup+1
    result = math.floor((remaining+idle-margin)/60)
    if result<1 or 60*result-idle<1:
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
                'LORD_STORAGE_BACKEND':'sqlite','LORD_TIMEOUT':str(context.idle_seconds),
                'LORD_NO_IGMS_ALLOWED':'true','LORD_CLEAN_MODE':'false', 'TSX_DISABLE_CACHE':'1',
                'NODE_OPTIONS':'--no-deprecation','HF_BBS_HOOK':'1'})

    def start(self, player, directory):
        if player != self.context.player_id:
            raise ValueError('LORD session identity changed')
        super().start(player,directory)

    def _prepare(self):
        m = minutes(self.deadline-time.monotonic(),self.context.idle_seconds,self.profile.cleanup_seconds)
        player = self.context.player_id
        if len(player)!=32 or any(c not in '0123456789abcdef' for c in player):
            raise ValueError('invalid canonical player identity')
        data = '\r\n'.join(('2','0','0','hfmodem BBS','1',player,player,'10',str(m),'1','1',''))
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
        self.projection.submitted(data.decode('utf-8').removesuffix('\r'))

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
        self.projection.feed(text)
        if final:
            output = self.projection.flush(final=True)
            if output: self._emit(GameEvent('text',output))
        self._retention()

    def _control(self,line):
        if line in {'HF_BBS key','HF_BBS line','HF_BBS pause'}:
            text = self.projection.flush()
            self._retention()
            if text: self._emit(GameEvent('text',text))
            self._prompt(line.split()[-1])
        elif line.startswith('HF_BBS'):
            raise ValueError('invalid LORD marker')

    def submit(self,text,mode='default'):
        actual = self._mode if mode=='default' else mode
        if mode=='pause' and not text and self._mode in {'line','key'}:
            if self._mode=='key':
                return super().submit('', 'pause')
            actual = 'line'
        if actual!=self._mode:
            return False
        if actual=='line':
            try:
                projected = project_input(text)
            except ValueError:
                return False
        else:
            projected = text
            if actual=='key' and (len(text)!=1 or not 32<=ord(text)<127):
                return False
        if not super().submit(projected,actual):
            return False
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
