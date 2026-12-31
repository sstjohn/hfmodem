# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Live text on the station page: the modes with no link, where the operator holds the key.

The mode runs as its console command does, started by `web_run`, and answers for itself
on a loopback port (`lanner.page`). What a page asks is passed on, and nothing is kept
here but the exchange buttons.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import socket
from urllib.parse import parse_qs, urlsplit

from hfmodem.core.contactlog import atomic_json
from hfmodem.lanner import page

PREFIX = '/live'
MODES = {'rtty': page.RTTY, 'cw': page.CW}
ANSWER_S = 2.0
STOP_S = 1.5


class WebLive:
    def __init__(self, service, buttons):
        self.service, self.buttons = service, Path(buttons)

    def ask(self, said, seconds=ANSWER_S):
        """What the session answers, or None when there is none. Raises `TimeoutError` when it does not answer."""
        try:
            found = json.loads(page.announcement().read_text(encoding='utf-8'))
            connection = socket.create_connection(('127.0.0.1', found['port']), timeout=seconds)
        except TimeoutError:
            raise
        except (OSError, ValueError, KeyError, TypeError):
            return None
        with connection:
            connection.sendall(json.dumps(dict(said, token=found['token'])).encode() + b'\n')
            with connection.makefile('rb') as stream:
                line = stream.readline()
        return json.loads(line) if line else None

    def running(self):
        """Whether the command that runs now is one of these."""
        run = self.service.run
        return run.running() and run.run.get('live') in MODES

    def kept(self, mode):
        try:
            return json.loads(self.buttons.read_text(encoding='utf-8'))[mode]
        except (OSError, ValueError, KeyError, TypeError):
            return MODES[mode]['buttons']

    def keep(self, mode, buttons):
        """Keep the exchange buttons on the station. None at all brings back the usual ones."""
        if mode not in MODES or not isinstance(buttons, list) or len(buttons) > 16 or not all(
                isinstance(b, list) and len(b) == 2 and all(isinstance(t, str) for t in b)
                and 0 < len(b[0].strip()) <= 20 and 0 < len(b[1]) <= 500 for b in buttons):
            raise ValueError('expected at most 16 buttons, each with a name and a text')
        try:
            every = json.loads(self.buttons.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            every = {}
        every.pop(mode, None)
        self.buttons.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self.buttons, dict(every, **({mode: buttons} if buttons else {})))
        return self.kept(mode)

    def start(self, mode, khz=None, contest=None):
        """Start the mode's command. Returns why it could not."""
        if mode not in MODES or not (khz is None or type(khz) in (int, float) and 100 <= khz <= 60000):
            raise ValueError('expected a mode, and a frequency in kHz')
        if contest and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9-]{0,31}', contest):
            raise ValueError('a contest is named by its ADIF id, such as CQ-WW-RTTY')
        words = [*MODES[mode]['words'], *(['--freq', f'{khz:.3f}'] if khz is not None else []),
                 *(['--contest', contest] if contest else [])]
        return self.service.run.start(
            words, MODES[mode]['name'] + (f' on {khz:g} kHz' if khz is not None else ''), live=mode)

    def stop(self):
        """Off the air at once. A session that does not say so is ended, and the transmitter read from here."""
        try:
            answer = self.ask(dict(do='stop'), STOP_S)
        except (OSError, ValueError):
            answer = None
        if answer is not None and answer.get('done'):
            return answer
        stopped = self.service.run.stop() if self.running() else None
        if stopped is not None:
            return dict(done=stopped.done, detail=stopped.detail)
        return answer or dict(done=False, detail='the session does not answer. Turn the transmitter off by hand, or run: '
                                                 f'hfmodem down "{self.service.station_file}"')

    def handle(self, request):
        url = urlsplit(request.path)
        path = url.path.removeprefix(PREFIX)
        if not self.service.web.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        try:
            if request.command == 'GET' and path == '':
                return request.reply(200, dict(hold_s=page.HOLD_S, longest=page.MAX_TEXT, audio_hz=page.AUDIO_HZ, modes=[
                    dict(mode, buttons=self.kept(name)) for name, mode in MODES.items()]))
            if request.command == 'GET' and path == '/look':
                asked = {k: v[0] for k, v in parse_qs(url.query).items()}
                seen = self.ask(dict(do='look', log=asked.get('log'), after=int(asked.get('after', 0))))
                return request.reply(200, seen or dict(log=None, starting=self.running()))
            if request.command != 'POST' or path not in ('/start', '/do', '/stop', '/buttons'):
                return request.reply(404, {'error': 'not found'})
            if (body := self.service.web.body(request, 3 * page.MAX_REQUEST // 4)) is None:
                return
            if path == '/stop':
                return request.reply(200, self.stop())
            if path == '/buttons':
                return request.reply(200, dict(buttons=self.keep(body.get('mode'), body.get('buttons'))))
            if path == '/start':
                problem = self.start(body.get('mode'), body.get('khz'), body.get('contest'))
                return request.reply(409 if problem else 202, {'error': problem} if problem else {})
            answer = self.ask(body)
        except TimeoutError:
            return request.reply(504, {'error': 'the session does not answer'})
        if answer is None:
            return request.reply(409, {'error': 'no session is running'})
        why = answer.get('refused')
        request.reply(409 if why else 200, {'error': why} if why else answer)
