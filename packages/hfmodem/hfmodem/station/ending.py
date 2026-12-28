# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ending a chat that does not answer a STOP, and proving the transmitter is off afterwards.

A process is known by its pid and start time, read again just before each signal.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

from hfmodem.core import claim
from hfmodem.core.down_posix import Processes, within
from hfmodem.core.native import NativeChild

#: How long a chat asked to end may take: one that can still act on it unkeys first.
CHAT_S = .5
#: How long a console may take to clean up and let go of the radio.
CONSOLE_S = 12
KILLED_S = 5
PROOF_S = 45


def process(pid, started):
    return NativeChild(pid, started, None, None, None)


def wait(done, seconds):
    deadline = time.monotonic() + seconds
    while not (found := done()) and time.monotonic() < deadline:
        time.sleep(.05)
    return found


def force_command(pid):
    """What an operator types to end a process that no longer acts on being asked."""
    return f'taskkill /F /PID {pid}' if os.name == 'nt' else f'kill -9 {pid}'


def end_chat(chat, holds):
    """End the chat, politely and then by force, while `holds` says that the radio is held for it."""
    for ask, seconds in ((chat.terminate, CHAT_S), (chat.kill, KILLED_S)):
        if not holds():
            raise claim.ClaimError('the radio has changed hands, and nothing was ended')
        ask()
        if wait(lambda: not chat.alive(), seconds):
            return
    raise claim.ClaimError(f'pid {chat.pid} does not end')


def end_quiet(chat):
    """End a chat that cannot transmit, with time to save its records."""
    for ask, seconds in ((chat.terminate, CONSOLE_S), (chat.kill, KILLED_S)):
        ask()
        if wait(lambda: not chat.alive(), seconds):
            return
    raise claim.ClaimError(f'pid {chat.pid} does not end')


def end_start(child):
    """End a console this service started, which has no chat yet and cleans up by itself when asked to end."""
    child.terminate()
    if not wait(lambda: child.poll() is not None, CONSOLE_S):
        end_tree(child)


def end_tree(child):
    """End a process and everything under it at once, by force."""
    if os.name == 'nt':
        return child.kill()
    rows = Processes(os.getpid(), None).table()
    # An unreaped child keeps its pid, so what this table has under it is the child's.
    under = [process(pid, rows[pid][3]) for pid in rows if within(pid, child.pid, rows)]
    if child.poll() is not None:
        return
    for each in reversed(under):
        each.kill()
    if not wait(lambda: child.poll() is not None and not any(each.alive() for each in under), KILLED_S):
        raise claim.ClaimError(f'pid {child.pid} does not end')


def proved(since):
    """Whether a cleanup since then read the transmitter as off."""
    try:
        row = json.loads((claim.state_dir() / 'cleanup.json').read_text(encoding='utf-8'))
        return row['at'] >= since and (row['line'] in ('low', 'vox') or row['cat'] == 'ok')
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prove(down):
    """Prove the transmitter off once nobody holds the radio; `down` is the command that does it."""
    environment = {k: v for k, v in os.environ.items() if k != 'RIG_CLAIMED'}
    try:
        ran = subprocess.run(down, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=PROOF_S,
                             env=environment)
    except subprocess.TimeoutExpired:
        raise claim.ClaimError(f'the cleanup did not finish in {PROOF_S} s') from None
    if ran.returncode:
        raise claim.ClaimError(((ran.stdout + ran.stderr).strip().splitlines() or ['the cleanup failed'])[-1])
