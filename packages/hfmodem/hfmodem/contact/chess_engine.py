# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Optional operator-supplied UCI executable; never imported or bundled."""
from pathlib import Path
import queue
import subprocess
import threading
import time


def suggest(position, executable, *, milliseconds=200, timeout=5, arguments=()):
    path = Path(executable).expanduser().resolve(strict=True)
    if not path.is_file() or not 1 <= milliseconds <= 10000 or not 0 < timeout <= 30:
        raise ValueError('invalid engine executable or budget')
    process = subprocess.Popen([str(path), *arguments], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True, bufsize=1)
    lines = queue.Queue(1024)
    stopped = threading.Event()

    def read():
        try:
            while not stopped.is_set():
                line = process.stdout.readline(4097)
                if not line:
                    break
                if len(line) > 4096:
                    stopped.set()
                    break
                lines.put_nowait(line.strip())
        except (queue.Full, UnicodeError, OSError):
            stopped.set()
        finally:
            if not lines.full():
                lines.put_nowait(None)

    reader = threading.Thread(target=read, name='chess-uci-reader', daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout

    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()

    def wait(prefix):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or stopped.is_set():
                raise TimeoutError('UCI engine deadline or output limit')
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError('UCI engine deadline') from None
            if line is None:
                raise ValueError('UCI engine exited')
            if line == prefix or line.startswith(prefix + ' '):
                return line

    try:
        send('uci')
        wait('uciok')
        send('isready')
        wait('readyok')
        send('position fen ' + position.fen())
        send(f'go movetime {milliseconds}')
        line = wait('bestmove').split()
        if len(line) < 2 or line[1] not in position.legal_moves():
            raise ValueError('engine returned an illegal move')
        return line[1]
    finally:
        stopped.set()
        try:
            send('quit')
        except (BrokenPipeError, OSError):
            pass
        try:
            process.wait(timeout=.2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        reader.join(timeout=1)
        process.stdin.close()
        process.stdout.close()
