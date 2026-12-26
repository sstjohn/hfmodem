# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The session's console: written off the hold loop, in order, and never the
reason a process cannot exit."""
from __future__ import annotations

import io
import subprocess
import sys
import textwrap
import threading

from hfmodem.shrike import onair


def _python(code: str, **kw) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", textwrap.dedent(code)], **kw)


def test_a_console_nobody_reads_does_not_stop_the_process_exiting():
    """Its pipe full, the drain gives up and the process exits cleanly: no
    interpreter abort over a writer lock a blocked console thread held."""
    proc = _python("""
        from hfmodem.shrike import onair
        from hfmodem.core import console
        console.DRAIN_S = 0.2
        @onair._console_off_loop
        def session():
            for n in range(20000):
                print(f"line {n} " + "x" * 60, flush=True)
            return 7
        raise SystemExit(session())
        """, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        code = proc.wait(timeout=60)
    finally:
        proc.kill()
    assert code == 7, proc.stderr.read()[-2000:]


def test_stdout_and_stderr_keep_their_order():
    proc = _python("""
        import sys
        from hfmodem.shrike import onair
        @onair._console_off_loop
        def session():
            for n in range(200):
                print(f"out {n}")
                print(f"err {n}", file=sys.stderr)
        session()
        """, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out, _ = proc.communicate(timeout=60)
    assert out.split("\n")[:400] == [f"{s} {n}" for n in range(200)
                                     for s in ("out", "err")], out[:500]


def test_a_failing_write_is_reported_and_the_console_keeps_going(capfd):
    class Tripping(io.StringIO):
        def write(self, text):
            raise RuntimeError("the console tripped")

    console, out = onair._Console(), io.StringIO()
    tripping = onair._ConsoleStream(console, Tripping())
    stream = onair._ConsoleStream(console, out)
    tripping.write("lost line\n")
    stream.write("kept line\n")
    console.close([tripping, stream], 5.0)
    assert out.getvalue() == "kept line\n"
    assert "the console tripped" in capfd.readouterr().err


def test_close_takes_every_thread_s_unfinished_line():
    console, out = onair._Console(), io.StringIO()
    stream = onair._ConsoleStream(console, out)
    worker = threading.Thread(target=stream.write, args=("from a worker",))
    worker.start()
    worker.join()
    stream.write("from the loop")
    console.close([stream], 5.0)
    assert sorted(out.getvalue().split("from ")[1:]) == ["a worker", "the loop"]


def test_deferred_receive_formatting_uses_the_writer_and_keeps_fifo(monkeypatch):
    console, out = onair._Console(), io.StringIO()
    stream = onair._ConsoleStream(console, out)
    entered, release = threading.Event(), threading.Event()
    threads = []

    def receive(text):
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        return text

    monkeypatch.setattr(sys, 'stdout', stream)
    try:
        stream.write('before\n')
        onair._console_defer(receive, 'received\n')
        assert entered.wait(5)
        # Even the formatter is stalled. Neither enqueue nor a normal decision
        # log depends on it finishing; no queue drain belongs to either path.
        onair._console_defer(lambda: 'second receive\n')
        stream.write('decision\n')
        assert not release.is_set()
    finally:
        release.set()
        console.close([stream], 5)
    assert threads == [console._thread.ident]
    assert threads[0] != threading.get_ident()
    assert out.getvalue() == 'before\nreceived\nsecond receive\ndecision\n'
