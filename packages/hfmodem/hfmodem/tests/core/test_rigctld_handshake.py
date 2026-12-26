# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A stock rigctld opening a pseudo-terminal, its modem lines simulated, for a radio keyed by RTS.

macOS lets a library stand in front of ioctl and tcsetattr, which is how a pty gets lines.
"""
import os
import shutil
import socket
import subprocess
import sys
import time

import pytest

from hfmodem.core import generic_cat, native
from hfmodem.tests import hermetic

pytestmark = pytest.mark.skipif(
    sys.platform != 'darwin' or not shutil.which('rigctld') or not shutil.which('clang'),
    reason='needs macOS, rigctld and clang')

LINES = r'''
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <termios.h>

static int bits;

static int lines_ioctl(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    void *p = va_arg(args, void *);
    va_end(args);
    switch (request) {
    case TIOCMBIS: bits |= *(int *)p; return 0;
    case TIOCMBIC: bits &= ~*(int *)p; return 0;
    case TIOCMSET: bits = *(int *)p; return 0;
    case TIOCMGET: *(int *)p = bits; return 0;
    }
    return ioctl(fd, request, p);
}

static int lines_tcsetattr(int fd, int when, const struct termios *wanted) {
    FILE *log = fopen(getenv("LINES_LOG"), "a");
    fprintf(log, "%d\n", !!(wanted->c_cflag & CRTSCTS));
    fclose(log);
    return tcsetattr(fd, when, wanted);
}

__attribute__((used, section("__DATA,__interpose"))) static struct { const void *ours, *theirs; } swaps[] = {
    {lines_ioctl, ioctl}, {lines_tcsetattr, tcsetattr}};
'''


@pytest.fixture
def handshake(tmp_path):
    """Whether rigctld opens the port with hardware flow control, given Hamlib settings."""
    import pty
    source, library = tmp_path / 'lines.c', tmp_path / 'lines.dylib'
    source.write_text(LINES)
    build = [shutil.which('clang'), '-dynamiclib', '-o', str(library), str(source)]
    hermetic.guard.admit(build, os.environ, exact=True)
    subprocess.run(build, check=True)

    def opened(conf, model=1036):
        log = tmp_path / f'{model}-{conf}.log'
        with socket.socket() as reservation:
            reservation.bind(('127.0.0.1', 0))
            port = reservation.getsockname()[1]
        hermetic.guard.own_port(port)
        radio, side = pty.openpty()
        daemon = subprocess.Popen(
            native.owned_rigctld_argv(shutil.which('rigctld'), model, os.ttyname(side), 38400, port, conf),
            env=dict(os.environ, DYLD_INSERT_LIBRARIES=str(library), LINES_LOG=str(log)),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 20
            while not (log.exists() and log.read_text().endswith('\n')):
                assert daemon.poll() is None and time.monotonic() < deadline, 'rigctld did not open the port'
                time.sleep(.02)
            return '1' in log.read_text().split()
        finally:
            daemon.kill()
            daemon.wait()
            os.close(radio)
            os.close(side)
    return opened


def test_the_serial_driver_is_not_given_a_keying_rts(handshake):
    cat = generic_cat.GenericCat('localhost', 1, profile=dict(
        generic_cat.GenericCat('localhost', 1).profile, model=1036, ptt_type='RTS'))
    assert handshake('ptt_type=RTS')
    assert not handshake(cat._conf())
