# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bridge link transactions to the sole modem owner's quiescence boundary."""
import threading
import time


class Retune:
    def __init__(self, execute, apply, valid):
        self.actual_dial = None
        self.attempted = False
        self.error = None
        self._cancel = threading.Event()
        self._applied = threading.Event()
        self._done = threading.Event()
        def work():
            try:
                execute(lambda: apply(self), lambda: valid() and not self.cancelled)
            except BaseException as error:
                self.error = error
            finally:
                if self.attempted:
                    self._applied.wait()
                self._done.set()
        self.worker = threading.Thread(target=work, name='chat-owner-retune', daemon=True)
        self.worker.start()

    @property
    def done(self):
        return self._done.is_set() and not self.worker.is_alive()

    @property
    def cancelled(self):
        return self._cancel.is_set()

    def cancel(self, *, timeout):
        if not self.done:
            self._cancel.set()


def retune_owner(execute, session, tuner, read_dial):
    def request(channel, valid):
        def apply(result):
            if not valid() or result.cancelled or session.line_state() is not False:
                raise ValueError('retune ownership or unkey proof revoked')
            result.attempted = True
            try:
                tuner(channel.dial_hz)
            finally:
                try:
                    result.actual_dial = read_dial()
                finally:
                    result._applied.set()
        return Retune(execute, apply, valid)
    return request


class Retirement:
    def __init__(self, client, close_host, host_retired, modem_retired, timeout):
        self.error = None
        self.host_retired = self.writer_retired = self.modem_retired = False
        self._cancel = threading.Event()
        self._done = threading.Event()
        deadline = time.monotonic() + timeout
        client.close(deadline=time.monotonic())

        def work():
            try:
                close_host(deadline)
                self.host_retired = host_retired()
                writer = client.data_writer
                if writer is not None:
                    writer._thread.join(max(0, deadline - time.monotonic()))
                self.writer_retired = writer is None or not writer._thread.is_alive()
                while not modem_retired() and time.monotonic() < deadline:
                    self._done.wait(.01)
                self.modem_retired = modem_retired()
                if not (self.host_retired and self.writer_retired and self.modem_retired):
                    raise TimeoutError('attachment owners did not retire; reservation retained')
            except BaseException as error:
                self.error = error
            finally:
                self._done.set()
        self.worker = threading.Thread(target=work, name='chat-owner-retire', daemon=True)
        self.worker.start()

    @property
    def done(self):
        return self._done.is_set() and not self.worker.is_alive()

    @property
    def cancelled(self):
        return self._cancel.is_set()

    def cancel(self, *, timeout):
        if not self.done:
            self._cancel.set()


def retire_owner(client, close_host, host_retired, modem_retired, *, timeout=25):
    return lambda: Retirement(client, close_host, host_retired, modem_retired, timeout)
