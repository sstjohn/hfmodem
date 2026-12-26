# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import multiprocessing
import logging
import queue
import threading
import time
from dataclasses import dataclass

from hfmodem.core.rates import CARD_RATE_HZ

MAX_LAG_S = 0.5


@dataclass
class Decoded:
    serial: int
    generation: int
    channel_epoch: int
    end: int
    frames: list
    hearing: bool = False


class _Lag:
    """How far decoding trails the capture: seconds behind the least delay seen."""

    def __init__(self):
        self._least = None

    def __call__(self, end):
        delay = time.monotonic() - end / CARD_RATE_HZ
        self._least = delay if self._least is None else min(self._least, delay)
        return delay - self._least


def _decode(inbox, results, watch=False):
    from hfmodem.core.childproc import end_with_owner, lower_priority
    end_with_owner()
    try:
        from .phy.demodulator import Demodulator
        from .radio import RollingDecoder

        try:
            lower_priority(10)
        except OSError as exc:
            logging.getLogger(__name__).warning('ARDOP decoder priority unchanged: %s', exc)
        session, epoch = None, 0
        demod = Demodulator(expect_session=lambda: session, rx_epoch=lambda: epoch)
        serial, decoder, lag = None, None, _Lag()
        results.send('ready')
        while (message := inbox.recv()) is not None:
            current, generation, channel_epoch, at, samples, session, epoch = message
            frames = []
            if current != serial:
                decoder = RollingDecoder(demod, lambda pos, frame: frames.append((pos, frame)))
                if watch:
                    demod.leader = False
                decoder._n = decoder._pushed = decoder._decoded_to = at
                serial = current
            decoder.push(samples)
            end = at + len(samples)
            # A window can cost more than the air it adds: 2.35 s for each 0.25 s while
            # an unproto beacon was keyed (2026-12-20 03:44Z). Audio already waiting
            # then joins the next pass, so the backlog stays near one pass's cost.
            if not (lag(end) > MAX_LAG_S and inbox.poll()):
                decoder.pump()
            hearing = watch and (demod.leader or decoder.response_pending or bool(frames))
            results.send(Decoded(serial, generation, channel_epoch, end, frames, hearing))
    except EOFError:
        pass
    except Exception as exc:
        results.send(f'{type(exc).__name__}: {exc}')
    finally:
        inbox.close()
        results.close()


class DecoderProcess:
    def __init__(self, *, watch=False):
        from hfmodem.core.childproc import start_single_threaded

        spawn = multiprocessing.get_context('spawn')
        self._inbox = queue.Queue(maxsize=128)
        incoming, self._input = spawn.Pipe(duplex=False)
        self._results, output = spawn.Pipe(duplex=False)
        self._decoded = queue.Queue(maxsize=128)
        self.failure = None
        self.ready = False
        self._closed = False
        self._pending = 0
        self._child = spawn.Process(target=_decode, args=(incoming, output, watch),
                                    name='ardop-decoder', daemon=True)
        try:
            start_single_threaded(self._child)
        except BaseException:
            output.close()
            incoming.close()
            self._input.close()
            self._results.close()
            raise
        output.close()
        incoming.close()
        self._sender = threading.Thread(target=self._send, name='ardop-decoder-input',
                                        daemon=True)
        self._reader = threading.Thread(target=self._collect, name='ardop-decoder-results',
                                        daemon=True)
        self._sender.start()
        self._reader.start()

    def _send(self):
        try:
            while True:
                message = self._inbox.get()
                self._input.send(message)
                if message is None:
                    return
        except (EOFError, OSError) as exc:
            if not self._closed:
                self.failure = f'ARDOP decoder input failed: {exc}'
        finally:
            self._input.close()

    def _collect(self):
        try:
            while not self._closed:
                result = self._results.recv()
                if result == 'ready':
                    self.ready = True
                elif isinstance(result, str):
                    self.failure = result
                    return
                else:
                    self._decoded.put_nowait(result)
        except queue.Full:
            self.failure = 'ARDOP decoder results queue full'
        except (EOFError, OSError):
            if not self._closed:
                self.failure = 'ARDOP decoder exited'

    def submit(self, serial, generation, channel_epoch, at, samples, session, epoch):
        if self._closed or self.failure is not None:
            return False
        # A child that has just started needs room for more while it catches up.
        if self._pending >= (128 if self.ready else 96):
            return False
        try:
            self._inbox.put_nowait((serial, generation, channel_epoch, at, samples,
                                   session, epoch))
        except queue.Full:
            return False
        self._pending += 1
        return True

    def poll(self):
        out = []
        for _ in range(128):
            try:
                out.append(self._decoded.get_nowait())
            except queue.Empty:
                break
            self._pending -= 1
        return out

    def discard(self):
        """Drop the audio still waiting for the child."""
        while True:
            try:
                self._inbox.get_nowait()
            except queue.Empty:
                return
            self._pending -= 1

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._inbox.put_nowait(None)
        except queue.Full:
            pass
        self._child.join(timeout=.2)
        for end in (self._child.terminate, self._child.kill):
            if self._child.is_alive():
                end()
                self._child.join(timeout=.2)
        self._sender.join(timeout=1)
        self._reader.join(timeout=1)
        # Windows: a child ended before it took its pipe leaves the write end open
        # in this process, so the reader sees no end of file until this closes.
        self._results.close()
        self._reader.join(timeout=1)
        if self._child.is_alive() or self._reader.is_alive() or self._sender.is_alive():
            raise RuntimeError('ARDOP decoder did not stop')
