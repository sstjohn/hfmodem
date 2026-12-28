# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One station drainer routes bounded observation copies by captured authority."""
from copy import deepcopy
import queue
import threading
import time

from hfmodem.core.rates import CARD_RATE_HZ


class LostAudio:
    """What the station's lanes had to drop unread, said in one line a minute."""
    EVERY_S = 60
    #: Shorter losses wait for company rather than read as 0.0 s.
    LEAST_N = CARD_RATE_HZ // 10

    def __init__(self, station, *, clock=time.monotonic):
        self._station, self._clock = station, clock
        self._first, self._said = self._totals(), self._totals()
        self._again_at = clock()

    def _totals(self):
        return {name: getattr(lane, 'lost_audio', 0)
                for name, lane in tuple(self._station.lanes.items())}

    def notice(self):
        """The line now due, or None."""
        if self._clock() < self._again_at:
            return None
        totals, parts = self._totals(), []
        for name, total in totals.items():
            if total < self._said.get(name, 0):
                self._said[name] = self._first[name] = 0        # the lane was started anew
            new = total - self._said.get(name, 0)
            if new < self.LEAST_N:
                totals[name] = total - new
                continue
            so_far = total - self._first.get(name, 0)
            parts.append(f'{name.upper()} {new / CARD_RATE_HZ:.1f} s'
                         + (f' ({so_far / CARD_RATE_HZ:.1f} s in all)' if so_far > new else ''))
        if not parts:
            return None
        self._said, self._again_at = totals, self._clock() + self.EVERY_S
        return 'This computer fell behind and lost received audio: ' + ', '.join(parts)


class Diagnostics:
    def __init__(self, *, capacity=1024):
        self._pending = queue.Queue(capacity)
        self._lock = threading.Lock()
        self._subscribers = {}
        self._dropped = {}

    def subscribe(self, authority, callback):
        token = object()
        with self._lock:
            self._subscribers[token] = (tuple(authority), callback)
        def unsubscribe():
            with self._lock:
                self._subscribers.pop(token, None)
                if not any(a == tuple(authority) for a, _ in self._subscribers.values()):
                    self._dropped.pop(tuple(authority), None)
        return unsubscribe

    def put(self, kind, *, authority=None, **fields):
        authority = tuple(authority) if authority is not None else None
        try:
            self._pending.put_nowait((kind, authority, deepcopy(fields)))
        except queue.Full:
            with self._lock:
                # Session count does not create an unbounded loss map.
                interested = any(a == authority for a, _ in self._subscribers.values())
                if interested:
                    self._dropped[authority] = self._dropped.get(authority, 0) + 1

    def _route(self, kind, authority, fields):
        with self._lock:
            callbacks = [callback for captured, callback in self._subscribers.values()
                         if captured == authority]
        for callback in callbacks:
            try:
                callback(kind, **deepcopy(fields))
            except Exception:
                pass  # An observation consumer cannot terminate the station owner.

    def drain(self, *, arbiter=None, rig=None, publish=None, limit=256):
        """Called only by the station polling owner, never a chat controller.

        Meter producers must attach their captured authority. An untagged
        report may be published station-wide but cannot be assigned to chat.
        """
        for source, kind in ((getattr(arbiter, 'records', None), 'arbiter'),
                             (getattr(rig, 'meter_reports', None), 'tx_meters')):
            if source is None:
                continue
            for _ in range(limit):
                try:
                    fields = deepcopy(source.get_nowait())
                except queue.Empty:
                    break
                authority = fields.pop('authority', None)
                authority = tuple(authority) if authority is not None else None
                if publish is not None:
                    try:
                        publish('tx', {**deepcopy(fields), 'authority': authority, 'kind': kind})
                    except Exception:
                        pass
                self._route(kind, authority, fields)
        for _ in range(limit):
            try:
                kind, authority, fields = self._pending.get_nowait()
            except queue.Empty:
                break
            self._route(kind, authority, fields)
        with self._lock:
            dropped, self._dropped = self._dropped, {}
        for authority, count in dropped.items():
            self._route('dropped', authority, dict(count=count))
