# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Twenty offline two-way contacts."""
from unittest.mock import patch

import numpy as np

from hfmodem.osprey.link import Session
from hfmodem.osprey.profile import RATE
from hfmodem.osprey.receiver import detect_pattern
from hfmodem.osprey.sequences import patterns
from .lab import WAVES


def transfer(sender, receiver, db, rng):
    start = sender.when
    burst = sender.due(start)
    wave = WAVES[burst.name]
    end = start+burst.duration
    sender.sent(burst, end)
    signal = burst.render(WAVES)
    assert len(signal) == round(burst.duration*RATE)
    if db is not None:
        power = np.mean(signal[800:-1600]**2)
        signal = signal+rng.normal(0, np.sqrt(power*4/3*10**(-db/10)), len(signal))
    if burst.pattern:
        hit = detect_pattern(signal, wave.mode.carriers, patterns(receiver.seed))
        assert hit is not None
        receiver.pattern(start+hit[0]/RATE, hit[1])
    else:
        offset = 800
        for raw in burst.payloads:
            assert burst.name in receiver.targets()
            stop = offset+wave.mode.samples
            result = wave.receive(signal[offset:stop], receiver.seed)
            assert result and result.payload == raw and result.seed == burst.seed, (burst.name, db)
            receiver.heard(burst.name, result, start+stop/RATE+.2)
            offset = stop+round(wave.mode.gap*RATE)
    return end, burst


def contact(index, width, sizes, caller, db):
    rng = np.random.default_rng(1000+index)
    names = ("N0CALL", "W1AW")
    stations = [Session(WAVES, calls=(name,), width=width) for name in names]
    bodies = [rng.bytes(size) for size in sizes]
    for station in stations:
        station.prepare()
        station.listening = True
    a, b = stations[caller], stations[1-caller]
    a.dial(names[caller], names[1-caller], 0, 42)
    with patch("hfmodem.osprey.link.secrets.randbelow", return_value=1234+index):
        transfer(a, b, db, rng)
    end, _ = transfer(b, a, db, rng)
    for station, body in zip(stations, bodies):
        station.tx.queue.extend(body)
    closer = (index+index//4) % 2
    closing = disconnect = False
    for _ in range(200):
        tx, rx = (a, b) if a.when < b.when else (b, a)
        assert end <= tx.when < 900
        end, burst = transfer(tx, rx, db, rng)
        if not closing and not a.pending and not b.pending:
            stations[closer].close()
            closing = True
        if burst.payloads and not burst.seed:
            assert burst.payloads[0][:4] == bytes([0, 4, 0, 42])
            disconnect = True
        if not a.active and not b.active:
            assert closing and disconnect and burst.pattern
            break
    else:
        raise AssertionError("contact did not close")
    for station, expected in zip(stations, reversed(bodies)):
        events = [event[0] for event in station.events]
        assert events.count("connected") == events.count("disconnected") == 1
        assert "warning" not in events
        assert b"".join(e[1] for e in station.events if e[0] == "data_received") == expected
    print(index, width, names[caller], db, *sizes, names[closer], round(end, 2), flush=True)


if __name__ == "__main__":
    cases = [(500, (600, 400)), (500, (600, 3000)), (2300, (1500, 1200)),
             (2300, (6000, 2600)), (2750, (3000, 1500))]
    for i, (width, sizes) in enumerate(cases):
        for caller in (0, 1):
            for noisy in (0, 1):
                contact(4*i+2*caller+noisy, width, sizes, caller, 15 if noisy else None)
