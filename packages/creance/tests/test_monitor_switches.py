# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Decoders switched on and off while a monitor runs on one capture."""

import io
import queue
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hfhost.audio import FS, AudioSource, Window

from creance.monitor import default_specs
from creance.monitor.aggregate import run
from creance.monitor.driver import ModemMonitor, MonitorSpec
from creance.monitor.switches import Switches
from creance.monitor.transport import Record, read_records

FRAME = 4800                                    # 0.1 s
SHRIKE = next(s for s in default_specs() if s.name == "shrike")

# Says where in its own audio it first heard anything, and how much it heard.
COUNTER = r'''
import sys, json
seen = 0
while raw := sys.stdin.buffer.read(9600):
    if not seen:
        sys.stdout.write(json.dumps({"t": 0.0, "kind": "FIRST", "grade": "confirmed"}) + "\n")
    seen += len(raw) // 2
sys.stdout.write(json.dumps({"t": seen / 48000, "kind": f"HEARD{seen}", "grade": "confirmed"}) + "\n")
'''


@pytest.mark.parametrize("typed, on, said", [
    ("/mon p4 only", {"p4"}, "decoding P4; off P1 P2 P3 VARA"),
    ("/monitor p3 off", {"p1", "p2", "p4", "vara"}, "decoding P1 P2 P4 VARA; off P3"),
    ("vara", {"p1", "p2", "p3", "p4"}, "decoding P1 P2 P3 P4; off VARA"),
    ("kestrel off", {"p1", "p2", "p3", "p4"}, "decoding P1 P2 P3 P4; off VARA"),
    ("P4 ON", {"p1", "p2", "p3", "p4", "vara"}, "decoding all"),
    ("", {"p1", "p2", "p3", "p4", "vara"}, "decoding all"),
])
def test_a_typed_command_switches_and_says_the_set(typed, on, said):
    switches = Switches(["vara", "p4", "p3", "p2", "p1"])
    assert switches.command(typed) == said
    assert switches.on == on


def test_all_restores_and_a_flip_turns_back_on():
    switches = Switches(["p1", "p4"])
    switches.command("p4 only")
    switches.command("p4")
    assert switches.command("p4") == "decoding P4; off P1"
    assert switches.command("/mon all") == "decoding all"


@pytest.mark.parametrize("typed", ["ardop on", "p4 maybe", "p4 on now"])
def test_an_unknown_mode_or_action_is_refused_and_changes_nothing(typed):
    switches = Switches(["p1", "p4"])
    with pytest.raises(ValueError):
        switches.command(typed)
    assert switches.on == {"p1", "p4"}


def _spec(tmp_path, name, modes, body=COUNTER):
    runner = tmp_path / f"{name}_runner.py"
    runner.write_text(body)
    return MonitorSpec(name, sys.executable, str(runner), str(tmp_path), modes=modes)


def _monitor(spec, switches):
    mon = ModemMonitor(spec, queue.Queue(), switches=switches)
    mon.alive = True
    return mon


def test_a_switched_off_runner_is_fed_nothing_and_holds_only_the_look_back(tmp_path):
    switches = Switches(["p4"])
    mon = _monitor(_spec(tmp_path, "p4", ("p4",)), switches)
    switches.set("p4", "off")
    for i in range(100):
        mon.feed(i * FRAME, bytes(2 * FRAME))
    assert mon.paused and not mon._pending and mon.decoded_s is None
    assert len(mon._held) * FRAME == ModemMonitor.LOOKBACK_S * FS
    switches.set("p4", "on")
    mon.feed(100 * FRAME, bytes(2 * FRAME))
    assert not mon.paused
    assert [t0 // FRAME for _, t0, _, _ in mon._pending] == list(range(40, 101))


def test_a_runner_with_no_modes_is_never_switched(tmp_path):
    switches = Switches(["p4"])
    switches.set("p4", "off")
    mon = _monitor(_spec(tmp_path, "tracker", ()), switches)
    mon.feed(0, bytes(2 * FRAME))
    assert not mon.paused and len(mon._pending) == 1


class _Flipping(AudioSource):
    """Fifteen seconds of frames, running ``then`` before frame ``at``."""

    window = Window(300, 2900, "test", 7100000)

    def __init__(self, at, then):
        self.at, self.then = at, then

    def frames(self):
        for i in range(150):
            if i == self.at:
                self.then()
            yield i * FRAME, bytes(2 * FRAME)


def _pass(tmp_path, switches, at, then):
    specs = [_spec(tmp_path, "shrike", ("p1", "p2", "p3")), _spec(tmp_path, "p4", ("p4",))]
    got = []
    run(_Flipping(at, then), specs, live=False, sinks=[got.append],
        out=io.StringIO(), summary_every_s=1e9, switches=switches)
    return {(d.modem, d.kind): d for d in got}


def test_only_solos_one_runner_and_the_others_hear_nothing(tmp_path):
    switches = Switches(["p1", "p2", "p3", "p4"])
    switches.set("p4", "only")
    got = _pass(tmp_path, switches, 0, lambda: None)
    assert ("p4", f"HEARD{150 * FRAME}") in got
    assert ("shrike", "HEARD0") in got and ("shrike", "FIRST") not in got


def test_switched_back_on_a_runner_resumes_on_live_audio_from_its_look_back(tmp_path):
    switches = Switches(["p1", "p2", "p3", "p4"])
    switches.set("p4", "off")
    got = _pass(tmp_path, switches, 100, lambda: switches.set("p4", "on"))
    assert got[("p4", "FIRST")].t == pytest.approx(100 * FRAME / FS - ModemMonitor.LOOKBACK_S)
    assert ("p4", f"HEARD{110 * FRAME}") in got
    assert ("shrike", f"HEARD{150 * FRAME}") in got


class _Sink(io.BytesIO):
    def close(self):
        pass


def _wire(switches, change):
    sink = _Sink()
    mon = _monitor(replace(SHRIKE, args=("--indexed-v1",)), switches)
    mon.proc = SimpleNamespace(stdin=sink)
    mon.feed(0, bytes(2 * FRAME))
    change()
    mon.feed(FRAME, bytes(2 * FRAME))
    mon._closing = True
    mon._write()
    return [(r.kind, r.t0, r.pcm if r.kind == "modes" else r.count)
            for r in read_records(io.BytesIO(sink.getvalue()))]


def test_an_indexed_runner_is_told_its_modes_only_when_they_change():
    switches = Switches(["p1", "p2", "p3"])
    assert _wire(switches, lambda: None) == [("pcm", 0, FRAME), ("pcm", FRAME, FRAME),
                                             ("eof", 2 * FRAME, 0)]
    switches = Switches(["p1", "p2", "p3"])
    assert _wire(switches, lambda: switches.set("p3", "off")) == [
        ("modes", 0, b"p1,p2"), ("pcm", 0, FRAME), ("pcm", FRAME, FRAME), ("eof", 2 * FRAME, 0)]


def _shrike(monkeypatch, modes, argv=("--indexed-v1",)):
    from creance.monitor.runners import shrike_runner as shrike
    from hfmodem.shrike import rxfront
    from hfmodem.shrike.p2stream import P2Stream

    records = [Record("modes", 0, 0, len(modes), modes),
               *(Record("pcm", 0, i * FS, FS, bytes(2 * FS)) for i in range(7)),
               Record("eof", 0, 7 * FS, 0)]
    monkeypatch.setattr(shrike.sys, "stdin", SimpleNamespace(
        buffer=io.BytesIO(b"".join(r.encode() for r in records))))
    monkeypatch.setattr(shrike, "_emit", lambda obj: None)
    calls = []
    monkeypatch.setattr(rxfront, "decode_events",
                        lambda audio, **kw: calls.append(("rxfront", kw)) or iter(()))
    monkeypatch.setattr(shrike.P3Controls, "read", lambda *a: calls.append(("p3",)) or [])
    push = P2Stream.push
    monkeypatch.setattr(P2Stream, "push", lambda self, *a, **kw: calls.append(("p2",)) or push(self, *a, **kw))
    assert shrike.main(list(argv)) == 0
    return calls


def test_shrike_decodes_only_the_modes_it_is_told(monkeypatch):
    calls = _shrike(monkeypatch, b"p2")
    assert ("p2",) in calls and not any(c[0] in ("rxfront", "p3") for c in calls)
    calls = _shrike(monkeypatch, b"p1")
    assert any(c[0] == "rxfront" for c in calls)
    assert not any(c[0] in ("p2", "p3") for c in calls)
    assert all(not kw["p3_headers"] and not kw["p3_packets"] and kw.get("p1_controls", True)
               for name, *rest in calls if name == "rxfront" for kw in rest)
    calls = _shrike(monkeypatch, b"p3")
    assert ("p3",) in calls and all(kw["p1_controls"] is False
                                    for name, *rest in calls if name == "rxfront" for kw in rest)


def test_a_switched_off_modem_starts_no_track_instance_until_it_is_on(monkeypatch):
    from creance.monitor.channelizer import Channelizer, _Track, tracker_spec

    monkeypatch.setattr(ModemMonitor, "start", lambda self: None)
    window = Window(300, 2900, "test", 7100000)
    switches = Switches(["p1", "p2", "p3", "p4"])
    switches.set("p4", "only")
    fan = Channelizer(window, tracker_spec(SHRIKE, window), [SHRIKE], queue.Queue(),
                      switches=switches)
    assert not fan.tracker.switches
    track = fan.live[7] = _Track(7, 5.0, 1500.0, 600.0, -30.0, "500-wide")
    track.wanted.add(("shrike", "pair"))
    fan._grant()
    assert not track.started and not track.wanted
    switches.set("all")
    track.wanted.add(("shrike", "pair"))
    fan._grant()
    assert ("shrike", "pair") in track.started
