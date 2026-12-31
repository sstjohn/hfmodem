# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Driver and fan-out, exercised with a stub runner subprocess.

The stub stands in for a modem's runner: it reads s16le on stdin and emits
detection JSON on stdout, exactly the contract the real runners honour, so the
subprocess plumbing, JSON parsing, fan-out and merge are all tested without
numpy or a modem present. One test starts the real lanner runner to check the
startup probe.
"""

import io
import math
import os
from pathlib import Path
import queue
import shutil
import struct
import sys
import threading
import time
from types import SimpleNamespace as NS
import wave

import pytest

from hfhost.audio import FS, AudioSource
from hfhost.testing.clock_steps import step_forward

from creance.monitor import default_specs
from creance.monitor.activity import CONFIRMED, Detection, format_detection
from creance.monitor.aggregate import run
from creance.monitor.driver import ModemMonitor, MonitorSpec, _Clock

FRAME = 4800                            # 0.1 s, as hfhost hands frames out


STUB = r'''
import sys, json
seen = 0
fired = set()
stdin = sys.stdin.buffer
while True:
    raw = stdin.read(9600)
    if not raw:
        break
    seen += len(raw)
    for thresh, det in ((20000, ("shrike", "PACTOR-3", "HEADER", "confirmed")),
                        (60000, ("kestrel", "VARA", "CR", "confirmed"))):
        if seen >= thresh and thresh not in fired:
            fired.add(thresh)
            modem, proto, kind, grade = det
            sys.stdout.write(json.dumps(
                {"t": seen / 96000.0, "modem": modem, "protocol": proto,
                 "kind": kind, "grade": grade, "station": "N1CALL"}) + "\n")
            sys.stdout.flush()
'''

DEAD = "import sys; sys.exit(0)"

# A runner slower than real time -- the load case that used to stall the reader.
# It reports at its own sample count, which is what the driver maps back onto
# the source's clock.
SLOW = r'''
import sys, json, time
seen = 0
stdin = sys.stdin.buffer
while True:
    raw = stdin.read(9600)
    if not raw:
        break
    time.sleep(0.05)                    # 0.1 s of audio costs 0.05 s of decode
    seen += len(raw) // 2
    sys.stdout.write(json.dumps(
        {"t": seen / 48000.0, "modem": "shrike", "protocol": "PACTOR-3",
         "kind": "HEADER", "grade": "confirmed"}) + "\n")
    sys.stdout.flush()
'''

# Reports its own sample count after every frame, so a detection's position can
# be checked against the source position the driver was handed.
TICKER = r'''
import sys, json
seen = 0
stdin = sys.stdin.buffer
while True:
    raw = stdin.read(9600)
    if not raw:
        break
    seen += len(raw) // 2
    sys.stdout.write(json.dumps(
        {"t": seen / 48000.0, "modem": "shrike", "protocol": "PACTOR-3",
         "kind": "HEADER", "grade": "confirmed"}) + "\n")
    sys.stdout.flush()
'''

# A runner that is behind the stream: it decodes nothing until EOF, then emits
# what it owes. Real runners lag by however much decode they are carrying, and
# under --fast that is most of the file -- so the tail of a capture is emitted
# after the audio has run out, not before.
LAGGARD = r'''
import sys, json, time
sys.stdin.buffer.read()                 # everything, then EOF
time.sleep(0.4)
sys.stdout.write(json.dumps(
    {"t": 9.0, "modem": "shrike", "protocol": "PACTOR-3", "kind": "HEADER",
     "grade": "confirmed", "station": "N1CALL"}) + "\n")
sys.stdout.flush()
'''

# Wedges on the audio rather than on startup, which is the fault being modelled:
# a runner that still owes decode when the stream ends and never gives it up. On
# the empty stream an availability probe hands it, it has nothing owing and exits.
WEDGED = "import sys, time\nif sys.stdin.buffer.read(): time.sleep(60)\n"

# A runner whose file is present and whose imports are not. The file existing is
# what `available()` used to answer with, and it is the wrong question: this one
# passes that check, starts, dies before it reads a byte, and leaves the pass
# reporting a quiet channel for the modem it was the only ear on.
UNIMPORTABLE = "import a_module_this_tree_does_not_have\n"


def _write_wav(path, seconds, rate=48000):
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", 1000) for _ in range(n)))


def _stub_spec(tmp_path, name, body=STUB):
    runner = tmp_path / f"{name}_runner.py"
    runner.write_text(body)
    return MonitorSpec(name, sys.executable, str(runner), str(tmp_path))


def test_modem_monitor_reads_detections_off_stdout(tmp_path):
    out: "queue.Queue[Detection]" = queue.Queue()
    m = ModemMonitor(_stub_spec(tmp_path, "shrike"), out)
    m.start()
    for i in range(10):
        m.feed(i * 4800, b"\x00" * 9600)
    got = []
    try:
        while len(got) < 2:
            got.append(out.get(timeout=5))
    finally:
        m.stop()
    kinds = {d.kind for d in got}
    assert "HEADER" in kinds
    assert all(d.grade == CONFIRMED for d in got)


def test_dead_runner_is_retired_without_raising(tmp_path):
    out: "queue.Queue[Detection]" = queue.Queue()
    m = ModemMonitor(_stub_spec(tmp_path, "shrike", DEAD), out)
    m.start()
    time.sleep(0.3)
    m.feed(0, b"\x00" * 9600)       # must not raise even though the pipe is gone
    assert m.alive is False
    m.stop()


def test_end_to_end_fan_out_and_merge(tmp_path):
    from hfhost.audio import WavReplaySource

    wav = tmp_path / "cap.wav"
    _write_wav(wav, 1.0)
    specs = [_stub_spec(tmp_path, "shrike"), _stub_spec(tmp_path, "kestrel")]
    out = io.StringIO()
    view = run(WavReplaySource(wav, realtime=False), specs,
               summary_every_s=1000, out=out)      # no periodic summary noise
    s = view.summary(1.0)
    # both stub modems' detections merged onto one view
    assert set(s["protocols"]) == {"PACTOR-3", "VARA"}
    assert s["overall"] == CONFIRMED.replace("confirmed", "active_confirmed")
    text = out.getvalue()
    assert "HEADER" in text and "CR" in text


def test_every_detection_reaches_every_sink_and_the_log_is_the_default(tmp_path):
    from hfhost.audio import WavReplaySource

    wav = tmp_path / "cap.wav"
    _write_wav(wav, 1.0)
    specs = [_stub_spec(tmp_path, "shrike"), _stub_spec(tmp_path, "kestrel")]
    one, two, out = [], [], io.StringIO()
    view = run(WavReplaySource(wav, realtime=False), specs, summary_every_s=1000,
               out=out, sinks=[one.append, two.append])
    assert one == two and {d.kind for d in one} == {"HEADER", "CR"}
    assert set(view.summary(1.0)["protocols"]) == {"PACTOR-3", "VARA"}
    assert "HEADER" not in out.getvalue()

    default = io.StringIO()
    run(WavReplaySource(wav, realtime=False), specs, summary_every_s=1000,
        out=default)
    lines = [ln for ln in default.getvalue().splitlines() if not ln.startswith(("#", "  =="))]
    assert sorted(lines) == sorted(format_detection(d) for d in one)


def test_a_lagging_runner_keeps_its_tail(tmp_path):
    """The end of a capture is where an ARQ exchange resolves — the reply, the
    data phase, the disconnect. Killing a runner at EOF drops exactly that, and
    a truncated sweep is indistinguishable from a quiet band."""
    from hfhost.audio import WavReplaySource

    wav = tmp_path / "cap.wav"
    _write_wav(wav, 0.2)
    out = io.StringIO()
    view = run(WavReplaySource(wav, realtime=False),
               [_stub_spec(tmp_path, "shrike", LAGGARD)],
               summary_every_s=1000, out=out)
    assert set(view.summary(9.0)["protocols"]) == {"PACTOR-3"}
    assert "HEADER" in out.getvalue()


def test_p4_replay_uses_the_recording_clock_without_a_console(tmp_path):
    from hfhost.audio import WavReplaySource

    wav = tmp_path / "cap.wav"
    _write_wav(wav, 0.2)
    runner = """
import json, sys
if sys.stdin.buffer.read():
    print(json.dumps(dict(t=0, modem='p4', protocol='PACTOR-4', kind='P4-WORD',
                          grade='confirmed', detail=' '.join(sys.argv[1:]))))
"""
    heard = []
    run(WavReplaySource(wav, realtime=False), [_stub_spec(tmp_path, "p4", runner)],
        sinks=[heard.append], out=io.StringIO())
    assert [d.detail for d in heard] == ["--recording"]


def test_a_wedged_runner_is_killed_and_reported_short(tmp_path, capsys):
    """The backstop, and it must be loud: a sweep that lost its tail has to say
    so rather than report a short answer as a complete one."""
    from hfhost.audio import WavReplaySource

    wav = tmp_path / "cap.wav"
    _write_wav(wav, 0.2)
    run(WavReplaySource(wav, realtime=False),
        [_stub_spec(tmp_path, "shrike", WEDGED)],
        summary_every_s=1000, drain_timeout=0.5, out=io.StringIO())
    assert "WARNING" in capsys.readouterr().err


def test_no_available_monitor_is_handled(tmp_path, capsys):
    out = io.StringIO()
    missing = MonitorSpec("ghost", sys.executable,
                          str(tmp_path / "nope.py"), str(tmp_path))
    from hfhost.audio import WavReplaySource
    wav = tmp_path / "cap.wav"
    _write_wav(wav, 0.2)
    view = run(WavReplaySource(wav, realtime=False), [missing], out=out)
    assert view.summary(1.0)["overall"] == "quiet"


# -- backpressure --------------------------------------------------------------

class _PacedSource(AudioSource):
    """Frames on demand, optionally paced, remembering how long the consumer
    took to take them. Stands in for a live capture without opening a device."""

    def __init__(self, frames, *, period: float = 0.0):
        self.n = frames
        self.period = period
        self.read_s = 0.0

    def frames(self):
        start = time.monotonic()
        for i in range(self.n):
            if self.period:
                time.sleep(self.period)
            yield i * FRAME, b"\x00" * (FRAME * 2)
        self.read_s = time.monotonic() - start


def test_a_slow_runner_does_not_stall_the_reader(tmp_path):
    """The defect, in the small.

    A runner slower than its input used to block ``feed``, which stopped the
    aggregate loop reading its source, which backed ffmpeg up, which made
    avfoundation discard audio nobody could count. Measured 2026-08-14 on a live
    pass: 74.6% of real time kept against the recorder's 91.0%. So the reader
    has to run at the source's pace no matter how far behind a runner falls.
    """
    src = _PacedSource(40)              # 4 s of audio, free to read
    run(src, [_stub_spec(tmp_path, "shrike", SLOW)], backlog_s=0.5, live=True,
        summary_every_s=1000, drain_timeout=2.0, out=io.StringIO())
    # the runner owes 40 * 0.05 = 2 s of decode; the reader must not have waited
    # for any of it
    assert src.read_s < 1.0, f"the reader was paced by the runner ({src.read_s:.2f}s)"


def test_audio_a_slow_runner_never_saw_is_counted_and_reported(tmp_path, capsys):
    """A drop here is a real loss and says so. The point is not that it is
    smaller than the loss it replaces — it is that it lands somewhere countable
    instead of upstream in a capture device that reports nothing."""
    run(_PacedSource(40), [_stub_spec(tmp_path, "shrike", SLOW)], backlog_s=0.3,
        summary_every_s=1000, drain_timeout=2.0, live=True, out=io.StringIO())
    err = capsys.readouterr().err
    assert "dropped" in err and "full feed backlog" in err
    assert "quiet on the audio that arrived" in err


def test_a_slow_runner_offline_is_waited_for_rather_than_starved(tmp_path, capsys):
    """Dropping is only right when waiting would lose more. Over a recording it
    would lose nothing at all — there is no capture device to discard anything
    while the reader pauses — so a `--fast` sweep waits and stays complete."""
    wav = tmp_path / "cap.wav"
    _write_wav(wav, 4.0)
    from hfhost.audio import WavReplaySource

    out = io.StringIO()
    run(WavReplaySource(wav, realtime=False),
        [_stub_spec(tmp_path, "shrike", SLOW)], backlog_s=0.3,
        summary_every_s=1000, drain_timeout=10.0, out=out)
    assert "dropped" not in capsys.readouterr().err
    # SLOW reports once per 0.1 s frame it reads, so every frame of the file
    # reached the decoder or the count is short
    assert sum(ln.startswith("[") for ln in out.getvalue().splitlines()) == 40


def test_a_live_pass_always_reports_what_it_kept(tmp_path, capsys):
    """Unconditionally, loss or no loss: a figure printed only when it is bad is
    a figure nobody has ever seen good, and so cannot judge."""
    run(_PacedSource(5), [_stub_spec(tmp_path, "shrike")], summary_every_s=1000,
        drain_timeout=2.0, live=True, out=io.StringIO())
    err = capsys.readouterr().err
    assert "# capture:" in err and "% of real time" in err


def test_a_stop_event_ends_the_pass_and_still_reports_the_capture(tmp_path, capsys):
    """The event `timeout`'s SIGTERM now sets, in place of the default
    disposition that used to kill the process before the summary printed."""
    stop = threading.Event()
    threading.Timer(0.15, stop.set).start()
    run(_PacedSource(100, period=0.05), [_stub_spec(tmp_path, "shrike")],
        summary_every_s=1000, drain_timeout=2.0, live=True, stop=stop,
        out=io.StringIO())
    err = capsys.readouterr().err
    assert "# stopped" in err
    assert "# capture:" in err and "% of real time" in err


def test_a_lossy_capture_is_named_as_a_capture_loss(tmp_path, capsys):
    """Half the audio never arrives: the pass must not read as a quiet channel."""
    run(_PacedSource(10, period=0.2), [_stub_spec(tmp_path, "shrike")],
        summary_every_s=1000, drain_timeout=2.0, live=True, out=io.StringIO())
    err = capsys.readouterr().err
    assert "never reached the decoders" in err
    assert "quiet on the audio that arrived" in err


# -- what the printed position is ----------------------------------------------

def test_a_detection_sits_at_its_source_position_not_the_runners_own_count(tmp_path):
    """A runner counts only the samples it was handed and reports against that.
    The driver puts every detection back on the source's clock, so the number
    that reaches the log is a position in the stream this process received."""
    out: "queue.Queue[Detection]" = queue.Queue()
    m = ModemMonitor(_stub_spec(tmp_path, "shrike", TICKER), out)
    m.start()
    for i in range(5):                  # the stream is already 1.0 s old
        m.feed(FS + i * FRAME, b"\x00" * (FRAME * 2))
    got = [out.get(timeout=5) for _ in range(5)]
    m.stop(2.0)
    assert [round(d.t, 3) for d in got] == [1.1, 1.2, 1.3, 1.4, 1.5]
    assert all(d.wall > 0 for d in got)


def test_the_clock_carries_dropped_audio_across_to_the_source_position():
    """Dropped audio shortens the runner's stream and nothing tells the runner
    so. The mark table is what keeps its timestamps meaning what they say."""
    clock = _Clock()
    for i in range(10):
        if i in (3, 4, 5):
            continue                    # dropped at a full backlog
        clock.mark(i * FRAME, 1000.0 + i * 0.1, FRAME)
    # the runner has been fed 7 frames and calls the last of them 0.6 s
    assert clock.fed == 7 * FRAME
    stream_t, wall = clock.locate(0.6)
    assert round(stream_t, 3) == 0.9    # frame 9 of the source, not frame 6
    assert round(wall, 3) == 1000.9
    # and before the gap the two clocks still agree
    assert round(clock.locate(0.2)[0], 3) == 0.2


def test_default_specs_are_named_and_share_one_interpreter(tmp_path):
    specs = {s.name: s for s in default_specs(tmp_path)}
    assert set(specs) == {"kestrel", "shrike", "besra", "p4", "lanner"}
    # one interpreter for all of them, since one distribution carries them all
    assert len({s.interpreter for s in specs.values()}) == 1
    # a base that is not there -> nothing available
    assert not any(s.available() for s in default_specs(tmp_path / "empty"))


@pytest.mark.parametrize('deep', [False, True])
def test_default_specs_only_change_lanner_for_no_rtty_usos(deep):
    defaults = {s.name: s for s in default_specs(deep=deep)}
    asked = {s.name: s for s in default_specs(deep=deep, no_rtty_usos=True)}
    assert defaults['lanner'].args == ()
    assert asked['lanner'].args == ('--no-rtty-usos',)
    assert defaults['kestrel'].args == (('--deep',) if deep else ())
    assert all(asked[name] == spec for name, spec in defaults.items() if name != 'lanner')


def test_a_runner_that_cannot_import_is_not_available(tmp_path):
    """Availability is whether the runner RUNS, not whether its file is on disk.

    Answered by layout, this returns True for a runner that dies on its first
    import, and the aggregator then drops the dead monitor and reports the
    channel as quiet for that modem. A monitor that cannot run and a band with
    nothing on it produce the same summary, which is the one confusion a monitor
    may never cause.
    """
    assert not _stub_spec(tmp_path, "ghost", UNIMPORTABLE).available()
    assert _stub_spec(tmp_path, "shrike").available()


def test_a_runner_that_cannot_import_is_named_rather_than_dropped(tmp_path, capsys):
    """The loss is reported the way every other loss in this pass is."""
    from hfhost.audio import WavReplaySource
    wav = tmp_path / "cap.wav"
    _write_wav(wav, 0.5)
    run(WavReplaySource(wav, realtime=False),
        [_stub_spec(tmp_path, "shrike"), _stub_spec(tmp_path, "ghost", UNIMPORTABLE)],
        out=io.StringIO())
    # The report has to be creance's own statement of the loss, not the runner's
    # traceback arriving on the stderr pump — that only appears for a monitor
    # that got far enough to be launched, which after this fix it does not.
    said = [ln for ln in capsys.readouterr().err.splitlines()
            if "not listening" in ln]
    assert len(said) == 1 and "ghost" in said[0]
    assert "a_module_this_tree_does_not_have" in said[0]


STALLED = r'''
import sys, time
time.sleep(1.5)
n = 0
stdin = sys.stdin.buffer
while True:
    raw = stdin.read(9600)
    if not raw:
        break
    n += len(raw)
print('{"t": 0.0, "modem": "shrike", "protocol": "PACTOR-3", "kind": "HEADER", '
      '"grade": "confirmed", "detail": "%d"}' % n, flush=True)
'''


def test_a_replay_waits_out_a_stalled_runner_and_drops_nothing(tmp_path):
    """A runner that stops reading for a while, as one on a loaded machine does:
    with a backlog far shorter than the stall, a lossless feed waits the stall
    out, and every byte reaches the runner."""
    out: "queue.Queue[Detection]" = queue.Queue()
    m = ModemMonitor(_stub_spec(tmp_path, "shrike", STALLED), out,
                     backlog_s=0.05, lossy=False)
    began = time.monotonic()
    m.start()
    for i in range(20):
        m.feed(i * 4800, b"\x00" * 9600)
    assert time.monotonic() - began > 0.5
    assert m.stop(10.0)
    assert m.dropped_samples == 0
    assert out.get(timeout=5).detail == str(20 * 9600)


SESSION = r'''
import os, sys
sys.stdin.buffer.read()
print('{"t": 0.0, "modem": "shrike", "protocol": "UNKNOWN", "kind": "SID", '
      '"grade": "tentative", "detail": "%d %d"}' % (os.getsid(0), os.getpgid(0)), flush=True)
'''


@pytest.mark.posix_only("sessions and process groups")
def test_a_runner_is_out_of_reach_of_the_terminals_interrupt(tmp_path):
    """A terminal's ^C goes to its foreground process group. A runner in it died
    on the operator's first ^C with a traceback, before the console could turn
    the interrupt into a drain; in its own session it only sees EOF."""
    out: "queue.Queue[Detection]" = queue.Queue()
    m = ModemMonitor(_stub_spec(tmp_path, "shrike", SESSION), out, lossy=False)
    m.start()
    assert m.stop(10.0)
    sid, pgid = map(int, out.get(timeout=5).detail.split())
    assert sid != os.getsid(0) and pgid != os.getpgid(0)


@pytest.mark.skipif(os.name != "nt", reason="Windows console control groups")
def test_a_runner_is_out_of_reach_of_the_consoles_ctrl_c(tmp_path, monkeypatch):
    """Windows sends ^C to every process on the console; a new process group
    starts with it disabled."""
    import subprocess

    from creance.monitor import driver

    flags = []
    def popen(*args, **kwargs):
        flags.append(kwargs.get("creationflags", 0))
        return real(*args, **kwargs)
    real = driver.subprocess.Popen
    monkeypatch.setattr(driver.subprocess, "Popen", popen)
    m = ModemMonitor(_stub_spec(tmp_path, "shrike"), queue.Queue(), lossy=False)
    m.start()
    assert m.stop(10.0)
    assert flags == [subprocess.CREATE_NEW_PROCESS_GROUP]


@pytest.mark.skipif(shutil.which("flac") is None, reason="no flac on PATH")
def test_a_tap_stored_as_flac_is_monitored_on_the_same_clock(tmp_path):
    """`creance monitor --wav` over an arm's tap after the station stored it:
    named as the WAV it was or as the FLAC it is, every detection lands where
    it did on the recording as written."""
    import subprocess

    from hfhost.audio import WavReplaySource

    tap = tmp_path / "tap.wav"
    _write_wav(tap, 1.0)

    def lines(path):
        out = io.StringIO()
        run(WavReplaySource(path, realtime=False),
            [_stub_spec(tmp_path, "shrike", TICKER)], summary_every_s=1000, out=out)
        return [ln for ln in out.getvalue().splitlines() if ln.startswith("[")]

    before = lines(tap)
    subprocess.run([shutil.which("flac"), "-s", "--keep-foreign-metadata", "-o",
                    str(tap.with_suffix(".flac")), str(tap)], check=True)
    tap.unlink()

    assert len(before) == 10
    assert lines(tap) == before
    assert lines(tap.with_suffix(".flac")) == before


def test_lanner_default_spec_passes_the_actual_startup_probe(tmp_path):
    spec = next(s for s in default_specs(tmp_path, deep=True) if s.name == 'lanner')
    assert spec.args == ()
    assert Path(spec.runner).name == 'lanner_runner.py'
    assert spec.unavailable() == ''


# Two runners as the console has them: one names a burst at 4 s as soon as it has
# read it, the other names one at 1 s only when its block ends. Both say how far
# they have read, which is what lets the console say them in on-air order.
PROMPT = r'''
import sys, json
print(json.dumps({"heard": 0.0}), flush=True)
seen = said = 0
while (raw := sys.stdin.buffer.read(9600)):
    seen += len(raw) // 2
    if seen >= 5 * 48000 and not said:
        said = 1
        print(json.dumps({"t": 4.0, "modem": "prompt", "protocol": "PACTOR-4",
                          "kind": "P4-CHIRP-CRC", "grade": "confirmed"}), flush=True)
    print(json.dumps({"heard": seen / 48000 - 1}), flush=True)
'''
BLOCKY = r'''
import sys, json
print(json.dumps({"heard": 0.0}), flush=True)
while sys.stdin.buffer.read(9600):
    pass
print(json.dumps({"t": 1.0, "modem": "blocky", "protocol": "PACTOR-3",
                  "kind": "HEADER", "grade": "confirmed"}), flush=True)
'''


def test_detections_are_said_in_on_air_order_whichever_runner_finished_first(tmp_path):
    """Each runner reads its own blocks, so the one that reads longer blocks
    says its bursts late; the console still says them in on-air order."""
    from hfhost.audio import WavReplaySource

    wav = tmp_path / "cap.wav"
    _write_wav(wav, 6.0)
    got = []
    run(WavReplaySource(wav, realtime=False),
        [_stub_spec(tmp_path, "prompt", PROMPT), _stub_spec(tmp_path, "blocky", BLOCKY)],
        summary_every_s=1000, out=io.StringIO(), sinks=[got.append])
    assert [(d.t, d.modem) for d in got] == [(1.0, "blocky"), (4.0, "prompt")]


def _at(t):
    return Detection(t=t, modem="shrike", protocol="PACTOR-3", kind="HEADER",
                     grade=CONFIRMED)


class _Read:
    def __init__(self, decoded_s=0.0):
        self.decoded_s = decoded_s


def test_a_detection_waits_until_every_reporting_runner_has_passed_it():
    from creance.monitor.aggregate import _Order

    shrike, p4, silent = _Read(), _Read(), _Read(None)
    order = _Order([shrike, p4, silent], math.inf)
    order.take([_at(36.0), _at(28.0)])
    shrike.decoded_s = 40.0
    assert order.release() == []
    p4.decoded_s = 30.0
    assert [d.t for d in order.release()] == [28.0]
    order.take([_at(32.0)])
    p4.decoded_s = 38.0
    assert [d.t for d in order.release()] == [32.0, 36.0]


def test_a_lagging_runner_holds_the_live_console_no_longer_than_the_bound():
    from creance.monitor.aggregate import _Order

    now = [0.0]
    order = _Order([_Read()], 15.0, clock=lambda: now[0])
    order.take([_at(9.0), _at(4.0)])
    now[0] = 14.9
    assert order.release() == []
    now[0] = 15.0
    assert [d.t for d in order.release()] == [4.0, 9.0]
    order.take([_at(2.0)])
    assert [d.t for d in order.release()] == [2.0], "behind what was said: said at once"
    order.take([_at(20.0)])
    assert order.release() == [] and [d.t for d in order.release(final=True)] == [20.0]


def test_a_whole_band_detection_held_for_its_twin_holds_the_ones_after_it():
    from types import SimpleNamespace
    from creance.monitor.aggregate import _Order

    merge = SimpleNamespace(held=[_at(107.94)])
    order = _Order([_Read(200.0)], math.inf, merge)
    order.take([_at(108.06)])
    assert order.release() == []
    merge.held = []
    order.take([_at(107.94)])
    assert [d.t for d in order.release()] == [107.94, 108.06]


def test_monitor_stop_waits_out_its_reader_through_a_forward_step(monkeypatch):
    def lingering():
        thread = threading.Thread(target=time.sleep, args=(0.1,), daemon=True)
        thread.start()
        return thread

    monitor = object.__new__(ModemMonitor)
    monitor.alive, monitor._closing, monitor._cv = True, False, threading.Condition()
    monitor.proc = NS(wait=lambda timeout: 0)
    monitor._writer, monitor._reader = lingering(), lingering()
    step_forward(monkeypatch, joins=True)
    assert monitor.stop(grace=5.0)
    assert not monitor._writer.is_alive() and not monitor._reader.is_alive()


@pytest.mark.realtime
def test_realtime_failures_report_contention(request):
    attaches = [p for p in request.config.pluginmanager.get_plugins()
                if hasattr(p, "_contention")]
    assert attaches, (
        "no loaded conftest attaches the contention note to a realtime failure, "
        "so a failure of this suite cannot be told from a busy machine without "
        "re-running it alone")
