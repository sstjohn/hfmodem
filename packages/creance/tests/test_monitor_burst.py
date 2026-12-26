# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""ARDOP Burst links on the monitors that run the besra runner."""

import io
import json
import queue

import numpy as np
import pytest
from scipy.signal import resample_poly

from creance.monitor import channelizer, default_specs
from creance.monitor.activity import CONFIRMED, TENTATIVE, Detection, render_summary
from creance.monitor.aggregate import run
from creance.monitor.runners import besra_runner as besra
from hfhost.audio import FS, WavReplaySource, Window
from hfmodem.besra.burst.monitor import Link, Told
from hfmodem.core import wav
from hfmodem.tests import piped
from hfmodem.tests.besra.burst_link import burst_link

BESRA = next(s for s in default_specs() if s.name == "besra")


@pytest.fixture(autouse=True)
def data_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("HFMODEM_DATA_DIR", str(tmp_path / "data"))


def listen(tmp_path, audio):
    path = tmp_path / "burst.wav"
    wav.write(path, resample_poly(audio, FS // 12000, 1) / 32768, FS)
    out, got = io.StringIO(), []
    view = run(WavReplaySource(str(path), realtime=False), [BESRA], out=out, sinks=[got.append],
               window_s=60.0)
    return got, view


def test_the_monitor_follows_a_burst_link(tmp_path):
    audio, _ = burst_link()
    got, view = listen(tmp_path, audio)
    assert {d.protocol for d in got} == {"ARDOP"} and {d.grade for d in got} == {CONFIRMED}
    assert [d.kind for d in got] == ["Burst offer", "Burst link", "Burst data", "Burst mode",
                                     "Burst data", "Burst data", "Burst data", "Burst closed"]
    assert (got[0].station, got[0].role, got[0].detail) == ("W9SSJ", "caller", "> K7ABC")
    assert [(d.station, d.role, d.text_lines) for d in got if d.kind == "Burst data"] == [
        ("W9SSJ", "sender", ["good evening "]), ("K7ABC", "sender", ["hello, 73 "]),
        ("W9SSJ", "sender", ["and to you "]), ("K7ABC", "sender", ["see you "])]
    assert abs(got[4].offset_hz - 6) < 1 and "S/N" in got[4].detail
    assert bytes.fromhex(got[4].monitor["bytes"]) == b"hello, 73 "
    assert "W9SSJ" in render_summary(view.summary(audio.size / 12000))


def test_the_monitor_joins_a_burst_link_midway(tmp_path):
    audio, marks = burst_link()
    got, _ = listen(tmp_path, audio[marks[1] - 3000:])
    assert got[0].kind == "Burst link, midway" and "only the call names" in got[0].detail
    assert [(d.station, d.text_lines) for d in got if d.kind == "Burst data"] == [
        ("station A", ["hello, 73 "]), ("station B", ["and to you "]), ("station A", ["see you "])]


def told(kind="data", data=b"", detail="", sender="W9SSJ"):
    return besra.burst(Told(0, kind, "", "W9SSJ", "K7ABC", sender, data, detail), 1.0)


def test_a_compressed_mail_shows_its_title_and_size():
    body = b"\x01\x0eHello world\x000\x00\x02" + bytes(range(128, 256))
    got = told(data=body)
    assert got["text_lines"] == ["mail: Hello world"]
    assert f"{len(body)} B of binary data" in got["detail"]
    assert bytes.fromhex(got["monitor"]["bytes"]) == body


def test_unsure_senders_and_unread_frames_are_said_as_such():
    assert told(data=b"hello", sender="")["detail"].startswith("W9SSJ or K7ABC")
    assert told("encrypted", detail="FIXED")["kind"] == "Burst encrypted"
    assert told("unread")["grade"] == TENTATIVE
    assert Detection.from_json(told()).station == "W9SSJ"


def test_a_later_track_knows_the_stations_of_a_link_already_followed():
    """The tracker ends a track in the pause between two turns, and the next
    track's instance starts in the middle of the link."""
    audio, marks = burst_link()
    pcm = np.rint(resample_poly(audio, FS // 12000, 1)).astype("<i2")
    cut = (marks[1] - 3000) * FS // 12000

    def hear(samples, *args):
        lines = piped.output_lines([BESRA.interpreter, BESRA.runner, *args], samples.tobytes(),
                                   cwd=BESRA.cwd, timeout=900)
        return [d for d in map(json.loads, lines) if "t" in d]

    first = [d for d in hear(pcm[:cut], "--centre", "1500") if "session" in d.get("monitor", {})][-1]
    known = json.dumps([first["monitor"]])
    later = hear(pcm[cut:], "--centre", "1500", "--burst-links", known)
    assert [(d["station"], d["text_lines"]) for d in later if d["kind"] == "Burst data"] == [
        ("K7ABC", ["hello, 73 "]), ("W9SSJ", ["and to you "]), ("K7ABC", ["see you "])]
    assert not any(d["kind"] == "Burst link, midway" for d in later)
    assert not any("Burst" in d["kind"] for d in hear(pcm, "--centre", "1500", "--no-burst"))


def test_tracks_get_what_other_instances_know_and_leave_the_tuned_dial_to_the_whole_band():
    track = channelizer._Track(1, 0.0, 1500.0, 500.0, -20.0, "x", home_hz=1500.0)
    out = queue.Queue()
    fan = channelizer.Channelizer(Window(0, 12000, ""), BESRA, [BESRA], out, whole_band=True)
    assert fan._burst_args("besra", track) == ("--no-burst",)
    track.home_hz = 4000.0
    assert fan._burst_args("besra", track) == ()
    link = Link(("W9SSJ", "K7ABC"), (0.0, 6.0))
    det = besra.burst(Told(0, "data", "", "W9SSJ", "K7ABC", "W9SSJ", b"hello", session=77, link=link), 1.0)
    fan.report(Detection.from_json(det))
    [flag, links] = fan._burst_args("besra", track)
    assert flag == "--burst-links" and json.loads(links) == [
        {"session": 77, "caller": "W9SSJ", "called": "K7ABC", "placed": True, "hz": [0.0, 6.0]}]
    assert fan._burst_args("kestrel", track) == ()
