# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import signal
from unittest.mock import MagicMock, Mock

import pytest

from creance import cli, monitor
from hfhost import audio


def test_monitor_is_the_only_command(capsys):
    parser = cli.build_parser()
    for argv in ([], ["run"], ["respond"], ["chat"], ["campaign"], ["conform"],
                 ["report"], ["modems"], ["selftest"]):
        with pytest.raises(SystemExit) as error:
            parser.parse_args(argv)
        assert error.value.code == 2
    assert capsys.readouterr().out == ""


def test_monitor_defaults_and_verbose():
    parse = cli.build_parser().parse_args
    args = parse(["monitor"])
    assert args.func is cli.cmd_monitor
    assert args.device == "USB Audio Device"
    assert args.window == 20 and args.summary_every == 10
    assert not args.fast and not args.deep and not getattr(args, "verbose", False)
    assert parse(["-v", "monitor"]).verbose
    assert parse(["monitor", "--verbose"]).verbose


@pytest.mark.parametrize("source,argv,expected", [
    ("device_source", ["--device", "input"], (("input",), {})),
    ("KiwiSource", ["--kiwi", "host:9000", "--freq", "7096.5"],
     (("host", 7096.5), dict(port=9000, mode="usb", span=3000))),
    ("WavReplaySource", ["--wav", "test.wav", "--fast", "--deep"],
     (("test.wav",), dict(realtime=False))),
])
def test_monitor_sources(monkeypatch, capsys, source, argv, expected):
    factory = Mock(return_value=MagicMock())
    monkeypatch.setattr(monitor if source == "device_source" else audio, source, factory)
    specs = Mock(return_value=monitor.default_specs())
    monkeypatch.setattr(monitor, "default_specs", specs)
    signals = Mock(SIGTERM=signal.SIGTERM)
    monkeypatch.setattr(cli, "signal", signals)
    run = Mock()
    monkeypatch.setattr(monitor, "run", run)

    assert cli.main(["monitor", *argv, "--modems", "lanner, besra", "--base", "tree",
                     "--window", "12.5", "--summary-every", "3"]) == 0
    factory.assert_called_once_with(*expected[0], **expected[1])
    specs.assert_called_once_with("tree", deep="--deep" in argv)
    stream, selected = run.call_args.args
    assert stream is factory.return_value
    stream.__enter__.assert_called_once_with()
    stream.__exit__.assert_called_once_with(None, None, None)
    assert [spec.name for spec in selected] == ["besra", "lanner"]
    assert run.call_args.kwargs["window_s"] == 12.5
    assert run.call_args.kwargs["summary_every_s"] == 3
    sig, stop = signals.signal.call_args.args
    assert sig == signal.SIGTERM
    stop(sig, None)
    assert run.call_args.kwargs["stop"].is_set()
    assert capsys.readouterr() == ("", "")


def test_monitor_usage_errors(monkeypatch, capsys):
    monkeypatch.setattr(monitor, "device_source", lambda device: None)
    assert cli.main(["monitor", "--kiwi", "host"]) == 2
    assert capsys.readouterr().err == "creance: --kiwi needs --freq (dial kHz)\n"
    assert cli.main(["monitor", "--deep"]) == 2
    assert capsys.readouterr().err == (
        "creance: --deep is offline only: a wideband decode costs seconds "
        "per burst and would back up a live stream. Use it with --wav.\n")
