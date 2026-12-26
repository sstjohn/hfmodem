# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every Windows key arms its own native deadman, through the entry points that key.

No test here arms one. Endpoints are emulated; see `test_windows_key_window`.
"""
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.core import posix, ptt, rig, serialline, vox, windeadman
from hfmodem.core.audio import ReplayAudio
from hfmodem.core.regulatory import Control, Unregulated, centred
from hfmodem.station.arbiter import Identity, TxArbiter
from hfmodem.tests.core.test_arbiter import req
from hfmodem.tests.core.test_rig import SocketPairRig
from hfmodem.tests.core.test_windows_key_window import wire  # noqa: F401
from hfmodem.tests.core.test_windows_serial_native import nt_only, run_child
from hfmodem.tests.core.windows_serial_fixture import Owner
from hfmodem.tests.macagua.test_radio_ready import live  # noqa: F401
from hfmodem.tests.shrike.test_standalone_cat import owner as standalone  # noqa: F401

BENCH = Unregulated(because='unit test, no radio')
EMISSION = centred(7_100_000, 500.0)
SLACK = rig._WATCHDOG_SLACK_S
BACKSTOP = ptt.KEY_BACKSTOP_S


@pytest.fixture
def idle(wire):  # noqa: F811
    """The emulated keying wire with nothing armed."""
    wire.protect(0)
    wire.left = lambda: ((wire.watchdog._word.value - wire.watchdog._clock())
                         / windeadman._TICKS_PER_SECOND if wire.watchdog._word.value else 0)
    return wire


@pytest.fixture
def line_rig(idle, monkeypatch):
    fake = SocketPairRig(ptt_type='None')
    monkeypatch.setattr(rig.Cat, '_connect', lambda self, deadline: fake.connect(deadline))
    held = rig.Rig(model='ft891', cat=rig.Cat('127.0.0.1', fake.port), ptt=ptt.RtsPtt(idle.name),
                   profile=BENCH, control=Control.LOCAL, mycall='N0CALL', transmit=True)
    held.ptt.open()
    held.arm(prove_ptt=False)
    idle.edges.clear()
    yield held
    held.close()
    fake.close()


@pytest.fixture
def cat_rig(idle, monkeypatch):
    driver = Owner([])
    monkeypatch.setattr(serialline, 'require_roles', lambda *ports: None)
    held = rig.Rig(model='generic', identity='', cat=driver, ptt=driver.keying_line(), profile=BENCH,
                   control=Control.LOCAL, transmit=True)
    held.arm(prove_ptt=False)
    yield held
    held._drain_cat()


@pytest.mark.parametrize('kwargs,bound', [
    (dict(duration_s=4.0, settle_s=.1), 6.1), (dict(duration_s=20.0), 25.0),
    (dict(open=True), 30 + SLACK), (dict(open=True, attended=True), 180 + SLACK),
    (dict(duration_s=10.0, attended=True, key_kind='tune'), 12.5)])
def test_a_line_key_is_bounded_behind_its_own_watchdog(idle, line_rig, kwargs, bound):
    for _ in range(2):
        token = line_rig.key(EMISSION, why='test', **kwargs)
        assert idle.high == {'rts'} and idle.ons()[-1].armed
        assert idle.left() == pytest.approx(bound + BACKSTOP)
        line_rig.unkey(token)
        assert not idle.high and idle.left() == 0


def test_the_ports_are_listed_at_arm_and_not_at_a_key(idle, line_rig, monkeypatch):
    listed = []
    require_roles = serialline.require_roles
    monkeypatch.setattr(serialline, 'require_roles', lambda *ports: listed.append(ports) or require_roles(*ports))
    line_rig.arm(prove_ptt=False)
    assert listed == [(None, idle.name)]
    line_rig.unkey(line_rig.key(EMISSION, why='test', duration_s=1.0))
    assert len(listed) == 1

    def wrong(*ports):
        raise OSError('serial role mismatch')
    monkeypatch.setattr(serialline, 'require_roles', wrong)
    with pytest.raises(rig.RigError, match='serial role mismatch'):
        line_rig.arm(prove_ptt=False)
    ons = len(idle.ons())
    with pytest.raises(rig.RigError, match='arm'):
        line_rig.key(EMISSION, why='test', duration_s=1.0)
    assert len(idle.ons()) == ons


def test_a_rig_keyed_by_vox_has_no_port_to_check(idle, monkeypatch):
    monkeypatch.setattr(vox, '_key', None)
    fake = SocketPairRig(ptt_type='None')
    monkeypatch.setattr(rig.Cat, '_connect', lambda self, deadline: fake.connect(deadline))
    line = vox.VoxPtt()
    held = rig.Rig(model='ft891', cat=rig.Cat('127.0.0.1', fake.port), ptt=line,
                   profile=BENCH, control=Control.LOCAL, mycall='N0CALL', transmit=True)
    try:
        held.arm(prove_ptt=False)
        token = held.key(EMISSION, why='test', duration_s=1.0)
        assert line.keyed and not vox.silent()
        held.unkey(token)
        assert not line.keyed and idle.left() == 0
    finally:
        held.close()
        fake.close()


def test_a_cat_key_is_bounded_behind_its_own_watchdog(idle, cat_rig):
    line = cat_rig.cat._line
    for _ in range(2):
        token = cat_rig.key(EMISSION, why='test', duration_s=1.0)
        assert line.state is True
        assert idle.left() == pytest.approx(3.0 + BACKSTOP)
        cat_rig.unkey(token)
        cat_rig._drain_cat()
        assert line.state is False and idle.left() == 0


@pytest.mark.parametrize('identification', [False, True])
def test_a_station_burst_and_its_cw_identification_key(idle, line_rig, identification):
    held = []
    idle.hook = lambda stage: held.append(idle.left()) if stage == 'return' else None
    arb = TxArbiter(ReplayAudio(np.zeros(48000 * 4, np.int16)), line_rig, identity=Identity('N0CALL'))
    for _ in range(2):
        if identification:
            arb.identify(EMISSION)
        else:
            arb.submit(req())
    assert arb.sent == 2 and len(idle.ons()) == 2
    assert all(SLACK + BACKSTOP < left <= 30 + BACKSTOP for left in held)
    assert not idle.high and idle.left() == 0


def test_an_operator_voice_over_keys(live, idle):  # noqa: F811
    session, _, _, audio = live
    session.rig.ptt = ptt.RtsPtt(idle.name)
    session.rig.ptt.open()
    session.play()
    assert idle.high == {'rts'} and idle.left() > BACKSTOP
    audio.streams[-1].frame()
    session.finish_playback()
    assert not idle.high and idle.left() == 0


def test_a_standalone_cat_burst_keys(standalone, idle, monkeypatch):  # noqa: F811
    held, driver, line, _ = standalone
    monkeypatch.setattr(serialline, 'require_roles', lambda *ports: None)
    burst = held.prepare_playback(np.ones(48000, np.float32), .05)
    assert burst(True)
    assert idle.left() > BACKSTOP
    assert burst(False)
    for receipt in list(line.receipts.values()):
        receipt.update('accepted')
    assert idle.left() == 0


@pytest.mark.parametrize('limit,bound', [(None, 60), (180.0, 185)])
def test_a_line_keyer_keys_within_its_own_limit(idle, limit, bound):
    keyer = ptt.LineKeyer(idle.name, lambda text: None, max_key_s=limit)
    keyer.arm()
    for _ in range(2):
        assert keyer.key(True)
        assert idle.high == {'rts'} and idle.left() == pytest.approx(bound)
        assert keyer.key(False)
        assert not idle.high and idle.left() == 0
    keyer.hand_back()


KEYS = {'rig': lambda line_rig, idle: line_rig.key(EMISSION, why='test', duration_s=4.0),
        'keyer': lambda line_rig, idle: idle.keyer.key(True)}


@pytest.fixture(params=KEYS)
def keying(request, idle, line_rig):
    idle.alarms = []
    idle.keyer = ptt.LineKeyer(idle.name, lambda text: None, idle.alarms.append, max_key_s=4.0)
    if request.param == 'keyer':
        idle.keyer.arm()
    idle.edges.clear()

    def key():
        try:
            up = KEYS[request.param](line_rig, idle)
        except rig.RigError as exc:
            idle.alarms.append(str(exc))
            up = False
        return bool(up)
    yield key
    idle.keyer.hand_back()


@pytest.mark.parametrize('live_s', [1, 60])
def test_an_unwind_deadline_admits_no_key_and_is_not_moved(idle, keying, live_s):
    rig.arm_deadman(live_s)
    before = idle.watchdog._word.value
    assert not keying()
    assert not idle.ons() and 'deadman' in ' '.join(idle.alarms)
    assert idle.watchdog._word.value == before


def test_a_stop_admits_no_key(idle, keying):
    idle.watchdog.stop(60)
    before = idle.watchdog._word.value
    assert not keying()
    assert not idle.ons() and idle.watchdog._word.value == before
    assert not idle.watchdog._timer_deadline


@pytest.mark.parametrize('other_s,admitted', [(5, False), (30, True)])
def test_a_key_joins_only_a_deadline_that_outlasts_it(idle, keying, other_s, admitted):
    other = posix.borrow_key(other_s)
    before = idle.watchdog._word.value
    assert keying() is admitted
    assert bool(idle.ons()) is admitted
    assert idle.watchdog._word.value == before
    if not admitted:
        other()
        assert idle.left() == 0


def test_a_lent_deadline_is_not_an_unwind(idle, line_rig, monkeypatch):
    monkeypatch.setattr(posix, 'os', NS(name='nt'))
    line_rig.key(EMISSION, why='test', duration_s=4.0)
    assert posix.itimer_left() == 0
    rig.arm_deadman(3)
    assert posix.itimer_left() == pytest.approx(3)
    line_rig.unkey()
    assert posix.itimer_left() == pytest.approx(3), 'an unkey must not end the unwind'


def fail_sample():
    raise RuntimeError('no card')


@pytest.mark.parametrize('fault', ['permit', 'protect', 'sample', 'refused'])
def test_a_key_that_never_stands_gives_its_deadline_back(idle, line_rig, monkeypatch, fault):
    kwargs = {}
    if fault == 'permit':
        def refuse(*args, **kwargs):
            raise rig.RigError('not permitted')
        monkeypatch.setattr(line_rig, 'permit', refuse)
    elif fault == 'protect':
        monkeypatch.setattr(line_rig.cat, 'protect', lambda *a: fail_sample())
    elif fault == 'sample':
        kwargs['sample_now'] = fail_sample
    else:
        idle.watchdog._gate = lambda handle, operation: windeadman._REFUSED
    with pytest.raises((RuntimeError, rig.RigError)):
        line_rig.key(EMISSION, why='test', duration_s=4.0, **kwargs)
    assert not idle.high and idle.left() == 0


def test_an_unkey_that_overtakes_the_key_gives_its_deadline_back(idle, line_rig):
    idle.hook = lambda stage: line_rig.unkey() if stage == 'enter' else None
    with pytest.raises(rig.RigError, match='overtook'):
        line_rig.key(EMISSION, why='test', duration_s=4.0)
    idle.hook = None
    assert not idle.high and idle.left() == 0


@pytest.mark.parametrize('readback', [None, serialline.SERIAL_RTS_STATE])
def test_an_unconfirmed_off_keeps_the_deadline(idle, line_rig, monkeypatch, readback):
    line_rig.key(EMISSION, why='test', duration_s=4.0)
    before = idle.watchdog._word.value
    read = serialline.read_outputs
    monkeypatch.setattr(serialline, 'read_outputs', lambda *args: readback)
    monkeypatch.setattr(line_rig.cat, 'emergency_unkey', lambda: None)
    try:
        line_rig.unkey()
    except rig.StuckTransmitter:
        pass
    assert idle.watchdog._word.value == before
    with pytest.raises(rig.RigError):
        line_rig.key(EMISSION, why='test', duration_s=.1)
    assert idle.watchdog._word.value == before and len(idle.ons()) == 1
    monkeypatch.setattr(serialline, 'read_outputs', read)


def test_an_unaccepted_cat_off_keeps_the_deadline(idle, cat_rig):
    token = cat_rig.key(EMISSION, why='test', duration_s=1.0)
    before = idle.watchdog._word.value
    cat_rig.cat._line.off_outcome = 'failed'
    cat_rig.unkey(token)
    cat_rig._drain_cat()
    assert cat_rig.attempts[token.seq].accounted and idle.watchdog._word.value == before


def test_a_cat_key_waits_for_the_off_before_it(idle, cat_rig):
    line = cat_rig.cat._line
    line.off_delay = .3
    cat_rig.unkey(cat_rig.key(EMISSION, why='test', duration_s=1.0))
    before = idle.watchdog._word.value
    idle.watchdog._clock = lambda: 101
    with pytest.raises(rig.RigError, match='already armed'):
        cat_rig.key(EMISSION, why='test', duration_s=1.0)
    assert before and idle.watchdog._word.value == before
    cat_rig._drain_cat()
    assert cat_rig.key(EMISSION, why='test', duration_s=1.0)


def test_the_ordinary_watchdog_acts_first_on_a_hung_owner(idle, line_rig):
    line_rig.max_key_s = .05
    line_rig.key(EMISSION, why='test', duration_s=4.0)
    assert idle.left() == pytest.approx(.05 + BACKSTOP)
    end = time.monotonic() + 5
    while idle.left() and time.monotonic() < end:
        time.sleep(.01)
    assert line_rig.retired and not idle.high and idle.left() == 0


def test_posix_takes_no_lease(monkeypatch):
    monkeypatch.setattr(rig, 'os', NS(name='posix'))
    monkeypatch.setattr(posix, 'borrow_key', lambda seconds: pytest.fail('leased'))
    assert rig.Rig._borrow_key(None, 4.0) is None


@nt_only
@pytest.mark.parametrize('mode', ['hung', 'gil'])
def test_the_native_deadman_ends_a_key_nothing_else_ends(mode):
    """The keyer has no watchdog of its own here: only the native timer is left."""
    code, output = run_child(f'''
from types import SimpleNamespace
from hfmodem.core import ptt, serialline
from serial.tools import list_ports
class Port:
    _port_handle = 123
    def __init__(self, **kwargs): pass
    def open(self): pass
    def close(self): pass
serial.Serial = Port
list_ports.comports = lambda: [SimpleNamespace(device='emulated-line', vid=0x0403, pid=0x6001)]
ptt.require_char_device = lambda port: None
state = {{'rts': False, 'dtr': False}}
serialline.drive = lambda ser, line, on: state.update({{line: on}})
serialline.read_outputs = lambda *args: int(state['dtr']) | (int(state['rts']) << 1)
def clear(handle, operation):
    state[{{4: 'rts', 6: 'dtr'}}[operation]] = False
    print('CLEAR', handle, sorted(state.items()), flush=True)
windeadman._escape = clear
ptt.KEY_BACKSTOP_S = .3
keyer = ptt.LineKeyer('emulated-line', lambda text: None, max_key_s=.2)
keyer.arm()
assert posix._windows_deadman._word.value == 0
assert keyer.key(True) and state['rts']
print('KEYED', flush=True)
if {mode!r} == 'gil':
    ctypes.PyDLL('kernel32').Sleep(60000)
time.sleep(60)
''', stderr_contains='outlasted its watchdog' if mode == 'hung' else None)
    assert code == 1 and output.startswith('KEYED')
    if mode == 'hung':
        assert "('rts', False)" in output.splitlines()[-1]
