# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import astuple, replace
from functools import wraps
import json
import numpy as np
import pytest
from hfmodem.core import rx_native
from hfmodem.shrike import rx_native_rolling as rolling
from hfmodem.shrike import p1rx, p2rx, pactor1, pactor2, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.native import receive_dsp

try:
    from hfmodem.core import _dsp
except ImportError:  # receive_build reports the missing build
    _dsp = None


@pytest.fixture(autouse=True)
def receive_build():
    receive_dsp()


NATIVE = dict(backend=rx_native.NATIVE_P1, allow_unadmitted=True)
FLAGS = dict(p3_headers=False, p2_markers=False, p1_marker_veto=True,
             p3_packets=False, p3_envelope=False)

# Seeds 18001..18003, sigma .25 noise, amplitude 1 controls/packets + .015
# AWGN, and noisy P2 markers. Frozen before validation: 2*max error + 1e-12.
BOUNDS = dict(tones=4.587178475459189e-05, fsk=4.637978807091713e-12,
              centres=43.93341970443826, marker=1.00044408920985e-12)
TAIL_LENGTHS = [1920, 2200, 2240, 2360, 3040, 4400, 6080, 6240, 6600,
                13200, 17600, 19200, 26400, 48100, 48800, 49600, 50080,
                50880, 51840, 52200, 52800, 54720, 55200, 56480, 93600,
                95200, 95700, 95760, 96000]


def decisions(native, reference, margin, bound, ancestor):
    wrong = np.flatnonzero(np.asarray(native).ravel() != np.asarray(reference).ravel())
    margins = np.asarray(margin).ravel()
    bounds = np.broadcast_to(bound, np.asarray(margin).shape).ravel()
    for i in wrong:
        print(json.dumps(dict(first_differing_ancestor=ancestor, index=int(i),
                              reference_margin=float(margins[i]), bound=float(bounds[i]))))
        assert abs(margins[i]) <= bounds[i]
    assert len(wrong) <= min(100, max(1, len(margins)//1000))
    return len(wrong)


def assert_reply(audio, native, reference, native_tones):
    assert (native is None) == (reference is None)
    if reference is None:
        return 0
    assert list(native[:2]) == list(reference[:2])
    if native[2] == reference[2]:
        assert native[2] == reference[2]
        return 0
    n = np.arange(rxfront.SPS)
    weights = [np.exp(-2j*np.pi*f*n/rxfront.FS) for f in (1400, 1600)]
    tones = np.array([[abs(audio[i:i+rxfront.SPS] @ w) for w in weights]
                      for i in range(0, len(audio)-rxfront.SPS, rxfront.SPS//2)])
    span = max(1, int(rxfront.P1_REPLY_MIN_MS/1000*rxfront.FS/(rxfront.SPS//2)))
    sums = np.convolve(tones.sum(1), np.ones(span), 'valid')
    totals = np.asarray(native_tones).sum(1)
    native_sums = ([sum(totals[i:i+span]) for i in range(len(totals)-span+1)]
                   if len(totals) >= span else [sum(totals)]*(span-len(totals)+1))
    best, chosen = int(sums.argmax()), int(np.argmax(native_sums))
    flips = decisions([chosen], [best], [sums[best]-sums[chosen]],
                      96*BOUNDS['tones'], f'decision/p1_reply/window-argmax/{len(audio)}')
    if flips:
        start = chosen*(rxfront.SPS//2)
        burst = audio[start:start+int(.40*rxfront.FS)]
        if len(burst) < rxfront.SPS*2:
            burst = audio
        F = abs(np.fft.rfft(burst*rxfront._window(len(burst))))
        f = np.fft.rfftfreq(len(burst), 1/rxfront.FS)
        guard = F[((f>900)&(f<1200)) | ((f>1800)&(f<2100))].mean()+1e-12
        mark = F[(f>1360)&(f<1440)].mean()/guard
        space = F[(f>1560)&(f<1640)].mean()/guard
        assert abs(native[2]-20*float(np.log10(min(mark, space)))) <= 2e-10
    else:
        assert abs(native[2]-reference[2]) <= 2e-10
        assert f'{native[2]:.1f}' == f'{reference[2]:.1f}'
    return flips


def assert_events(audio, record, expected):
    actual = list(rolling.events(record))
    assert len(actual) == len(expected), dict(event_differences=(actual, expected))
    flips = 0
    for native, reference in zip(actual, expected):
        if reference.kind != 'p1reply':
            assert native == reference, dict(event_differences=(native, reference))
            continue
        assert replace(native, text=reference.text) == reference
        start = round(reference.t*rxfront.FS)
        seg = audio[start:start+2*rxfront.FS]
        profile = _dsp.rx_p1_profile(rx_native.owned_buffer(seg, len(seg), **NATIVE))
        reply = rxfront._p1_reply(seg)
        count = assert_reply(seg, profile['reply'], reply, profile['reply_tones'])
        flips += count
        reference_db, native_db = (f'+{r[2]:.1f} dB over guard' for r in (reply, profile['reply']))
        assert reference_db in reference.text
        assert native_db in native.text
        assert native.text == reference.text.replace(reference_db, native_db)
        if not count:
            assert native == reference
    print(json.dumps(dict(comparison='rolling-events', flips=flips)))
    return flips


def supplied_reference(audio, request):
    a, b = request['segment']
    seg, kind = audio[a:b], request['kind']
    if kind in ('control', 'acquire'):
        fn = p1rx.decode_control_signal if kind == 'control' else p1rx.acquire_control_signal
        cs = fn(seg, request['t0'], request['dur'])
        return dict(cs=None if cs is None else (int(cs[0]), 0 if kind == 'acquire' else int(cs[1]), int(cs[2])))
    if kind == 'connect':
        cn = p1rx.decode_connect(seg)
        frames = [] if cn is None else [(0., cn)]
    elif kind == 'callb':
        frames = p1rx.decode_call_b_all(seg, centre=request['centre'])
    else:
        assert kind == 'search_calls'
        frames = p1rx.search_calls(seg, request['mycall'], strict=request['strict'])
    return dict(frames=[(t, astuple(cn)) for t, cn in frames])


def component_read(audio, supplier=supplied_reference, **options):
    scan = rolling.scanner(audio, **NATIVE, **options)
    request = scan.advance()
    while not request['done']:
        request = scan.advance(**supplier(audio, request))
    return request


def boundary_tones(n, edge=300):
    t = np.arange(n) / 48000
    bin_index = round(edge*n/48000) + (-1 if edge == 300 else 1)
    return (np.cos(2*np.pi*(bin_index*48000/n)*t)
            + np.cos(2*np.pi*1400*t) + np.cos(2*np.pi*1600*t)).astype(np.float32)


def fixture(name):
    rng = np.random.default_rng(18100)
    if name == 'controls':
        a = np.concatenate([np.concatenate([np.zeros(9600), pactor1.control_signal(i, invert=bool(i%2)),
                                            np.zeros(14400)]) for i in range(6)])
    elif name == 'adjacent-controls':
        a = np.r_[np.zeros(9600), pactor1.control_signal(0), np.zeros(2400),
                  pactor1.control_signal(4), np.zeros(72000)]
    elif name == 'connect-data':
        a = np.concatenate([pactor1.connect_signal('W9SSJ', lead_s=.2, tail_s=.15),
                            pactor1.packet_signal(b'FIRST', 100), np.zeros(13920),
                            pactor1.packet_signal(b'FAST', 200, invert=True), np.zeros(13920)])
    elif name == 'callb':
        a = np.concatenate([np.zeros(9600), pactor1.build_call_b('W9SSJ', 'robust'),
                            np.zeros(17760), pactor1.build_call_b('W9SSJ', 'fs_normal')])
    elif name == 'reply':
        f = np.repeat(np.where(rng.integers(0, 2, 35), 1400., 1600.), 480)
        burst = .11*np.cos(1.2 + 2*np.pi*np.cumsum(f)/48000)
        a = np.concatenate([np.zeros(9600), burst, np.zeros(69600)])
        a += .025*np.cos(2*np.pi*2300*np.arange(len(a))/48000)
    elif name == 'marker':
        a = np.concatenate([np.zeros(14400), .11*pactor2.frame_marker(6), np.zeros(72000)])
    elif name == 'noise':
        return rng.normal(0, .04, 96000).astype(np.float32)
    elif name == 'frequency-boundary-tail':
        return np.r_[np.zeros(96000, np.float32), boundary_tones(3040)]
    else:
        assert name == 'silence'
        return np.zeros(96000, np.float32)
    return (a + rng.normal(0, .0008, len(a))).astype(np.float32)


def assert_markers(native, reference):
    assert len(native) == len(reference)
    for n, r in zip(native, reference):
        assert (*n[:4], n[5]) == (*r[:4], r[5]), dict(marker_difference=(n, r))
        assert abs(n[4]-r[4]) <= BOUNDS['marker']


@pytest.mark.parametrize('name', ['controls', 'adjacent-controls', 'connect-data', 'callb', 'reply', 'marker', 'silence', 'noise', 'frequency-boundary-tail'])
def test_component_events_and_requests(name, monkeypatch):
    audio = fixture(name)
    record, calls = component_read(audio), []
    functions = {'control': 'decode_control_signal', 'acquire': 'acquire_control_signal',
                 'connect': 'decode_connect', 'callb': 'decode_call_b_all', 'search_calls': 'search_calls'}
    for kind, attribute in functions.items():
        original = getattr(p1rx, attribute)
        def wrap(fn, kind):
            @wraps(fn)
            def read(seg, *args, **kwargs):
                start = (seg.ctypes.data-audio.ctypes.data)//audio.itemsize
                calls.append(dict(kind=kind, segment=(start, start+len(seg)),
                                  t0=args[0] if kind in ('control', 'acquire') else 0.,
                                  dur=args[1] if kind in ('control', 'acquire') else 0.,
                                  centre=kwargs.get('centre')))
                return fn(seg, *args, **kwargs)
            return read
        monkeypatch.setattr(p1rx, attribute, wrap(original, kind))
    expected, actual = list(rxfront.decode_events(audio, **FLAGS)), list(rolling.events(record))
    assert_events(audio, record, expected)
    assert record['requests'] == calls
    assert not record['complete']
    assert record['backend'] == rx_native.NATIVE_P1
    assert record['arithmetic_id'] == rx_native.DEFAULT_ARITHMETIC_ID
    assert 'p2_marker_veto' in record['native'] and len(record['supplied']) == 5
    markers = p2rx.find_markers(audio, threshold=.90)
    assert_markers(record['markers'], markers)
    if name == 'controls':
        assert {e.kind for e in actual} >= {'cs', 'unassigned'}
    if name == 'adjacent-controls':
        assert [(e.kind, e.cs, e.spare) for e in actual if e.kind in ('cs','unassigned')] == [('cs',0,None),('unassigned',None,4)]
    if name == 'connect-data':
        assert [e.kind for e in actual].count('packet') >= 2
    if name == 'reply':
        assert any(e.kind == 'p1reply' for e in actual)
    if name == 'marker':
        assert any(m[4] >= .94 for m in markers)
        assert rxfront._fsk_present(rxfront._Spectrum(audio[:96000]))
        assert not actual
    if name == 'frequency-boundary-tail':
        assert not any(e.t == 2. and e.kind == 'fsk' for e in actual)
        assert not any(r['kind'] == 'connect' and r['segment'] == (96000, 99040)
                       for r in record['requests'])


@pytest.mark.parametrize('baud', [100, 200])
def test_qrt_preserves_fill(baud):
    field = b'\x1eB\x1eY\x1eE'.ljust(pactor1.DATA_FIELD[baud], b'\x1e')
    a = np.concatenate([pactor1.connect_signal('W9SSJ', lead_s=.2, tail_s=.15),
                        pactor1.packet_signal(field, baud, qrt=True), np.zeros(13920)])
    audio = (a + np.random.default_rng(18100).normal(0, .0008, len(a))).astype(np.float32)
    record = component_read(audio)
    expected = list(rxfront.decode_events(audio, **FLAGS))
    native, = [r for r in record['observations'] if r['kind'] == 'packet']
    reference, = [e for e in expected if e.kind == 'packet']
    assert native['baud'] == baud
    assert native['status'] == reference.packet[1] == (spec.STATUS_QRT | 1)
    assert native['payload'] == native['field'] == field
    assert reference.packet[2] == reference.field == field
    assert_events(audio, record, expected)


def test_fsk_frequency_boundary_profile():
    audio = boundary_tones(3040)
    sp = rxfront._Spectrum(audio)
    assert sp.freq[19] == 300.00000000000006
    assert rxfront._occupied_bw(sp) == pytest.approx(1310.526315789474)
    assert not rxfront._fsk_present(sp)
    record = _dsp.rx_p1_profile(rx_native.owned_buffer(audio, len(audio), **NATIVE))
    assert record['fsk'] is False
    assert record['fsk_margins'][1] == 450-rxfront._occupied_bw(sp)


def test_tail_lengths_cover_frequency_thresholds():
    thresholds = np.array([300, 2700, 1300, 1700, 1340, 1460, 1540, 1660,
                           900, 1200, 1800, 2100, 1360, 1440, 1560, 1640])
    n = np.array(TAIL_LENGTHS)[:, None]
    bins = np.rint(n*thresholds/48000)
    old = bins*(48000/n)
    reference = bins*(1/(n*(1/48000)))
    affected = ((old > thresholds) != (reference > thresholds)) | ((old < thresholds) != (reference < thresholds))
    assert affected.any(axis=0).all()


def tail_audio(n, signal):
    rng = np.random.default_rng(18101+n)
    if signal in ('low-edge', 'high-edge'):
        audio = boundary_tones(n, 300 if signal == 'low-edge' else 2700)
    elif signal in ('reply', 'reply-tied'):
        count = max(1, min(35, int(n*.4)//480))
        frequencies = np.repeat(np.where(rng.integers(0, 2, count), 1400., 1600.), 480)
        audio = np.zeros(n)
        audio[:len(frequencies)] = .11*np.cos(1.2+2*np.pi*np.cumsum(frequencies)/48000)
        t = np.arange(n)/48000
        audio += .025*np.cos(2*np.pi*1200*t) + .025*np.cos(2*np.pi*1800*t)
        if signal == 'reply':
            audio += rng.normal(0, .0008, n)
        audio = audio.astype(np.float32)
    else:
        audio = rng.normal(0, .04, n).astype(np.float32)
    return audio


@pytest.mark.parametrize('n', TAIL_LENGTHS)
@pytest.mark.parametrize('signal', ['low-edge', 'high-edge', 'reply', 'reply-tied', 'noise'])
def test_tail_spectral_decisions(n, signal):
    audio = tail_audio(n, signal)
    record = _dsp.rx_p1_profile(rx_native.owned_buffer(audio, n, **NATIVE))
    sp = rxfront._Spectrum(audio)
    assert record['fsk'] == rxfront._fsk_present(sp)
    assert record['fsk_margins'][1] == 450-rxfront._occupied_bw(sp)
    reply = rxfront._p1_reply(audio)
    flips = assert_reply(audio, record['reply'], reply, record['reply_tones'])
    print(json.dumps(dict(comparison='tail-reply', signal=signal, n=n, flips=flips)))


@pytest.mark.parametrize('n', [n for n in TAIL_LENGTHS if n >= 17600])
def test_tied_reply_rolling_events(n):
    audio = tail_audio(n, 'reply-tied')
    record = component_read(audio)
    expected = list(rxfront.decode_events(audio, **FLAGS))
    assert any(e.kind == 'p1reply' for e in expected)
    assert_events(audio, record, expected)


@pytest.mark.parametrize('fault', ['over-bound', 'unexplained-db'])
def test_reply_flip_rejects_unjustified_difference(fault, monkeypatch, capsys):
    audio = tail_audio(96000, 'reply-tied')
    record = _dsp.rx_p1_profile(rx_native.owned_buffer(audio, len(audio), **NATIVE))
    reply = list(record['reply'])
    if fault == 'over-bound':
        monkeypatch.setitem(BOUNDS, 'tones', 0.)
    else:
        reply[2] += 1.
    with pytest.raises(AssertionError):
        assert_reply(audio, reply, rxfront._p1_reply(audio), record['reply_tones'])
    report = json.loads(capsys.readouterr().out)
    assert report['first_differing_ancestor'] == 'decision/p1_reply/window-argmax/96000'
    assert report['reference_margin'] > 0


@pytest.mark.parametrize('name', ['controls', 'adjacent-controls', 'connect-data', 'callb', 'reply', 'marker', 'silence', 'noise'])
def test_profile_decisions(name):
    audio = fixture(name)[:96000]
    r = _dsp.rx_p1_profile(rx_native.owned_buffer(audio, len(audio), **NATIVE))
    p1, wide, ts = rxfront._cs_profile(audio)
    # Frozen analytic bound from the factored Hann kernel's 128-eps L1 contract.
    frames = np.lib.stride_tricks.sliding_window_view(audio, 960)[::48][:len(p1)]
    mag = np.abs(np.fft.rfft(frames*rxfront._window(960), axis=1))[:, 7:52]
    err = 128*np.finfo(float).eps*np.abs(frames.astype(float)).sum(axis=1)
    floor = np.median(mag, axis=1)+1e-12
    bounds = []
    for native, ref in zip(r['profile'][:2], (p1, wide)):
        bound = np.where(floor > err, err*(1+abs(ref))/(floor-err), 0.) + 16*np.finfo(float).eps*abs(ref)
        assert np.all(abs(native-ref) <= bound)
        bounds.append(bound)
    native_p, native_w = map(np.asarray, r['profile'][:2])
    flips = decisions(native_w < 2.5, wide < 2.5, wide-2.5, bounds[1], 'profile/wide-veto')
    xs, native_xs = np.where(wide < 2.5, p1, 0.), np.where(native_w < 2.5, native_p, 0.)
    flips += decisions(native_xs > 4., xs > 4., xs-4., bounds[0], 'profile/energy')
    mask = xs > 4.
    gap = 0
    for i, on in enumerate(mask):
        if not on:
            gap += 1
        else:
            if 0 < gap <= 20:
                mask[i-gap:i] = True
            gap = 0
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    for lo, hi in edges.reshape(-1,2):
        near = np.r_[xs[max(0,lo-50):lo], xs[hi:hi+50]]
        nnear = np.r_[native_xs[max(0,lo-50):lo], native_xs[hi:hi+50]]
        half = .5*((np.median(near) if len(near) else 0.)+np.median(xs[lo:hi]))
        nhalf = .5*((np.median(nnear) if len(nnear) else 0.)+np.median(native_xs[lo:hi]))
        flips += decisions(native_xs >= nhalf, xs >= half, xs-half,
                           bounds[0]+max(bounds[0]), 'profile/half-height')
    np.testing.assert_array_equal(r['profile'][2], ts)
    assert r['runs'] == rxfront._p1_runs((p1, wide, ts))
    assert r['bursts'] == rxfront._p1_cs_bursts(audio)
    assert r['fsk'] == rxfront._fsk_present(rxfront._Spectrum(audio))
    assert r['centres'] == rxfront.call_b_centres(audio)
    sp = rxfront._Spectrum(audio)
    f, F = sp.freq, sp.mag
    off = (f>300)&(f<2700)&~((f>1300)&(f<1700))
    fsk_margin = min(F[(f>1340)&(f<1460)].max(), F[(f>1540)&(f<1660)].max())-6*(np.median(F[off])+1e-9)
    assert abs(r['fsk_margins'][0]-fsk_margin) <= BOUNDS['fsk']
    flips += decisions(np.array(r['fsk_margins']) > 0, [fsk_margin>0, rxfront._occupied_bw(sp)<450],
                       [fsk_margin,450-rxfront._occupied_bw(sp)], [BOUNDS['fsk'],0], 'spectrum/fsk')
    p, df = abs(np.fft.rfft(audio))**2, 48000/len(audio)
    def powers(offset):
        return np.array([p[int((fc+offset-25)/df):int((fc+offset+25)/df)+1].sum() for fc in p1rx.CALL_B_SWEEP])
    lo, hi = powers(-100), powers(100)
    margins = np.minimum(lo,hi)-1.5*(float(np.median(np.r_[lo,hi]))+1e-30)
    assert np.max(abs(r['centre_margins']-margins)) <= BOUNDS['centres']
    flips += decisions(np.array(r['centre_margins'])>0, margins>0, margins, BOUNDS['centres'], 'spectrum/call-B-centres')
    w = np.exp(-2j*np.pi*np.array([1400,1600])[:,None]*np.arange(480)/48000)
    rt = abs(np.lib.stride_tricks.sliding_window_view(audio,480)[::240][:len(range(0,len(audio)-480,240))] @ w.T)
    nt = np.array(r['reply_tones'])
    assert np.max(abs(nt-rt)) <= BOUNDS['tones']
    for j in range(2):
        flips += decisions(nt[:,j]>.35*nt[:,j].max(), rt[:,j]>.35*rt[:,j].max(),
                           rt[:,j]-.35*rt[:,j].max(), 1.35*BOUNDS['tones'], 'reply/tone-on')
    nsum, rsum = nt.sum(1), rt.sum(1)
    flips += decisions(nsum>.4*nsum.max(), rsum>.4*rsum.max(), rsum-.4*rsum.max(),
                       2.8*BOUNDS['tones'], 'reply/hot')
    nk, rk = np.convolve(nsum,np.ones(24),'valid'), np.convolve(rsum,np.ones(24),'valid')
    k, best = int(nk.argmax()), int(rk.argmax())
    flips += decisions([k==best], [True], [rsum.max() if k==best else rk[best]-rk[k]],
                       96*BOUNDS['tones'], 'reply/burst-window-argmax')
    print(json.dumps(dict(fixture=name, flips=flips, min_profile_margin=float(np.min(abs(xs-4))),
                          min_wide_margin=float(np.min(abs(wide-2.5))), marker_bound=BOUNDS['marker'])))
    assert flips == 0
    reply = rxfront._p1_reply(audio)
    assert (r['reply'] is None) == (reply is None)
    if reply is not None:
        assert r['reply'][:2] == list(reply[:2])
        assert abs(r['reply'][2]-reply[2]) <= 2e-10


@pytest.mark.parametrize('acquiring,mycall,linked', [(True, None, False), (False, 'W9SSJ', False), (False, None, True)])
def test_component_options(acquiring, mycall, linked):
    audio = fixture('controls' if acquiring else 'connect-data')
    options = dict(acquiring=acquiring, mycall=mycall, linked=linked)
    assert_events(audio, component_read(audio, **options), list(rxfront.decode_events(audio, **FLAGS, **options)))


@pytest.mark.parametrize('k,sense,swapped', [(0, 1, False), (9, -1, False), (14, 1, True), (7, -1, True)])
def test_marker_arrangements(k, sense, swapped):
    walks = [sense*w for w in pactor2.marker_steps(k)]
    tones = (1600., 1400.) if swapped else (1400., 1600.)
    a = pactor2._render(walks, tones, 48000, pactor2._stagger(48000))
    audio = np.concatenate([np.zeros(11040), a, np.zeros(48000)]).astype(np.float32)
    record = component_read(audio)
    ref = p2rx.find_markers(audio, threshold=.9)
    assert len(ref) == 1
    assert_markers(record['markers'], ref)
    assert ref[0][2:4] == (k,sense) and ref[0][5] == swapped


@pytest.mark.parametrize('file,start', [('pos_pactor1_local.wav', 8.2), ('oracle_pactor3_dl6maa.wav', 2.8),
                                        ('pos_p2_sl3_hb9ak.wav', 0.)])
def test_component_corpus(file, start):
    path = evidence.CORPUS/'regress'/'fixtures'/file
    if not path.exists():
        pytest.skip(f'corpus excerpt absent: {path}')
    audio = rxfront.load_wav(str(path))[int(start*48000):int((start+2)*48000)].astype(np.float32)
    record = component_read(audio)
    assert_events(audio, record, list(rxfront.decode_events(audio, **FLAGS)))
    assert_markers(record['markers'], p2rx.find_markers(audio, threshold=.9))


def test_input_and_seam_validation():
    audio = np.zeros(96000, np.float32)
    with pytest.raises(ValueError):
        rolling.scanner(audio, **NATIVE, hop_s=0.)
    scan = rolling.scanner(audio, **NATIVE, linked=True)
    assert scan.advance()['kind'] == 'callb'
    with pytest.raises(ValueError, match='wrong decoder result'):
        scan.advance(cs=(0,0,0))
    assert scan.advance(frames=[])['kind'] == 'callb'


@pytest.mark.parametrize('hole', [0, 1, 20, 21])
@pytest.mark.parametrize('length', [59, 60, 61, 260, 261])
def test_holes_half_height_and_length(hole, length):
    p = np.zeros(500)
    p[40:40+length+1] = 12.
    p[60:60+hole] = 0.
    wide = np.zeros_like(p)
    wide[55] = 2.5
    ts = np.arange(len(p))*.001+.01
    ref = rxfront._p1_runs((p, wide, ts))
    assert _dsp.rx_p1_runs(p.tolist(), wide.tolist(), ts.tolist()) == ref


def test_marker_dedup_and_arm():
    audio = np.zeros(96000, np.float32)
    a = pactor2.frame_marker(1)
    b = pactor2.frame_marker(12)
    audio[9600:9600+len(a)] = a
    audio[57600:57600+len(b)] = b
    record = component_read(audio)
    ref = p2rx.find_markers(audio, threshold=.9)
    assert_markers(record['markers'], ref)
    assert len(ref) == 2 and all(m[4] >= .94 for m in ref)
    assert_events(audio, record, list(rxfront.decode_events(audio, **FLAGS)))
