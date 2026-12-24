# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""No-hardware native capability checks for installed wheels and station admission.

Pure Python remains useful for replay/development. It cannot establish native
DSP execution, P4 LONG slot timing, or table-fit tiers 2/3 and check search.
"""
from importlib import import_module
import json
import warnings

LIMITS = ('replay/development only when native kernels are unavailable: native DSP execution, '
          'P4 LONG slot timing, table-fit tiers 2/3 and check search are not established')


def _dsp_smoke():
    import numpy as np
    native = import_module('hfmodem.core._dsp')
    selected = import_module('hfmodem.core.p1_native')
    if selected._dsp is not native or selected.ABS_VARIANT is None:
        raise RuntimeError('DSP extension loaded but active front end uses NumPy: ' + selected.NATIVE)
    audio = np.array([1., 2., 3.])
    oscillators = [np.ones(1, dtype=np.complex128)]
    out = np.zeros((1, 3))
    if not native.sliding_magnitudes(audio, 1, oscillators, out, selected.ABS_VARIANT):
        raise RuntimeError('DSP rejected tiny input')
    np.testing.assert_allclose(out, [[1., 2., 3.]], rtol=1e-12, atol=1e-12)
    return str(native.__file__)


def _cdylib_smoke(module):
    owner = import_module(module)
    path = owner._library_path()
    # Reload explicitly to retain the OS's DLL/dependency error rather than
    # accepting a loader's development fallback or a previously cached backend.
    backend = owner.NativeBackend(owner.ct.CDLL(str(path)))
    backend.self_test()
    if owner.backend is None:
        raise RuntimeError('native self-test passed but active backend is Python')
    return str(path)


def probe():
    checks = {
        'dsp': _dsp_smoke,
        'p4long': lambda: _cdylib_smoke('hfmodem.shrike.p4longnative'),
        'tablefit': lambda: _cdylib_smoke('hfmodem.kestrel.banks.fit'),
    }
    result = {}
    for name, check in checks.items():
        try:
            result[name] = {'available': True, 'detail': check()}
        except (ImportError, OSError, AttributeError, ValueError, RuntimeError, AssertionError) as exc:
            result[name] = {'available': False, 'detail': str(exc)}
    return result


def report():
    p4c2generated = import_module('hfmodem.shrike.p4c2generated')
    kernels = probe()
    packaged = {size: p4c2generated.packaged(size) or 'yes' for size in p4c2generated.DEFAULT_SIZES}
    cached = {size: p4c2generated.cached(size) for size in p4c2generated.DEFAULT_SIZES}
    cold = [size for size, ready in cached.items() if not ready]
    max_level = 5
    for ready in cached.values():
        if not ready:
            break
        max_level += 1
    return {'station_ready': all(item['available'] for item in kernels.values()),
            'kernels': kernels, 'limits': LIMITS,
            'p4_speed_ladder': {'packaged': packaged, 'cached': cached, 'cold_sizes': cold,
                                'max_speedlevel': max_level}}


def require_station():
    result = report()
    if not result['station_ready']:
        missing = '; '.join(f'{name}: {item["detail"]}' for name, item in result['kernels'].items()
                            if not item['available'])
        raise RuntimeError(f'Full station readiness requires all native kernels: {missing}. '
                           'Install the native hfmodem wheel for this Python/platform, or rebuild '
                           'with Rust MSVC and Visual C++ Build Tools/Windows SDK on Windows. ' + LIMITS)
    ladder = result['p4_speed_ladder']
    damaged = [f'{size} {state}' for size, state in ladder['packaged'].items()
               if state not in ('yes', 'missing')]
    if damaged:
        warnings.warn('Packaged C2 tables set aside for the user cache: ' + '; '.join(damaged)
                      + '. Reinstall hfmodem to restore them', stacklevel=2)
    if ladder['cold_sizes']:
        sizes = ', '.join(map(str, ladder['cold_sizes']))
        warnings.warn(f'P4 speed ladder tops out at SL{ladder["max_speedlevel"]}: '
                      f'no SL6–10 C2 table for sizes: {sizes}. Release wheels carry them; '
                      'a source install generates them offline, with a C compiler, by '
                      'python -m hfmodem.shrike.p4c2generated', stacklevel=2)
    return result


if __name__ == '__main__':
    result = report()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['station_ready'] else 1)
