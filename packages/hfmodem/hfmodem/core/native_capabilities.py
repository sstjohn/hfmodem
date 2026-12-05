# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""No-hardware native capability checks for installed wheels and station admission.

Pure Python remains useful for replay/development. It cannot establish native
DSP execution, P4 LONG slot timing, or table-fit tiers 2/3 and check search.
"""
from importlib import import_module
import json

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
    kernels = probe()
    return {'station_ready': all(item['available'] for item in kernels.values()),
            'kernels': kernels, 'limits': LIMITS}


def require_station():
    result = report()
    if not result['station_ready']:
        missing = '; '.join(f'{name}: {item["detail"]}' for name, item in result['kernels'].items()
                            if not item['available'])
        raise RuntimeError(f'Full station readiness requires all native kernels: {missing}. '
                           'Install the native hfmodem wheel for this Python/platform, or rebuild '
                           'with Rust MSVC and Visual C++ Build Tools/Windows SDK on Windows. ' + LIMITS)
    return result


if __name__ == '__main__':
    result = report()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['station_ready'] else 1)
