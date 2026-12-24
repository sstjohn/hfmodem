# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stage instrumentation accounts for CPU without changing DSP or iteration work."""
import numpy as np
import pytest

from hfmodem.shrike import p4decode, p4short


@pytest.fixture
def bench(tools):
    return pytest.importorskip('bench_p4_decode', reason='tools/bench_p4_decode.py is not in this tree')


@pytest.fixture
def stages(bench):
    from p4_decode_stages import Stages
    return Stages()


def test_instrumented_short_frontends_keep_results_and_exact_accounting(bench, stages):
    random = np.random.default_rng(1216)
    z = random.normal(size=24000) + 1j * random.normal(size=24000)

    def call():
        return (p4short.short_scores(z, first_training_start=1500, frequency_offset=1.25),
                p4short.fading_symbols(z, first_training_start=1500, frequency_offset=1.25))

    expected = bench.plain(call())
    with stages.installed():
        actual, elapsed = stages.measured(bench.measured, call)
    bench.equal(bench.plain(actual), expected)
    row = stages.rows[0]
    assert abs(sum(row['cpu_ms'].values()) - elapsed[0]) <= 1e-6
    assert all(row['cpu_ms'][name] > 0 for name in (
        'conversion_filter', 'training_cfo', 'channel_noise', 'llr_demap', 'python_other'))
    assert row['counts']['placement_calls'] == 2
    assert row['counts']['onset_hypotheses'] == 6
    assert row['counts']['cfo_hypotheses'] == 6 * 61


def test_each_turbo_iteration_is_counted_once(bench, stages):
    def call():
        return p4decode.turbo_decode(np.zeros(352), np.zeros(352), np.zeros(352), np.arange(352))

    expected = bench.plain(call())
    with stages.installed():
        actual, elapsed = stages.measured(bench.measured, call)
    bench.equal(bench.plain(actual), expected)
    row = stages.rows[0]
    assert row['counts']['turbo_candidates'] == 1
    assert row['counts']['candidates_length_352'] == 1
    for iteration in range(1, 9):
        assert row['counts'][f'iterations_{iteration}'] == 1
        assert row['cpu_ms'][f'turbo_{iteration}'] > 0
    assert abs(sum(row['cpu_ms'].values()) - elapsed[0]) <= 1e-6
