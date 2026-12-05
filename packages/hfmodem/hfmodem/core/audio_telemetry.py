# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded whole-stream distributions, computed off the callback for reports."""
import math


class Distribution:
    WIDTH = .0001
    LIMIT = 10000

    def __init__(self):
        self.bins = {}
        self.count = 0
        self.minimum = self.maximum = None
        self.outside = 0

    def add(self, value):
        if not math.isfinite(value):
            self.outside += 1
            return
        bucket = math.ceil(value / self.WIDTH - 1e-8)
        if abs(bucket) > self.LIMIT:
            self.outside += 1
        bucket = max(-self.LIMIT, min(self.LIMIT, bucket))
        self.bins[bucket] = self.bins.get(bucket, 0) + 1
        self.count += 1
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def report(self):
        bins = sorted(self.bins.copy().items())
        count = sum(n for _, n in bins)
        def percentile(fraction):
            if not count:
                return None
            target, seen = math.ceil(count * fraction), 0
            for bucket, n in bins:
                seen += n
                if seen >= target:
                    return bucket * self.WIDTH
        return dict(count=count, min=self.minimum, max=self.maximum,
                    p50=percentile(.50), p95=percentile(.95), p99=percentile(.99),
                    bin_width_s=self.WIDTH, outside_range=self.outside,
                    histogram={str(k): n for k, n in bins})
