# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Explicit WASAPI admission; never retry a different endpoint or mode."""
from dataclasses import dataclass
import math
import sys


@dataclass(frozen=True)
class StreamPolicy:
    mode: str = 'exclusive'
    auto_convert: bool = False

    def __post_init__(self):
        if self.mode not in ('exclusive', 'shared'):
            raise ValueError('wasapi_mode must be exclusive or shared')
        if type(self.auto_convert) is not bool:
            raise ValueError('wasapi_auto_convert must be a boolean')
        if self.auto_convert and self.mode != 'shared':
            raise ValueError('WASAPI conversion requires explicit shared mode')

    def settings(self, sd, input_device, output_device, rate):
        devices = [input_device] + ([] if output_device is None else [output_device])
        try:
            info = [sd.query_devices(d) for d in devices]
            hosts = [sd.query_hostapis(d['hostapi'])['name'] for d in info]
        except Exception as exc:
            if sys.platform == 'win32':
                raise ValueError(f'cannot establish WASAPI host policy: {exc}') from exc
            return None
        if 'Windows WASAPI' not in hosts:
            if sys.platform == 'win32':
                raise ValueError('Windows station audio requires WASAPI endpoints')
            return None
        if any(host != 'Windows WASAPI' for host in hosts):
            raise ValueError('WASAPI policy requires both directions on WASAPI')
        if self.mode == 'shared' and not self.auto_convert:
            for device in info:
                actual = device['default_samplerate']
                if actual != rate:
                    raise ValueError(f'WASAPI shared endpoint reports {actual:g} Hz; requested '
                                     f'{rate:g} Hz; conversion requires wasapi_auto_convert=true')
        try:
            return sd.WasapiSettings(exclusive=self.mode == 'exclusive',
                                     auto_convert=self.auto_convert)
        except (AttributeError, TypeError) as exc:
            raise ValueError('sounddevice must support WasapiSettings with auto_convert; '
                             'install a current Windows sounddevice wheel') from exc

    def admit(self, native, *, rate, channels):
        """Refuse a native format this policy did not permit converting from."""
        for direction in ('input', 'output'):
            fmt = native[direction]
            if fmt is None or self.auto_convert:
                continue
            if fmt['rate'] != rate:
                raise ValueError(f"negotiated native {direction} rate {fmt['rate']} Hz; "
                                 f"requested {rate} Hz; conversion refused")
            if self.mode == 'shared' and fmt['channels'] != channels:
                raise ValueError(f"negotiated native {direction} channels differ; "
                                 "shared conversion requires wasapi_auto_convert=true")


def validate_buffer(blocksize, latency):
    if type(blocksize) is not int or blocksize < 0:
        raise ValueError('blocksize must be a nonnegative integer (0 selects host buffering)')
    if latency not in ('low', 'high'):
        raise ValueError('latency must be low or high')


def negotiated(stream, *, rate, channels, blocksize, duplex):
    def pair(value):
        return list(value) if isinstance(value, (tuple, list)) else [value, value]
    actual = dict(rate=stream.samplerate, channels=pair(stream.channels),
                  dtype=pair(stream.dtype), blocksize=stream.blocksize,
                  latency_s=pair(stream.latency) if duplex else [stream.latency, None])
    if (actual['rate'] != rate or actual['channels'] != [channels, channels]
            or actual['dtype'] != ['float32', 'float32'] or actual['blocksize'] != blocksize):
        raise ValueError(f'negotiated client format differs from requested profile: {actual}')
    # Check before start, while admission still owns cleanup. These values feed
    # sample offsets and capture holdback as well as the persisted telemetry.
    latencies = actual['latency_s'] if duplex else actual['latency_s'][:1]
    if any(not math.isfinite(value) or value < 0 for value in latencies):
        raise ValueError(f"negotiated latency must be finite and nonnegative: {latencies}")
    if not duplex:
        actual['channels'][1] = actual['dtype'][1] = None
    return actual
