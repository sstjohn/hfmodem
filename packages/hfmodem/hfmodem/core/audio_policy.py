# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WASAPI stream admission and format refusals."""
from dataclasses import dataclass
import math
import sys


class FormatRefused(ValueError):
    """Only a format refusal allows setup to try the next mode."""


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

    @property
    def label(self):
        return f'WASAPI {self.mode}' + (' with conversion' if self.auto_convert else '')

    def open_error(self, sd, exc):
        code = exc.args[1] if len(exc.args) > 1 else None
        host = None
        if len(exc.args) > 2 and isinstance(exc.args[2], tuple):
            host = exc.args[2][1] & 0xffffffff
        elif code == -9996 and hasattr(getattr(sd, '_lib', None), 'Pa_GetLastHostErrorInfo'):
            # WASAPI reports Initialize failures as paInvalidDevice. sounddevice
            # includes the HRESULT only for paUnanticipatedHostError.
            host = sd._lib.Pa_GetLastHostErrorInfo().errorCode & 0xffffffff
        detail = str(exc)
        # AUDCLNT_E_DEVICE_IN_USE or paDeviceUnavailable.
        if (host == 0x8889000A or code == -9985 or 'AUDCLNT_E_DEVICE_IN_USE' in detail
                or 'busy' in detail.lower()):
            return ValueError(f'{self.label} endpoint busy. Close other sound programs and try again. {exc}')
        # PortAudio groups refused WASAPI formats under paInvalidSampleRate.
        if (isinstance(exc, FormatRefused) or code in (-9998, -9997, -9994)
                or host in (0x88890008, 0x8889000E)
                or 'AUDCLNT_E_UNSUPPORTED_FORMAT' in detail or 'AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED' in detail
                or 'Invalid sample rate' in detail or '[PaErrorCode -9997]' in detail):
            return FormatRefused(f'Windows refused the {self.label} format at 48000 Hz. {exc}')
        return ValueError(f'{self.label} stream open failed: {exc}')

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
                    raise FormatRefused(f'Windows reports {actual:g} Hz for a shared endpoint. '
                                        f'WASAPI shared at {rate:g} Hz needs conversion.')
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
                raise FormatRefused(f"negotiated native {direction} rate {fmt['rate']} Hz, "
                                    f"requested {rate} Hz without conversion")
            if self.mode == 'shared' and fmt['channels'] != channels:
                raise FormatRefused(f"negotiated native {direction} channels differ. "
                                    "Shared mode needs conversion.")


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
        raise FormatRefused(f'negotiated client format differs from requested profile: {actual}')
    # Check before start, while admission still owns cleanup. These values feed
    # sample offsets and capture holdback as well as the persisted telemetry.
    latencies = actual['latency_s'] if duplex else actual['latency_s'][:1]
    if any(not math.isfinite(value) or value < 0 for value in latencies):
        raise ValueError(f"negotiated latency must be finite and nonnegative: {latencies}")
    if not duplex:
        actual['channels'][1] = actual['dtype'][1] = None
    return actual
