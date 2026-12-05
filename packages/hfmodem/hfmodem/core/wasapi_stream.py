# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Read format/buffer descriptors of an already opened WASAPI stream."""
import ctypes as C
import struct
import uuid


def describe_stream(pointer, *, duplex, library):
    try:
        get_format = library.PaWasapi_GetDeviceCurrentFormat
        get_buffers = library.PaWasapi_GetFramesPerHostBuffer
    except AttributeError as exc:
        raise ValueError('PortAudio must export PaWasapi_GetDeviceCurrentFormat and '
                         'PaWasapi_GetFramesPerHostBuffer for negotiated telemetry') from exc
    get_format.argtypes = [C.c_void_p, C.c_void_p, C.c_uint, C.c_int]
    get_format.restype = C.c_int
    get_buffers.argtypes = [C.c_void_p, C.POINTER(C.c_uint), C.POINTER(C.c_uint)]
    get_buffers.restype = C.c_int

    def format_(output):
        buffer = C.create_string_buffer(40)
        size = get_format(pointer, buffer, len(buffer), output)
        if not 18 <= size <= 40:
            raise ValueError(f'WASAPI current format read failed ({size})')
        tag, channels, rate, byte_rate, align, bits, extra = struct.unpack_from('<HHIIHHH', buffer.raw)
        if (not channels or not rate or not align or not bits or extra + 18 > size
                or tag not in (1, 3, 65534)):
            raise ValueError('WASAPI returned an invalid current format descriptor')
        result = dict(format_tag=tag, channels=channels, rate=rate,
                      bytes_per_second=byte_rate, block_align=align, bits_per_sample=bits)
        if tag == 65534:
            if size < 40 or extra < 22:
                raise ValueError('WASAPI returned a truncated extensible format')
            valid, mask = struct.unpack_from('<HI', buffer.raw, 18)
            result.update(valid_bits_per_sample=valid, channel_mask=mask,
                          subformat=str(uuid.UUID(bytes_le=buffer.raw[24:40])))
        return result

    result = dict(input=format_(0), output=format_(1) if duplex else None)
    inp, out = C.c_uint(), C.c_uint()
    status = get_buffers(pointer, C.byref(inp), C.byref(out))
    if status < 0 or not inp.value or duplex and not out.value:
        raise ValueError(f'WASAPI host buffer read failed ({status})')
    result['host_buffer_frames'] = [inp.value, out.value if duplex else None]
    return result


def native_stream_format(sd, stream, *, duplex):
    from .wasapi import Native
    try:
        address = int(sd._ffi.cast('uintptr_t', sd._ffi.addressof(sd._lib, 'Pa_GetDeviceInfo')))
        library = Native().module_from_address(address)
        pointer = int(sd._ffi.cast('uintptr_t', stream._ptr))
        return describe_stream(pointer, duplex=duplex, library=library)
    except (OSError, AttributeError) as exc:
        raise ValueError(f'cannot read negotiated WASAPI format from loaded PortAudio: {exc}') from exc
