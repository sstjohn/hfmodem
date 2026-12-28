# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""`hfmodem harrier`: FT8, WSPR, JS8 and OHFD messages to WAV files and back.

The same input gives the same output: nothing here reads the clock, a radio, a sound
card or the network.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from hfmodem.harrier import js8, js8_message, js8_words
from hfmodem.harrier.ohfd import CENTRE_HZ
from hfmodem.harrier.slot import MODES, OHFD_SPEED, SNR_BANDWIDTH_HZ, Mode, decode, pack, render

#: The peak of an encoded file, short of full scale.
PEAK = 0.5


def _hex(mode: Mode, bits: int) -> str:
    return f"{bits:0{(mode.bits + 3) // 4}X}"


def _mode(args) -> Mode:
    name = f"ohfd{args.speed or OHFD_SPEED}" if args.mode == "ohfd" else args.mode
    if name not in MODES:
        raise ValueError("OHFD's --speed is 30, 60 or 120")
    return MODES[name]


def _js8_speed(args) -> js8.Speed:
    if (args.speed or "normal") not in js8.SPEEDS:
        raise ValueError(f"JS8's --speed is {', '.join(js8.SPEEDS)}")
    return js8.SPEEDS[args.speed or "normal"]


def _encode(args) -> None:
    from hfmodem.core import wav
    mode = _mode(args)
    if args.message is None and args.bits is None:
        raise ValueError("give --message or --bits")
    if args.out.suffix.lower() == ".json":
        raise ValueError("--out names the WAV; the JSON goes beside it")
    if args.rate not in (12000, 24000, 48000):
        raise ValueError("--rate is 12000, 24000 or 48000")
    bits = pack(mode, args.message) if args.bits is None else int(args.bits, 16)
    if None not in (args.bits, args.message) and pack(mode, args.message) != bits:
        raise ValueError(f"{args.message!r} packs to {_hex(mode, pack(mode, args.message))}, "
                         f"not to {_hex(mode, bits)}")
    if not 100 <= args.freq <= 5000:
        raise ValueError("--freq is between 100 and 5000 Hz")
    sent = render(mode, bits, args.freq, args.rate)
    start = round((mode.start_s + args.start_offset) * args.rate)
    slot = np.zeros(round(mode.slot_s * args.rate) if mode.clocked else max(start, 0) + len(sent.audio))
    if not mode.clocked and start < 0:
        raise ValueError("--start-offset is from 0 up")
    if start < 0 or start + len(sent.audio) > len(slot):
        latest = mode.slot_s - mode.duration_s - mode.start_s
        raise ValueError(f"--start-offset puts the transmission outside its slot; "
                         f"{mode.name.upper()} takes {-mode.start_s:g} to {latest:.2f}")
    slot[start:start + len(sent.audio)] = PEAK * sent.audio
    wav.write(args.out, slot, args.rate, mode=mode.name, message=args.message,
              bits=_hex(mode, bits), bit_count=mode.bits, tones=sent.tones.tolist(),
              frequency_hz=args.freq, frequency_names=mode.names_hz,
              start_sample=start, end_sample=start + len(sent.audio),
              start_offset_s=args.start_offset)


def _decode(args) -> None:
    from hfmodem.core import wav
    mode = _mode(args)
    audio = wav.read(args.wav, 12000)
    heard = decode(mode, audio, 12000, start=round(args.slot_start * 12000))
    rows = []
    for h in heard:
        row = dict(message=h.message, bits=_hex(mode, h.bits), frequency_hz=round(h.offset_hz, 2))
        if mode.clocked:
            row.update(time_offset_s=round(h.dt_s, 3), snr_db=round(h.snr_db, 1), sure=h.sure, hashed=h.hashed)
        else:
            row.update(began_s=round(h.slot, 2), snr_db=round(h.snr_db, 1), speed=int(h.mode[4:]))
        if h.drift_hz is not None:
            row["drift_hz"] = round(h.drift_hz, 2)
        rows.append(row)
    text = json.dumps(dict(mode=args.mode, wav=args.wav.name, slot_start_s=args.slot_start,
                           bit_count=mode.bits, snr_bandwidth_hz=SNR_BANDWIDTH_HZ,
                           frequency_names=mode.names_hz, usual_start_s=mode.start_s,
                           decodes=rows), indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _encode_js8(args) -> None:
    from hfmodem.core import wav
    speed = _js8_speed(args)
    if not args.message or not args.call:
        raise ValueError("JS8 takes --message and --call")
    frames = js8_message.pack(args.message, args.call, args.grid, dense=speed.dense)
    per = round(speed.signal.slot_s * args.rate)
    out = np.zeros(per * len(frames))
    for n, frame in enumerate(frames):
        x = js8.waveform(speed, *frame, args.freq, args.rate)
        at = n * per + round((speed.signal.start_s + args.start_offset) * args.rate)
        if at < 0 or at + len(x) > len(out):
            raise ValueError("--start-offset puts the transmission outside its slot")
        out[at:at + len(x)] += PEAK * x
    wav.write(args.out, out, args.rate, mode="js8", speed=speed.name, message=args.message,
              frames=[dict(bits=f"{payload:018X}", flags=flags) for payload, flags in frames],
              frequency_hz=args.freq, frequency_names="lowest tone", slot_s=speed.signal.slot_s)


def _decode_js8(args) -> None:
    from hfmodem.core import wav
    speed = _js8_speed(args)
    if not js8_words.words().whole:
        print(js8_words.MISSING, file=sys.stderr)
    frames, messages = js8.listen(speed, wav.read(args.wav, 12000), 12000,
                                  start=round(args.slot_start * 12000))
    text = json.dumps(dict(
        mode="js8", speed=speed.name, wav=args.wav.name, snr_bandwidth_hz=SNR_BANDWIDTH_HZ,
        frames=[dict(slot_s=slot, bits=f"{d.payload:018X}", flags=d.flags, frequency_hz=round(d.hz, 2),
                     time_offset_s=round(d.dt_s, 3), snr_db=round(d.snr_db, 1),
                     **{k: v for k, v in vars(d.frame).items() if v not in ("", None)})
                for slot, d in frames],
        messages=[dict(call=m.call, to=m.to, message=str(m), whole=m.whole, begun_s=round(m.begun, 1),
                       frequency_hz=round(m.hz, 1), snr_db=round(m.snr_db, 1)) for m in messages]),
        indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def run(args) -> int:
    if args.action == "encode" and args.freq is None:
        args.freq = CENTRE_HZ if args.mode == "ohfd" else 1500.0
    try:
        verbs = (_encode_js8, _decode_js8) if args.mode == "js8" else (_encode, _decode)
        verbs[args.action == "decode"](args)
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0
