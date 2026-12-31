# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Record one whole on-air exchange from a third-party receiver, unwindowed.

Everything this project has measured about its own transmissions has come from
its own capture stream, which is sliced into 240 ms listen windows and blanked
across the keyed interval. So our transmitted waveform AS THE BAND CARRIES IT has
never been observed -- not the audio we render, but what leaves the rig and
arrives somewhere else, with the linear amplifier, the ALC and the antenna in the
path.

A KiwiSDR a few hundred miles away hears both stations on one clock with no
windowing by us. That is the only vantage from which "did our packet land on the
raster the gateway set" and "what did the gateway send, and when" are the same
measurement.

AGC is off and ADPCM is off (`kiwirx` defaults): a re-levelling receiver puts a
per-symbol amplitude error on the very thing being examined.

`--peer` says which of the two stations the receiver is there for. Without it the
witness is placed around us, which is right when our own emission is the thing
being read. The arms that key over the peer need the opposite (see `WHICH
STATION` below), and a witness placed for us cannot serve them. `--prefer` names
one outright, for when a particular receiver is known to be the only vantage that
resolves both stations and no distance can say so.

`--witness-near peer` instead places the receiver nearest the peer, to record
our transmissions as heard near the gateway. `--prefer` still takes precedence.

`--out` takes the arm's directory as readily as a file path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import signal
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import NamedTuple

import numpy as np

FINALIZE_GRACE_S = 30.0

# WHICH STATION THE WITNESS IS FOR. Every measurement this tool was built for was
# of our own emission, so "a few hundred miles away" meant a few hundred from us.
# The arms that transmit over the peer invert that: our receiver is muted for two
# of every three of the peer's answer slots, so only a third party can say
# whether the peer answered during them -- and a Kiwi inside our ground wave
# hears our carrier and not a gateway 662 mi behind it. On 2026-08-30 the only
# way to reach toward Arkansas was a distance window, which cannot express a
# direction: `--near 500 --far 900` selected a receiver 516 mi away in Virginia.
# `--peer` names the station to be heard, which is the thing a distance from us
# can never say.
#
# HOW FAR A WITNESS MAY BE, AND WHY THAT IS MEASURED FROM US. A witness is read
# by registering it against our own keying, so one that cannot hear our key-down
# holds no answer slot of ours whatever it heard of the peer. The pairs in this
# station's captures that registered sit at 103 and 329 mi from us; every one
# that did not is 581 mi or further -- 581, 609, 652, 805, 830 and 1074, the last
# two 717 and 685 mi from their gateways and neither any use for it. Inside
# NEAR_MI our own carrier is the only thing a Kiwi hears.
NEAR_MI, FAR_MI = 50.0, 500.0

# HOW MANY GET TRIED. The walk stops at the first receiver that answers, so this
# is not a cost, it is how many full or unreachable Kiwis a night may hold before
# an arm goes unwitnessed. The attempt that ended in `all 2 client slots taken`
# is the reason it is not one. A receiver passed over because its front refused
# is not tried and does not count.
TRIES = 8

# A REFUSED CONNECTION IS AN ANSWER. Nothing listens at that address, and the
# kiwisdr.com proxy is one address for every numbered receiver behind it: from
# 12-08 it refused this station outright, and each arm spent its whole budget
# asking three of its receivers three times each before reaching a direct one.
PROXY = ".proxy.kiwisdr.com"


def front(host: str) -> str:
    """What a connection to `host` actually reaches."""
    return PROXY[1:] if host.lower().endswith(PROXY) else host.lower()


# HOW OFTEN ONE IS ASKED BEFORE THE WALK MOVES ON. A Kiwi that drops the socket
# or sends no audio has said nothing about the next minute: on 09-14 Empire
# closed before sending audio once, and the arm spent its 600 s on Dayton, 408 mi
# out, whose recording does not carry this station's 236 ms controls over its own
# noise. A FULL receiver is a different answer -- that one is a fact about the
# receiver and is taken the first time, as `open_first_available` always has.
ATTEMPTS, BACKOFF_S = 3, 1.5

# WHEN THE TWO STATIONS ARE CLOSE ENOUGH TO SIT EITHER SIDE OF ONE RECEIVER.
# Detour off the great circle ranks a receiver by an ellipse, which on a long
# path admits one sitting beside either end; under this separation the midpoint
# is reachable and a receiver at it hears both stations at the most similar
# range, which is what "one clock" asks for.
PAIR_MI = 300.0

# HOW OFTEN THE SIDECAR IS RE-WRITTEN WHILE THE RECORDING RUNS. The audio is
# normalised per file and so cannot be written a block at a time, but a witness
# that is killed outright should still leave which receiver it got and how long
# it had been listening.
FLUSH_S = 30.0

# Where a callsign becomes a grid. None of these is in the repository, so a
# callsign that is not in them is said out loud rather than guessed at -- a
# witness placed at an invented peer is worse than one placed at us and known to
# be. Until 12-10 the lookup read the gateway listings from the data root itself,
# where nothing has ever put them, and every arm was placed for us.
from consolelib.operator import data_root, mode_root, roster_file
_GRID = re.compile(r"[A-R]{2}[0-9]{2}([A-X]{2})?$", re.I)
MODES = ("pactor", "vara", "ardop", "rpr", "mercury", "data2g", "aether", "ion", "ohf2800", "modem73", "sabir")


def roster_paths() -> list[Path]:
    """The rosters the arms fly from, then the listings a refresh saves."""
    return [*(roster_file(mode) for mode in MODES),
            *(data_root() / "cache" / f"winlink-{mode}-gateways.csv" for mode in ("pactor", "vara", "ardop"))]


def _listed(path: Path) -> list[tuple[str, str]]:
    """`(callsign, grid)` for every station a roster or a listing names."""
    if path.suffix == ".json":
        return [(p.get("call") or "", p.get("grid") or "")
                for p in json.loads(path.read_text(encoding="utf-8")).get("peers", [])]
    out = []
    for row in csv.DictReader(path.open(encoding="utf-8-sig")):
        r = {(k or "").strip().lower(): (v or "") for k, v in row.items()}
        out.append((r.get("basecallsign") or r.get("callsign") or "",
                    r.get("gridsquare") or r.get("grid") or ""))
    return out


def banner_grid(call: str, recent: int = 20) -> str | None:
    """The grid a gateway gave for itself in its banner on one of our recent arms.

    `W9SSJ has 111 daily minutes remaining with K4MSU (EM56UO)` is the station
    naming its own square, and it reaches a gateway no listing carries."""
    said = re.compile(rf"mail: banner: .*\bwith {re.escape(call)}(?:-\d+)? \(([A-R]{{2}}\d\d(?:[A-X]{{2}})?)\)", re.I)
    logs = sorted((log for mode in MODES for log in mode_root(mode).glob(f"arms/*-{call.lower()}-*/arm.log")),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for log in logs[:recent]:
        with log.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if "banner:" in line and (m := said.search(line)):
                    return m[1].upper()
    return None


# THE INVENTORY IS THE PUBLIC DIRECTORY, AS IT STANDS TONIGHT. The one the arms
# flew from on 12-10 was six weeks old, its free slots a reading from October,
# and its only direct receiver inside 500 mi was one that admits no API client
# (`ext_api` 0) and answers `too_busy=0` however empty it is. A slot is free to
# this tool only when it is free to an API client.
DIRECTORY = "http://rx.linkfanel.net/kiwisdr_com.js"
INVENTORY = ("hostname", "port", "name_location", "grid", "lat_lon", "free_channels",
             "users_max", "antenna", "sw_version", "hf_bands_hz")


def inventory(text: str) -> list[dict]:
    """The directory's receivers as inventory rows, free slots counted for an API client."""
    body = text[text.index("["):text.rindex("]") + 1]
    out = []
    for r in json.loads(re.sub(r",\s*([\]}])", r"\1", body)):
        url = urllib.parse.urlsplit(r.get("url", ""))
        gps = re.match(r"\(?\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", r.get("gps", ""))
        if r.get("status") != "active" or r.get("offline") != "no" or not url.hostname or not gps:
            continue
        try:
            free = min(int(r["users_max"]) - int(r["users"]), int(r.get("ext_api", 0)))
        except (KeyError, ValueError):
            continue
        out.append(dict(hostname=url.hostname, port=url.port or 80, name_location=r.get("name", ""),
                        grid=r.get("grid", ""), lat_lon=f"{gps[1]},{gps[2]}", free_channels=free,
                        users_max=r["users_max"], antenna=r.get("antenna", ""),
                        sw_version=r.get("sw_version", ""), hf_bands_hz=r.get("bands", "")))
    return out


def refresh(path: Path, fetch=None) -> int:
    """Rewrite the inventory from the directory; returns how many receivers it holds."""
    if fetch is None:
        def fetch():
            with urllib.request.urlopen(DIRECTORY, timeout=30) as reply:
                return reply.read().decode("utf-8")
    rows = inventory(fetch())
    if not rows:
        raise ValueError(f"{DIRECTORY} listed no receiver; {path} is left as it was")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.new")
    with staged.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, INVENTORY)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(staged, path)
    return len(rows)


class Cand(NamedTuple):
    host: str
    port: int
    name: str
    mi_us: float
    mi_peer: float | None        # None when no peer was named
    mi_mid: float | None = None  # from the midpoint of us and the peer


class Take(NamedTuple):
    """The receiver the walk settled on, with the audio its probe already holds."""
    session: object
    cand: Cand
    probe: list
    t0: float
    blocks: object


# WHAT THE PROBE IS ALLOWED TO CONCLUDE. A peak is a level and a level cannot
# tell band noise from a receiver's own noise, so `peak >= DEAF_PEAK` passed
# three receivers on 2026-09-03 and 09-04 whose whole recording was noise. What
# separates them is whether anything ever stood over that noise: all 17 probes in
# this station's captures from a receiver hearing nothing are flat to 1.0-1.4 dB
# over 20 s, and none of them ever exceeds it. Flatness alone is not deafness --
# 12% of working receivers' first 20 s are that flat too, on a quiet channel --
# so a candidate is dropped only when it is BOTH flat and under the level a
# working receiver's band noise sits at.
PROBE_S, DEAF_S = 4.0, 20.0
DEAF_PEAK, SIGNAL_DB = 5e-3, 6.0

# A late witness cannot overlap enough of a short arm to align its keying.
# Standalone recordings retain 20 s; launchers supply their smaller search budget.
PLACE_S = 20.0

# K0NTS-20 12-16 21:06/21:07/21:09Z: deaf 20 s probes consumed admission.
# No protocol tape sets an optional receiver's connect-and-probe budget.
RECEIVER_S = 5.0

# WHAT THE RECORDER MUST HOLD AT ONCE. The probe's audio, up to `DEAF_S`, is
# handed over in one go when the receiver is kept; the recorder's 2 s default cut
# every witness of 12-11 and 12-12 off at sample 25088 and dropped the rest of
# its probe. After a stall the Kiwi's own queue (64 messages, 2.7 s) and this
# host's socket buffer (128 KiB, 5.5 s) arrive together too, so the bound is the
# probe plus that burst.
QUEUE_S = DEAF_S + 10.0

# The modem keys on the same machine; a recorder that only has to keep a socket
# drained gives way to it. The queue and the socket buffer cover its waits.
NICE = 10


class Late(Exception):
    """The placement budget ran out, wherever the walk had got to."""


def _late(*_):
    raise Late


def great_circle(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 3959.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    h = (math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2)
         * math.sin(math.radians(b[1] - a[1]) / 2) ** 2)
    return 2 * r * math.asin(min(1.0, math.sqrt(h)))


def latlon(lat_lon: str) -> tuple[float, float]:
    la, lo = (float(v) for v in lat_lon.strip('"').split(","))
    return la, lo


def peer_latlon(spec: str, rosters=None) -> tuple[tuple[float, float], str]:
    """Where `--peer` is, from a callsign, a grid, or a bare `lat,lon`.

    A callsign is what an arm actually holds, so the rosters it is calling from
    are where the grid comes from, and a gateway's own banner after them. Matched
    on the base call, because a station is listed as `K5DAT` and called as
    `K5DAT-13`.
    """
    spec = spec.strip()
    if "," in spec:
        return latlon(spec), spec
    if _GRID.fullmatch(spec):
        return grid_to_latlon(spec), spec.upper()
    call = spec.upper().split("-")[0]
    paths = [Path(p) for p in rosters] if rosters else roster_paths()
    for path in paths:
        if not path.is_file():
            continue
        for listed, grid in _listed(path):
            grid = grid.strip()
            if listed.strip().upper().split("-")[0] == call and _GRID.fullmatch(grid):
                return grid_to_latlon(grid), f"{call} {grid.upper()}"
    if not rosters and (grid := banner_grid(call)):
        return grid_to_latlon(grid), f"{call} {grid}"
    raise LookupError(f"{spec}: no grid for it in " + ", ".join(f"{p.parent.name}/{p.name}" for p in paths)
                      + ("" if rosters else ", or in its banner on our recent arms"))


def midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    la1, la2 = math.radians(a[0]), math.radians(b[0])
    dlo = math.radians(b[1] - a[1])
    bx, by = math.cos(la2) * math.cos(dlo), math.cos(la2) * math.sin(dlo)
    la = math.atan2(math.sin(la1) + math.sin(la2),
                    math.hypot(math.cos(la1) + bx, by))
    return math.degrees(la), a[1] + math.degrees(math.atan2(by, math.cos(la1) + bx))


def preferred(c: Cand, prefer: str | None) -> bool:
    """Whether `--prefer` names this receiver: host, `host:port`, or its first label.

    `22059.proxy.kiwisdr.com` is one receiver an operator knows by the number in
    front, so that is enough to name it with.
    """
    if not prefer:
        return False
    host = c.host.lower()
    return prefer.strip().split(":")[0].lower() in (host, host.split(".")[0])


def candidates(path: Path, want: int | None, near: float = NEAR_MI, far: float = FAR_MI,
               peer: tuple[float, float] | None = None,
               prefer: str | None = None,
               station: tuple[float, float] | None = None,
               witness_near: str = 'us') -> list[Cand]:
    """Receivers with a free slot, ranked by whether they can hear BOTH stations.

    Three tests in that order, because they fail differently. Outside `near`-`far`
    OF US the recording cannot be registered against our keying and holds no
    answer slot to read, which is the failure that costs the whole arm. Nearer us
    than the peer, our carrier sits over the peer's answer. Between those, the
    receiver closest to the great-circle path hears the two of them on the most
    similar footing.

    The ones that fail a test are kept as a tail rather than dropped -- a witness
    from the wrong place is still a second clock, and `placement` says which.

    Under `PAIR_MI` apart the third test becomes the distance from the MIDPOINT of
    the two stations: detour ranks by an ellipse, which on a short path is wide
    enough to seat a receiver beside one end of it, and one end is where a witness
    hears one station. `--prefer` is the operator saying which receiver this is,
    and it outranks all three -- the geometry describes candidates, and a named
    one has already been chosen.

    Peer placement ignores those tests and orders by distance to the peer.
    Without a peer location it falls back to the usual placement around us.
    """
    mid = midpoint(station, peer) if peer and station else None
    out = []
    for row in csv.DictReader(path.open()):
        try:
            if int(row["free_channels"]) < 1:
                continue
            here = latlon(row["lat_lon"])
            out.append(Cand(row["hostname"], int(row["port"]), row["name_location"],
                            great_circle(station, here) if station else math.nan,
                            great_circle(peer, here) if peer else None,
                            great_circle(mid, here) if mid else None))
        except Exception:
            continue
    if witness_near == 'peer' and peer is not None:
        out = [c for c in out if c.mi_peer is not None and math.isfinite(c.mi_peer)]
        out.sort(key=lambda c: (not preferred(c, prefer), c.mi_peer))
        return out[:want]
    if station is None:
        out.sort(key=lambda c: (not preferred(c, prefer), c.mi_peer or 0.0))
        return out[:want]
    apart = great_circle(station, peer) if peer else 0.0
    close = peer is not None and apart <= PAIR_MI
    out.sort(key=lambda c: (not preferred(c, prefer), not near <= c.mi_us <= far,
                            blind(c), c.mi_mid if close else off_path(c, apart),
                            c.mi_us))
    return out[:want]


def blind(c: Cand) -> bool:
    """Nearer us than the peer: our own carrier is over whatever the peer sent."""
    return c.mi_peer is not None and c.mi_peer > c.mi_us


def off_path(c: Cand, apart: float) -> float:
    """Miles of detour off the great circle between the two stations."""
    return 0.0 if c.mi_peer is None else c.mi_us + c.mi_peer - apart


def over_noise(x: np.ndarray, fs: float) -> float:
    """How far the loudest 40 ms of a probe stands over the probe's own median."""
    n = int(fs * 0.04)
    m = len(x) // n
    if m < 20:
        return 0.0
    lvl = 10 * np.log10(np.mean(x[:m * n].reshape(m, n).astype(np.float64) ** 2,
                                axis=1) + 1e-20)
    return float(lvl.max() - np.median(lvl))


def usable(x: np.ndarray, fs: float) -> bool:
    """Whether a probe proves the receiver is hearing the band and not itself."""
    return over_noise(x, fs) >= SIGNAL_DB or float(np.abs(x).max()) >= DEAF_PEAK


def placement(c: Cand, label: str | None, apart: float, witness_near: str = 'us') -> str:
    """Why this receiver was taken, in one line, where the choice is made.

    IT IS A PLACEMENT AND NOT A LICENCE. Distances say where the receiver stands;
    they cannot say that a slot in its recording is the slot we keyed over, and
    reading a silence needs both. On 2026-08-31 a receiver 717 mi from the gateway
    and 830 mi from us passed the old geometry gate and the deaf probe, and could
    not be registered against our own recording at all. So the sentence stops at
    what geometry knows and hands the rest to `witness_align`, which the arm runs
    at teardown.
    """
    if witness_near == 'peer' and label is not None and c.mi_peer is not None:
        us = 'distance from us unknown (no [station] grid)' if math.isnan(c.mi_us) else f'{c.mi_us:.0f} mi from us'
        return (f'WITNESS PLACED NEAR PEER: {c.host}, {c.mi_peer:.0f} mi from {label}, '
                f'{us} -- records what the peer receives')
    if math.isnan(c.mi_us):
        where = "" if c.mi_peer is None else f", {c.mi_peer:.0f} mi from {label}"
        return (f"WITNESS PLACED, STATION LOCATION UNKNOWN: {c.host}{where} -- no [station] grid, "
                "so nothing is claimed about its distance from us, whether it hears our key-down, "
                "or the path between the stations. The alignment verdict at teardown says "
                "whether it reads that way.")
    if label is None or c.mi_peer is None:
        return (f"WITNESS PLACED FOR US: {c.host}, {c.mi_us:.0f} mi from us and no "
                "peer named -- our own emission is all this placement covers.")
    why = []
    if not NEAR_MI <= c.mi_us <= FAR_MI:
        why.append(f"outside the {NEAR_MI:.0f}-{FAR_MI:.0f} mi from us our key-down "
                   "has ever registered from, so the pair may not be one measurement")
    if blind(c):
        why.append(f"nearer us than {label}, so our carrier is over the peer's answer")
    return (f"WITNESS PLACED{' SHORT' if why else ''}: {c.host}, {c.mi_us:.0f} mi "
            f"from us and {c.mi_peer:.0f} mi from {label}, "
            f"{off_path(c, apart):.0f} mi off the {apart:.0f} mi path between them"
            + (" -- " + "; ".join(why) if why else
               " -- near enough to us to register and nearer the peer than we are, "
               "so both stations are on one clock")
            + ". The alignment verdict at teardown says whether it reads that way.")


def resolve_out(spec: str) -> Path:
    """`--out` as a file, or as the arm's directory to write `witness.wav` into.

    Twelve arms on 2026-09-13 lost the recording at teardown to an
    IsADirectoryError: the launcher handed over the session directory, which is
    the obvious thing to hand over, and the tool found out at the write -- after
    the audio it had spent the arm collecting was the only copy.
    """
    p = Path(spec)
    if p.is_dir() or spec.endswith(os.sep) or not p.suffix:
        return p / "witness.wav"
    return p


def listen(session, blocks, stopping: list, deadline: float) -> tuple[list, float]:
    """Audio until the receiver has proved it hears the band, `DEAF_S` passes, or
    the placement budget runs out -- which returns what it has rather than
    throwing away a receiver that had already proved itself."""
    heard, t0 = [], time.time()
    try:
        for blk in blocks:
            heard.append(blk)
            waited = time.time() - t0
            if stopping or waited >= DEAF_S or time.time() >= deadline:
                break
            if waited >= PROBE_S and len(heard) % 16 == 0 and over_noise(
                    audio(heard), session.sample_rate) >= SIGNAL_DB:
                break
    except TimeoutError:
        # K0NTS-20 12-16: a bounded probe must still judge the audio already
        # received, rather than discard usable cover. No protocol tape sets this policy.
        if not heard or time.time() < deadline:
            raise
        print(f'WITNESS PROBE DEADLINE: retaining {sum(len(b.samples) for b in heard)} '
              'samples; the stream may require reconnection', flush=True)
    return heard, t0


def audio(blocks) -> np.ndarray:
    return np.concatenate([np.asarray(b.samples, dtype=np.float32) for b in blocks])


def acquire(client, cands: list[Cand], dial_hz: float, stopping: list,
            current: dict, receiver_options: dict | None = None) -> Take | None:
    """A session on the best receiver that answers AND hears the band.

    ASKED AGAIN BEFORE THE WALK MOVES ON. A dropped socket or a stream that opens
    and sends nothing is a moment, not a property: on 09-14 the only receiver that
    resolves both this station's controls and WS8EOC closed once before sending
    audio, and the arm spent its whole 600 s on one 408 mi away that does not
    carry a 236 ms control over its own noise. A FULL receiver is answering about
    itself and is taken at its word the first time.

    A candidate that answers and is deaf is not retried either -- the probe has
    already listened for up to `DEAF_S`, which is the measurement, not a mishap.

    THE WHOLE WALK IS BOUNDED BY `PLACE_S`, wherever it has got to when the
    budget runs out -- mid-handshake on a Kiwi that will never answer as readily
    as between candidates.
    """
    busy = getattr(client, "BUSY_ERRORS", ())
    deadline = time.time() + PLACE_S
    timer = not getattr(client, 'DEADLINES', False)
    if timer:
        signal.signal(signal.SIGALRM, _late)
        signal.setitimer(signal.ITIMER_REAL, PLACE_S)
    try:
        return walk(client, cands, dial_hz, stopping, current, busy, deadline,
                    receiver_options)
    except Late:
        shut(current)
        print(f"WITNESS LATE: nothing was recording {PLACE_S:.0f}s after the walk "
              "began, so no receiver is placed.", flush=True)
        return None
    finally:
        if timer:
            signal.setitimer(signal.ITIMER_REAL, 0)


def walk(client, cands: list[Cand], dial_hz: float, stopping: list, current: dict,
         busy, deadline: float, receiver_options: dict | None = None) -> Take | None:
    """The candidate list itself, under `acquire`'s budget."""
    refused, tried = set(), 0
    for c in cands:
        url = f"{c.host}:{c.port}"
        if front(c.host) in refused:
            continue
        if tried == TRIES:
            break
        tried += 1
        # K0NTS-20 12-16: w9adkiwi and w9xa each spent 20 s on noise;
        # one receiver must leave time for the next. No protocol tape sets the cap.
        receiver_deadline = min(deadline, time.time() + RECEIVER_S)
        for attempt in range(1, ATTEMPTS + 1):
            if stopping:
                return None
            if time.time() >= deadline:
                raise Late
            if time.time() >= receiver_deadline:
                break
            try:
                options = dict(receiver_options or {})
                if getattr(client, 'DEADLINES', False):
                    options['deadline'] = time.monotonic() + max(0, receiver_deadline - time.time())
                current["s"] = session = client.KiwiSession(c.host, c.port, dial_hz, **options)
                session.start()
                heard, t0 = listen(session, blocks := session.blocks(), stopping,
                                   receiver_deadline)
            except Late:
                raise
            except busy as e:
                print(f"  {url:38s} full ({type(e).__name__}) -- taking the next "
                      "candidate rather than polling it", flush=True)
                shut(current)
                break
            except ConnectionRefusedError:
                refused.add(front(c.host))
                print(f"  {url:38s} refused the connection -- "
                      + (f"passing over every receiver behind {front(c.host)}"
                         if front(c.host) != c.host.lower() else "taking the next candidate"),
                      flush=True)
                shut(current)
                break
            except Exception as e:
                print(f"  {url:38s} failed on try {attempt} of {ATTEMPTS} "
                      f"({type(e).__name__}: {e})", flush=True)
                shut(current)
                if time.time() >= deadline:
                    raise Late
                if time.time() >= receiver_deadline:
                    break
                if attempt < ATTEMPTS:
                    time.sleep(min(BACKOFF_S * attempt, max(0, receiver_deadline - time.time())))
                continue
            if not heard:
                print(f"  {url:38s} opened and sent no audio on try {attempt} of "
                      f"{ATTEMPTS}", flush=True)
                shut(current)
                if time.time() >= deadline:
                    raise Late
                if time.time() >= receiver_deadline:
                    break
                if attempt < ATTEMPTS:
                    time.sleep(min(BACKOFF_S * attempt, max(0, receiver_deadline - time.time())))
                continue
            if time.time() >= deadline:
                raise Late
            x = audio(heard)
            if stopping or usable(x, session.sample_rate):
                if getattr(client, 'DEADLINES', False):
                    session.placed()
                return Take(session, c, heard, t0, blocks)
            print(f"WITNESS DEAF: {url} delivered noise and nothing in it over "
                  f"{time.time() - t0:.0f}s -- peak {float(np.abs(x).max()):.5f}, "
                  f"flat to {over_noise(x, session.sample_rate):.1f} dB; dropping "
                  "it and taking the next candidate.", flush=True)
            shut(current)
            break
    return None


def recording_blocks(client, args, take, current, stopping, settings, status):
    try:
        yield from _recording_blocks(client, args, take, current, stopping, settings, status)
    finally:
        shut(current)


def _recording_blocks(client, args, take, current, stopping, settings, status):
    """Keep a placed receiver alive until the recording bound, including reconnects.

    A placement timeout can unwind every generator down to WebSocket.messages.
    Clearing the socket deadline cannot revive those iterators. Treat an early
    EOF exactly like a drop, preserving the probe and the elapsed source clock.
    Only deadline-capable clients can safely reconnect inside this bound.
    """
    from types import SimpleNamespace
    session, cand, probe, t0, blocks = take
    rate = session.sample_rate
    end = time.monotonic() + max(0., args.seconds - (time.time() - t0))
    position = sum(len(b.samples) + getattr(b, 'skipped', 0) for b in probe)
    reconnecting = False
    last_audio = time.monotonic()
    block_s = max((len(b.samples) / rate for b in probe), default=0.)
    while not stopping and time.monotonic() < end:
        try:
            for block in blocks:
                if stopping or time.monotonic() >= end:
                    return
                if reconnecting:
                    # A new connection has no sequence continuity with the old
                    # one. Preserve elapsed time instead of sliding later RF early.
                    first = max(position, round((time.monotonic() - (end - args.seconds)) * rate))
                    block = SimpleNamespace(samples=block.samples,
                        skipped=first - position + getattr(block, 'skipped', 0))
                    reconnecting = False
                    status['failed'] = False
                position += len(block.samples) + getattr(block, 'skipped', 0)
                last_audio, block_s = time.monotonic(), len(block.samples) / rate
                yield block
            reason = 'stream ended'
        except Exception as exc:
            reason = f'{type(exc).__name__}: {exc}'
        if stopping:
            return
        if time.monotonic() >= end:
            if time.monotonic() - last_audio > 2 * block_s:
                status['failed'] = True
                print(f'WITNESS SHORT: {cand.host}:{cand.port} unavailable at the recording bound '
                      f'({reason})', flush=True)
            return
        status['interruptions'] += 1
        if not getattr(client, 'DEADLINES', False):
            # Legacy/injected finite sources have no timed reconnect contract.
            # Preserve their file-publication semantics, but say why they ended.
            print(f'WITNESS SHORT: {cand.host}:{cand.port} {reason}; '
                  'bounded reconnect unavailable; writing received audio', flush=True)
            return
        status['failed'] = True
        print(f'WITNESS SHORT: {cand.host}:{cand.port} {reason}; '
              'reconnecting within the recording bound', flush=True)
        shut(current)
        reconnecting = True
        while not stopping and time.monotonic() < end:
            # Backoff is bounded too; no retry extends --seconds.
            time.sleep(min(BACKOFF_S, max(0., end - time.monotonic())))
            if stopping or time.monotonic() >= end:
                return
            try:
                options = dict(settings, deadline=min(end, time.monotonic() + RECEIVER_S))
                current['s'] = session = client.KiwiSession(cand.host, cand.port, args.dial * 1e3, **options)
                session.start()
                if round(session.sample_rate) != round(rate):
                    raise ValueError('receiver sample rate changed across reconnect')
                session.placed()
                until = getattr(session, 'record_until', None)
                if until:
                    until(end)
                blocks = session.blocks()
                status['reconnects'] += 1
                print(f'WITNESS RECONNECTED: {cand.host}:{cand.port}', flush=True)
                break
            except Exception as exc:
                shut(current)
                print(f'WITNESS RECONNECT FAILED: {type(exc).__name__}: {exc}', flush=True)
        else:
            return


def skipped(block, rate: float, t0: float) -> int:
    """The samples the Kiwi dropped ahead of `block`, said once per drop."""
    count = getattr(block, 'skipped', 0)
    if count:
        print(f'WITNESS GAP: the receiver dropped {count / rate:.2f} s of audio '
              f'{time.time() - t0:.0f} s in; the recording keeps the gap where it fell.', flush=True)
    return count


def shut(current: dict) -> None:
    session = current.pop("s", None)
    if session is not None:
        try:
            session.close()
        except Exception:
            pass


from hfmodem.core.capture_producer import restore_signals
from hfcapture import grid_to_latlon
from hfmodem.core import config


def operating_capture(args, out, ownership, receiver, got, probe, t0, blocks,
                      stopping, label, apart, settings, lifecycle, status=None):
    from hfmodem.core.recording import RecordingSession, resolve_recording, ChildControlReceiver, control_fd
    from hfmodem.core.capture_identity import Recording
    from hfmodem.besra.monitor import _Level
    resolved = resolve_recording()
    summary_owner = ownership
    # The reservation binds out.stem/ as an owned directory; a session opened
    # first would create it plain and the reservation would then refuse it.
    if ownership is not None and resolved.policy != 'off':
        ownership = Recording.reserve(ownership.audio.writer, out.stem + '/receive.wav',
                                      clock_id=ownership.audio.record['clock_id'], continuous=True)
    directory = out.parent / out.stem
    rec = RecordingSession(resolved.policy, directory, source=resolved.source, attached_children=False)
    rate = receiver.sample_rate
    lane = rec.stream('witness', rate=round(rate), clock='kiwi-1', ownership=ownership,
                      queue_s=QUEUE_S)
    lane.row.update(measured_rate=rate, header_rate=round(rate), scale=1.,
                    monotonic_origin=time.monotonic() + t0 - time.time(), clock_uncertainty_s=None,
                    utc_start=t0, receiver=f'{got.host}:{got.port}', dial_khz=args.dial,
                    mode=args.mode, requested_settings=settings, peer=label,
                    station_miles=None if math.isnan(got.mi_us) else got.mi_us,
                    peer_miles=got.mi_peer, midpoint_miles=got.mi_mid, path_miles=apart)
    # No samples have been pushed yet: name and date every segment from the
    # probe's first sample, rather than the later recorder reservation.
    if lane.writer is not None:
        lane.writer.started = t0
    controls = ChildControlReceiver(rec, control_fd())
    levels = _Level()
    failed = False
    def feed(block):
        controls.drain()
        samples = np.asarray(block.samples, dtype=np.float32)
        levels.add(samples)
        lane.push(lane.position + skipped(block, rate, t0), samples)
    try:
        controls.drain()
        print(placement(got, label, apart, args.witness_near), flush=True)
        for block in probe:
            feed(block)
        try:
            for block in blocks:
                feed(block)
                if stopping or time.time() - t0 >= args.seconds or controls._closed:
                    break
        except Exception as exc:
            failed = True
            print(f'WITNESS SHORT: receiver unavailable: {exc}', flush=True)
    finally:
        blocks.close()
        try:
            receiver.close()
        except Exception as exc:
            failed = True
            print(f'WITNESS SHORT: receiver close failed: {exc}', flush=True)
        controls.drain()
        controls._finish()
        if status is not None:
            failed |= status['failed']
            lane.row.update(interruptions=status['interruptions'], reconnects=status['reconnects'])
        lane.row.update(samples=levels.n, peak=levels.peak, rms=levels.rms,
                        complete=not failed)
        def publish_capture():
            facts = dict(lane.row, sample_rate=rate, samplerate=round(rate),
                         started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
                         recording_policy=resolved.policy, recording_index=out.stem + '/recording.json',
                         capture_state='partial' if failed else 'finalized',
                         normalised_to=None, hears_us=None if math.isnan(got.mi_us) else args.near <= got.mi_us <= args.far,
                         resolves_peer=None if got.mi_peer is None or math.isnan(got.mi_us) else got.mi_peer <= got.mi_us)
            if ownership:
                ownership.sidecar.update({'utc_start': t0,
                    'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0))})
            if summary_owner:
                summary_owner.sidecar.update(facts)
            else:
                from hfmodem.core import wav
                wav._write_json(out.with_suffix('.json'), facts)
        rec.after_pending(publish_capture)
        rec.close()
    retained = sum(row.get('state') != 'discarded' for row in rec.index['contacts'].values())
    if resolved.policy == 'contacts':
        print(f'WITNESS COVERAGE: contact-only; retained {retained} contact(s) in {directory}', flush=True)
    elif resolved.policy == 'off':
        print('WITNESS COVERAGE: recording off; intentional absence', flush=True)
    else:
        stored = sum(row['samples'] for row in rec.index['segments'] if row['state'] == 'finalized')
        print(f'WITNESS COVERAGE: everything; retained {stored} samples in {directory}', flush=True)
    print(f'WITNESS LEVEL: peak {levels.peak:.5f} rms {levels.rms:.5f}; fixed scale 1', flush=True)
    if not failed:
        lifecycle.complete()
    return 0


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dial", type=float, required=True, help="receiver dial in kHz")
    ap.add_argument("--mode", choices=('usb', 'lsb'), default='usb', help='receiver sideband (default USB)')
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--out", required=True)
    from hfmodem.core import capture_producer
    capture_producer.arguments(ap)
    from consolelib.operator import witness_inventory
    ap.add_argument("--candidates", type=Path, default=witness_inventory())
    ap.add_argument("--grid", help="station grid; defaults to configured station grid")
    ap.add_argument("--near", type=float, default=NEAR_MI)
    ap.add_argument("--far", type=float, default=FAR_MI)
    ap.add_argument("--peer", help="the station this witness is FOR: gateway "
                                   "callsign, grid, or lat,lon. Without it the "
                                   "receiver is placed around us.")
    ap.add_argument('--witness-near', choices=('us', 'peer'), default='us',
                    help='place near us or nearest the peer; --prefer wins (default: %(default)s)')
    ap.add_argument("--prefer", help="take this receiver first, ahead of the "
                                     "geometry: hostname, host:port, or the "
                                     "number in front of a proxy name.")
    ap.add_argument("--passband", nargs=2, type=int, metavar=("LOW", "HIGH"),
                    help="positive audio passband in Hz for either sideband; omitted uses client defaults")
    ap.add_argument("--agc-gain", type=int,
                    help="explicit fixed receiver gain with AGC off; omitted uses client defaults")
    ap.add_argument("--place-seconds", type=float, default=PLACE_S,
                    help="how long the walk may take to start recording; a camp "
                         "has no arm to keep up with and can wait for a busy Kiwi")
    ap.add_argument('--receiver-seconds', type=float, default=RECEIVER_S,
                    help='maximum connect and probe time for each receiver')
    return ap


@restore_signals
def main(argv: list[str] | None = None, client=None) -> int:
    from hfmodem.core import capture_producer
    global PLACE_S, RECEIVER_S
    ap = build_parser()
    args = ap.parse_args(argv)
    PLACE_S = args.place_seconds
    RECEIVER_S = args.receiver_seconds
    if not (math.isfinite(PLACE_S) and PLACE_S > 0
            and math.isfinite(RECEIVER_S) and RECEIVER_S > 0):
        ap.error('--place-seconds and --receiver-seconds must be positive and finite')
    if args.passband is not None and not 0 <= args.passband[0] < args.passband[1] <= 6000:
        ap.error("--passband requires 0 <= LOW < HIGH <= 6000 Hz")
    if args.agc_gain is not None and not 0 <= args.agc_gain <= 120:
        ap.error("--agc-gain requires 0..120")
    if not args.candidates.is_file():
        print(f'WITNESS NONE: candidate inventory absent: {args.candidates}', flush=True)
        return 1
    out = resolve_out(args.out)
    ownership = capture_producer.prepare(out, capture_id=args.capture_id,
        capture_root=args.capture_root, capture_role=args.capture_role,
        roles=("launcher-witness", "console-witness"))
    with capture_producer.Lifecycle(ownership) as lifecycle:

        # Imported here rather than at the top so the receiver choice above can be
        # exercised without the vendored Kiwi client on the path.
        if client is None:
            from consolelib import kiwi_client as client

        # AN UNRESOLVABLE PEER DOES NOT COST THE RECORDING. The roster may be stale
        # or absent and the callsign may be one nobody publishes; a witness placed
        # for us is still a second clock, and `placement` below says which it is.
        peer = label = None
        if args.peer:
            try:
                peer, label = peer_latlon(args.peer)
            except (LookupError, ValueError) as e:
                print(f"WITNESS: --peer {e} -- placing the receiver for us instead.",
                      flush=True)

        if args.witness_near == 'peer' and peer is None:
            reason = 'no peer named' if not args.peer else 'peer location unavailable'
            print(f'WITNESS: --witness-near peer: {reason} -- falling back to us placement.', flush=True)
            args.witness_near = 'us'

        grid = args.grid if args.grid is not None else config.grid()
        station = grid_to_latlon(grid) if grid else None
        cands = candidates(Path(args.candidates), None, args.near, args.far, peer,
                           args.prefer, station, args.witness_near)
        if not cands:
            print("no receiver with a free slot", flush=True)
            return 1
        if args.prefer and not preferred(cands[0], args.prefer):
            print(f"WITNESS: --prefer {args.prefer} names no receiver with a free slot "
                  "in the candidate list -- the geometry chooses instead.", flush=True)
        apart = great_circle(station, peer) if peer and station else 0.0
        if args.witness_near == 'peer':
            print(f'{len(cands)} candidates, nearest {label} first, ignoring the near-us window:', flush=True)
        elif station is None:
            print(f"{len(cands)} candidates, station location unknown (no [station] grid): "
                  + (f"nearest {label} first, with no distance window or path test:" if peer else
                     "in the candidate list's order, with no distance window:"), flush=True)
        else:
            print(f"{len(cands)} candidates, {args.near:.0f}-{args.far:.0f} mi from us and "
                  f"nearest the {apart:.0f} mi path to {label} first:" if peer else
                  f"{len(cands)} candidates, {args.near:.0f}-{args.far:.0f} mi from us "
                  "first, nearest inside that:", flush=True)
        for c in cands[:TRIES]:
            near_peer = "" if c.mi_peer is None else f"{c.mi_peer:5.0f} mi peer  "
            if c.mi_peer is not None and station is not None:
                near_peer += f"{off_path(c, apart):5.0f} mi off  "
            us = "    ? mi us" if math.isnan(c.mi_us) else f"{c.mi_us:5.0f} mi us"
            print(f"  {us}  {near_peer}{c.host}:{c.port}  {c.name[:40]}",
                  flush=True)

        # A DEAF RECEIVER IS WORSE THAN NO RECEIVER, because a placement line will
        # otherwise license "what it did not hear, the peer did not send" from a
        # receiver that heard nothing at all -- three of six arms on 2026-08-30 came
        # back at peak 0.0006 while the geometry verdict read `nearer the peer`.
        current: dict = {}
        stopping: list = []

        # Wake the socket reader even when the receiver stays connected and silent.
        def stop(*_):
            stopping.append(True)
            s = current.get("s")
            # NOTHING TO SAVE YET MEANS GO NOW. Between candidates there is no open
            # session and the search is blocked in a Kiwi handshake that no flag
            # reaches, so a handler that only sets one leaves the launcher waiting out
            # its SIGTERM grace before SIGKILL -- which is how two arms lost a witness
            # that had already chosen its receiver correctly.
            if s is None:
                if current.get('recording'):
                    return  # A reconnect backoff still has the probe to save.
                os._exit(143)
            getattr(s, 'stop', s.close)()

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        from hfmodem.core import posix
        posix.on_stop(stop)
        if os.name == 'nt':
            from hfmodem.core import winproc
            winproc.declare_grace(FINALIZE_GRACE_S)
            winproc.install_channels()

        walked = time.time()
        receiver_options = {}
        if args.mode != 'usb':
            receiver_options['mode'] = args.mode
        if args.passband is not None:
            receiver_options["passband"] = tuple(args.passband)
        if args.agc_gain is not None:
            receiver_options["agc_gain"] = args.agc_gain
        take = acquire(client, cands, args.dial * 1e3, stopping, current, receiver_options)
        if take is None:
            print("WITNESS NONE: "
                  + ("the placement budget above ran out"
                     if time.time() - walked >= PLACE_S else
                     "no candidate answered and heard the band")
                  + ". This arm has no usable third-party cover.", flush=True)
            return 1
        session, got, probe, t0, blocks = take
        current['recording'] = True
        status = dict(failed=False, interruptions=0, reconnects=0)
        until = getattr(session, 'record_until', None)
        if until:
            until(time.monotonic() + max(0., args.seconds - (time.time() - t0)))
        blocks = recording_blocks(client, args, take, current, stopping, receiver_options, status)

        if 'HFMODEM_RECORDING_CONTROL_FD' in os.environ:
            return operating_capture(args, out, ownership, session, got, probe, t0, blocks,
                                     stopping, label, apart, receiver_options, lifecycle, status)

        fs = session.sample_rate
        url = f"{got.host}:{got.port}"
        print(f"recording {args.seconds:.0f}s from {url} at dial {args.dial:.1f} kHz, "
              f"{fs:.0f} Hz", flush=True)
        print(placement(got, label, apart, args.witness_near), flush=True)

        out.parent.mkdir(parents=True, exist_ok=True)
        side = out.with_suffix(".json")
        client_path = Path(client.__file__) if getattr(client, "__file__", None) else None
        client_source = ({"path": str(client_path),
                          "sha256": hashlib.sha256(client_path.read_bytes()).hexdigest()}
                         if client_path and client_path.is_file() else None)

        # The dial belongs WITH the audio. the kc9ghz_answer_20260806 recording is a
        # witness that reads 41 of 41 tones of our own connect request and no longer has a
        # frequency attached to it, because the dial was printed and nothing kept the
        # print. A witness that cannot say what it was tuned to corroborates a waveform
        # and nothing else.
        # `utc_start` is the FIRST sample, probe included -- `acc` starts with the
        # probe audio, so a t0 taken after it dated every witness that many seconds
        # late, and a frame anchor is read against this.
        def save(x: np.ndarray, complete: bool) -> float:
            """The sidecar, WHILE IT RECORDS as well as at the end.
    
                The audio is normalised per file, so it cannot be written a block at a
                time; this can, and a witness that is killed outright then still says
                which receiver it had and how long it had been listening, which is the
                difference between "we did not witness this arm" and "the recording is
                gone". `complete` is the recording, not the file.
                """
            peak = float(np.abs(x).max()) or 1.0
            placed_blind = math.isnan(got.mi_us)
            facts = {'utc_start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)), 'dial_khz': args.dial, 'mode': args.mode, 'centre_khz': args.dial + (1.5 if args.mode == 'usb' else -1.5), 'receiver': url, 'requested_settings': receiver_options, 'client_source': client_source, 'seconds': len(x) / fs, 'sample_rate': fs, 'peak': peak, 'peak_dbfs': 20 * math.log10(max(peak, 1e-12)), 'rms': float(x.std()), 'normalised_to': 0.9, 'complete': complete and not status['failed'], 'peer': label, 'peer_miles': got.mi_peer, 'station_miles': None if placed_blind else got.mi_us, 'midpoint_miles': got.mi_mid, 'path_miles': apart or None, 'off_path_miles': None if got.mi_peer is None or placed_blind else off_path(got, apart), 'hears_us': None if placed_blind else args.near <= got.mi_us <= args.far, 'resolves_peer': None if got.mi_peer is None or placed_blind else got.mi_peer <= got.mi_us}
            if ownership is None:
                side.write_text(json.dumps(facts, indent=2) + '\n')
            else:
                facts['capture_state'] = ('finalized' if wrote and not status['failed'] else 'partial') if complete else 'ongoing'
                if complete and wrote:
                    facts['sha256'] = hashlib.sha256(out.read_bytes()).hexdigest()
                if complete and (not wrote):
                    facts['complete'] = False
                ownership.sidecar.update(facts)
            return peak

        # STOPPED IS NOT KILLED. `--seconds` is set long, because an arm's length is
        # not known when it starts and a witness that stops early loses the tail --
        # the changeover and the acknowledgement, which is the part worth having. What
        # ends the recording is the arm ending, and that arrives as a SIGTERM. Under
        # the default disposition it took every sample with it: the audio accumulates
        # in memory and is written once at the end, so the arm we came to witness
        # would have left no file at all.
        #
        # THE CLOCK STARTS AT THE RECEIVER WE KEPT. `t0` is the first sample of the
        # session being recorded, not of the process, so a walk that spent a minute on
        # receivers that refused still records the full `--seconds` from the one that
        # answered, rather than a remainder of it.
        stream_error = False
        # A whole-file witness has no gap to record, so a dropped span is held as silence.
        acc, flushed = [], t0
        def keep(blk):
            if missing := skipped(blk, fs, t0):
                acc.append(np.zeros(missing, np.float32))
            acc.append(np.asarray(blk.samples, dtype=np.float32))
        for blk in probe:
            keep(blk)
        save(np.concatenate(acc), complete=False)
        try:
            for blk in blocks:
                keep(blk)
                now = time.time()
                if stopping or now - t0 >= args.seconds:
                    break
                if now - flushed >= FLUSH_S:
                    flushed = now
                    save(np.concatenate(acc), complete=False)
        except Exception as e:
            stream_error = True
            print(f"WITNESS SHORT: {url} stopped sending after {time.time() - t0:.0f}s "
                  f"({type(e).__name__}: {e}) -- writing what it did send.", flush=True)
        finally:
            # NOT IN THE WAY OF THE WRITE. A receiver that goes away can throw out of
            # its own close, and the audio is still in hand at that point; letting
            # that reach the caller would discard a recording that had already run to
            # its end.
            blocks.close()
            try:
                session.close()
            except Exception as e:
                stream_error = True
                print(f"WITNESS: {url} did not close cleanly ({type(e).__name__}: {e})"
                      " -- the recording below is unaffected.", flush=True)

        if not acc:
            print("no audio", flush=True)
            return 1
        x = np.concatenate(acc)
        # 16-bit, PER-FILE NORMALISED to 0.9 -- every witness peaks at 0.89996 on disk,
        # whatever the receiver was doing. The printed peak/rms are the levels BEFORE
        # that, so an absolute level can be recovered, which shrike's own captures
        # cannot offer.
        #
        # Those two facts are easy to combine wrongly, and were: two witnesses of the
        # same transmitter printed peaks 16 dB apart and that was read as our signal
        # having weakened, when it describes the KiwiSDR's own gain and AGC state.
        # Measured relative to the band inside each file -- the only comparison a
        # normalised file supports -- the quieter-printing one was 4.9 dB BETTER.
        # Compare across witnesses only against something in the same recording.
        #
        # A WAV header holds a whole number of hertz and this receiver's clock is
        # 11998.874629, so the header is a rounded copy and the sidecar below is the
        # measurement. `witness_align.witness_rate` reads the sidecar for that
        # reason; resampling to make the header true would put an interpolation on
        # the very waveform this file exists to hold.
        peak = float(np.abs(x).max()) or 1.0
        wrote = True
        try:
            audio_path = out
            sink = None
            if ownership:
                audio_path, sink = ownership.audio.temporary()
            try:
                with wave.open(sink if sink is not None else str(audio_path), 'wb') as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(int(round(fs)))
                    w.writeframes((x / max(peak, 1e-09) * 0.9 * 32767).astype(np.int16).tobytes())
            finally:
                if sink is not None:
                    sink.close()
            if ownership:
                ownership.audio.publish_file(audio_path)
        except Exception as e:
            wrote = False
            print(f'WITNESS: the audio could not be written to {out} ({type(e).__name__}: {e}) -- the sidecar still says what was heard.', flush=True)
        stream_error |= status['failed']
        save(x, complete=True)
        if wrote:
            print(f"wrote {out}  {len(x)/fs:.1f}s at {fs:.6g} Hz "
                  f"({'stopped with the arm' if stopping else 'partial; receiver unavailable' if status['failed'] else 'ran its full --seconds'})",
                  flush=True)
        print(f"wrote {side}", flush=True)
        # THE FILE'S OWN LEVEL SAYS NOTHING, so the true one is said here. Every
        # witness peaks at 0.89996 on disk whatever the receiver was doing, and four
        # captures at peak 0.05 read as healthy until someone opened the sidecar.
        print(f"WITNESS LEVEL: peak {peak:.5f} ({20 * math.log10(max(peak, 1e-12)):+.1f} "
              f"dBFS) rms {x.std():.5f} at the receiver -- the .wav is normalised to "
              "0.9, so nothing about the file's own level is a measurement."
              + ("\nWITNESS LEVEL: that is near-silence; this receiver heard nothing."
                 if peak < 1e-3 else ""), flush=True)
        if wrote and not stream_error:
            lifecycle.complete()
        return 0 if wrote else 1


if __name__ == "__main__":
    from hfmodem.core.childproc import lower_priority
    lower_priority(NICE)
    raise SystemExit(main())
