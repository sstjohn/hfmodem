# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""What audio passband a transmission of ours will actually fill.

`core.regulatory.Emission` is per *call* and takes the numbers from whoever built
it. This module holds them: "shrike is about to key here,
what does that occupy" — which is what the channel sense, the receiver's filter
and the emission-profile check all need, and all three read it from here.

Edges are the -26 dB span of this station's own modulators, rounded outward
for the selected profile's placement check. The outermost carrier plus its symbol
rate is not a substitute. For the FSK waveforms it errs on the safe side: pactor
measures 436.9-2568.6 against the 380-2620 that rule gives. For VARA it does not —
its handshake alphabet measures 612.4 Hz at the bottom where the lowest carrier
sits at 679.7, so the rule runs 68 Hz inside the emission rather than outside it.

The distinction matters because these numbers are what the emission-profile check judges
a band edge on. A sense band that is too narrow costs a wait; a declared passband
that is too narrow is a station keying outside the segment it believes it is in.

A key is answered for the whole transmission and not for its first burst. PACTOR
is where that bites: the burst a launcher can name is the PACTOR-1 connect at
1200-1800 Hz, but the ARQ that follows upshifts on its own to `max_sl`, and the
sense runs before there is a link to ask. So the answer here is the widest burst
the session can reach, and `tests/core/test_occupied.py` holds it against
`shrike.session.occupied_hz`, which computes each one from the waveform.

A CALL MAY BE NARROWER THAN ITS PROTOCOL, and then it is entitled to a narrower
sense -- but only if the narrowness is enforced rather than intended. That is the
whole of the PACTOR entry below: unqualified it answers for a session that may
climb to speed level 6, because one did, on air, on 2026-08-18
(`link upgraded to PACTOR-3 at SL3`, then `SL3 pkt` keyed); qualified with the
ceiling the call is run under it answers for that ceiling instead. A launcher may
only ask for the narrow answer by also handing the modem the flag that holds the
link there, so the declaration and the emission cannot come apart.
"""
from __future__ import annotations

#: The widest band judged, and it is the passband the rig is asked for --
#: `core.occupied.FILTER_HZ` is this number, not one of its own. `_widen` clips
#: every declared emission to it, so a top edge under the filter leaves air
#: inside the receiver that nothing here scores: at 2700 it took 265 Hz off
#: sabir's own 140-2860 Hz row, which is the top of what that gear is about to
#: key, and a carrier at 2707 Hz on 7103.5 kHz read 12 Hz below the edge because
#: the tone search could not reach its peak. The corpus puts the receiver's -6 dB
#: point at 2906-3018 Hz across seven captures and flat to within 2 dB at 2800,
#: and nothing is bought by stopping short of it: false-busy holds at 2 of 78
#: verified-empty windows and false-clear at 1 of 2 for every top edge from 2700
#: to 3200. `shape` is fenced separately by `_SKIRT_FREE` and `tone` is an excess
#: over a LOCAL median, which subtracts a filter skirt rather than importing it.
FULL_BAND = (400.0, 3000.0)

#: The passband the rig is asked for, and the one every calibration in
#: `core.busy` was recorded through -- so it is `FULL_BAND`'s top edge rather
#: than a second copy of the same number. Narrowing it to the emission is a real
#: receive gain and it is not taken here: it would move the noise reference the
#: occupancy thresholds are measured against, and no capture exists at any other
#: width. `dsp` filtering does the same job after the fact.
FILTER_HZ = int(FULL_BAND[1])

# Centred Burst emissions, rounded out from the -26 dB sweeps in 22-BURST.
BURST_OFDM_HZ = {500: 860, 1000: 1380, 2000: 2420, 2400: 2740}
BURST_SYNC_HZ = {500: 800, 1000: 1400, 2000: 2480, 2400: 2480}
BURST_WIDE_HZ, BURST_SPREAD_HZ, BURST_TONE_HZ = 2790, 2760, 2560
_BURST_ROWS = {('ardop', str(hz)): (1500 - hz / 2, 1500 + hz / 2)
               for hz in (*BURST_OFDM_HZ.values(), *BURST_SYNC_HZ.values(),
                          BURST_WIDE_HZ, BURST_SPREAD_HZ, BURST_TONE_HZ)}

# Sabir host ceiling, waveform and occupied passband, narrowest first.
SABIR_FORMS = {
    500: ('tones at 46.875 baud', (1280., 1720.)),
    1500: ('1125 Hz OFDM', (840., 2160.)),
    2750: ('2625 Hz OFDM', (140., 2860.)),
}

#: ``(modem, bandwidth) -> (low_hz, high_hz)``, bandwidth as the launchers spell it.
OCCUPIED_HZ = {
    ("pactor", ""): (380.0, 2620.0),         # SL6 data, 480-2520 Hz at 100 Bd
    # The highest speed level the call may reach; 1 is a link held in PACTOR-1,
    # since PACTOR-3's own level 1 cannot be entered cold (arq.ArqConfig.entry_sl)
    # and no call ever opens there. Only `--pactor1-only` reaches this row.
    ("pactor", "1"): (1200.0, 1800.0),       # the FSK connect, 1400/1600 at 100 Bd
    # The VARA rows are the -26 dB span of this station's own encoder, over the
    # handshake alphabet swept tone by tone and the DATA over: 612.4-2401.3 at
    # BW2300, 1084.7-1866.6 at BW500, 318.7-2527.3 at BW2750. The carrier
    # extremes alone said 680-2297 and 1172-1781, which is 68 Hz narrow at the
    # bottom of BW2300 and 104 at the top -- a tone's skirts are the emission as
    # much as its centre is. At BW2750 the over's bottom skirt runs 244 Hz below
    # its lowest carrier at 562.5: twenty unwindowed 512-sample bins against
    # BW2300's sixteen, and the base burst carries no cyclic prefix to shape it.
    ("vara", "500"): (1080.0, 1870.0),
    ("vara", "2300"): (610.0, 2405.0),
    ("vara", "2750"): (315.0, 2530.0),
    # Mercury: every waveform a contact of each width may key, whole bursts of random
    # payloads by Welch PSD at 30 Hz resolution, 26 dB below the mean density in the band.
    ("mercury", "500"): (1065.0, 1940.0),
    ("mercury", "2300"): (265.0, 2670.0),
    ("mercury", "2750"): (70.0, 2865.0),
    ("ardop", "200"): (1375.0, 1625.0),      # 4FSK 1425-1575 at 50 Bd
    ("ardop", "500"): (1250.0, 1750.0),
    ("ardop", "1000"): (1000.0, 2000.0),
    ("ardop", "2000"): (500.0, 2500.0),
    ("ardop", "2400"): (300.0, 2700.0),
    **_BURST_ROWS,
    # Every Data2G mode each bandwidth admits: Welch PSD at 30 Hz, -26 dB.
    ("data2g", "500"): (1190.0, 1855.0),
    ("data2g", "1200"): (840.0, 2210.0),
    ("data2g", "2300"): (240.0, 2805.0),
    # Aether HF, every frame kind of each width with random payloads, measured as Mercury's
    # are: 1130..1870 Hz and 225..2770 Hz.
    ("aether", "500"): (1125.0, 1875.0),
    ("aether", "2300"): (220.0, 2775.0),
    # Ion HF's default 2450 Hz waveforms, centred at 1500 Hz.
    ("ion", "2450"): (220.0, 2780.0),
    # MODEM73 wide ROBUST and OFDM after the station transmit filter.
    ("modem73", "2400"): (140.0, 2860.0),
    # OHF 2800 at -26 dB, up to 467 Hz narrow and 2738 Hz wide.
    ("ohf2800", "500"): (1266.0, 1734.0),
    ("ohf2800", "2800"): (131.0, 2869.0),
    # Sabir's 56-carrier gears centered at 1500 Hz, including shaped skirts.
    # A 32-payload sweep per gear measures 147.9..2852.1 Hz at -26 dB;
    # rounded outward with margin. Carrier endpoints alone are insufficient.
    ("sabir", ""): SABIR_FORMS[2750][1],
    **{('sabir', str(width)): edges for width, (_, edges) in SABIR_FORMS.items()},
    # Converted Robust Packet bursts, both levels and limiter settings, 48 cases.
    ("rpr", ""): (1247.0, 1755.0),
    # HF packet, in each form and with random and steady tones, measured as Mercury's are.
    ("packet", ""): (1150.0, 1850.0),
    ("packet", "500"): (1150.0, 1850.0),
    # JS8's lowest tone runs from 500 to 2500 Hz, and a signal from 3 tone spacings below it
    # to 10 above. The lane states each emission's own extent; this is the reach of them all.
    ("js8", ""): (400.0, 2815.0),
    ("rpr", "500"): (1247.0, 1755.0),
    # Serial and parallel bateleur waveforms, including 39-tone's pilot.
    # Welch PSD at 30 Hz resolution bandwidth, -26 dB below its peak;
    # tests/bateleur/test_phy.py covers short and 30-second payloads.
    ("bateleur", "3000"): (350.0, 2995.0),
    # ALE calls and random words, measured by the same Welch procedure.
    ("ale", ""): (400.0, 2860.0),
    # HF selcall (CCIR 493-4 land mobile): 1700/1870 Hz FSK at 100 Bd. Calls
    # of every kind and a dot pattern measure 1533.2..2035.2 Hz at -26 dB.
    ("selcall", ""): (1530.0, 2040.0),
    # Maritime DSC, the same way: every format measures 1443.6..1954.9 Hz.
    ("dsc", ""): (1440.0, 1960.0),
    # 3G ALE fast link setup, on bateleur's own pulse.
    ("flsu", ""): (350.0, 2995.0),
    # HFDL, the same way: every rate measures 284.2..2595.7 Hz.
    ("hfdl", ""): (280.0, 2600.0),
    # Aviation SELCAL: its lowest and highest tones, the same way.
    ("air-selcal", ""): (275.0, 1595.0),
    # RADE V2, from this station's sender: speech measures 1000..1953 Hz.
    ("radev2", ""): (995.0, 1960.0),
    # NORA V2 occupies 797 Hz at 99% power, centred on 1500 Hz.
    ("norav2", ""): (1100.0, 1900.0),
    ("pacev1", ""): (1200.0, 1800.0),
    # SITOR-A, 1615/1785 Hz FSK at 100 Bd: its shortest burst, a single 70 ms
    # signal, measures 1397.5..2001.0 Hz at -26 dB over all 35 signals.
    ("sitor", ""): (1395.0, 2005.0),
    ("bateleur", "3200"): (350.0, 3140.0),
}

#: Rows wider than `FILTER_HZ`. Each is keyed only by a station that has said
#: its rig passes it — the setting that selects the row is the rig's top
#: audio edge — and the occupancy sense, calibrated through `FULL_BAND`, does not
#: score the part of it above 3000 Hz.
BEYOND_FILTER = frozenset({("bateleur", "3200")})


def occupied_hz(modem: str, bw: str = "") -> tuple[float, float]:
    """The band ``modem`` at ``bw`` will fill, or `FULL_BAND` if unlisted.

    The fallback suits a listener and nothing else. `FULL_BAND` reaches the filter
    at the top but starts at 400, which sits *inside* the sabir row and the pactor
    row at the bottom — so an unlisted mode is answered plausibly rather than
    widely. That is fine for a sense, which costs a wait when it is wrong.
    `keyed_hz` is the gate's answer, and it refuses instead.
    """
    return OCCUPIED_HZ.get((modem.lower(), str(bw)), FULL_BAND)


def keyed_hz(modem: str, bw: str = "") -> tuple[float, float]:
    """The band to judge a transmission of ours by, before it is permitted.

    Two things separate this from `occupied_hz`. An unlisted waveform raises
    rather than defaulting, because a passband that is a guess makes the band edge
    a guess and there is no safe direction to guess in. And a call that has not
    pinned its bandwidth is answered with the union of everything that modem can
    key, on the same reasoning the pactor rows are written on: what a gate must
    judge is the widest burst the call is permitted to reach, not the narrowest it
    happens to open with.
    """
    name, want = modem.lower(), str(bw)
    if (name, want) in OCCUPIED_HZ:
        return OCCUPIED_HZ[(name, want)]
    # Burst always pins the bandwidth it keys.
    rows = [v for (m, b), v in OCCUPIED_HZ.items()
            if m == name and (m, b) != ("ardop", "2400") and (m, b) not in _BURST_ROWS]
    if rows and not want:
        return min(lo for lo, _ in rows), max(hi for _, hi in rows)
    known = sorted(b or "(unpinned)" for m, b in OCCUPIED_HZ if m == name)
    raise ValueError(
        f"no passband on file for {modem!r} at bandwidth {want!r}, so where its "
        f"emission ends is unknown and no band edge can be checked against it. "
        + (f"Known for {modem!r}: {', '.join(known)}."
           if known else
           "Measure it from the modulator and add a row to "
           "core.occupied.OCCUPIED_HZ before keying it."))


def clipped(passband_hz: int | None, band: tuple[float, float],
            centre_hz: float = 1500.0) -> str:
    """Why ``passband_hz`` is too narrow for ``band``, or ``""`` if it is not.

    The rig reports a width and not where it sits, so this assumes the filter is
    centred on ``centre_hz`` — true of PKTUSB on this station's rig, and the one
    part of the answer CAT cannot confirm.
    """
    if passband_hz is None:
        return ("the rig did not report a filter width, so whether our own signal "
                "leaves the radio whole is unknown")
    need = 2 * max(centre_hz - band[0], band[1] - centre_hz)
    if passband_hz >= need:
        return ""
    return (f"the rig's filter is {passband_hz} Hz and this emission needs "
            f"{need:.0f} Hz about {centre_hz:.0f} — {band[0]:.0f}-{band[1]:.0f} Hz "
            f"of audio into a filter that passes "
            f"{centre_hz - passband_hz / 2:.0f}-{centre_hz + passband_hz / 2:.0f}")
