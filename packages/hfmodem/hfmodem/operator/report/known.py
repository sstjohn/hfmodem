# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What a report may hold without being asked: the event fields, settings and devices known to be harmless.

Anything absent from here leaves the station only as its kind and length. List a
new field once its values can only be a reading, a callsign or one of a few
words this program chose; never list one that can carry what somebody typed or
sent. The forms a log line may have are in `forms`.
"""
from __future__ import annotations

NUMBER = 'number'            # a number, a truth value, or nothing
CALL = 'call'
LOCATOR = 'locator'          # cut to its first four characters
TIME = 'time'
DEVICE = 'device'            # the model stays, a serial number does not
LABEL = 'label'              # what a transmission is called, in one of the listed forms
HOST = 'host'                # a modem host command or reply, in one of the listed forms
PROSE = 'prose'              # what somebody said or a program explained: withheld, and named for its length

_MODE = ('PACTOR-1', 'PACTOR-2', 'PACTOR-3', 'PACTOR-4', 'vara', 'pactor', 'ardop', 'mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73', 'js8', 'sitor', 'ident',
         'rpr', 'packet', 'ale', 'sabir', 'PACTOR', 'VARA', 'ARDOP', 'vchat', 'pchat', 'achat', 'mchat', 'dchat', 'rchat', 'hchat', 'tchat')
_LINK = dict(peer=CALL, how=('answer', 'call', 'incoming'), dial_hz=NUMBER, bandwidth_hz=NUMBER, n=NUMBER,
             started_utc=TIME, ended_utc=TIME)
_CHAT_STATE = ('monitoring', 'connecting', 'connected', 'failed', 'returned-to-calling-frequency')

#: Every event kind whose fields are known, and what each field may hold. A field not named is withheld.
EVENTS = {
    'slot': dict(slot=NUMBER, qso=('coverage', 'stage', 'control', 'text', 'message'), station=CALL,
                 state=('signal', 'quiet', 'busy'), text=PROSE, audio_hz=NUMBER, calls=CALL, level=NUMBER, mode=_MODE),
    'heard': dict(call=CALL, frame_kind=('rup-beacon', 'beacon', 'cq', 'broadcast', 'id'), band_m=NUMBER, dial_hz=NUMBER,
                  received_unix=NUMBER, rf_source=('beacon', 'cq'), rx_frequency_hz=NUMBER, n=NUMBER, slot=NUMBER,
                  beacon=NUMBER, bandwidth_hz=NUMBER, sn=NUMBER, grid=LOCATOR),
    'burst': dict(direction=('rx', 'tx'), at=NUMBER, seconds=NUMBER, protocol=_MODE, dial_hz=NUMBER, what=PROSE,
                  bytes=NUMBER, copy=NUMBER, db=NUMBER, text=PROSE, note=PROSE),
    'passband': dict(slots=NUMBER, wide_offset=NUMBER),
    'state': dict(state=_CHAT_STATE, dial_hz=NUMBER, raw=_CHAT_STATE),
    'beacon': dict(dial_hz=NUMBER, bandwidth_hz=NUMBER),
    'tx_meters': dict(utc_start=TIME, seconds=NUMBER, reads=NUMBER, peak_watts=NUMBER, peak_alc=NUMBER,
                      unread=NUMBER, unmeasured=NUMBER),
    'arbiter': dict(protocol=_MODE, outcome=('released', 'refused', 'keyed', 'cut'), end=NUMBER, key_index=NUMBER,
                    keyed_s=NUMBER, emission_start=NUMBER, emission_end=NUMBER, cut=NUMBER),
    'capture_rate': dict(device=DEVICE, share=NUMBER, slow=NUMBER),
    'band': dict(band_m=NUMBER, dial_hz=NUMBER, from_band_m=NUMBER),
    'link': dict(_LINK, event=('connected', 'disconnected', 'host_lost'), reason=('capture fault',)),
    'contact': _LINK,
    'tx': dict(status=('queued', 'acknowledged', 'discarded'), bytes=NUMBER, text=PROSE),
    'link_recovery': dict(state=('requested', 'received', 'closing', 'waiting')),
    'answer_late': dict(frame=PROSE, peer=CALL, late_ms=NUMBER, receive_delay_ms=NUMBER),
    'monitor_call': dict(variant=('Robust', 'Normal', 'Longpath'), dial_hz=NUMBER, called=CALL),
    'peer_protocol_error': dict(peer=CALL, generation=NUMBER, bytes=NUMBER, truncated=NUMBER),
    'tx_record': dict(generation=NUMBER, protocol=_MODE, profile=_MODE),
    'rx_partial': dict(generation=NUMBER, protocol=_MODE, profile=_MODE),
    'rx_record': dict(generation=NUMBER, protocol=_MODE, profile=_MODE),
    'broadcast_rx': dict(source=CALL, command=NUMBER, dial_hz=NUMBER),
    'away': dict(on=NUMBER, new_vmails=NUMBER),
    'notice': dict(text=PROSE), 'error': dict(text=PROSE), 'rx': dict(text=PROSE), 'rx_unframed': dict(text=PROSE),
    'kiss': dict(raw=PROSE), 'kiss-sent': dict(raw=PROSE), 'sent': dict(raw=PROSE), 'text': dict(raw=PROSE),
    'message': dict(raw=PROSE), 'tag': dict(raw=PROSE), 'broadcast': dict(raw=PROSE),
    'host': dict(raw=HOST),
    'command': dict(raw=HOST),
    'tune': dict(raw=NUMBER),
    'station_identified': dict(raw=('advanced beacon text', 'outbound link setup', 'application text',
                                    'AX.25 source address')),
    'peer_kind': dict(raw=('chat client',)),
    #: A line of the log that is itself JSON.
    'tx_event': dict(schema=NUMBER, reason=('late',), event=('waveform', 'completed'), tx_id=NUMBER, protocol=_MODE,
                     direction=('tx', 'rx'), available_mono_s=NUMBER, label=LABEL, sample_rate=NUMBER,
                     waveform_samples=NUMBER, slot=NUMBER, ptt_start_sample=NUMBER, ptt_end_sample=NUMBER,
                     audio_start_sample=NUMBER, audio_end_sample=NUMBER, ptt_s=NUMBER, output_enqueue_sample=NUMBER,
                     driver_offset_samples=NUMBER, tx_offset_hz=NUMBER, outcome=('sent', 'refused', 'interrupted', 'error')),
}

#: Settings and measurements a report may give, by the name the programs record them under.
FACTS = frozenset('''
    010408 010409 010410 010411 010412 010413 010414 010415 010416 010417 010418 030108 030109 030110 030401
    AF AGC ALC ANF APF ATT IF_SHIFT MN MODE_MAIN MODE_SUB MON MONITOR_GAIN NARROW NB NOTCHF NR PREAMP R._FIL RAWSTR RF_GAIN
    RFPOWER STRENGTH SWR TUNER VFO WIDTH
    adc_origin advertised after_robust allowed amplitude answer answered audio_lost_samples audio_overflows
    audio_underruns blocksize burst bw_hz by calibration_status called_centre_hz capture_state cat ceiling centre_hz
    changeover_p1_cs clock clock_uncertainty_s closed codec_gain codec_gain_working_point command_path connected connect
    continuous control control_phase control_placement control_stagger control_tail cr_retry_form cr_train_s crest_limit
    cycles data_retries decoded_max acknowledged_max dial_hz dial_off_by_hz direction entry_sl estimated_error_s
    estimated_lost_samples event filter_hz fits follow_offset forced from_sample geometry_samples grid_loss_seen
    high_speed hold initial_reply_rotation_ms input_gain interruptions keep_slots keyed latency latency_samples
    latency_source level link_retries listed_bw_hz long_cycle lost_samples mail mail_timeout_s mail_wait_greeting max_cr
    max_key_s max_link_setups max_pactor_level max_speed_level measured_rate minimum_slot_remaining_s minimum_timeout_s
    missing_samples mode monotonic_origin name normalised_on_write not_sent observe_after_link_down offset_hz offset_s onset
    origin p1_drive p1_entry_response p1_mail p1_status_bits45 p1_watts p2_mail p3_breakin_cs5 p3_cs4_parity p3_drive
    p3_fallback p3_mail p3_max_down p3_max_try p3_maxdown_hold p3_qrt_confirm p3_repeated_cs4 p3_soft_combine
    p3_unread_after_gear p3_watts p4_after_t27_normal_short p4_answer_base_tx_latency_ms p4_answer_offset
    p4_answer_residual_ms p4_answer_residual_samples p4_arm p4_breakin p4_chain_reset p4_chirp_ack p4_data p4_drive p4_entry
    p4_entry_timeout p4_first_ack p4_hold_cycles p4_link p4_link_timeout p4_long_ack p4_mail p4_normal_ack p4_normal_long
    p4_opening p4_probe_t27_normal_short p4_speed_ladder p4_word_render model radio pactor1_only peak phase position pounce_s
    power_clamp_w power_w prepare_radio preset probe_intermediate_query ptt ptt_settle_s qrm_guard rate reached recording
    repeat_gear required_s retune rfpower rit rms robust_answer robust_calls robust_calls_sent robust_p2_marker_flag
    robust_p2_max robust_p2_opening row sample samples scale scope sense setup_phase setup_train_s share slow speed_policy
    speed_up split state status tap_tail_s timeout_s timing_valid traffic_sl transmit tx_drive tx_latency_ms tx_vfo
    unannounced underruns unknown_from value window_end_ms window_start_ms witness witness_near witness_seconds writable xit
    xruns
    '''.split())
#: Groups of facts, whose names say nothing either.
GROUPS = frozenset('''
    adjustments codec_capabilities codec_gains codec_levels drive_sources funcs generation level levels menu modes output
    input radio raw readings readings_at_end rig sound station tx_timing_plan audio_telemetry uncertain source_anchor
    ardop mercury data2g aether ion ohf2800 modem73 js8 kestrel pactor sabir vara rpr packet ale rtty sitor voice cw options received sent
    '''.split())
#: Facts that name a sound card or an adapter.
DEVICES = frozenset(('input', 'output', 'device', 'p4_audio_input', 'p4_audio_output'))
#: Sound cards and radio interfaces by the names their drivers give, compared without case or spacing.
SOUND_DEVICES = (
    'USB AUDIO  CODEC', 'USB Audio Device', 'USB PnP Sound Device', 'USB PnP Audio Device', 'USB Audio',
    'USB Sound Device', 'USB Advanced Audio Device', 'C-Media USB Audio Device', 'C-Media USB Headphone Set', 'CM108 Audio Controller',
    'Generic USB Audio Device', 'AIOC Audio', 'All-In-One-Cable', 'DigiRig', 'DigiRig Mobile', 'DigiRig Lite', 'SignaLink USB',
    'RIGblaster Advantage', 'RIGblaster Blue', 'MicroHAM CODEC', 'DRA-30', 'DRA-50', 'DRA-65', 'DRA-100', 'CUBILUX HLMS-C4',
    'CUBILUX HLMS-C4 Line IN', 'Burr-Brown from TI USB Audio CODEC', 'PCM2901 Audio Codec', 'PCM2903 Audio CODEC',
    'PCM2904 Audio Codec', 'IC-705', 'IC-7300', 'IC-7300MK2', 'IC-7610', 'IC-7851', 'IC-9700', 'IC-905', 'FTDX10', 'FTDX101',
    'FT-710', 'FT-891', 'FT-991A', 'TS-590SG', 'TS-890S', 'K4', 'KX2', 'KX3', 'G90', 'X6100', 'X6200', 'TX-500', 'QDX', 'QMX',
    'FlexRadio DAX', 'DAX Audio RX 1', 'DAX Audio TX', 'BlackHole 2ch', 'BlackHole 16ch', 'BlackHole 64ch',
    'CABLE Input', 'CABLE Output', 'VB-Audio Virtual Cable', 'VB-Cable', 'Loopback Audio', 'Soundflower (2ch)', 'Loopback',
    'MacBook Pro Microphone', 'MacBook Pro Speakers', 'MacBook Air Microphone', 'MacBook Air Speakers', 'Mac mini Speakers',
    'Mac Studio Speakers', 'iMac Microphone', 'iMac Speakers', 'External Microphone', 'External Headphones', 'Built-in Audio',
    'HDA Intel PCH', 'HD-Audio Generic', 'Realtek High Definition Audio', 'Realtek(R) Audio', 'Realtek Audio',
    'High Definition Audio Device', 'Intel Smart Sound Technology', 'NVIDIA High Definition Audio', 'AMD High Definition Audio Device',
    'bcm2835 Headphones', 'vc4-hdmi', 'default', 'pulse', 'pipewire',
)
#: Every word a fact may hold; any other is given by its length.
FACT_WORDS = frozenset('''
    accept all always answer attended auto audio-start automatic axis call cat card cleared complete connect contacts current
    dac entry error everything exclusive fetch-only flown force form FSK full grant high high-axis held icom input inverted
    k9 keyed kiwi link local long low MEASURED off on ongoing open operator output p1-share-default p2 p2-mail p3 p4-bench
    p4-robust pactor-1 parity partial pmc pounce proposed provisional-fallback repeat replica replica reply rig-profile
    rigctld robust rts rx send shared station station-toml stock supported toggle tx UNMEASURED unknown unsupported up us
    VFOA VFOB x27 yaesu read USB LSB PKTUSB PKTLSB CW CWR RTTY PKTFM USB-D DATA-U C 8
    --p1-mail --p2-mail --p3-mail --p4-mail chat finalized remote generic hamlib ftdx10 ft891 ft-891 g90 x6100 x6200 ic7300
    ic-7300 ic705 ic-705 ic7100 ic9700 ft991 ft991a ft710 ft857 ft817 ft818 k3 kx2 kx3 ts590 ts2000 testrig
    '''.split())
