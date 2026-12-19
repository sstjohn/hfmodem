# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""12-17 IRS adaptation: recorded opportunities, CRCs and armed answer slots.

WS8EOC-40's supplied copy has no local RX audio for the terminal interval.
Its replay uses transcript CRC outcomes, never invented post-CS5 peer traffic.
The two controls reuse P3EFF1's real recorded-input/CRC/RadioTx harness.
"""
import json
from pathlib import Path

import pytest

from hfmodem.shrike import arq, onair, p3frame, rxfront, spec
from hfmodem.shrike.p3trial import ReplyClock
from hfmodem.tests.shrike.onair_support import _Bench, _Rig, _Session
from hfmodem.tests.shrike.test_p3_eff1_1217 import PINS, replay
from hfmodem.tests.shrike.test_v27_arq_emission_opportunity import linked, packet

if not Path(__file__).with_name('fixtures').joinpath('p3-irs-1217.json').exists():
    pytest.skip('p3-irs-1217.json is not in this tree', allow_module_level=True)
CASE = json.loads(Path(__file__).with_name('fixtures').joinpath('p3-irs-1217.json').read_text())


def finish(a, *, good=False, phase=None, ticks=1, source=None, occupied=False):
    token = a.begin_receive_opportunity()
    op = a._receive_opportunity
    op.packet_phase, op.elapsed_ticks, op.crc = phase, ticks, good
    op.occupied = occupied
    a.qualify_peer(token, a._link_generation, source or ('current CRC' if good else None))
    a.finish_receive_opportunity(token)
    return op


def terminal_replay(tmp_path, threshold):
    s = _Session(role=arq.IRS)
    a, r = s.host.arq, s.rx
    a.cfg.speed_up, a.cfg.repeat_gear = 'hold', 0
    a.cfg.p3_max_down = threshold
    a.cfg.long_cycle = a.cycle_long = True
    a._receive_opportunity_serial = 166
    a._rx_seen, a._expected_seq = True, 0
    a._p3_rx_sl = a._sl = 2
    first = CASE['tail'][0]
    phase = first['row'] - p3frame.DATA_OFFSET * rxfront.SPS
    g = onair._MasterGrid(first['answer'] - first['slot']*60000,
        60000, 1920, packet_n=46080, cs_n=5760, d_max_n=6240)
    g.protocol, g.sending = spec.Protocol.PACTOR3, False
    g.regear(True)
    g.keyed_slot = first['slot'] - 3
    g.note_p3_packet(phase, 154320, 180000, identity=(False, 2, 0, b'recorded'))
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, settle=.04,
                       record_audio=False)
    tx.attach(s.host)
    s.host.peer = tx
    tx.sessrx, tx.defer_p3_cs, tx.p3_follow_offset = r, True, 'none'
    tx.p3_control_waveform, tx.p3_control_stagger = 'current', 'lead-5'
    tx.reply_clock = ReplyClock(entry_phase=phase, pulse_epoch=phase)
    bench = tx.live = _Bench(seconds=0, holdback=916)
    bench.limit = CASE['tail'][-1]['answer'] + onair.FS
    bench.LAT = bench._lat = 756
    bench.tx_latency_n, bench.geometry_n = 336, 0
    results = []
    for pin in CASE['tail']:
        g.anchor = pin['answer'] - pin['slot']*60000
        tx.aim(g, pin['slot'])
        g.p3_interval(True, pin['slot'])
        bench.now = bench.pos = pin['end'] - 4800
        tx.arm_p3_reply()
        assert tx._p3_armed is not None
        aimed = tx.key_instant(g, pin['slot'])
        bench.now = bench.pos = pin['end']
        token = a.begin_receive_opportunity()
        op = a._receive_opportunity
        op.packet_phase = pin['row']/onair.FS
        op.cycle_ticks = 3
        if pin['opportunity'] == 167:
            a.on_rx_packet(2, bytes.fromhex(CASE['last']['payload']), 0x20, True,
                          protocol=spec.Protocol.PACTOR3, cycle_long=True,
                          packet_phase=pin['row']/onair.FS)
        a.qualify_peer(token, a._link_generation,
                       'current CRC' if op.crc else None)
        a.settle_peer_presence(elapsed_ticks=3)
        s.host.tick(elapsed_ticks=3, cycle_ticks=3)
        tx.emit_pending_cs()
        a.finish_receive_opportunity(token)
        results.append(dict(opportunity=token, errors=a._p3_rx_errors,
            word=tx._p3_emitted_cs, slot=tx.slots_used[-1], refused=tx.refused,
            audio=tx.tx_audio_start, aimed=aimed, recorded=pin['answer']))
    return a, results


@pytest.mark.parametrize('threshold,opportunity,line', [(5,172,7396),(6,173,7430)])
def test_ws8eoc40_terminal_fade_keys_cs5_on_maxdown(tmp_path, threshold, opportunity, line):
    a, rows = terminal_replay(tmp_path, threshold)
    assert [r['errors'] for r in rows] == list(range(15))
    first = next(r for r in rows if r['word'] == arq.CS_NAK)
    assert first['opportunity'] == opportunity
    assert next(p['line'] for p in CASE['tail'] if p['opportunity']==opportunity) == line
    assert all(r['word'] == (arq.CS_ACK if r['errors'] < threshold else arq.CS_NAK) for r in rows)
    assert all(not r['refused'] and r['audio']==r['aimed']==r['recorded'] for r in rows)
    assert a._p3_irs.down.origin == 2 and a._p3_irs.down.target == 1
    assert a.rx_seq == 0 and a._expected_seq == 1
    (tmp_path/f'ws8eoc40-maxdown-{threshold}.json').write_text(json.dumps(rows,indent=2))


@pytest.mark.parametrize('outcome', ['silent','carrier','header','bad-crc','free-running'])
@pytest.mark.parametrize('threshold', [5,6])
def test_all_failed_data_opportunities_feed_one_count(outcome, threshold):
    a, io = linked(repeat_gear=0)
    a._p3_rx_sl = 2
    a.cfg.p3_max_down = threshold
    for n in range(1, threshold+1):
        token=a.begin_receive_opportunity()
        op=a._receive_opportunity
        if outcome=='bad-crc':
            for _ in range(8):
                a.on_rx_packet(2,b'bad',1,False,protocol=spec.Protocol.PACTOR3)
        op.carrier=outcome=='carrier'
        a.qualify_peer(token,a._link_generation,'tracked SL2 header' if outcome=='header' else None)
        a.settle_peer_presence(elapsed_ticks=1)
        assert a._p3_error_reply(count=False)==(arq.CS_NAK if n==threshold else arq.CS_REQUEST)
        a.finish_receive_opportunity(token)
        assert a._p3_rx_errors==n


def test_skipped_long_cycles_count_once_each_not_per_short_tick():
    a, io = linked(repeat_gear=0)
    a.cycle_long=True
    a._p3_rx_sl=2
    finish(a,ticks=9)
    assert a._p3_rx_errors==3
    for _ in range(7):
        assert a._p3_error_reply(count=False)==arq.CS_REQUEST
    assert a._p3_rx_errors==3


def test_previous_crc_repairs_its_cycle_and_does_not_clear_current_failure():
    a, io = linked(repeat_gear=0)
    a._p3_rx_sl=2
    finish(a,phase=10.)
    finish(a,phase=11.25)
    token=a.begin_receive_opportunity()
    op=a._receive_opportunity
    op.packet_phase=12.5
    a.on_rx_packet(2,b'late',1,True,protocol=spec.Protocol.PACTOR3,packet_phase=11.25)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors==1
    assert [r.crc for r in a._p3_irs.receptions]==[False,True,False]


def test_duplicate_crc_resets_failure_run_without_adding_clean_progress():
    a, io = linked(repeat_gear=0)
    packet(a)
    for _ in range(5): finish(a)
    before=a.rx_progress
    packet(a)
    assert a._p3_rx_errors==0 and a.rx_progress==before
    assert a._clean_run==0


def test_expired_cs4_needs_fresh_clean_run_even_without_a_high_candidate():
    a, io = linked(repeat_gear=0)
    a.cfg.p3_speed_up_after=2
    for seq in (0,1): packet(a,seq);io.emit()
    req=a._p3_irs.request
    assert req.emitted and (req.origin,req.counter)==(3,1)
    for _ in range(req.remaining): finish(a)
    assert a._p3_irs.request is None and a._p3_cs4_failures==1
    for _ in range(8): packet(a,1);io.emit();assert io.emissions[-1]!=arq.CS_SPEED_UP
    for seq in (2,3): packet(a,seq);io.emit()
    assert io.emissions[-2:]==[arq.CS_ACK,arq.CS_SPEED_UP]
    assert a._p3_cs4_failures==1
    packet(a,0)  # old level still cannot clear acquisition history
    assert a._p3_cs4_failures==1
    a.on_rx_packet(4,b'higher',1,True,protocol=spec.Protocol.PACTOR3)
    assert a._p3_cs4_failures==0 and a._p3_irs.request is None


def test_structural_presence_cannot_erase_decode_silence():
    a, io=linked(repeat_gear=0)
    a._silent_cycles=7
    token=a.begin_receive_opportunity()
    a._receive_opportunity.silence_pending=True
    a.qualify_peer(token,a._link_generation,'tracked SL3 long header')
    a.finish_receive_opportunity(token)
    assert a._silent_cycles==8 and a._p3_rx_errors==1


@pytest.mark.parametrize('name',['k4msu','ws8eoc'])
def test_good_recorded_controls_keep_crc_and_own_slot_gains(name,tmp_path,monkeypatch,capsys):
    rows=[]
    for pin in PINS[name]['rows']:
        got=replay(onair,name,pin,tmp_path,monkeypatch,opportunity=True)
        assert got['errors']==(0 if got['accepted'] else 1)
        assert got['word']!=arq.CS_NAK
        assert got['slots']==[pin['slot']] and not got['refused']
        assert got['audio']==pin['answer']
        rows.append(got)
    assert sum(r['accepted'] for r in rows)>=(17 if name=='k4msu' else 16)
    (tmp_path/f'{name}-irs-current-replay.json').write_text(json.dumps(rows,indent=2))
    capsys.readouterr()


def test_late_local_decode_restores_channel_evidence_without_crediting_duplicates():
    a,io=linked(repeat_gear=0)
    a.cfg.p3_speed_up_after=3
    a._p3_rx_sl=2
    finish(a,phase=10.)
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=11.25
    a.on_rx_packet(2,b'late good',0,True,protocol=spec.Protocol.PACTOR3,packet_phase=10.)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=12.5
    a.on_rx_packet(2,b'next late good',1,True,protocol=spec.Protocol.PACTOR3,packet_phase=11.25)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors==1
    # The next reader repairs the third opportunity with an old counter.
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=13.75
    a.on_rx_packet(2,b'next late good',1,True,protocol=spec.Protocol.PACTOR3,packet_phase=12.5)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    # Two new CRC-valid fields are retained as channel evidence; the duplicate
    # supplies no third credit. It is still the current unread cycle's failure.
    assert a._clean_run==2
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors==1


def test_auto_opening_uses_sustained_channel_evidence_and_own_slot(tmp_path):
    from hfmodem.tests.shrike.p3_reply_support import receiving,arm_reply,emit_reply
    s,tx,live,g=receiving(tmp_path)
    a=s.host.arq
    a.cfg.speed_up='auto'
    a.cfg.p3_speed_up_after=1000
    a.cfg.repeat_gear=0
    # Two loaded, CRC-valid SL2 DATA fields qualify the next turn; no forced
    # SL4/SL5 opening follows a remembered nominal speed.
    for seq in (1,2):
        a.on_rx_packet(2,b'channel evidence',seq,True,protocol=spec.Protocol.PACTOR3)
    assert a._p3_irs.qualified_level==2
    a._take_link()
    tx.aim(g,4)
    phase=(g.boundary(4)-round(.9*onair.FS))/onair.FS
    # Use the existing copy-scoped opening selector's actual answer scope.
    phase=(g.anchor+4*g.slot_n-tx.p3_answer_n+tx._p3_control_lead(arq.CS_ACK))/onair.FS
    a.on_rx_packet(1,b'RMS',0,True,breakin=True,protocol=spec.Protocol.PACTOR3,
                   packet_phase=phase)
    arm_reply(tx,live,g,4)
    assert emit_reply(tx,live)==arq.CS_SPEED_UP
    assert a._p3_irs.request.opening and a._p3_irs.opening_level==3
    # stock reference facts section 5.5 has a separate two-failure high-opening rule.
    a.cfg.p3_max_down=5
    words=[]
    for slot in range(5,12):
        arm_reply(tx,live,g,slot)
        token=a.begin_receive_opportunity()
        a.qualify_peer(token,a._link_generation,None)
        a.settle_peer_presence(elapsed_ticks=1)
        words.append(emit_reply(tx,live))
        a.finish_receive_opportunity(token)
    assert words[:2]==[arq.CS_SPEED_UP,arq.CS_ACK]
    assert words[2:]==[arq.CS_ACK]*4+[arq.CS_NAK]
    assert (a._p3_irs.down.origin,a._p3_irs.down.target)==(2,1)


def test_ws8eoc40_recorded_body_never_recycles_an_unconfirmed_request(tmp_path):
    a,io=linked(repeat_gear=0)
    a.cfg.p3_speed_up_after=2
    a.cfg.max_retries=1000
    a.cfg.long_cycle=True
    a._receive_opportunity_serial=92
    asks=[]
    failed=0
    phase=0.
    for step in CASE['timeline']:
        token=a.begin_receive_opportunity()
        op=a._receive_opportunity
        op.cycle_ticks=3
        if step['frames']:
            phase=step['frames'][-1]['row']/onair.FS
            if step['source']=='previous CRC': phase+=3.75
        else: phase+=3.75
        op.packet_phase=phase
        for f in step['frames']:
            if f['line'] < 4004:
                continue
            before,req=a._clean_run,a._p3_irs.request
            new=not a._rx_seen or f['status']&3!=a.rx_seq
            a.on_rx_packet(f['sl'],bytes.fromhex(f['payload']),f['status'],True,
                protocol=spec.Protocol.PACTOR3,cycle_long=f['long'],packet_phase=f['row']/onair.FS)
            if io.pending==arq.CS_SPEED_UP:
                assert req is None and new
                assert before+1 >= 2*2**min(3,max(0,a._p3_cs4_failures-1))
        a.qualify_peer(token,a._link_generation,
                       step['source'] if step['source']!='unsupported' else None)
        a.settle_peer_presence(elapsed_ticks=3)
        failed=max(failed,a._p3_cs4_failures)
        if io.pending==arq.CS_SPEED_UP:
            asks.append((token,a._p3_cs4_failures,a.rx_seq))
        io.emit()
        a.finish_receive_opportunity(token)
    assert failed>=1 and len(asks)>=2, (asks,a.state,a.role,io.logs[-20:])
    assert len(asks)<len(CASE['cs4_slots'])
    (tmp_path/'ws8eoc40-body-policy.json').write_text(json.dumps(
        dict(requests=asks,failed_acquisitions=failed,recorded_requests=CASE['cs4_slots']),indent=2))


def test_late_crc_can_repair_one_of_the_skipped_long_cycles():
    a,io=linked(repeat_gear=0)
    a.cycle_long=True
    a._p3_rx_sl=2
    finish(a,phase=17.5,ticks=9)
    assert [round(r.phase*onair.FS) for r in a._p3_irs.receptions]==[480000,660000,840000]
    assert a._p3_rx_errors==3
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=21.25
    a.on_rx_packet(2,b'late skipped',1,True,protocol=spec.Protocol.PACTOR3,
                   packet_phase=13.75,cycle_long=True)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors==2


def test_held_cs4_after_expiry_cannot_create_another_acquisition():
    a,io=linked(repeat_gear=0)
    a.cfg.p3_speed_up_after=1
    packet(a);io.emit()
    for _ in range(3): finish(a)
    assert a._p3_irs.request is None and a._p3_cs4_failures==1
    for _ in range(9): a.on_cs_emitted(arq.CS_SPEED_UP)
    assert a._p3_irs.request is None and a._p3_cs4_failures==1


def test_cs4_opening_reads_short_sl3_in_time_without_experimental_flag(monkeypatch):
    from hfmodem.tests.shrike.test_p3_irs_sl3_ack_1003 import crop,receiver,budget,stage_sl3
    audio,p=crop(201)
    s=receiver(p['row'])
    a,r=s.host.arq,s.rx
    r.p3_wideband_prekey=False
    a._p3_rx_sl=1
    s.host._p3_answering_changeover=True
    a.on_cs_emitted(arq.CS_SPEED_UP)
    s.host._p3_answering_changeover=False
    r.note_p3_speedup_emitted(1,3)
    assert r.wideband_prekey_active() and r.sl3_prekey_expected()
    spent,trace=budget(s,monkeypatch,18.)
    stage_sl3(s,audio,p['origin'])
    onair._scan_frame(r,audio,p['origin'],tracked_only=True)
    ev,=s.packets
    assert ev.packet[:2]==(3,0x23) and ev.packet[3]
    assert trace==['wideband_packet_at'] and spent[0]+6<=18.
    assert a._p3_irs.request is None and a._p3_cs4_failures==0


def test_unconfirmed_local_turn_does_not_forgive_peer_receive_failures():
    a,io=linked(repeat_gear=0)
    a.cfg.p3_max_down=5
    a._p3_rx_sl=2
    for _ in range(4): finish(a)
    a._take_link()
    a._resume_peer_stint()
    assert a._p3_rx_errors==4
    finish(a)
    assert a._p3_error_reply(count=False)==arq.CS_NAK


def test_old_high_crc_does_not_replace_a_later_confirmed_lower_level():
    a,io=linked(repeat_gear=0)
    a._p3_rx_sl=2
    finish(a,phase=10.)
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=11.25
    a.on_rx_packet(2,b'later lower',1,True,protocol=spec.Protocol.PACTOR3,packet_phase=11.25)
    a.qualify_peer(token,a._link_generation,'current CRC')
    a.finish_receive_opportunity(token)
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=12.5
    a.on_rx_packet(3,b'earlier higher',0,True,protocol=spec.Protocol.PACTOR3,packet_phase=10.)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors==1 and a._p3_rx_sl==2


def test_expired_cs4_releases_held_word_even_under_repeat_policy(tmp_path):
    from hfmodem.tests.shrike.p3_reply_support import receiving,arm_reply,emit_reply
    s,tx,live,g=receiving(tmp_path)
    a=s.host.arq
    a.cfg.speed_up='auto'
    a.cfg.p3_speed_up_after=1
    a.cfg.p3_unread_after_gear='repeat'
    arm_reply(tx,live,g,2)
    a.on_rx_packet(1,b'loaded',1,True,protocol=spec.Protocol.PACTOR3)
    assert emit_reply(tx,live)==arq.CS_SPEED_UP
    words=[]
    for slot in range(3,9):
        token=a.begin_receive_opportunity()
        a.qualify_peer(token,a._link_generation,None)
        a.settle_peer_presence(elapsed_ticks=1)
        arm_reply(tx,live,g,slot)
        words.append(emit_reply(tx,live))
        a.finish_receive_opportunity(token)
    assert words[0]==arq.CS_SPEED_UP
    assert arq.CS_SPEED_UP not in words[1:]
    assert words[-1]==arq.CS_NAK and a._p3_rx_errors==6
    assert a._p3_cs4_failures==1


def test_crc_before_regrid_repairs_the_crossed_cycle_not_the_new_reply():
    a,io=linked(repeat_gear=0)
    a.cycle_long=True
    token=a.begin_receive_opportunity()
    op=a._receive_opportunity
    op.packet_phase=10.
    a.on_rx_packet(2,b'recovered before slot moved',1,True,
        protocol=spec.Protocol.PACTOR3,packet_phase=10.,cycle_long=True)
    # The driver recovered a later answer slot after this decode.
    op.packet_phase,op.current_crc,op.elapsed_ticks=13.75,False,6
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    assert [round(r.phase*onair.FS) for r in a._p3_irs.receptions]==[480000,660000]
    assert [r.crc for r in a._p3_irs.receptions]==[True,False]
    assert a._p3_rx_errors==1


def test_nominal_gear_changes_and_control_emission_cannot_clear_failures():
    a,io=linked(repeat_gear=0)
    a._p3_rx_sl=2
    for _ in range(4): finish(a)
    for level,word in [(3,arq.CS_SPEED_UP),(1,arq.CS_ACK),(2,arq.CS_NAK)]:
        a.speed_level=level
        a.on_cs_emitted(word)
        assert a._p3_rx_errors==4


def test_direct_cycle_callers_share_skipped_accounting_and_bounded_trial():
    a,io=linked(repeat_gear=0)
    a.cycle_long=True
    a._p3_rx_sl=2
    a.on_cs_emitted(arq.CS_SPEED_UP)
    a._rx_this_cycle=False
    a.on_cycle(elapsed_ticks=9,cycle_ticks=3)
    assert a._p3_rx_errors==3
    assert a._p3_irs.request is None and a._p3_cs4_failures==1
    a.on_cycle(elapsed_ticks=6,cycle_ticks=3)
    assert a._p3_rx_errors==5


def test_retaining_bounded_crc_history_does_not_cap_the_failure_count():
    a,io=linked(repeat_gear=0)
    for _ in range(200): a._p3_error_reply(2)
    assert len(a._p3_irs.receptions)==128 and a._p3_rx_errors==200
    a.on_rx_packet(2,b'valid',1,True,protocol=spec.Protocol.PACTOR3)
    assert a._p3_rx_errors==0
    a._p3_error_reply(2)
    assert a._p3_rx_errors==1


def test_old_level_data_settles_an_unconfirmed_high_opening():
    a,io=linked(repeat_gear=0)
    io._p3_answering_changeover=True
    a.on_cs_emitted(arq.CS_SPEED_UP)
    io._p3_answering_changeover=False
    a.on_rx_packet(1,b'old level DATA',1,True,protocol=spec.Protocol.PACTOR3)
    assert a._p3_irs.opening_level is None and a._p3_irs.request is None
    assert a._p3_cs4_failures==1 and a._p3_rx_errors==0


def test_crc_valid_repeated_changeover_is_not_successful_expected_data():
    a,io=linked(repeat_gear=0)
    a._p3_rx_sl=2
    finish(a)
    token=a.begin_receive_opportunity()
    a.on_rx_packet(1,b'RMS',0,True,breakin=True,protocol=spec.Protocol.PACTOR3)
    a.qualify_peer(token,a._link_generation,'current CRC')
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors==2 and a._silent_cycles==0


def test_structural_presence_preserves_a_shorter_explicit_error_limit():
    a,io=linked(repeat_gear=0)
    a.cfg.host_error_limit=3
    for _ in range(3):
        token=a.begin_receive_opportunity()
        a.qualify_peer(token,a._link_generation,'tracked SL2 long header')
        a.on_cycle()
        a.finish_receive_opportunity(token)
    assert a._host_air_errors==3 and a._silent_cycles==3 and a._qrt_pending


@pytest.mark.parametrize('name',['k4msu','ws8eoc'])
def test_recorded_channel_evidence_qualifies_the_next_cs4_opening(name,tmp_path,monkeypatch,capsys):
    from hfmodem.tests.shrike.p3_reply_support import receiving,arm_reply,emit_reply
    pins=PINS[name]['rows']
    pair=next((x,y) for x,y in zip(pins,pins[1:])
              if x['sl']==y['sl'] and ((y['status']-x['status'])&3)==1)
    fields=[]
    for pin in pair:
        got=replay(onair,name,pin,tmp_path,monkeypatch,opportunity=True)
        assert got['accepted'] and got['errors']==0 and not got['refused']
        fields.append(got['packet'])
    s,tx,live,g=receiving(tmp_path)
    a=s.host.arq
    a._reset_rx_seq()
    a.cfg.speed_up='auto'
    a.cfg.p3_speed_up_after=1000
    a.cfg.repeat_gear=0
    for sl,status,payload in fields:
        a.on_rx_packet(sl,bytes.fromhex(payload),status,True,
                       protocol=spec.Protocol.PACTOR3,cycle_long=True)
    assert a._p3_irs.qualified_level>=2
    a._take_link()
    tx.aim(g,4)
    phase=(g.anchor+4*g.slot_n-tx.p3_answer_n+tx._p3_control_lead(arq.CS_ACK))/onair.FS
    a.on_rx_packet(1,b'RMS',0,True,breakin=True,protocol=spec.Protocol.PACTOR3,
                   packet_phase=phase)
    arm_reply(tx,live,g,4)
    assert emit_reply(tx,live)==arq.CS_SPEED_UP
    assert a._p3_irs.request.opening and s.rx._p3_expected()==(1,3)
    capsys.readouterr()


def test_cs5_changeover_grant_is_not_an_ordinary_down_request():
    a,io=linked(repeat_gear=0)
    for _ in range(a.cfg.p3_max_down): finish(a)
    io._p3_answering_changeover=True
    a.on_cs_emitted(arq.CS_NAK)
    assert a._p3_irs.down is None and a._p3_rx_errors==a.cfg.p3_max_down


def test_crc_predating_the_emitted_request_cannot_confirm_it_or_clear_backoff():
    a,io=linked(repeat_gear=0)
    a.cfg.p3_speed_up_after=1
    a._p3_rx_sl=1
    finish(a,phase=10.)
    def receive(phase,seq):
        token=a.begin_receive_opportunity()
        a._receive_opportunity.packet_phase=phase
        a.on_rx_packet(1,b'fresh',seq,True,protocol=spec.Protocol.PACTOR3,packet_phase=phase)
        a.qualify_peer(token,a._link_generation,'current CRC')
        io.emit()
        a.finish_receive_opportunity(token)
    receive(11.25,0)
    for phase in (12.5,13.75,15.): finish(a,phase=phase)
    assert a._p3_cs4_failures==1
    a.cfg.p3_speed_up_after=2
    receive(16.25,1)
    receive(17.5,2)
    request=a._p3_irs.request
    assert request is not None and request.phase==17.5
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=18.75
    a.on_rx_packet(2,b'old higher',0,True,protocol=spec.Protocol.PACTOR3,packet_phase=10.)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    assert a._p3_irs.request is request and a._p3_cs4_failures==1
    assert a._p3_rx_errors==1


def test_first_higher_crc_after_request_expiry_is_acked_before_a_cycle_change():
    a,io=linked(repeat_gear=0)
    a.cycle_long=True
    a._p3_rx_sl=1
    a.on_cs_emitted(arq.CS_SPEED_UP)
    for _ in range(3): finish(a,ticks=3)
    assert a._p3_irs.request is None and a._p3_cs4_failures==1
    a.on_rx_packet(2,b'confirmed higher',1,True,protocol=spec.Protocol.PACTOR3,cycle_long=True)
    assert io.pending==arq.CS_REQUEST and a.cycle_request is None
    assert a._p3_cs4_failures==0 and a.cycle_long
    a.on_rx_packet(2,b'next higher',2,True,protocol=spec.Protocol.PACTOR3,cycle_long=True)
    assert io.pending==arq.CS_CYCLE_TOG


@pytest.mark.parametrize('trial',[False,True])
def test_historical_crc_after_current_data_keeps_the_current_level_and_trial(trial):
    a,io=linked(repeat_gear=0)
    a.cfg.speed_up='hold'
    a._p3_rx_sl=2
    finish(a,phase=8.75)
    if trial:
        token=a.begin_receive_opportunity()
        a._receive_opportunity.packet_phase=10.
        a.on_rx_packet(2,b'origin',0,True,protocol=spec.Protocol.PACTOR3,packet_phase=10.)
        a.qualify_peer(token,a._link_generation,'current CRC')
        a.on_cs_emitted(arq.CS_SPEED_UP)
        a.finish_receive_opportunity(token)
    request=a._p3_irs.request
    token=a.begin_receive_opportunity()
    a._receive_opportunity.packet_phase=11.25
    a.on_rx_packet(2,b'current',1,True,protocol=spec.Protocol.PACTOR3,packet_phase=11.25)
    a.on_rx_packet(3,b'historical',0,True,protocol=spec.Protocol.PACTOR3,packet_phase=8.75)
    a.qualify_peer(token,a._link_generation,'previous CRC')
    a.finish_receive_opportunity(token)
    assert a._p3_rx_errors==0 and a._p3_rx_sl==2
    assert a._p3_irs.receptions[-1].level==2
    assert a._p3_irs.request is request
