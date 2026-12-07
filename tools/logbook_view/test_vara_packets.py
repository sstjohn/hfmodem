# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from vara_packets import consolidate


def event(name, lo, hi, **fields):
    return {'id':name,'kind':name,'t0':lo,'t1':hi,'status':'classified burst',
            'direction':'tx','origin':'test','detail':'test',**fields}


def test_one_packet_keeps_ptt_scanner_and_classifier_as_evidence():
    got=consolidate([event('tx connect-request-retry',10,12,evidence_type='ptt'),
                     event('CR',10.2,10.2),event('connect-response',10.2,11.9)])
    assert len(got)==1 and got[0]['kind']=='tx connect-request-retry'
    assert {o['kind'] for o in got[0]['observations']}=={'CR','connect-response'}


def test_individual_frames_within_an_over_survive():
    got=consolidate([event('tx DATA over #1',10,18,evidence_type='ptt'),
                     event('DATA over',10.1,17.9,frame_type='data',status='CRC pass'),
                     event('frame1',10.2,13.9,frame_type='data',symbols='one',status='CRC pass'),
                     event('frame2',14.1,17.8,frame_type='data',symbols='two',status='CRC pass')])
    assert [e['id'] for e in got]==['frame1','frame2']
    assert all(e['transmit_label']=='tx DATA over #1' for e in got)
    assert len(got[0]['observations'])==2


def test_adjacent_packets_and_opposite_directions_are_not_merged():
    got=consolidate([event('first',1,2,frame_type='data',status='CRC pass'),
                     event('second',2.1,3,frame_type='data',status='CRC pass'),
                     event('rx',1,2,frame_type='data',status='CRC pass',direction='rx')])
    assert len(got)==3


def test_response_at_transmit_boundary_is_not_hidden_inside_our_request():
    got=consolidate([event('tx connect-request-retry',10,12,evidence_type='ptt'),
                     event('CR',10.2,10.2),
                     event('connect-response',11.9,11.9,direction='rx')])
    assert [e['kind'] for e in got]==['tx connect-request-retry','connect-response']
    assert [o['kind'] for o in got[0]['observations']]==['CR']


def test_payload_bytes_are_lossless_and_keep_frame_boundaries():
    from vara_packets import packet_bytes
    blocks=[packet_bytes(bytes(range(256)), 'decoded frame'), packet_bytes(b'', 'decoded frame')]
    assert bytes.fromhex(blocks[0]['hex'])==bytes(range(256))
    assert [b['length'] for b in blocks]==[256,0]


def test_header_detector_timestamp_is_not_attached_as_a_frame_edge():
    packet=event('body',36,36.81,frame_type='data',status='CRC pass',direction='rx')
    header=event('header',35.86,35.86,status='decoded control',direction='rx',timestamp_only=True)
    got=consolidate([packet,header])
    assert [e['id'] for e in got]==['header','body']
    assert 'observations' not in packet


def test_crc_classifier_cannot_hide_decoded_base_payload():
    from vara_packets import packet_bytes
    got = consolidate([
        event('classification', 1, 5, frame_type='data', status='CRC pass'),
        event('base', 1, 5, frame_type='data', status='CRC pass',
              payloads=[packet_bytes(b'\x00\xffhello', 'VARA decoded body')]),
    ])
    assert len(got) == 1 and got[0]['id'] == 'base'
    assert bytes.fromhex(got[0]['payloads'][0]['hex']) == b'\x00\xffhello'
    assert got[0]['observations'][0]['id'] == 'classification'


import pytest


@pytest.mark.parametrize('overs', [1, 2])
def test_blind_replay_retains_crc_passing_base_bytes(tmp_path, monkeypatch, overs):
    import numpy as np
    from types import SimpleNamespace
    import vara_view as view

    samples = np.zeros(4 * view.FS)
    class Gate:
        def push(self, chunk): return []
        def flush(self): return [(0, samples)]
        def reference(self): return None
    monkeypatch.setattr(view.monitor, 'MonitorGate', Gate)
    monkeypatch.setattr(view.monitor, 'HandshakeScanner',
                        lambda calls: SimpleNamespace(push=lambda chunk: []))
    miss = SimpleNamespace(ok=False, frames=(), level=4)
    monkeypatch.setattr(view.varaofdm, 'decode_burst', lambda *a, **kw: miss)
    monkeypatch.setattr(view.varatone, 'decode_burst', lambda *a, **kw: miss)
    monkeypatch.setattr(view, '_tone_burst', lambda *a: False)
    monkeypatch.setattr(view.monitor, 'classify',
                        lambda *a, **kw: view.monitor.Result('DATA over', '7 bytes', 'CRC ok'))
    monkeypatch.setattr(view.monitor.RX, 'detect_overs',
                        lambda x: [(i * len(x) // overs, (i + 1) * len(x) // overs) for i in range(overs)])
    raw = b'\x00\xffhello'
    monkeypatch.setattr(view.phy, 'decode_level',
                        lambda *a, **kw: SimpleNamespace(level=4, frames=(raw,)))
    events = view.replay(samples, 2300, ['N0CALL', 'N1TEST'], tmp_path,
                         progress=lambda *a, **kw: None)
    assert len(events) == overs and all(e['kind'] == 'Base data L4' for e in events)
    assert sum(len(e['payloads']) for e in events) == overs
    assert events[0]['status'] == 'CRC pass'
    assert bytes.fromhex(events[0]['payloads'][0]['hex']) == raw
    assert 'energy-gate window' in events[0]['timing_precision']


@pytest.mark.parametrize('width', [500, 2300, 2750])
def test_base_receiver_runs_without_a_legacy_classifier_verdict(tmp_path, monkeypatch, width):
    import numpy as np
    from types import SimpleNamespace
    import vara_view as view
    samples=np.pad(view.phy.render(b'base evidence'.ljust(view.phy.payload_size(str(width)),b'\0'),0,bw=str(width)),(view.FS//4,view.FS//4))
    class Gate:
        def push(self, chunk): return []
        def flush(self): return [(0,samples)]
        def reference(self): return None
    monkeypatch.setattr(view.monitor,'MonitorGate',Gate)
    monkeypatch.setattr(view.monitor,'HandshakeScanner',lambda calls: SimpleNamespace(push=lambda chunk: []))
    # A legacy classifier miss must not prevent a current base receiver read.
    monkeypatch.setattr(view.monitor,'classify',lambda *a,**k: view.monitor.Result('unknown','',''))
    got=view.replay(samples,width,['N0CALL','N1TEST'],tmp_path,progress=lambda *a,**k:None)
    assert got and all(e['status']=='CRC pass' and e['bandwidth_hz']==width for e in got)
    assert all(e['identity_verified'] and e['stage']=='base' for e in got)


def test_alternate_width_requires_verified_bytes(tmp_path, monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    import vara_view as view
    samples=np.zeros(4*view.FS)
    class Gate:
        def push(self,chunk): return []
        def flush(self): return [(0,samples)]
        def reference(self): return None
    monkeypatch.setattr(view.monitor,'MonitorGate',Gate)
    monkeypatch.setattr(view.monitor,'HandshakeScanner',lambda calls: SimpleNamespace(push=lambda chunk: []))
    miss=SimpleNamespace(ok=False,frames=(),level=4)
    monkeypatch.setattr(view.varaofdm,'decode_burst',lambda *a,**k:miss)
    monkeypatch.setattr(view.varatone,'decode_burst',lambda *a,**k:miss)
    monkeypatch.setattr(view,'_tone_burst',lambda *a:False)
    monkeypatch.setattr(view.monitor.RX,'detect_overs',lambda x:[])
    trials=[]
    def read(audio,bw,level):
        trials.append(bw)
        return SimpleNamespace(level=3,frames=(b'checked body',)) if bw=='2750' else None
    monkeypatch.setattr(view.phy,'decode_level',read)
    got=view.replay(samples,500,['N0CALL','N1TEST'],tmp_path,progress=lambda *a,**k:None)
    assert trials==['500','2300','2750']
    assert len(got)==1 and got[0]['kind']=='Base data L3'
    assert got[0]['bandwidth_hz']==2750 and got[0]['status']=='CRC pass'


def test_link_setup_body_is_never_exported_as_application_data():
    from vara_packets import vara_payloads,packet_bytes
    e=dict(kind='Base link-setup L4',stage='base',status='CRC pass',
           payloads=[packet_bytes(b'checked setup body','VARA decoded body',frame_family='link-setup')])
    vara_payloads([e],'N0CALL')
    block=e['payloads'][0]
    assert block['hex']==b'checked setup body'.hex()
    assert block['payload_hex'] is None and block['payload_length'] is None
    assert block['layer']=='VARA decoded body'


def test_secondary_base_setup_preserves_the_complete_body_without_stage():
    from vara_packets import vara_payloads,packet_bytes
    body=b'complete checked setup body'
    row=dict(kind='Base link-setup L4',status='CRC pass',
             payloads=[packet_bytes(body,'VARA decoded body',frame_family='link-setup')])
    event=dict(kind='Base data L4',status='CRC pass',views={'other':{'decoded':[row]}})
    vara_payloads([event],'N0CALL')
    assert row['payloads'][0]['layer']=='VARA decoded body'
    assert row['payloads'][0]['payload_hex'] is None
    assert row['payloads'][0]['hex']==body.hex()
