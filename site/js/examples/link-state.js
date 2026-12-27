// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
let waveforms={};
export function setWaveforms(catalog){waveforms=catalog;}
export function listenSources(manifest){return (manifest.sources||[{id:'rx',kind:manifest.recording.kind,url:manifest.recording.url,offset_s:0}]).filter(s=>s.url&&s.offset_s!==null);}
export function waveformRows(protocol,bw){return Object.values(waveforms).filter(r=>protocol==='VARA'?r.protocol==='VARA'&&r.bandwidth_hz===bw:r.protocol.startsWith(protocol)).sort((a,b)=>a.protocol.localeCompare(b.protocol)||a.level-b.level);}
// Replay evidence only: no future events, no inferred delivery or negotiated rate.
const good = e => (e.identity_provenance==='live log'&&e.identity_verified===true)||/^(CRC pass|decoded control|logged PTT)/.test(e.status || '');
const localTx = e => (e.identity_provenance==='live log'&&e.direction==='tx') || e.evidence_type==='ptt' || !!e.transmit_label || e.tx_confirmed===true;
const txStart = e => e.burst_t0 ?? e.t0;
const txEnd = e => e.burst_t1 ?? e.t1;
const text = e => [e.kind,e.transmit_label].filter(Boolean).join(' ');
export function radioMode(e, protocol, bw=null) {
  if (!e) return 'Not observed';
  if(e.waveform)return `${e.protocol} · ${e.waveform}`;
  if(e.burst)return ['ARDOP Burst',e.modulation,e.carrier_count?`${e.carrier_count} carrier${e.carrier_count===1?'':'s'}`:'',e.burst.width_hz?`${e.burst.width_hz} Hz`:'',e.burst.speed_bps?`${e.burst.speed_bps} bit/s`:''].filter(Boolean).join(' · ');
  if(e.tx_waveform?.modulation)e={...e,...e.tx_waveform};
  const s=text(e);
  const p=e.protocol||(/^P3 /.test(s)?'PACTOR-3':/^P2 /.test(s)?'PACTOR-2':/^P4 /.test(s)?'PACTOR-4':protocol);
  const level=e.level ?? Number(s.match(/(?:SL|L)(\d+)/)?.[1]||0);
  const row=waveforms[`${p}:${p==='VARA'?(e.bandwidth_hz||bw):0}:${level}`];
  if(row&&good(e)){return `${p} · ${p==='VARA'?'L':'SL'}${level} · ${row.family} · ${row.modulation} · ${row.carrier_count} carriers · ${Number(row.symbol_rate.toFixed(2))} Bd/carrier`;}
  if(localTx(e)&&e.modulation)return `${p}${e.level!=null?` · ${p==='VARA'?'L':'SL'}${e.level}`:''} · ${e.modulation}${e.carrier_count?` · ${e.carrier_count} carrier${e.carrier_count===1?'':'s'}`:''}${e.symbol_rate?` · ${e.symbol_rate} Bd/carrier`:''} · transmitter record`;
  if(p==='ARDOP')return `ARDOP${e.status==='header candidate'?' · candidate':''} · ${e.modulation||e.stage||s}${e.carrier_count?` · ${e.carrier_count} carrier${e.carrier_count===1?'':'s'}`:''}${e.symbol_rate?` · ${e.symbol_rate} Bd/carrier`:''}`;
  if(p==='PACTOR-4' && e.stage)return `PACTOR-4 · ${e.stage}`;
  if((e.status||'').startsWith('control pattern matched'))return `${p} · control`;
  if (!good(e)) return localTx(e)?'Local TX · waveform not decoded':'Unconfirmed signal';
  if (/P3 SL|PACTOR-3/.test(s+' '+p) && e.level != null)
    return `PACTOR-3 · SL${e.level} · ${e.stage?.includes('BPSK')?'DBPSK':'DQPSK'}${e.carrier_hz?.length?` · ${e.carrier_hz.length} carriers`:''} · 100 Bd/carrier`;
  if (/P2 SL/.test(s) && e.level != null)
    return `PACTOR-2 · SL${e.level} · ${['DBPSK','DQPSK','8-DPSK','16-DPSK'][e.level-1] || 'DPSK'} · 2 carriers · 100 Bd/carrier`;
  if (/P1 \d+ Bd/.test(s)) return `PACTOR-1 · ${s.match(/\d+ Bd/)[0]} · FSK`;
  if (/Robust answer|robust call|PACTOR-1.*(connect|CS)|connect->/.test(s)) return 'PACTOR-1 · FSK control';
  if (protocol==='VARA') {
    if (e.stage) return `VARA${e.level!=null?` · L${e.level}`:''} · ${e.stage}`;
    if (/Base.*L\d+/.test(s)) return `VARA · ${s.match(/L\d+/)[0]} · index modulation`;
    return 'VARA · control';
  }
  return `${p} · control`;
}
function transition(e, protocol) {
  if (!good(e)) return null;
  const s=text(e);
  if(protocol==='ARDOP' && /ConReq/.test(s))return ['Calling',1];
  if(protocol==='ARDOP' && /ConAck/.test(s))return [e.direction==='rx'&&!localTx(e)?'Peer answered · negotiating':'Local connection acknowledgement',2];
  if (/disconnect|link.closed|closing link/i.test(s)) return ['Disconnect observed',0];
  if (/ENTRY/i.test(s)) return ['PACTOR-3 entry attempts',3];
  if (/Robust answer/.test(s)) return ['Peer answered · negotiating',2];
  if (/connect-response/.test(s)) return ['Peer answered · negotiating',2];
  if (/connected-ack/.test(s)) return ['Link acknowledgement observed',4];
  if (/link-setup/.test(s)) return ['Link setup',3];
  if (/connect->|connect.request|\bCR\b|robust call/.test(s)) return ['Calling',1];
  if (e.frame_type==='data' && e.status.startsWith('CRC pass')) return ['Data frames observed',4];
  return null;
}
// A Burst link says in every frame whose turn it is, so its state follows from the last one on the air.
export function stations(manifest={}) {
  const called=manifest.called||manifest.call||'the other station',caller=manifest.caller||'the local station';
  return manifest.local_role==='called'?{local:called,peer:caller}:{local:caller,peer:called};
}
export function burstState(events,time,manifest={}) {
  const heard=events.filter(e=>txStart(e)<=time&&e.burst?.step!=='id'&&(e.burst||good(e)&&/^(Con(Req|Ack)|(DISC|END)$)/.test(e.kind))).sort((a,b)=>txStart(a)-txStart(b));
  const e=heard.at(-1);
  if(!e)return {phase:'Before the call',evidence:null};
  const evidence=heard.findLast(x=>evidenceAvailable(x,time))||null,on=time<txEnd(e),{local,peer}=stations(manifest);
  const sender=e.burst?.sender||(e.direction==='tx'?local:peer),ours=sender===local,to=ours?peer:local;
  if(!e.burst)return {phase:/^ConReq/.test(e.kind)?`${sender} calling ${to}`:/^ConAck/.test(e.kind)?'ARDOP connected':'Link closed',evidence};
  const last=heard.at(-2),again=last?.burst&&last.direction===e.direction&&['poll','data'].includes(last.burst.step);
  const waiting=`Waiting for ${to} to answer`;
  const phase={
    offer:on?`Offering Burst to ${to}`:`Burst offered · waiting for ${to}`,
    accept:'Burst accepted',
    call:on?`${sender} calling ${to}`:waiting,answer:on?`${sender} answering`:'Call answered',refusal:`${sender} refused the call`,
    data:on?(ours?`Sending to ${to}`:`Receiving from ${sender}`):waiting,
    acknowledgement:on?`${sender} acknowledging`:`${to}’s turn`,
    poll:on?`Asking ${to} ${again?'again':'to answer'}`:waiting,
    closing:on?'Closing the link':`Closing · waiting for ${to}`,
    closed:'Link closed',abort:'Link ended',control:on?`Receiving from ${sender}`:waiting
  }[e.burst.step];
  return {phase,evidence};
}
// How much of each station's data the other one has said it has.
export function burstProgress(events,time) {
  const rows=new Map();
  if(!events.some(e=>e.burst&&txStart(e)<=time))return [];
  for(const e of events){
    if(!e.burst?.total||e.burst.received===undefined||!e.burst.sender)continue;
    const row=rows.get(e.burst.sender)||{by:e.burst.sender,received:0,total:e.burst.total};
    if(evidenceAvailable(e,time))row.received=Math.max(row.received,e.burst.received);
    rows.set(e.burst.sender,row);
  }
  return [...rows.values()];
}
export function linkState(events,time,protocol,selected=null,bw=null,manifest={}) {
  const bursts=events.filter(e=>e.burst);
  if(protocol==='ARDOP' && bursts.length && bursts.every(e=>e.burst.step==='offer')){
    const end=Math.max(...bursts.map(txEnd));
    if(events.some(e=>e.t0>=end && evidenceAvailable(e,time) &&
      (e.direction==='rx' || e.direction==='tx' && e.frame_type==='data')))
      events=events.filter(e=>!e.burst);
  }
  // Decoded frames are known at their end. Selection explicitly inspects a whole frame.
  const host=events.filter(e=>localTx(e)&&txStart(e)<=time).map(e=>({...e,t0:txStart(e),t1:txStart(e),kind:e.transmit_label||e.kind,status:'logged PTT interval',frame_type:'observation',direction:'tx'}));
  const available=events.filter(e=>(e.available_at_s ?? e.t1 ?? Infinity)<=time || e===selected).concat(host).sort((a,b)=>a.t1-b.t1);
  let phase='Waiting for a call or data',rank=0,evidence=null;
  const last={tx:null,rx:null};
  for (const e of available) {
    if (good(e) && e.direction in last) last[e.direction]=e;
    const next=transition(e,protocol);
    if (next && (next[1]>=rank || next[1]===0)) { [phase,rank]=next; evidence=e; }
  }
  const transmitting=events.find(e=>localTx(e)&&txStart(e)<=time&&time<(txEnd(e)??Infinity));
  const active=selected || transmitting || events.filter(e=>e.t0<=time && time<(e.t1 ?? Infinity)).sort((a,b)=>Number(!!b.symbols)-Number(!!a.symbols))[0];
  const direction=active&&(localTx(active)?'tx':active.direction);
  const activity=active?(direction==='tx'?'Caller transmitting':direction==='rx'?'Called station received':(active.observation_label||'Signal · direction uncertain')):'Between listed packets';
  if(events.some(e=>e.burst))({phase,evidence}=burstState(events,time,manifest));
  return {phase,activity,active,last,evidence,mode:active?radioMode(active,protocol,bw):'No current packet',age:evidence?Math.max(0,time-evidence.t1):null};
}

export function packetAt(events,time) {
  const usable=events.filter(e=>e.views || e.symbols || e.frame_type==='data' || e.burst);
  const active=usable.filter(e=>e.t0<=time && time<(e.t1 ?? Infinity));
  active.sort((a,b)=>Number(!!b.symbols)-Number(!!a.symbols) || Number(b.frame_type==='data')-Number(a.frame_type==='data'));
  return active[0] || usable.filter(e=>e.t1!=null&&e.t1<=time).at(-1) || null;
}
export function packetProgress(e,time) {
  return e?.t1!=null?Math.max(0,Math.min(1,(time-e.t0)/Math.max(.001,e.t1-e.t0))):null;
}
export function symbolVisible(t,time,whole=false,window=null) {
  return whole || (t<=time && (window===null || t>=time-window));
}
export function exchangeNote(events,time) {
  const past=events.filter(e=>(e.available_at_s ?? e.t1 ?? Infinity)<=time);
  const entries=past.filter(e=>good(e)&&/ENTRY/.test(text(e)));
  if(entries.length) {
    const start=entries[0].t0;
    const replies=past.filter(e=>e.t0>=start&&e.direction==='rx'&&good(e));
    const data=replies.filter(e=>e.frame_type==='data');
    return `${entries.length} entry packet${entries.length===1?'':'s'}. ${data.length?`${data.length} peer data frame${data.length===1?'':'s'} decoded.`:replies.length?`${replies.length} peer control repl${replies.length===1?'y':'ies'} decoded; no data decoded yet.`:'No reply decoded yet.'}`;
  }
  const last=past.filter(good).at(-1);
  if(last?.status?.startsWith('CRC pass after'))return 'Read by combining repeats of this frame.';
  return '';
}

// Evidence categories describe the check that ran, never application delivery.
export function evidenceClass(e) {
  const s=e.status||'';
  if(s.startsWith('CRC pass')||/read with the repeat/.test(s))return 'verified';
  if(/CRC failed|body decode failed|truncated body/.test(s))return 'failed';
  if(/partial|training lock|header-only control|header candidate/.test(s))return 'partial';
  if(s.startsWith('decoded control')||(e.identity_provenance==='live log'&&e.frame_type==='control'&&e.direction==='rx'))return 'control';
  if(localTx(e)||s.startsWith('logged PTT'))return 'tx';
  return 'candidate';
}
export function evidenceAvailable(e,time){return (e.available_at_s ?? e.t1 ?? Infinity)<=time;}
export function directionLabel(e,manifest={}) {
  const local=manifest.local_role||'caller',peer=local==='caller'?'called':'caller';
  if(localTx(e)||e.direction==='tx')return `Local TX · ${manifest[local]||'local station'}`;
  if(e.direction==='rx')return `RX · ${manifest[peer]||manifest.call||'other station'}${/assumed/.test(e.attribution||'')?' (assumed)':''}`;
  return e.observation_label || 'Unattributed signal';
}
export function eventLabel(e){if(e.observation_label)return e.observation_label;const label=e.kind;if(e.transmit_label?.includes('SL1 ENTRY')&&label.startsWith('P3 '))return label.replace(' data',' entry');if(label.startsWith('connect->'))return 'Connect request → '+label.slice(9);if(['unknown','long burst','one-hot burst','wideband'].includes(label)){const named=e.observations?.find(o=>['CR','connect-response','connected-ack','link-setup'].includes(o.kind));if(named)return eventLabel(named);if(label==='unknown')return 'Unidentified signal';}if(e.transmit_label?.startsWith('tx link-setup'))return 'Link setup · '+label.replace('Base data','Base');if(label.startsWith('tx link-setup'))return 'Link setup';if(label.startsWith('tx connect-request-retry'))return 'Connect request · retry';if(label==='CR'||label.startsWith('tx connect-request'))return 'Connect request';if(label==='connect-response')return 'Connect response';if(label==='link-setup')return 'Link setup';if(label==='connected-ack')return 'Link acknowledgement';return label;}
// Control signals carry no CRC, so their names are the whole result.
export function resultLabel(e){return (e.status||'').startsWith('control pattern matched')?'':e.kind==='unknown'&&e.status==='classified burst'?'not decoded':e.status||'';}
export function signalDescription(e,frame,manifest={}){return `${eventLabel(e)} · ${directionLabel(e,manifest)} · ${e.t0.toFixed(2)} s to ${(e.t1??e.t0).toFixed(2)} s · ${frame.status}. Download the JSON for the full plot data.`;}
export function playbackSummary(events,time) {
  const completed=events.filter(e=>evidenceAvailable(e,time));
  const inbound=completed.filter(e=>e.direction==='rx'&&!localTx(e));
  const verified=inbound.filter(e=>(e.status||'').startsWith('CRC pass'));
  const latest=inbound.reduce((a,b)=>!a||b.t1>a.t1?b:a,null);
  return {tx:events.filter(e=>(localTx(e)||e.direction==='tx')&&txStart(e)<=time).length,
    verified:verified.length,combined:verified.filter(e=>e.combined||/combining/.test(e.status)).length,
    failed:inbound.filter(e=>evidenceClass(e)==='failed').length,
    partial:inbound.filter(e=>['partial','candidate'].includes(evidenceClass(e))).length,
    controls:inbound.filter(e=>evidenceClass(e)==='control').length,
    lastRxAge:latest?Math.max(0,time-latest.t1):null};
}
export function matchesEvent(e,direction='all',result='all',query='') {
  const way=localTx(e)?'tx':e.direction;
  return (direction==='all'||way===direction)&&
    (result==='all'||evidenceClass(e)===result)&&
    (!query||[e.kind,e.status,e.transmit_label,e.summary,e.detail].join(' ').toLowerCase().includes(query.toLowerCase()));
}

export function byteRecords(event, source=null) {
  if(!event)return [];
  // A chosen receiver must stand on its own evidence; never borrow another's bytes.
  const rows=source&&source!==event.source_id?(event.views?.[source]?.decoded||[]):[event];
  return rows.filter(e=>(e.replay_evidence?.status||e.status||'').startsWith('CRC pass')).flatMap(e=>(e.payloads||[]).map((p,index)=>({
    ...p,index,kind:e.replay_evidence?.kind||e.kind,status:e.replay_evidence?.status||e.status,provenance:e.payload_provenance,t0:e.t0??event.t0,t1:e.t1??event.t1,
    available_at_s:e.available_at_s??e.t1??event.t1,combined:!!e.combined
  })));
}
export function hexDump(hex) {
  const bytes=hex.match(/../g)||[];
  return Array.from({length:Math.ceil(bytes.length/16)},(_,row)=>{
    const at=row*16,part=bytes.slice(at,at+16);
    const text=part.map(h=>{const n=parseInt(h,16);return n>=32&&n<=126?String.fromCharCode(n):'·';}).join('');
    return `${at.toString(16).padStart(4,'0')}  ${part.join(' ').padEnd(47)}  ${text}`;
  }).join('\n');
}
export function readableBytes(hex) {
  return (hex.match(/../g)||[]).map(h=>{const n=parseInt(h,16);return n===10?'\n':n===13?'␍':n===9?'⇥':n>=32&&n<=126?String.fromCharCode(n):`\\x${h}`;}).join('');
}
export function trafficBytes(events,time) {
  return events.flatMap(e=>byteRecords(e).filter(p=>evidenceAvailable(p,time)&&p.payload_hex!==null).map(p=>({
    ...p,hex:p.payload_hex??p.hex,length:p.payload_length??p.length,layer:p.payload_layer??p.layer,event:e})))
    .sort((a,b)=>a.available_at_s-b.available_at_s);
}

export function exchangeRows(events,time,whole=false) {
  const prior=new Map();
  return [...events].sort((a,b)=>a.t0-b.t0).filter(e=>whole||e.t0<=time).map(e=>{
    const ready=evidenceAvailable(e,time),direction=localTx(e)?'tx':e.direction||'observed';
    // What this station sent is known as it goes out.
    const identified=whole||ready||direction==='tx'&&!!e.burst;
    const key=identified&&e.status?.startsWith('CRC pass')&&e.packet_sha256?`${direction}:${e.packet_sha256}`:null;
    const repeat=key?prior.get(key):null;if(key)prior.set(key,e);
    return {event:e,direction,identified,ready,repeat,
      active:e.t0<=time&&time<(e.t1??Infinity),future:e.t0>time,
      label:identified?e.kind:direction==='tx'?(e.transmit_label||'Local transmission'):'Signal · decode pending',
      result:identified?resultLabel(e):direction==='tx'?'Local TX recorded':''};
  });
}
export function packetAnatomy(event,time) {
  if(!event)return {parts:[],current:null,progress:null};
  const duration=event.t1==null?null:Math.max(0,event.t1-event.t0);
  const raw=event.anatomy?.length?event.anatomy:[{start_s:0,end_s:duration,label:event.evidence_type==='ptt'?'Recorded keying interval':'Packet interval',basis:'Whole packet.'}];
  const parts=raw.map(p=>({...p,start_s:Math.max(0,p.start_s),end_s:p.end_s==null?duration:Math.min(duration??Infinity,p.end_s)})).filter(p=>p.end_s==null||p.end_s>p.start_s);
  const position=Math.round((time-event.t0)*1e9)/1e9;
  return {parts,current:parts.find(p=>p.start_s<=position&&(p.end_s==null||position<p.end_s))||null,progress:packetProgress(event,time)};
}

// Frequency bounds come from retained FFT bins, never a presumed radio filter.
export function frequencyView(manifest, mode='full') {
 const wf=manifest.waterfall, maximum=(wf.bins-1)*wf.hz_per_bin;
 const center=manifest.audio_center_hz??1500, width=Number(manifest.bw_hz);
 const expected=Number.isFinite(width)&&width>0;
 const low=mode==='signal'&&expected?Math.max(0,center-width/2):0;
 const high=mode==='signal'&&expected?Math.min(maximum,center+width/2):maximum;
 if(high<=low)return frequencyView(manifest,'full');
 // Pixel edges are half a bin beyond the bin centers. Keep the axis calibrated.
 return {low,high,maximum,expected,
  sourceTop:wf.bins-.5-high/wf.hz_per_bin,
  sourceHeight:(high-low)/wf.hz_per_bin,
  firstBin:Math.max(0,Math.ceil(low/wf.hz_per_bin)),
  lastBin:Math.min(wf.bins-1,Math.floor(high/wf.hz_per_bin))};
}
