// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const source=await readFile(new URL('../js/examples/link-state.js',import.meta.url),'utf8');
const {burstProgress,burstState,byteRecords,evidenceClass,exchangeRows,linkState,playbackSummary,radioMode}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
const manifest={caller:'W9SSJ',called:'K7ABC',local_role:'caller'};
const frame=(t0,t1,direction,step,burst={},more={})=>({id:`b${t0}`,t0,t1,direction,kind:`Burst ${step}`,status:'CRC pass',tx_confirmed:direction==='tx',burst:{step,sender:direction==='tx'?'W9SSJ':'K7ABC',...burst},...more});
const events=[
 {id:'req',t0:0,t1:1,direction:'tx',tx_confirmed:true,kind:'ConReq500M',status:'decoded control (RS or repetition check)'},
 {id:'ack',t0:2,t1:3,direction:'rx',kind:'ConAck500',status:'decoded control (RS or repetition check)'},
 frame(4,6,'tx','offer'),frame(8,10,'rx','accept'),
 frame(12,14,'tx','data',{start:0,end:50,total:100},{frame_type:'data',payloads:[{hex:'41',position:0}]}),
 frame(20,22,'tx','poll',{received:0,total:30}),
 frame(24,26,'rx','acknowledgement',{received:50,total:100}),
 frame(26,28,'rx','data',{start:0,end:30,total:30},{status:'session heading read; data read with the repeat at 32.0 s',available_at_s:34}),
 frame(29,30,'tx','acknowledgement',{received:0,total:30}),
 frame(32,34,'rx','data',{start:0,end:30,total:30},{status:'CRC pass after combining two copies',combined:true,frame_type:'data'}),
 frame(35,36,'tx','closing',{received:30,total:30}),frame(38,39,'rx','closed',{received:100,total:100})];
const phase=(t,m=manifest,list=events)=>linkState(list,t,'ARDOP',null,500,m).phase;

test('the state of a Burst link follows each frame',()=>{
 assert.deepEqual([-1,.5,2.5,5,7,9,13,15,21,23,25,27,29.5,31,33,35.5,37,38.5].map(t=>phase(t)),
  ['Before the call','W9SSJ calling K7ABC','ARDOP connected','Offering Burst to K7ABC','Burst offered · waiting for K7ABC','Burst accepted',
   'Sending to K7ABC','Waiting for K7ABC to answer','Asking K7ABC again','Waiting for K7ABC to answer','K7ABC acknowledging','Receiving from K7ABC',
   'W9SSJ acknowledging','K7ABC’s turn','Receiving from K7ABC','Closing the link','Closing · waiting for K7ABC','Link closed']);
});
test('a Data2G link follows its bursts and names their signal',()=>{
 const data2g=(...args)=>({...frame(...args),protocol:'Data2G',waveform:'2300 Hz · 16-point · rate 2/3 · 16 data parts in 10.6 s'});
 const list=[data2g(0,2,'tx','call'),data2g(3,5,'rx','answer'),data2g(6,8,'tx','data',{received:0,total:9},{frame_type:'data'}),
  data2g(10,12,'rx','acknowledgement',{received:50,total:50}),data2g(13,15,'tx','closing'),data2g(16,18,'rx','closed'),data2g(19,21,'tx','id')];
 const at=t=>linkState(list,t,'Data2G',null,2300,manifest);
 assert.deepEqual([1,2.5,4,5.5,7,9,11,14,17,20].map(t=>at(t).phase),['W9SSJ calling K7ABC','Waiting for K7ABC to answer','K7ABC answering','Call answered',
  'Sending to K7ABC','Waiting for K7ABC to answer','K7ABC acknowledging','Closing the link','Link closed','Link closed']);
 assert.equal(at(7).mode,'Data2G · 2300 Hz · 16-point · rate 2/3 · 16 data parts in 10.6 s');
 assert.deepEqual(burstProgress(list,12),[{by:'W9SSJ',received:0,total:9},{by:'K7ABC',received:50,total:50}]);
});
test('only a completed peer frame after the last unanswered offer restores ordinary ARDOP',()=>{
 const ack={kind:'DATAACK',direction:'rx',status:'header-only control',t0:7,t1:8};
 const idle={kind:'IDLE',direction:'tx',evidence_type:'ptt',t0:12,t1:13};
 const reply={...ack,kind:'BREAK',t0:14,t1:15};
 const data={kind:'4PSK.200.100.E',direction:'rx',frame_type:'data',status:'CRC pass',t0:16,t1:20};
 const list=[...events.slice(0,3),ack,frame(9,11,'tx','offer'),idle,reply,data];
 const state=(rows,t)=>linkState(rows,t,'ARDOP',null,500,manifest);
 for(const t of [8,11,13,14.9])assert.equal(phase(t,manifest,list),'Burst offered · waiting for K7ABC');
 for(const t of [15,20,142])assert.deepEqual(state(list,t),state(list.filter(e=>!e.burst),t));
});
test('local data ends an unanswered offer and leaves an accepted link alone',()=>{
 const data={kind:'4PSK.200.100.E',direction:'tx',frame_type:'data',status:'CRC pass',t0:7,t1:8};
 const list=[...events.slice(0,3),data];
 assert.equal(phase(7.9,manifest,list),'Burst offered · waiting for K7ABC');
 assert.equal(phase(8,manifest,list),'Data frames observed');
 assert.equal(phase(10,manifest,[...list,events[3]]),'Burst accepted');
});
test('a called station is told apart from its caller',()=>{
 const called={caller:'K7ABC',called:'W9SSJ',local_role:'called'};
 const swapped=events.map(({burst,...e})=>({...e,direction:e.direction==='tx'?'rx':'tx',tx_confirmed:e.direction==='rx',...(burst?{burst:{...burst,sender:e.direction==='tx'?'K7ABC':'W9SSJ'}}:{})}));
 assert.equal(phase(.5,called,swapped),'K7ABC calling W9SSJ');
 assert.equal(phase(13,called,swapped),'Receiving from K7ABC');
 assert.equal(phase(27,called,swapped),'Sending to K7ABC');
 assert.equal(phase(15,called,swapped),'Waiting for W9SSJ to answer');
});
test('progress is what the other station had said by then',()=>{
 assert.deepEqual(burstProgress(events,3),[]);
 assert.deepEqual(burstProgress(events,25),[{by:'W9SSJ',received:0,total:30},{by:'K7ABC',received:0,total:100}]);
 assert.deepEqual(burstProgress(events,40),[{by:'W9SSJ',received:30,total:30},{by:'K7ABC',received:100,total:100}]);
});
test('copies read together are read, and count as one frame',()=>{
 const [first,second]=[events[7],events[9]];
 assert.deepEqual([first,second].map(evidenceClass),['verified','verified']);
 const counts=playbackSummary(events.filter(e=>e.t0>=26&&e.burst?.step==='data'),40);
 assert.deepEqual([counts.verified,counts.combined,counts.failed],[1,1,0]);
 assert.deepEqual(byteRecords(first),[]);
});
test('what this station sends is named as it goes out',()=>{
 const row=t=>exchangeRows(events,t).at(-1);
 assert.equal(row(13).label,'Burst data');
 assert.equal(row(25).label,'Signal · decode pending');
});
test('a Burst waveform is given by its kind, width and speed',()=>{
 assert.equal(radioMode({...events[4],modulation:'QPSK',carrier_count:19,burst:{...events[4].burst,width_hz:500,speed_bps:149}},'ARDOP'),
  'ARDOP Burst · QPSK · 19 carriers · 500 Hz · 149 bit/s');
 assert.equal(burstState([],5,manifest).phase,'Before the call');
});
