// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {selectContacts,contactPage} from '../js/logbook/filters.mjs';
const rows=[
 {id:'a',mode:'PACTOR-3',band:'40 m',activity:'Winlink mail',peer:'W1ABC-2',startedUtc:'2026-10-01',priority:2},
 {id:'b',mode:'Voice',band:'20 m',activity:'QSO',peer:'W2ABC',startedUtc:'2026-09-01',priority:1},
 {id:'c',mode:'VARA',band:'40 m',activity:'Winlink mail',peer:'W1ABC-8',startedUtc:'2026-11-01',priority:3}];
test('facets combine with AND and repeated facet values with OR',()=>{
 assert.deepEqual(selectContacts(rows,new URLSearchParams('mode=PACTOR-3&mode=VARA&band=40+m&activity=Winlink+mail')).map(r=>r.id),['c','a']);
 assert.deepEqual(selectContacts(rows,new URLSearchParams('mode=Voice&band=40+m')),[]);
});
test('callsigns retain SSIDs; base grouping and case-insensitive search work',()=>{
 assert.deepEqual(selectContacts(rows,new URLSearchParams('peer=w1abc-2')).map(r=>r.id),['a']);
 assert.deepEqual(selectContacts(rows,new URLSearchParams('peer=w1abc-2&base=1')).map(r=>r.id),['c','a']);
});
test('selection, date order, empty results and pagination are deterministic',()=>{
 assert.deepEqual(selectContacts(rows,new URLSearchParams()).map(r=>r.id),['c','a','b']);
 assert.deepEqual(selectContacts(rows,new URLSearchParams('sort=newest')).map(r=>r.id),['c','a','b']);
 assert.deepEqual(selectContacts(rows,new URLSearchParams('sort=oldest')).map(r=>r.id),['b','a','c']);
 const many=Array.from({length:101},(_,id)=>({id}));
 assert.equal(contactPage(many,2).rows[0].id,24);assert.equal(contactPage(many,99).page,5);
 assert.equal(contactPage([],1).pages,1);assert.equal(contactPage([],1).rows.length,0);
});

const {publicContacts}=await import('../js/demo/public-qsos.mjs');
const contact={feature:'',id:'a-contact',local:'W9SSJ',peer:'W1ABC-2',mode:'PACTOR-1',activity:'Winlink mail',band:'40 m',startedUtc:'2026-09-11T04:00:13Z',outcome:'4 received · link closed',audioKind:'rig rx',durationSeconds:266.312,priority:1,outcomeFacts:{kind:'mail',complete:true,close:'acknowledged',sent:0,received:4,delivered:0},inspectorHref:'/examples/logbook/a-contact/',listenHref:'/examples/logbook/a-contact/#listening',audio:'/examples/logbook/a-contact/listen.mp3',previewHref:'/examples/logbook/a-contact/spectrum.png',trace:'tt..|..vc'};
test('generalized contacts accept real mail, voice and text outcomes; reject incomplete close and duplicates',()=>{
 assert.equal(publicContacts([contact])[0].outcomeFacts.received,4);
 for(const [mode,kind] of [['Voice','qso'],['CW','text'],['PSK31','text']])assert.equal(publicContacts([{...contact,mode,outcomeFacts:{kind,complete:true,close:'acknowledged'}}])[0].mode,mode);
 for(const facts of [{...contact.outcomeFacts,close:'invalid'},{...contact.outcomeFacts,complete:false},{...contact.outcomeFacts,received:0,close:'unconfirmed'}])assert.throws(()=>publicContacts([{...contact,outcomeFacts:facts}]),/Public logbook/);
 assert.throws(()=>publicContacts([contact,contact]),/duplicate/);
 assert.equal(publicContacts([{...contact,audio:'https://audio.example.test/a.mp3'}])[0].audio,'https://audio.example.test/a.mp3');
 assert.throws(()=>publicContacts([{...contact,audio:'javascript:alert(1)'}]),/Public logbook/);
 assert.equal(publicContacts([{...contact,source_path:'/'+'Users/private'}])[0].source_path,undefined);
});

test('obsolete release queries do not hide contacts; mail can complete without a close receipt',()=>{
 assert.deepEqual(selectContacts(rows,new URLSearchParams('release=0.7.2')).map(r=>r.id),['c','a','b']);
 assert.equal(publicContacts([{...contact,release:'0.7.2'}])[0].release,undefined);
 assert.equal(publicContacts([{...contact,outcomeFacts:{...contact.outcomeFacts,close:'unconfirmed'}}])[0].outcomeFacts.close,'unconfirmed');
});

test('a refused call is a contact only while no mail moved and no close is claimed',()=>{
 const refused={kind:'mail',complete:true,close:'unconfirmed',sent:0,received:0,delivered:0,link:'refused'};
 assert.equal(publicContacts([{...contact,outcomeFacts:refused}])[0].outcomeFacts.link,'refused');
 for(const change of [{link:undefined},{link:'dropped'},{link:'invalid'},{sent:1},{close:'acknowledged'}])
  assert.throws(()=>publicContacts([{...contact,outcomeFacts:{...refused,...change}}]),/Public logbook/);
});

test('unpublished audio keeps the contact and its stable inspection and transport URLs',()=>{
  const silent=publicContacts([{...contact,audio:null}])[0];
  assert.equal(silent.audio,null);
  assert.equal(silent.inspectorHref,contact.inspectorHref);
  assert.equal(silent.listenHref,contact.listenHref);
  assert.equal(silent.trace,contact.trace);
});

const {compactOutcome}=await import('../js/logbook/ledger-values.mjs');
test('compact ledger outcomes retain established counts and receipts',()=>{
 for(const [full,compact] of [
  ['1 sent','↑1'],
  ['RadioPost · 1 sent · gateway receipt · link closed','RadioPost ↑1✓ closed'],
  ['1 sent · destination receipt confirmed','↑1 receipt✓'],
  ['3 received · link closed','↓3 closed'],
  ['link closed','closed'],
  ['1 sent · destination receipt confirmed · link dropped','↑1 receipt✓ dropped'],
  ['VARA chat · text both ways','chat text↑↓'],
  ['VARA chat · text received · 2 messages received','chat text↓ ↓2'],
  ['call refused · no mail moved','call refused no mail'],
  ['unfamiliar retained fact','unfamiliar retained fact']
 ])assert.equal(compactOutcome(full),compact);
});

const {evidenceLabel}=await import('../js/logbook/ledger-values.mjs');
test('evidence labels publish measurements and omit builder diagnostics',()=>{
 for(const renderState of ['partial','unavailable','measured audio',''])
  assert.equal(evidenceLabel({durationSeconds:65,renderState,renderGaps:[{panel:'test'}]}),'1:05');
 assert.equal(evidenceLabel({durationSeconds:65,renderState:'decoded',verified:4}),'1:05 · decoded · 4 verified');
 assert.equal(evidenceLabel({durationSeconds:0,renderState:'unavailable'}),'');
});
