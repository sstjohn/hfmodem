// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const source=await readFile(new URL('../js/examples/link-state.js',import.meta.url),'utf8');
const {eventLabel,directionLabel,linkState}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
test('undecoded audio is labelled separately from missing sender evidence',()=>{
 const e={kind:'Not identified',status:'not identified',direction:'observed',t0:0,t1:1,observation_label:'No decoded PACTOR frame'};
 assert.equal(eventLabel(e),'No decoded PACTOR frame');
 assert.equal(directionLabel(e),'No decoded PACTOR frame');
 assert.equal(linkState([e],.5,'PACTOR').activity,'No decoded PACTOR frame');
 assert.equal(directionLabel({...e,observation_label:undefined}),'Unattributed signal');
});
test('incoming contacts name the correct local and peer stations',()=>{
 const manifest={caller:'K9AJC',called:'W9SSJ',local_role:'called'};
 assert.equal(directionLabel({direction:'tx'},manifest),'Local TX · W9SSJ');
 assert.equal(directionLabel({direction:'rx'},manifest),'RX · K9AJC');
});
