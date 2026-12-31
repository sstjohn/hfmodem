// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import test from 'node:test';
import assert from 'node:assert/strict';
import {statSync} from 'node:fs';
import {place, course, frame, project, arc, vector, sun, greyLine} from './earth.mjs';
import {live, logged, contacts, example} from './globe.mjs';

const near = (a,b,tolerance=1e-7) => assert.ok(Math.abs(a-b)<tolerance,`${a} vs ${b}`);
test('locator centres include subsquares and extended digits',()=>{
  const [lat,lon]=place('en53');
  near(lat,43.5); near(lon,-89);
  near(place('EN53aa00')[1],-90+1/240);
  for (const bad of ['ZZ00','AAZ0','AA00YY','grid','',undefined]) assert.equal(place(bad),null);
});

test('flat radii and azimuths, limb, date line, antipodes',()=>{
  const home=[0,179], view=frame(home), east=[0,-179];
  const [x,y]=project(view(vector(east)),true);
  near(x,2/180); near(y,0);
  near(course(home,east).miles,138.19,.02); near(course(home,east).bearing,90);
  near(project(view(vector([45,179])),true)[1],-.25);
  assert.equal(project(view(vector([0,0])),false),null);
  for (const end of [east,home,[0,-1],[90,0]]) {
    const path=arc(home,end);
    for (const p of path) near(Math.hypot(...p),1);
    vector(end).forEach((v,i)=>near(path.at(-1)[i],v));
  }
});
test('subsolar point at equinox, solstice and six hours later',()=>{
  const noon=Date.parse('2026-03-20T12:00:00Z')/1000;
  near(sun(noon)[0],0,.3); near(sun(noon)[1],2,.4); near(sun(noon+21600)[1],-88,.4);
  near(sun(Date.parse('2026-06-21T12:00:00Z')/1000)[0],23.44,.1);
  const path=greyLine([0,90],[0,0]);
  for (const v of path) near(v[0],0);
  assert.ok(['make_earth.py','earth.json'].reduce((n,f)=>n+statSync(new URL(f,import.meta.url)).size,0)<200000);
});
test('no future evidence or guessed place, no arc with a missing endpoint',()=>{
  const data=example(200000), log=contacts(data.entries,data.station.call);
  const model=live(data,log,200000,10800,()=>true);
  assert.equal(model.rows.length,40);
  assert.equal(model.rows.filter(r=>!r.point).length,2);
  assert.ok(model.paths.some(p=>p.working && p.own));
  assert.ok(live(data,log,200000,10800,r=>r.chat).rows.every(r=>r.chat));
  const single={...data,events:[{at:10,sender:'N1EX',receiver:'N0EX',kind:'CQ'},
    {at:20,sender:'N1EX',receiver:'N0EX',located:'N1EX',grid:'EM10'}]};
  assert.equal(live(single,[],15,30,()=>true).paths.length,0);
  assert.equal(live(single,[],30,30,()=>true).paths.length,1);
});
test('log counts contacts, weights repeats, and keeps each logged home',()=>{
  const data=example(200000);
  const e=data.entries[0];
  const rows=contacts([e,e,{...e,my_grid:'AA11'},{...e,grid:''},{...e,reached:['keyed']},
    {...e,my_grid_source:'Station settings'}],data.station.call);
  const map=logged(rows);
  assert.equal(map.homes.length,2);
  assert.equal(map.rows.length,5);
  assert.deepEqual(map.paths.map(p=>p.count),[2,1]);
  assert.equal(contacts(data.entries,'N0EX').length,2400);
});
