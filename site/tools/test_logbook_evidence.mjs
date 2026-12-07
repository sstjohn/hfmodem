// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// Keyboard actions use Tab/Enter only; DOM inspection never moves focus.
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
const require=createRequire(resolve(process.argv[2],'package.json'));
const {chromium}=require('playwright'),axe=require('axe-core');
const origin=process.argv[3]||'http://127.0.0.1:59069';
const report={browser:'',axe:[],keyboard:[],reflow:[],targets:[],errors:[]};
const browser=await chromium.launch({headless:true});
report.browser=browser.version();
process.on('uncaughtException',async error=>{report.errors.push(error.stack);await writeFile(process.argv[4]||'/tmp/logbook-accessibility-evidence.json',JSON.stringify(report,null,2)+'\n');console.error(error);await browser.close();process.exitCode=1;});
const page=await browser.newPage({viewport:{width:1280,height:900},reducedMotion:'reduce'});
page.on('pageerror',e=>report.errors.push(e.message));
await page.route('**/*',route=>new URL(route.request().url()).origin===origin?route.continue():route.abort());
async function ready(route){
 await page.goto(origin+route);
 if(await page.locator('#ledger-filters').count())await page.waitForFunction(()=>!document.getElementById('ledger-filters').hidden);
 if(await page.locator('#workspace').count()){
  await page.locator('#workspace').waitFor({state:'visible'});
  if(await page.locator('#waterfall').isVisible())await page.waitForFunction(()=>Number(document.getElementById('waterfall').dataset.frequencyHigh)>0);
  assert.doesNotMatch(await page.locator('#notice').innerText(),/Could not load|affected plot|Invalid waterfall/);
 }
}
async function expandEvidence(){await page.evaluate(()=>document.querySelectorAll('details').forEach(el=>{el.open=true;}));}
const entries=await(await page.request.get(origin+'/logbook.json')).json();
const missing=entries.find(e=>e.renderState==='unavailable'&&!e.audio);
const selected=[...new Set(entries.map(e=>e.mode))].map(mode=>entries.find(e=>e.mode===mode&&['decoded','measured audio'].includes(e.renderState)&&e.renderGaps.every(g=>!['Decoded bytes','Constellation','Per-frame breakdown and timing'].includes(g.panel)))||entries.find(e=>e.mode===mode&&['decoded','measured audio'].includes(e.renderState))||entries.find(e=>e.mode===mode));
const draftVoice=entries.find(e=>e.mode==='Voice');
const routes=[...new Set(['/', '/about/',...selected.map(e=>e.inspectorHref),...(missing?[missing.inspectorHref]:[]),...(draftVoice?[draftVoice.inspectorHref]:[])])];
for(const theme of ['light','dark']){
 await page.emulateMedia({colorScheme:theme});
 for(const route of routes){
  await ready(route);await expandEvidence();await page.addScriptTag({content:axe.source});
  const audit=await page.evaluate(async()=>axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}}));
  report.axe.push({route,theme,violations:audit.violations.map(v=>({id:v.id,nodes:v.nodes.map(n=>({target:n.target,summary:n.failureSummary}))}))});
 }
}
for(const route of routes){
 await ready(route);await expandEvidence();
 const small=await page.evaluate(()=>[...document.querySelectorAll('a[href],button,select,input,summary')].flatMap(el=>{
  if(el.closest('[hidden]')||!el.getClientRects().length||el.matches('.skip,[disabled]'))return [];
  const target=el.matches('input[type=checkbox],input[type=radio]')?el.closest('label')||el:el;
  const r=target.getBoundingClientRect();if(!r.width||!r.height)return [];
  return r.width<43.5||r.height<43.5?[{name:el.textContent.trim().slice(0,60)||el.getAttribute('aria-label')||el.id,width:r.width,height:r.height}]:[];
 }));
 report.targets.push({route,small});
 for(const [width,zoom] of [[320,1],[1280,2]]){
  await page.setViewportSize({width,height:900});await ready(route);await expandEvidence();
  await page.evaluate(zoom=>{document.documentElement.style.zoom=zoom;},zoom);
  const dimensions=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth}));
  report.reflow.push({route,width,zoom,...dimensions,pass:dimensions.scrollWidth<=dimensions.width});
 }
}
await writeFile(process.argv[4]||'/tmp/logbook-accessibility-evidence.json',JSON.stringify(report,null,2)+'\n');
if(missing){await ready(missing.inspectorHref);assert.match(await page.locator('#sessionFacts').innerText(),/0 recording sources.*No retained recording/);assert.equal(await page.locator('.sourcebar').isVisible(),false);}
if(draftVoice){await ready(draftVoice.inspectorHref);assert.match(await page.locator('#transcript summary').innerText(),/unreviewed machine draft/);assert.doesNotMatch(await page.locator('#sessionFacts').innerText(),/Mail delivery|local station is the caller/);}
await page.setViewportSize({width:1280,height:900});
async function tabTo(predicate,max=80){
 for(let n=1;n<=max;n++){await page.keyboard.press('Tab');if(await page.evaluate(predicate))return n;}
 throw Error('Keyboard target not reached');
}
await ready('/');await page.waitForFunction(()=>!document.getElementById('ledger-filters').hidden);
const skip=await tabTo(()=>document.activeElement.matches('a.skip'));
await page.keyboard.press('Enter');assert.equal(await page.evaluate(()=>document.activeElement.id),'ledger');
const open=await tabTo(()=>document.activeElement.matches('.ledger-row a'));
const entryHref=await page.evaluate(()=>document.activeElement.getAttribute('href'));
await page.keyboard.press('Enter');await page.waitForURL(origin+entryHref);await page.locator('#workspace').waitFor({state:'visible'});
report.keyboard.push({task:'Home: open first entry via skip to ledger',tabs:skip+open});
await ready('/');
const fieldTabs=await tabTo(()=>document.activeElement.id==='contact-field');
assert.equal(await page.locator('#contact-field a').count(),entries.length);
assert.equal(await page.locator('#contact-field a:not([tabindex="-1"])').count(),0);
await page.keyboard.press('ArrowRight');
const fieldHref=await page.locator('#contact-field .selected').getAttribute('href');
assert.ok((await page.locator('#field-selected').innerText()).length>20);
await page.keyboard.press('Enter');await page.waitForURL(origin+fieldHref);
report.keyboard.push({task:'Home: select and open a contact from the field',tabs:fieldTabs,arrowKeys:1});
for(const entry of selected){
 await ready(entry.inspectorHref);
 const bypass=await tabTo(()=>document.activeElement.matches('a.skip'));
 await page.keyboard.press('Enter');
 const jump=await tabTo(()=>document.activeElement.getAttribute('href')==='#transport');
 await page.keyboard.press('Enter');
 const play=await tabTo(()=>document.activeElement.id==='play');
 assert.equal(await page.locator('#play').isDisabled(),false,entry.mode+' recording available');
 await page.keyboard.press('Enter');
 if(entry.audio)await page.waitForFunction(()=>!document.querySelector('audio').paused&&document.querySelector('audio').currentTime>0);
 else {
  assert.equal(await page.locator('audio, #listen').count(),0);
  assert.equal(await page.locator('#recording-publication').textContent(),'The recording is not yet published.');
  await page.waitForFunction(()=>Number.parseFloat(document.getElementById('clock').textContent)>0);
 }
 await page.keyboard.press('Enter');
 if(entry.audio)assert.equal(await page.locator('audio').evaluate(a=>a.paused),true);
 const tables=await tabTo(()=>document.activeElement.getAttribute('href')==='#evidence-tables');
 await page.keyboard.press('Enter');assert.equal(await page.evaluate(()=>document.activeElement.id),'evidence-tables');
 assert.equal(await page.locator('#evidence-tables table caption').count(),1);
 const back=await tabTo(()=>document.activeElement.getAttribute('href')==='/');
 await page.keyboard.press('Enter');await page.waitForURL(origin+'/');
 report.keyboard.push({mode:entry.mode,route:entry.inspectorHref,playTabs:bypass+jump+play,pauseTabs:0,dataTabs:tables,returnTabs:back});
}
for(const [place,route] of [['Home','/'],['Entry',selected[0].inspectorHref]])for(const [name,href] of [['overview','/about/'],['source','https://github.com/sstjohn/hfmodem']]){
 await ready(route); // Start with a fresh document, no programmatic focus.
 let count=0;for(;count<20;){count++;await page.keyboard.press('Tab');if(await page.evaluate(href=>document.activeElement.getAttribute('href')===href,href))break;}
 assert.ok(count<20);report.keyboard.push({task:place+': '+name,tabs:count});
}
const voice=selected.find(e=>e.mode==='Voice');
if(voice){
 await ready(voice.inspectorHref);
 const skip=await tabTo(()=>document.activeElement.matches('a.skip'));await page.keyboard.press('Enter');
 const jump=await tabTo(()=>document.activeElement.getAttribute('href')==='#transport');await page.keyboard.press('Enter');
 const play=await tabTo(()=>document.activeElement.id==='play');
 const transcript=await tabTo(()=>document.activeElement.getAttribute('href')==='#transcript');await page.keyboard.press('Enter');
 assert.equal(await page.locator('#transcript').evaluate(el=>el.open),true);
 assert.equal(await page.evaluate(()=>document.activeElement.matches('#transcript summary')),true);
 const text=await tabTo(()=>document.activeElement.matches('#transcript pre'));
 assert.ok((await page.locator('#transcript pre').innerText()).length>50);
 report.keyboard.push({task:'Voice: open spoken transcript',tabs:skip+jump+play+transcript,readTextTabs:text});
}
await ready('/');await page.screenshot({path:process.argv[5]||'/tmp/logbook-home-evidence.png',fullPage:false});
await browser.close();
await writeFile(process.argv[4]||'/tmp/logbook-accessibility-evidence.json',JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report,null,2));
assert.deepEqual(report.errors,[]);
assert.ok(report.axe.every(r=>r.violations.length===0),'axe violations');
assert.ok(report.reflow.every(r=>r.pass),'reflow failure');
assert.ok(report.targets.every(r=>r.small.length===0),'targets below 44 CSS px');
