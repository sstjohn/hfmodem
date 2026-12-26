// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import assert from 'node:assert/strict';
import {checkMobileLogbook} from './test_mobile_logbook_browser.mjs';
export function keyboardContacts(entries){
 const withFrames=entries.filter(entry=>entry.frames>0);
 return [...new Set(withFrames.map(entry=>entry.mode))].map(mode=>{
  const candidates=withFrames.filter(entry=>entry.mode===mode);
  return candidates.find(entry=>entry.renderState==='decoded')||candidates[0];
 });
}

export async function tabTo(page,predicate,key='Tab'){
 for(let n=1;n<=80;n++){await page.keyboard.press(key);if(await page.evaluate(predicate))return n;}
 throw Error('Keyboard target not reached');
}

export async function checkContactKeyboard(page,baseURL,entry){
 await page.goto(new URL(entry.inspectorHref,baseURL).href);
 await page.locator('#workspace').waitFor({state:'visible'});
 const bypass=await tabTo(page,()=>document.activeElement.matches('a.skip'));
 await page.keyboard.press('Enter');
 const jump=await tabTo(page,()=>document.activeElement.getAttribute('href')==='#transport');
 await page.keyboard.press('Enter');
 let play=await tabTo(page,()=>document.activeElement.id==='play');
 const external=entry.audio&&new URL(entry.audio,baseURL).origin!==new URL(baseURL).origin;
 if(external){
  play+=await tabTo(page,()=>document.activeElement.id==='listen');
  await page.keyboard.press('Space');
  assert.equal(await page.locator('#listen').isChecked(),false);
  play+=await tabTo(page,()=>document.activeElement.id==='play','Shift+Tab');
 }
 const listen=entry.audio&&!external;
 assert.equal(await page.locator('#play').isDisabled(),false,entry.mode+' playback available');
 await page.keyboard.press('Enter');
 if(listen)await page.waitForFunction(()=>!document.querySelector('audio').paused&&document.querySelector('audio').currentTime>0);
 else {
  if(!entry.audio)assert.equal(await page.locator('audio, #listen').count(),0);
  assert.equal(await page.locator('#recording-publication').count(),0);
  await page.waitForFunction(()=>Number.parseFloat(document.getElementById('clock').textContent)>0);
 }
 await page.keyboard.press('Enter');
 if(listen)assert.equal(await page.locator('audio').evaluate(a=>a.paused),true);
 const tables=await tabTo(page,()=>document.activeElement.getAttribute('href')==='#evidence-tables');
 await page.keyboard.press('Enter');assert.equal(await page.evaluate(()=>document.activeElement.id),'evidence-tables');
 assert.equal(await page.locator('#evidence-tables table caption').count(),1);
 const back=await tabTo(page,()=>document.activeElement.getAttribute('href')==='/');
 await page.keyboard.press('Enter');await page.waitForURL(new URL('/',baseURL).href);
 return {mode:entry.mode,route:entry.inspectorHref,playTabs:bypass+jump+play,pauseTabs:0,dataTabs:tables,returnTabs:back};
}

export async function checkLogbook(page,baseURL,axeSource){
 const errors=[],audioRequests=[];
 page.on('pageerror',error=>errors.push(error.message));
 const track=request=>{if(/\.(flac|mp3|opus)(?:\?|$)/.test(request.url()))audioRequests.push(request.url());};page.on('request',track);
 const home=async()=>{await page.goto(baseURL);await page.waitForFunction(()=>!document.getElementById('ledger-filters').hidden);};
 await home();
 const entries=await(await page.request.get(new URL('/logbook.json',baseURL).href)).json();
 assert.equal(await page.locator('.ledger-row').count(),Math.min(24,entries.length));
 assert.equal(await page.locator('table.ledger-table th[scope=col]').count(),7);
 assert.equal(await page.locator('#contact-field a').count(),entries.length);
 assert.equal(await page.locator('.ledger-row a').count(),Math.min(24,entries.length),'one stop per row');
 for(const href of ['/about/','https://github.com/sstjohn/hfmodem'])assert.ok((await page.locator(`header a[href="${href}"]`).boundingBox()).y<900);
 assert.deepEqual(audioRequests,[],'home never preloads recordings');assert.equal(await page.locator('audio').count(),0);
 await page.goto(baseURL+'#modes');assert.equal(await page.locator('#modes').isVisible(),true,'legacy fragment preserved');
 await home();assert.equal(await page.locator('[name=release]').count(),0);
 assert.ok(entries.every(entry=>!('release' in entry)));
 await page.locator('.filter-group>summary').click();
 await page.locator('#ledger-filters > details').filter({has:page.locator('input[name=mode]')}).locator('summary').click();
 await page.locator('input[name=mode]').first().check();await page.locator('input[name=mode]').nth(1).check();
 assert.equal(new URL(page.url()).searchParams.getAll('mode').length,2);
 await page.getByRole('button',{name:'Clear',exact:true}).click();
 await page.locator('#peer').fill('no-such-call');assert.equal(await page.locator('.ledger-row').count(),0);assert.equal(await page.locator('#ledger-empty').isVisible(),true);
 await page.getByRole('button',{name:'Clear',exact:true}).click();await page.goBack();assert.equal(await page.locator('#peer').inputValue(),'no-such-call');
 const facetPath='/logbook/mode/vara/';
 const logbookLink=page.getByRole('navigation',{name:'Main navigation'}).getByRole('link',{name:'Logbook'});
 const checkCurrent=async(path,current)=>{
  await page.waitForURL(new URL(path,baseURL).href);
  await logbookLink.and(page.locator(`[aria-current="${current}"]`)).waitFor();
 };
 await page.goto(new URL(facetPath,baseURL).href);
 await page.waitForFunction(()=>!document.getElementById('ledger-filters').hidden);
 await checkCurrent(facetPath,'location');
 await page.locator('.filter-group>summary').click();
 await page.getByRole('button',{name:'Clear',exact:true}).click();
 await checkCurrent('/','page');
 await page.goBack();
 await checkCurrent(facetPath,'location');
 assert.equal(await page.locator('#filter-labels').textContent(),'mode: VARA');
 await page.goForward();
 await checkCurrent('/','page');
 assert.equal(await page.locator('#filter-labels').textContent(),'All contacts');
 for(const theme of ['light','dark'])for(const width of [1280,320]){
  await page.emulateMedia({colorScheme:theme,reducedMotion:'reduce'});await page.setViewportSize({width,height:900});await home();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`${theme} home reflows at ${width}`);
  if(axeSource){await page.addScriptTag({content:axeSource});const result=await page.evaluate(()=>axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}}));assert.deepEqual(result.violations.map(v=>v.id),[]);}
 }
 await checkMobileLogbook(page,baseURL);
 await home();
 await page.setViewportSize({width:1280,height:900});await page.locator('.skip').press('Enter');assert.equal(await page.evaluate(()=>document.activeElement.id),'ledger');
 for(const entry of entries){
  const requestCount=audioRequests.length;
  await page.goto(new URL(entry.inspectorHref,baseURL).href);
  const hasInspector=Boolean(entry.audio||entry.frames||entry.previewHref);
  if(hasInspector)await page.locator('#workspace').waitFor({state:'visible'});
  else assert.equal(await page.locator('#workspace, #transport, #notice').count(),0,entry.id);
  assert.equal(await page.locator('.contact-heading #badge').textContent(),entry.mode);
  assert.equal(await page.locator('audio').count(),entry.audio?1:0,'only pinned published audio has a player');
  assert.equal(await page.locator('#listen').count(),entry.audio?1:0);
  assert.equal(await page.locator('#recording-publication, .render-gaps').count(),0);
  if(entry.audio)assert.equal(await page.locator('audio').getAttribute('preload'),'none');
  assert.equal(await page.locator('#evidence-tables table caption').count(),entry.frames?1:0);
  if(!entry.audio)assert.equal(audioRequests.length,requestCount,'contacts without published audio never request it');
  assert.doesNotMatch(await page.locator('body').innerText(),/\bgaps\b|unavailable|(?:close|text)\?/i);
  if(hasInspector)assert.equal(await page.locator('#sessionOutcome').innerText(),entry.outcome);
  else {
   assert.equal(await page.locator('.contact-heading p').last().innerText(),'Mail: '+entry.outcome);
   assert.equal(await page.locator('#transcript pre').isVisible(),true,entry.id);
  }
  await page.setViewportSize({width:320,height:900});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),entry.peer+' mobile reflow');await page.setViewportSize({width:1280,height:900});
 }
 const received=entries.find(entry=>entry.inspectorHref.includes('2026-12-07-183048-w6ids-ardop'));
 if(received){
  const url=new URL(received.inspectorHref,baseURL);
  const manifestURL=new URL('manifest.json',url).href;
  for(const [count,logged,show] of [[0,null,false],[1,2,false],[1,1,true],[2,1,true]]){
   const mock=async route=>{
    const response=await route.fetch();
    const manifest=await response.json();
    manifest.comparison={...manifest.comparison,replayed_rx_frames:count,logged_rx_overs:logged};
    await route.fulfill({response,json:manifest});
   };
   await page.route(manifestURL,mock);
   try {
    await page.goto(url.href);
    await page.locator('#workspace').waitFor({state:'visible'});
    assert.match(await page.locator('#sessionOutcome').innerText(),/1 received/);
    const comparison=page.locator('#comparison');
    assert.equal(await comparison.isVisible(),show);
    assert.equal(await comparison.textContent(),show?`${count} data frame${count===1?'':'s'} received`:'');
   } finally {
    await page.unroute(manifestURL,mock);
   }
  }
 }
 const keyboard=keyboardContacts(entries);
 await page.setViewportSize({width:1280,height:900});
 for(const entry of keyboard)await checkContactKeyboard(page,baseURL,entry);
 assert.ok(audioRequests.every(url=>!url.startsWith('https://sstjohn.github.io/hfmodem-audio/')));
 page.off('request',track);assert.deepEqual(errors,[]);
 return {contacts:entries.length,modes:[...new Set(entries.map(e=>e.mode))],homePreload:'none',singleStopRows:true,mobile:true,keyboardModes:keyboard.map(entry=>entry.mode)};
}
