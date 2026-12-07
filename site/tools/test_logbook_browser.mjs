// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import assert from 'node:assert/strict';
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
 for(const theme of ['light','dark'])for(const width of [1280,320]){
  await page.emulateMedia({colorScheme:theme,reducedMotion:'reduce'});await page.setViewportSize({width,height:900});await home();
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`${theme} home reflows at ${width}`);
  if(axeSource){await page.addScriptTag({content:axeSource});const result=await page.evaluate(()=>axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}}));assert.deepEqual(result.violations.map(v=>v.id),[]);}
 }
 await page.setViewportSize({width:1280,height:900});await page.locator('.skip').press('Enter');assert.equal(await page.evaluate(()=>document.activeElement.id),'ledger');
 for(const entry of entries){
  const requestCount=audioRequests.length;
  await page.goto(new URL(entry.inspectorHref,baseURL).href);await page.locator('#workspace').waitFor({state:'visible'});
  const unpublished=await page.locator('#recording-publication').count()===1;
  assert.equal(await page.locator('audio').count(),unpublished?0:1,'unpublished audio has no player');
  assert.equal(await page.locator('#listen').count(),unpublished?0:1);
  if(!unpublished)assert.equal(await page.locator('audio').getAttribute('preload'),'none');
  else {
   assert.equal(await page.locator('#recording-publication').textContent(),'The recording is not yet published.');
   assert.equal(await page.locator('#transcript').count(),1);
   assert.doesNotMatch(await page.locator('#notice').textContent(),/No recording audio is retained|could not be loaded or decoded/);
   if(await page.locator('#transport').isVisible()){
    await page.locator('#play').click();await page.waitForFunction(()=>Number.parseFloat(document.getElementById('clock').textContent)>0);
    await page.locator('#play').click();
    await page.locator('#seek').press('ArrowRight');
    await page.locator('#speed').selectOption('2');
   }
  }
  assert.equal(await page.locator('#evidence-tables table caption').count(),1);
  if(!entry.audio)assert.equal(audioRequests.length,requestCount,'unpublished contacts never request audio');
  if(entry.renderGaps.length)assert.equal(await page.locator('.render-gaps').count(),1);
  await page.setViewportSize({width:320,height:900});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),entry.peer+' mobile reflow');await page.setViewportSize({width:1280,height:900});
 }
 assert.ok(audioRequests.every(url=>!url.startsWith('https://sstjohn.github.io/hfmodem-audio/')));
 page.off('request',track);assert.deepEqual(errors,[]);
 return {contacts:entries.length,modes:[...new Set(entries.map(e=>e.mode))],homePreload:'none',singleStopRows:true,mobile:true};
}
