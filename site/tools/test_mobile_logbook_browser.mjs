// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import assert from 'node:assert/strict';

// Reflow must expose whole peers, not merely keep the document scrollWidth small.
export async function checkMobileLogbook(page, baseURL) {
 const routes=['','?page=2','logbook/page/2/','logbook/mode/pactor-3/','logbook/band/80-m/'];
 const checked=[];
 const inspect=async(target,route,width,exchange=false)=>{
  const result=await target.evaluate(exchange=>{
   const ledger=document.querySelector(exchange?'#evidence-tables .table-wrap':'#ledger');
   const peers=[...document.querySelectorAll(exchange?'#evidence-tables tbody th[scope=row]':'.ledger-row th[scope=row]')];
   const failures=[];
   for(const peer of peers){
    const anchor=peer.querySelector('a')||peer,link=peer.querySelector('.ledger-peer')||anchor,cell=peer.getBoundingClientRect(),bounds=ledger.getBoundingClientRect(),hit=anchor.getBoundingClientRect();
    const range=document.createRange();range.selectNodeContents(link);
    const rects=[...range.getClientRects()];
    const clipped=rects.some(r=>r.left<Math.max(0,cell.left,bounds.left,hit.left)-1||r.right>Math.min(innerWidth,cell.right,bounds.right,hit.right)+1||r.top<cell.top-1||r.bottom>cell.bottom+1);
    const hidden=[peer,anchor,link].some(e=>['hidden','clip'].includes(getComputedStyle(e).overflowX)||getComputedStyle(e).textOverflow==='ellipsis');
    if(!rects.length||clipped||hidden||peer.scrollWidth>peer.clientWidth+1)failures.push(link.textContent);
   }
   const density=[];
   if(!exchange)for(const row of document.querySelectorAll('.ledger-row')){
    const peer=row.querySelector('.ledger-peer'),coordinates=row.querySelector('.ledger-coordinates'),tuning=row.querySelector('.ledger-tuning');
    if(!peer||!coordinates||!tuning){density.push('missing ledger values');continue;}
    const line=parseFloat(getComputedStyle(tuning).lineHeight);
    if(tuning.getBoundingClientRect().height>line+1)density.push('tuning/outcome wraps: '+tuning.textContent);
    if(Math.abs(peer.getBoundingClientRect().top-coordinates.getBoundingClientRect().top)>4)density.push('peer/time not on first line');
    for(const cell of row.querySelectorAll('[data-label]')){
     if(!['none','normal','""'].includes(getComputedStyle(cell,'::before').content))density.push('visible field label');
     if(getComputedStyle(cell).display==='none')density.push('accessible cell removed');
    }
    // Check all visible text, including outcome and evidence, against the viewport.
    for(const node of [peer,coordinates,tuning,row.querySelector('.evidence')]){
     const walk=document.createTreeWalker(node,NodeFilter.SHOW_TEXT);
     while(walk.nextNode()){
      const range=document.createRange();range.selectNodeContents(walk.currentNode);
      if([...range.getClientRects()].some(r=>r.left<0||r.right>innerWidth+1))density.push('value outside viewport');
     }
    }
   }
   return {peers:peers.length,failures,density,page:document.documentElement.scrollWidth,viewport:innerWidth,ledger:ledger.scrollWidth,visible:ledger.clientWidth};
  },exchange);
  assert.deepEqual(result.density,[],`${route} at ${width}: three unlabelled lines with every value visible`);
  assert.ok(result.peers>0,`${route}: rows rendered`);
  assert.deepEqual(result.failures,[],`${route} at ${width}: complete peer text must fit its cell and visible ledger`);
  assert.ok(result.page<=result.viewport,`${route} at ${width}: no page scroll`);
  assert.ok(result.ledger<=result.visible+1,`${route} at ${width}: no ledger scroll needed`);
 };
 const staticContext=await page.context().browser().newContext({javaScriptEnabled:false});
 const staticPage=await staticContext.newPage();
 try {
  for(const width of [375,390,430])for(const route of routes){
   for(const [target,js] of [[page,true],[staticPage,false]]){
    await target.setViewportSize({width,height:900});
    await target.goto(new URL(route,baseURL).href);
    if(js)await target.waitForFunction(()=>!document.getElementById('ledger-filters').hidden);
    await inspect(target,route,width);
    if(js){
     // Include SSIDs even when the current first page has only base callsigns.
     await target.locator('.ledger-row .ledger-peer').evaluateAll(links=>links.forEach((link,i)=>link.textContent=i%2?'K5DAT-13':'W9SSJ-10'));
     await inspect(target,route+' (SSID fixtures)',width);
    }
   }
   checked.push({route,width});
  }
  for(const width of [375,390,430]){
   const route='examples/logbook/pactor3-send/';
   for(const [target,js] of [[page,true],[staticPage,false]]){
    await target.setViewportSize({width,height:900});
    await target.goto(new URL(route,baseURL).href);
    if(js)await target.locator('#workspace').waitFor({state:'visible'});
    await inspect(target,route,width,true);
    await target.locator('#evidence-tables tbody th[scope=row]').evaluateAll(cells=>cells.forEach((cell,i)=>cell.textContent=i%2?'connect→K5DAT-13':'connect→W9SSJ-10'));
    await inspect(target,route+' (SSID fixtures)',width,true);
   }
   checked.push({route,width});
  }
 } finally {await staticContext.close();}
 await page.setViewportSize({width:1280,height:900});
 return checked;
}
