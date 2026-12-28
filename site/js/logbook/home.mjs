// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import {compactOutcome,evidenceLabel} from './ledger-values.mjs';
import {sheetAreaAt,sheetMarks} from './sheet.mjs';
import {loadContactCatalogue} from '../demo/public-qsos.mjs';
import {selectContacts,contactPage} from './filters.mjs';
const form=document.getElementById('ledger-filters'),host=document.getElementById('ledger-rows'),main=document.querySelector('.ledger');
const make=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
const glyphs={'PACTOR-1':'○','PACTOR-3':'●','PACTOR-4':'◉','VARA':'■','ARDOP':'▲','ARDOP Burst':'△','Data2G':'▼','Mercury':'◇','Aether HF':'□','Voice':'×'},bars={t:[0,6],v:[9,6],c:[9,3],f:[12,3],s:[14,1]},svg=name=>document.createElementNS('http://www.w3.org/2000/svg',name);
function trace(value){
 const [tx]=value.split('|'),root=svg('svg'),paths={};
 for(const rail of value.split('|'))for(const run of rail.matchAll(/([a-z])\1*/g)){const [y,h]=bars[run[1]],w=run[0].length;paths[run[1]]=(paths[run[1]]||'')+`M${run.index} ${y}h${w}v${h}h-${w}z`;}
 root.setAttribute('class','trace');root.setAttribute('viewBox',`0 0 ${tx.length} 15`);root.setAttribute('width',tx.length);root.setAttribute('height',15);root.setAttribute('preserveAspectRatio','none');root.setAttribute('aria-hidden','true');
 for(const [mark,d] of [['base',`M0 7h${tx.length}v1h-${tx.length}z`],...Object.entries(paths)]){const path=svg('path');path.setAttribute('class',mark);path.setAttribute('d',d);root.append(path);}
 return root;
}
function row(record){
 const tr=make('tr');tr.className='ledger-row';tr.dataset.entry=record.id;tr.setAttribute('role','row');
 const date=make('td'),time=make('time');time.dateTime=record.startedUtc;time.append(record.startedUtc.slice(0,10),make('br'),record.startedUtc.slice(11,19));date.append(time);date.className='numeric';tr.append(date);
 for(const value of [record.band,record.dialHz?(record.dialHz/1000).toFixed(3):'—',record.mode])tr.append(make('td',value));
 tr.children[2].className='numeric';
 const glyph=make('span',glyphs[record.mode]);glyph.className='glyph';glyph.setAttribute('aria-hidden','true');tr.children[3].prepend(glyph);
 const peer=make('th'),link=make('a'),call=make('span',record.peer);call.className='ledger-peer';link.append(call);peer.scope='row';link.href=record.inspectorHref;
 const coordinates=make('span');coordinates.className='ledger-coordinates';coordinates.setAttribute('aria-hidden','true');
 coordinates.append(make('span',`${record.startedUtc.slice(0,10)} ${record.startedUtc.slice(11,19)}`),make('span',record.band));
 const tuning=make('span');tuning.className='ledger-tuning';tuning.setAttribute('aria-hidden','true');
 tuning.append(make('span',record.dialHz?(record.dialHz/1000).toFixed(3):'—'),make('span',record.mode),make('span',compactOutcome(record.outcome)));
 link.setAttribute('aria-label',`Open ${record.peer}, ${record.mode}, ${record.startedUtc}`);peer.append(link,coordinates,tuning);tr.append(peer);
 const evidence=make('td',evidenceLabel(record));evidence.className='evidence';
 if(record.previewHref){const strip=new Image(record.trace.length>>1,24);strip.className='strip';strip.loading='lazy';strip.alt='';strip.src=record.previewHref;evidence.append(strip);}
 evidence.append(trace(record.trace));
 tr.append(make('td',record.outcome),evidence);
 for(const [i,label] of ['Date UTC','Band','Dial kHz','Mode','Peer','Outcome','Evidence'].entries()){
  const cell=tr.children[i];cell.setAttribute('role',i===4?'rowheader':'cell');
  if(i!==4)cell.dataset.label=label;
 }
 return tr;
}
const sheet=document.getElementById('contact-sheet');
if(sheet){
 const output=document.getElementById('sheet-selected'),plate=sheet.closest('.plate');
 const fallback=JSON.parse(sheet.dataset.layout),sources=[...sheet.closest('picture').querySelectorAll('source[media]')].map(source=>({media:matchMedia(source.media),layout:JSON.parse(source.dataset.layout)}));
 const activeLayout=()=>sources.find(source=>source.media.matches)?.layout||fallback;
 const under=event=>sheetAreaAt(activeLayout(),sheet.getBoundingClientRect(),event.clientX,event.clientY);
 const marks=[];let current;
 const show=area=>{if(area?.[3]===current)return;current=area?.[3];output.textContent=area?area[4]:'';sheet.style.cursor=area?'pointer':'';marks.splice(0).forEach(mark=>mark.remove());
  for(const box of area?sheetMarks(activeLayout(),current):[]){const mark=document.createElement('i');mark.style.cssText=`left:${box.left}%;top:${box.top}%;width:${box.width}%;height:${box.height}%`;plate.append(mark);marks.push(mark);}};
 sheet.addEventListener('pointermove',event=>show(under(event)));
 sheet.addEventListener('pointerleave',()=>show());
 sheet.addEventListener('click',event=>{const area=under(event);if(area)location.href=area[3];});
 sheet.addEventListener('load',()=>show());
 for(const source of sources)source.media.addEventListener('change',()=>show());
}
const field=document.getElementById('contact-field');
if(field){
 const marks=[...field.querySelectorAll('a')];let index=-1;
 const select=i=>{i=(i+marks.length)%marks.length;if(i===index)return;marks[index]?.classList.remove('selected');index=i;marks[index].classList.add('selected');document.getElementById('field-selected').textContent=marks[index].getAttribute('aria-label');if(document.activeElement===field)marks[index].scrollIntoView({block:'nearest',inline:'nearest'});};
 const nearest=event=>{const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(field.getScreenCTM().inverse());let found=-1,distance=22;marks.forEach((mark,i)=>{const d=Math.hypot(p.x-Number(mark.dataset.x),p.y-Number(mark.dataset.y));if(d<distance){distance=d;found=i;}});return found;};
 field.addEventListener('pointermove',event=>{const i=nearest(event);if(i>=0)select(i);});
 field.addEventListener('click',event=>{if(!event.detail||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;const i=nearest(event);if(i>=0){event.preventDefault();location.href=marks[i].getAttribute('href');}});
 field.addEventListener('focus' ,()=>{if(index<0)select(0);});
 field.addEventListener('keydown',event=>{
  if(['ArrowRight','ArrowDown','ArrowLeft','ArrowUp','Home','End'].includes(event.key)){event.preventDefault();select(event.key==='Home'?0:event.key==='End'?marks.length-1:index+(['ArrowRight','ArrowDown'].includes(event.key)?1:-1));}
  else if(event.key==='Enter'&&index>=0){event.preventDefault();location.href=marks[index].getAttribute('href');}
 });
}
if(form&&host){try{
 const initialPath=location.pathname,logbookLink=document.querySelector('.masthead nav a[href="/"]');
 const records=await loadContactCatalogue();
 function read(){
  const params=new URLSearchParams(location.search);
  if(location.pathname===initialPath){
   if(!location.search&&main.dataset.facet)params.set(main.dataset.facet,main.dataset.value);
   if(!params.has('page')&&main.dataset.page!=='1')params.set('page',main.dataset.page);
  }
  return params;
 }
 function render(){
  const params=read();
  const atHome=location.pathname==='/'||location.pathname==='/index.html';
  logbookLink?.setAttribute('aria-current',atHome?'page':'location');
  for(const field of form.elements){if(field.type==='checkbox')field.checked=field.name==='base'?params.get('base')==='1':params.getAll(field.name).includes(field.value);else if(field.name){const value=params.get(field.name)||(field.name==='sort'?'newest':'');if(field.value!==value)field.value=value;}}
  const filtered=selectContacts(records,params),page=contactPage(filtered,params.get('page'));host.replaceChildren(...page.rows.map(row));
  document.getElementById('filter-count').textContent=`${filtered.length} contacts · ${new Set(filtered.map(r=>r.peer)).size} stations · page ${page.page} of ${page.pages}`;
  const labels=['mode','band','activity','peer'].flatMap(k=>params.getAll(k).map(v=>`${k}: ${v}`));document.getElementById('filter-labels').textContent=labels.join(' · ')||'All contacts';
  document.getElementById('ledger-empty').hidden=filtered.length>0;
  const pager=document.querySelector('.ledger-pages');pager.replaceChildren();for(let i=1;i<=page.pages;i++){const a=make('a',String(i)),next=new URLSearchParams(params);next.set('page',String(i));a.href='/?'+next;a.dataset.page=String(i);if(i===page.page)a.setAttribute('aria-current','page');pager.append(a);}
 }
 function navigate(params,replace=false){history[replace?'replaceState':'pushState'](null,'','/'+(params.size?'?'+params:''));render();}
 form.hidden=false;if(location.search)form.closest('details.filter-group').open=true;
 form.addEventListener('submit',event=>event.preventDefault());
 let searchEditing=false;form.elements.peer.addEventListener('blur',()=>{searchEditing=false;});
 form.addEventListener('input',event=>{const params=new URLSearchParams(new FormData(form));if(form.elements.base.checked)params.set('base','1');else params.delete('base');for(const [key,value] of [...params])if(!value||key==='sort'&&value==='newest')params.delete(key);navigate(params,event.target.name==='peer'&&searchEditing);searchEditing=event.target.name==='peer';});
 form.addEventListener('reset',event=>{event.preventDefault();navigate(new URLSearchParams());});
 document.querySelector('.ledger-pages').addEventListener('click',event=>{const link=event.target.closest('a');if(!link||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;event.preventDefault();navigate(new URLSearchParams(new URL(link.href).search));});
 window.addEventListener('popstate',render);
 render();
}catch(error){document.getElementById('filter-count').textContent+=' · Browse the links below.';}}
