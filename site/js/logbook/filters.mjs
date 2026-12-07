// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
export const PAGE_SIZE=24;
export function baseCall(call){return call.replace(/-\d+$/,'');}
export function selectContacts(rows,params){
 const values=key=>params.getAll(key).filter(Boolean);
 const filtered=rows.filter(row=>['mode','band','activity'].every(key=>!values(key).length||values(key).includes(row[key]))&&(!params.get('peer')||(params.get('base')==='1'?baseCall(row.peer):row.peer).toLowerCase().includes((params.get('base')==='1'?baseCall(params.get('peer')):params.get('peer')).toLowerCase())));
 const order=params.get('sort')||'newest';
 return filtered.sort((a,b)=>a.startedUtc.localeCompare(b.startedUtc)*(order==='oldest'?1:-1)||a.id.localeCompare(b.id));
}
export function contactPage(rows,page){const pages=Math.max(1,Math.ceil(rows.length/PAGE_SIZE)),current=Math.max(1,Math.min(pages,Number(page)||1));return {rows:rows.slice((current-1)*PAGE_SIZE,current*PAGE_SIZE),page:current,pages};}
