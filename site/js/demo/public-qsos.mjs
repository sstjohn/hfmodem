// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// Read-only adapter for the curated public logbook. No station services or audio copies.
import {reviewedReplays as approved} from '../logbook/reviewed.mjs';

export const PUBLIC_QSO_ROUTES = Object.freeze(approved.map(([route]) => route));

function check(condition, message) {
  if (!condition) throw new Error(`Public logbook: ${message}`);
}

function publicText(value, field, optional = false) {
  if (optional && value == null) return '';
  check(typeof value === 'string' && (optional || value.length > 0), `${field} is missing`);
  check(!/(?:\/Users\/|\/private\/|working\/|\/file\/|\/api\/)/.test(value), `${field} contains a private reference`);
  return value;
}

function roster(entries) {
  check(Array.isArray(entries) && entries.length === approved.length, 'expected the reviewed replay roster');
  const byRoute = new Map(entries.map(entry => [entry?.route, entry]));
  check(byRoute.size === approved.length, 'duplicate example route');
  return approved.map(([route, peer, protocol, manifestProtocol, role]) => {
    const entry = byRoute.get(route);
    check(entry && entry.peer === peer && entry.protocol === protocol && entry.role?.toLowerCase() === role,
          `unexpected identity or role for ${route}`);
    return {entry, route, peer, protocol, manifestProtocol, role};
  });
}

// Pure projection also allows build checks to use the approved files without networking.
export function publicQsoRows(entries, manifests) {
  return Object.freeze(roster(entries).map(({entry, route, peer, protocol, manifestProtocol, role}) => {
    const manifest = manifests[route];
    check(manifest && manifest.protocol === manifestProtocol && manifest.call === peer &&
          manifest.called === peer && manifest.caller === 'W9SSJ' && manifest.example_role === role &&
          manifest.qso_only === true, `manifest does not match ${route}`);
    const started = publicText(manifest.started_utc, `${route} start time`);
    check(entry.date === started.slice(0, 10) && entry.time === started.slice(11, 16), `start time mismatch for ${route}`);
    const session = manifest.session;
    check(session && entry.band === `${session.band_m} m`, `band mismatch for ${route}`);
    check(Number.isInteger(session.dial_hz) && session.dial_hz > 0, `dial is missing for ${route}`);
    check(Number.isFinite(manifest.duration_s) && manifest.duration_s > 0, `duration is missing for ${route}`);
    const counts = {};
    for (const key of ['sent', 'received', 'delivered']) {
      check(Number.isInteger(session.mail?.[key]) && session.mail[key] >= 0, `${route} ${key} count is missing`);
      counts[key] = session.mail[key];
    }
    check(counts.delivered <= counts.sent && counts[role === 'send' ? 'sent' : 'received'] > 0,
          `mail outcome does not establish the selected role for ${route}`);
    const speed = {};
    for (const key of ['acknowledged', 'decoded', 'top']) {
      speed[key] = session.speed?.[key] == null ? null : publicText(session.speed[key], `${route} ${key} speed`);
    }
    check(Array.isArray(manifest.limits) && manifest.limits.length > 0, `limitations are missing for ${route}`);
    const limits = Object.freeze(manifest.limits.map(value => publicText(value, `${route} limitation`)));
    const sources = Object.freeze((manifest.sources || []).map(source => Object.freeze({
      kind: publicText(source.kind, `${route} source kind`),
      audioAvailable: source.audio_available === true,
    })));
    return Object.freeze({
      route, protocol, role: entry.role, local: manifest.caller, peer,
      band: entry.band, date: entry.date, time: entry.time, startedUtc: started,
      dialHz: session.dial_hz, bandwidthHz: manifest.bw_hz, durationSeconds: manifest.duration_s,
      speedLabel: publicText(entry.speed, `${route} speed label`), speed: Object.freeze(speed),
      mailLabel: publicText(entry.mail, `${route} mail label`), mail: Object.freeze(counts),
      note: publicText(entry.note, `${route} note`, true), sources, limits,
      inspectorHref: `../examples/${route}/`,
      manifestHref: `../examples/${route}/manifest.json`,
      evidenceHref: '../examples/logbook/',
      dataLossHref: '../examples/logbook/#data-loss',
    });
  }));
}

async function readJson(href, fetcher) {
  const response = await fetcher(new URL(href, import.meta.url));
  check(response.ok, `could not load ${href} (${response.status})`);
  return response.json();
}

export async function loadPublicQsos(fetcher = globalThis.fetch) {
  const entries = await readJson('../../examples/logbook/entries.json', fetcher);
  const selected = roster(entries); // Reject unexpected data before requesting any manifests.
  const pairs = await Promise.all(selected.map(async ({route}) =>
    [route, await readJson(`../../examples/${route}/manifest.json`, fetcher)]));
  return publicQsoRows(entries, Object.fromEntries(pairs));
}

// Successful station contacts use a mode-independent schema. The old operating
// desk above retains its published partial-results replay roster.
export function publicContacts(entries){
 check(Array.isArray(entries),'catalogue must be an array');
 const ids=new Set();
 return Object.freeze(entries.map(entry=>{
  check(entry&&entry.local==='W9SSJ'&&/^[A-Z0-9/-]+$/.test(entry.peer),'unexpected station identity');
  check(/^[a-z0-9][a-z0-9-]+$/.test(entry.id)&&!ids.has(entry.id),'duplicate or invalid contact ID');ids.add(entry.id);
  for(const field of ['mode','activity','band','startedUtc','outcome','audioKind'])publicText(entry[field],field);
  check(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(entry.startedUtc),'invalid UTC start');
  check(Number.isFinite(entry.durationSeconds)&&entry.durationSeconds>=0,'invalid recording duration');
  publicText(entry.feature||'Further recorded contact','feature');
  check(Number.isInteger(entry.priority)&&entry.priority>0,'missing editorial order');
  for(const field of ['dialHz','centreHz'])check(entry[field]==null||(Number.isInteger(entry[field])&&entry[field]>0),'invalid frequency');
  const facts=entry.outcomeFacts;
  check(facts?.complete===true&&['acknowledged','unconfirmed'].includes(facts.close),'session is incomplete or close is unconfirmed');
  check(['mail','qso','text','file'].includes(facts.kind),'unknown outcome kind');
  check(facts.link==null||['dropped','refused'].includes(facts.link),'unknown link outcome');
  if(facts.kind==='mail'){
   for(const key of ['sent','received','delivered'])check(Number.isInteger(facts[key])&&facts[key]>=0,`missing ${key} outcome`);
   const moved=facts.sent+facts.received>0,refused=facts.link==='refused';
   check(!refused||(!moved&&facts.close==='unconfirmed'),'a refused call cannot move mail or close');
   check((moved||refused||facts.close==='acknowledged')&&facts.delivered<=facts.sent,'no completed mail outcome');
  }
  for(const field of ['inspectorHref','listenHref','previewHref']){
   if(field==='previewHref'&&entry[field]==null)continue;
   const href=publicText(entry[field],field);
   check(href.startsWith('/examples/')&&!href.includes('..')&&!href.includes('\\')&&!href.startsWith('//'),'invalid public asset URL');
  }
  if(entry.audio!=null){const url=new URL(entry.audio,'https://hfmodem.ssj.lol');check(['http:','https:'].includes(url.protocol)&&!url.username&&!url.password&&!entry.audio.includes('..'),'invalid audio URL');}
  check(entry.inspectorHref===`/examples/logbook/${entry.id}/`,'contact URL does not match ID');
  const renderGaps=entry.renderGaps||[];
  check(Array.isArray(renderGaps),'invalid rendering gaps');
  for(const gap of renderGaps){publicText(gap.panel,'panel');publicText(gap.why,'gap reason');}
  check(/^[.t]+\|[.sfcv]+$/.test(entry.trace),'invalid exchange trace');
  // Explicit projection prevents accidental serialization of provenance extras.
  return Object.freeze({...Object.fromEntries(['id','local','peer','mode','feature','activity','startedUtc','band','dialHz','centreHz','durationSeconds','outcome','outcomeFacts','inspectorHref','listenHref','priority','audio','audioKind','previewHref','trace','frames','verified'].map(key=>[key,key==='outcomeFacts'?Object.freeze(Object.fromEntries(['kind','complete','close','sent','received','delivered','link'].filter(k=>k in facts).map(k=>[k,facts[k]]))):entry[key]])),renderState:entry.renderState||'',renderGaps:Object.freeze(renderGaps.map(gap=>Object.freeze({panel:gap.panel,why:gap.why})))});
 }));
}
export async function loadContactCatalogue(fetcher=globalThis.fetch){return publicContacts(await readJson('../../logbook.json',fetcher));}
