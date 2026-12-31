// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import {ask, el as make, watch} from './run.mjs';
import {addView} from './views.mjs';

const SOURCES = ['our receiver', 'PSKReporter', 'WSPRnet', 'ohfd.org', 'FreeDV Reporter', 'Reverse Beacon Network'];
const AGES = [[1, 'Last hour'], [3, 'Last 3 hours'], [24, 'Last day'], [168, 'Last 7 days'], [720, 'Last 30 days']];
const MODE_NAMES = {pactor: 'PACTOR', vara: 'VARA', ardop: 'ARDOP', rpr: 'Robust Packet', packet: 'HF packet'};
const EVIDENCE = {
  heard: 'recent reports', calls: 'past calls', quiet: 'listeners did not report us', none: ''};
const TASKS = {
  both: 'Send and receive mail', send: 'Send the queued mail', receive: 'Receive mail', reach: 'Contact only, no mail',
  sound: 'Sound only'};
const ROWS = 150, REPORTS = 'waiting for reports';

const el = (tag, props = {}, ...children) => make(tag, props, ...children.flat().filter(child => child !== false));

export function when(iso, zone) {
  const at = new Date(iso);
  if (isNaN(at)) return '';
  const local = at.toLocaleString([], {month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZone: zone});
  return `${local} (${at.toISOString().slice(11, 16)} UTC)`;
}

export const mhz = hz => (hz / 1e6).toFixed(4);
export const miles = n => n === null || n === undefined ? '\u2014' : `${n.toLocaleString()} mi`;
export const signal = db => db === null || db === undefined ? '' : `${db > 0 ? '+' : ''}${Math.round(db)} dB`;

/** The receptions a filter leaves, the newest first. */
export function filtered(rows, {band, hours, source, way, plan}, now = Date.now()) {
  return rows.filter(r => (!band || r.band === band) && (!source || r.source === source) && (!way || r.way === way)
    && (plan ? r.plan === plan : now - Date.parse(r.at) <= hours * 3600e3))
    .sort((a, b) => Date.parse(b.at) - Date.parse(a.at));
}

/** The APRS stations heard within so many hours, each with how far it has faded: 0 just heard, 1 about to go. */
export function onMap(stations, hours, now = Date.now()) {
  return stations.map(s => ({...s, faded: Math.max(0, now / 1000 - s.at) / (hours * 3600)})).filter(s => s.faded <= 1);
}

const POINTS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
export const away = s => s.miles === null ? '' : `${miles(s.miles)} ${POINTS[Math.round(s.bearing / 45) % 8]} (${s.bearing}\u00b0)`;

/** What is known of one band. Listeners who report nothing are evidence; no sounding is none. */
export function bandWord(band, soundings, {hours, plan}, now = Date.now()) {
  const here = soundings.filter(s => s.band === band && (plan ? s.plan === plan : now - Date.parse(s.at) <= hours * 3600e3))
    .sort((a, b) => Date.parse(b.at) - Date.parse(a.at));
  if (!here.length) return {kind: 'none', text: 'Not sounded yet'};
  const [us, them] = ['heard_us', 'we_heard'].map(way => new Set(here.flatMap(s => s[way])).size);
  const at = when(here[0].at);
  if (us || them) return {kind: 'heard', at, text: `${us} station${us === 1 ? '' : 's'} heard us, ${them} heard here`};
  if (here.some(s => s.listeners === true)) return {
    kind: 'quiet', at, text: 'Stations were listening, and none of them reported us'};
  if (here[0].signal.startsWith('hear-')) return {kind: 'quiet', at, text: 'Listened, and heard nobody'};
  return {kind: 'none', at, text: here.every(s => s.listeners === false) ? 'Sounded, with no listeners on the band' : 'Sounded, with no word on who was listening'};
}

/** Points of the great circle from `a` to `b`, each beside the last one however far round it goes. */
export function greatCircle(a, b, n = 48) {
  const rad = Math.PI / 180;
  const v = ([la, lo]) => [Math.cos(la * rad) * Math.cos(lo * rad), Math.cos(la * rad) * Math.sin(lo * rad), Math.sin(la * rad)];
  const p = v(a), q = v(b), d = Math.acos(Math.max(-1, Math.min(1, p.reduce((s, x, i) => s + x * q[i], 0))));
  if (d < 1e-6 || Math.PI - d < 1e-6) return [a, b];
  let last = a[1];
  return Array.from({length: n + 1}, (_, i) => {
    const A = Math.sin((1 - i / n) * d) / Math.sin(d), B = Math.sin(i / n * d) / Math.sin(d);
    const [x, y, z] = p.map((c, j) => A * c + B * q[j]);
    let lon = Math.atan2(y, x) / rad;
    lon += 360 * Math.round((last - lon) / 360);
    last = lon;
    return [Math.atan2(z, Math.hypot(x, y)) / rad, lon];
  });
}

/** One line of world.json as latitudes and longitudes, moved `shift` degrees. */
export function line(steps, shift = 0) {
  const points = [];
  let lon = 0, lat = 0;
  for (let i = 0; i < steps.length; i += 2) {
    lon += steps[i]; lat += steps[i + 1];
    points.push([lat / 100, lon / 100 + shift]);
  }
  return points;
}

const get = path => ask(`plans/${path}`), post = (path, body) => ask(`plans/${path}`, body);

const box = (label, props, ...after) => el('label', {className: 'tick'}, el('input', {type: 'checkbox', ...props}), label, ...after);
const pick = (label, options, props = {}) => el('label', {}, `${label} `, el('select', props,
  options.map(([value, text]) => el('option', {value}, text))));
const ticked = part => [...part.querySelectorAll('input:checked')].map(input => input.value);
/** A number field: null when empty, and what the station refuses when it holds no number. */
export const amount = input => input.validity.badInput ? 'not a number' : input.value === '' ? null : Number(input.value);
const duration = s => s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`;

/** The map and the tables beside it. The two pages share the one, so a choice made on it stays. */
class Findings {
  constructor(setup, chosen, onChoice) {
    this.setup = setup; this.chosen = chosen; this.onChoice = onChoice;
    this.receptions = []; this.soundings = []; this.peers = []; this.dropped = 0; this.plan = null;
    const change = () => this.draw();
    this.band = pick('Band', [['', 'All'], ...setup.bands.map(b => [b, `${b} m`])], {onchange: change});
    this.age = pick('Age', AGES, {onchange: change});
    this.age.querySelector('select').value = '24';
    this.source = pick('Source', [['', 'All'], ...SOURCES.map(s => [s, s])], {onchange: change});
    this.way = pick('Show', [['', 'Both ways'], ['heard us', 'Who heard us'], ['we heard', 'Whom we heard']], {onchange: change});
    this.mode = pick('Mode', [['', 'All'], ...setup.modes.map(m => [m.name, MODE_NAMES[m.name] ?? m.name])], {onchange: change});
    this.kind = pick('Kind', [['', 'All'], ['mail', 'Mail gateways'], ['bbs', 'BBSs'], ['chat', 'Chat stations']], {onchange: change});
    this.search = el('input', {type: 'search', placeholder: 'Callsign', ariaLabel: 'Callsign', oninput: change});
    this.only = box('Stations to call', {checked: false, onchange: change});
    this.aprs = []; this.withAprs = box('APRS stations', {checked: true, onchange: change});
    this.reopened = el('p', {className: 'reopened', hidden: true});
    this.canvas = el('div', {className: 'map', role: 'img', ariaLabel: 'Map of the soundings; the tables below have the same facts'});
    this.legend = el('p', {className: 'key'},
      el('i', {className: 'us'}), 'heard us ', el('i', {className: 'them'}), 'we heard ', el('i', {className: 'peer'}), 'could be called ', el('i', {className: 'aprs'}), 'APRS');
    this.bands = el('div', {className: 'scroll'}); this.heard = el('div', {className: 'scroll'}); this.callable = el('div', {className: 'scroll callable'}); this.reports = el('div', {className: 'scroll'});
    this.callHead = el('h2', {}, 'Stations to call');
    this.element = el('div', {className: 'findings'},
      el('div', {className: 'filters'}, this.band, this.age, this.source, this.way, this.only, this.withAprs),
      this.reopened, this.canvas, this.legend,
      setup.station.lat === null && el('p', {className: 'warn'},
        'Set grid under [station] in the station file to see paths and distances.'),
      el('h2', {}, 'Bands'), this.bands, el('h2', {}, 'Heard'), this.heard, el('h2', {}, 'APRS stations heard'), this.reports,
      this.callHead, el('div', {className: 'filters'}, this.search, this.mode, this.kind), this.callable);
  }

  value(part) { return part.querySelector('select').value; }

  get filter() {
    return {band: Number(this.value(this.band)) || null, hours: Number(this.value(this.age)),
      source: this.value(this.source), way: this.value(this.way), plan: this.plan};
  }

  async show() {
    if (!this.map) {
      const home = this.setup.station;
      this.map = L.map(this.canvas, {minZoom: 1, maxZoom: 7, zoomSnap: .5, attributionControl: false, worldCopyJump: false})
        .setView(home.lat === null ? [25, -40] : [home.lat, home.lon], 3);
      this.placed = L.layerGroup().addTo(this.map);
      this.peerDots = L.layerGroup().addTo(this.map);
      this.paths = L.layerGroup().addTo(this.map);
      this.spots = L.layerGroup().addTo(this.map);
      fetch('world.json').then(answer => answer.json()).then(world => {
        const pane = this.map.createPane('world');
        pane.style.zIndex = 150;
        for (const [kind, shape] of [['land', L.polygon], ['states', L.polyline], ['borders', L.polyline]]) {
          shape([-360, 0, 360].flatMap(shift => world[kind].map(steps => kind === 'land' ? [line(steps, shift)] : line(steps, shift))),
            {pane: 'world', interactive: false, className: `world-${kind}`, weight: kind === 'states' ? .5 : .8}).addTo(this.map);
        }
      }).catch(() => {});
    }
    this.map.invalidateSize();
    await this.refresh();
  }

  async refresh() {
    const [found, listed, heard] = await Promise.all([get('map'), get('peers'), get('aprs')]);
    Object.assign(this, found, listed, heard);
    this.draw(true);
  }

  /** Fresh APRS reports, with the view left where it is. */
  async listen() {
    Object.assign(this, await get('aprs'));
    this.drawAprs();
  }

  reopen(plan) {
    this.plan = plan?.id ?? null;
    this.reopened.hidden = !plan;
    if (plan) this.reopened.replaceChildren(`Showing only the sounding of ${when(plan.created)}. `,
      el('button', {type: 'button', onclick: () => this.reopen(null)}, 'Show all again'));
    this.draw(true);
  }

  listed() {
    const {band} = this.filter, mode = this.value(this.mode), kind = this.value(this.kind), q = this.search.value.trim().toUpperCase();
    return this.peers.filter(p => (!band || p.band === band) && (!mode || p.mode === mode) && (!q || p.call.toUpperCase().includes(q))
      && (!kind || (kind === 'bbs' ? p.bbs : p.kind === kind)))
      .sort((a, b) => (b.chance ?? -1) - (a.chance ?? -1));
  }

  draw(fit = false) {
    const rows = filtered(this.receptions, this.filter), peers = this.listed(), home = this.setup.station;
    const about = call => {
      const its = rows.filter(r => r.call === call);
      return el('div', {className: 'about'}, el('b', {}, call), ` ${its[0].grid} ${miles(its[0].miles)}`, el('ul', {}, its.slice(0, 12).map(r => el('li', {},
        `${r.band} m, ${r.way}: `, el('b', {}, signal(r.snr) || 'heard'), ` ${r.mode}`, el('small', {}, `${when(r.at)}, ${r.source}`)))),
        its.length > 12 && `and ${its.length - 12} more in the table`);
    };
    if (this.map) {
      for (const layer of [this.paths, this.spots, this.peerDots]) layer.clearLayers();
      const reach = home.lat === null ? [] : [[home.lat, home.lon]], seen = new Set();
      for (const r of rows) {
        const key = `${r.way}|${r.call}|${r.band}`;
        if (r.lat === null || seen.has(key)) continue;
        seen.add(key);
        const kind = r.way === 'heard us' ? 'us' : 'them';
        const path = home.lat === null ? [[r.lat, r.lon]] : greatCircle([home.lat, home.lon], [r.lat, r.lon]);
        if (path.length > 1) L.polyline(path, {className: `path-${kind}`, weight: 1.5, interactive: false}).addTo(this.paths);
        const at = path.at(-1);
        reach.push(at);
        L.circleMarker(at, {radius: kind === 'us' ? 6 : 8, className: `spot-${kind}`}).bindTooltip(() => el('span', {},
          el('b', {}, r.call), ` ${r.way} on ${r.band} m, ${[r.mode, signal(r.snr)].filter(Boolean).join(' ')}`, el('br'),
          `${miles(r.miles)}; press for all its reports`)).bindPopup(() => about(r.call), {maxWidth: 270, maxHeight: 260}).addTo(this.spots);
      }
      if (this.only.querySelector('input').checked) {
        this.brush ??= L.canvas({padding: .3});
        const color = getComputedStyle(this.element).getPropertyValue('--peer').trim(), places = new Map();
        for (const p of peers) if (p.lat !== null) places.set(`${p.call}|${p.grid}`, [...places.get(`${p.call}|${p.grid}`) ?? [], p]);
        for (const here of places.values()) {
          const [best] = here, evidence = best.evidence !== 'none';
          L.circleMarker([best.lat, best.lon], {
            renderer: this.brush, radius: 4, color, weight: 1.2, fillColor: color, fillOpacity: evidence ? .8 : 0})
            .bindTooltip(() => el('span', {}, el('b', {}, best.call), ` ${miles(best.miles)}`, ...here.slice(0, 5).flatMap(p => [
              el('br'), `${p.band} m ${MODE_NAMES[p.mode] ?? p.mode}: ${p.likely}`]), here.length > 5 && el('br'),
              here.length > 5 && `and ${here.length - 5} more channels`))
            .on('click', () => { this.search.value = best.call; this.draw(); this.callHead.scrollIntoView({block: 'nearest'}); })
            .addTo(this.peerDots);
        }
      }
      if (home.lat !== null) L.circleMarker([home.lat, home.lon], {radius: 5, className: 'home'}).bindTooltip(() =>
        el('span', {}, el('b', {}, home.call || 'This station'), ` ${home.grid}`)).addTo(this.spots);
      if (fit && reach.length < 2 && this.withAprs.querySelector('input').checked)
        reach.push(...onMap(this.aprs, this.filter.hours).map(s => [s.lat, s.lon]));
      if (fit && reach.length > 1) this.map.fitBounds(L.latLngBounds(reach).pad(.15), {maxZoom: 5});
    }
    this.drawBands();
    this.drawHeard(rows);
    this.drawPeers(peers);
    this.drawAprs();
  }

  drawAprs() {
    const on = this.withAprs.querySelector('input').checked, stations = on ? onMap(this.aprs, this.filter.hours) : [];
    const mode = s => MODE_NAMES[s.mode] ?? s.mode, said = s => [s.what, s.weather, s.text].filter(Boolean).join(', ');
    if (this.map) {
      this.placed.clearLayers();
      for (const s of stations.toReversed()) {
        const opacity = 1 - .65 * s.faded, [tall, wide] = s.box;
        if (tall) L.rectangle([[s.lat - tall / 2, s.lon - wide / 2], [s.lat + tall / 2, s.lon + wide / 2]],
          {className: 'aprs-area', opacity, weight: 1, interactive: false}).addTo(this.placed);
        if (s.trail.length > 1) L.polyline(s.trail, {className: 'aprs-trail', opacity, weight: 2, interactive: false}).addTo(this.placed);
        const about = () => el('div', {className: 'about'}, el('b', {}, s.call), ` ${away(s)}`, el('br'), said(s), el('br'),
          el('small', {}, `${mode(s)}, ${when(s.at * 1000)}${s.path ? `, via ${s.path}` : ''}`));
        L.marker([s.lat, s.lon], {opacity, alt: s.call, icon: L.divIcon({className: 'aprs-mark', iconSize: [12, 12], html: el('span', {}, s.call)})})
          .bindTooltip(about).bindPopup(about, {maxWidth: 270}).addTo(this.placed);
      }
    }
    this.reports.replaceChildren(stations.length ? table(['Station', 'Report', 'Distance', 'Time', 'Mode'], stations.slice(0, ROWS).map(s =>
      el('tr', {}, el('th', {scope: 'row'}, s.call), el('td', {}, said(s), el('small', {}, s.position + (s.box[0] ? ', an area' : ''))),
        el('td', {}, away(s)), el('td', {}, when(s.at * 1000)), el('td', {}, mode(s), s.path && el('small', {}, `via ${s.path}`)))))
      : el('p', {className: 'muted'}, on ? 'Reports heard by the packet monitor, chat and beacons appear here.' : 'APRS stations are hidden.'),
      more(stations.length));
  }

  drawBands() {
    const {band} = this.filter;
    this.bands.replaceChildren(table(['Band', 'What the soundings say', 'Last sounded'],
      (band ? [band] : this.setup.bands).map(b => {
        const word = bandWord(b, this.soundings, this.filter);
        return el('tr', {className: `evidence-${word.kind}`}, el('th', {scope: 'row'}, `${b} m`), el('td', {}, word.text), el('td', {}, word.at ?? ''));
      })));
  }

  drawHeard(rows) {
    if (!rows.length) return this.heard.replaceChildren(el('p', {className: 'muted'}, 'Reports appear here after a sounding. Wider filters show older ones.'));
    this.heard.replaceChildren(table(['Station', '', 'Band', 'Signal', 'Distance', 'Time', 'Source'], rows.slice(0, ROWS).map(r =>
      el('tr', {}, el('th', {scope: 'row'}, r.call), el('td', {}, r.way), el('td', {}, `${r.band} m`), el('td', {}, [signal(r.snr), r.mode].filter(Boolean).join(' ')),
        el('td', {}, miles(r.miles)), el('td', {}, when(r.at)), el('td', {}, r.source)))), more(rows.length + this.dropped));
  }

  drawPeers(peers) {
    if (!peers.length) return this.callable.replaceChildren(el('p', {className: 'muted'},
      this.peers.length ? 'Wider filters show more stations.' : 'Load the station lists with: hfmodem console gateways'));
    const channel = p => `${MODE_NAMES[p.mode] ?? p.mode} ${p.band} m`;
    this.callable.replaceChildren(table(['Station', 'Channel', 'Distance', 'Likely', 'Why'], peers.slice(0, ROWS).map(p => el('tr', {className: `evidence-${p.evidence}`},
      el('th', {scope: 'row'}, p.can_call ? box(p.call, {checked: this.chosen.has(p.id), ariaLabel: `Choose ${p.call} on ${channel(p)}`,
        onchange: event => { if (event.target.checked) this.chosen.set(p.id, p); else this.chosen.delete(p.id); this.onChoice(); }}) : p.call),
      el('td', {}, channel(p), el('small', {}, `${mhz(p.dial_hz)} MHz`)), el('td', {}, miles(p.miles)),
      el('td', {}, p.likely, el('small', {}, EVIDENCE[p.evidence])),
      el('td', {}, p.why, p.warnings.map(w => el('small', {className: 'warn'}, w)),
        !p.can_call && el('small', {}, 'Call it from the Chat page.'))))), more(peers.length));
  }
}

const table = (heads, rows) => el('table', {}, el('thead', {}, el('tr', {}, heads.map(head => el('th', {scope: 'col'}, head)))), el('tbody', {}, rows));
const more = count => count > ROWS ? el('p', {className: 'muted'}, `The first ${ROWS} of ${count.toLocaleString()} are listed. Use the filters to see the others.`) : '';

/** What runs now, with the controls for it, at the head of both pages. */
class RunBar {
  constructor(act) {
    this.act = act; this.key = null;
    this.element = el('div', {className: 'running', role: 'status'});
  }

  draw(now) {
    const key = JSON.stringify([now.run, now.busy, now.stopping, now.plan?.progress, now.plan?.steps.map(s => s.state)]);
    if (key === this.key) return;
    this.key = key;
    const {run, plan} = now;
    if (!run) return this.element.replaceChildren(el('b', {}, now.busy ?? 'Nothing is running'),
      el('span', {}, now.busy ? 'It will not be interrupted. A sounding or a campaign can start when the radio is free.' : 'Nothing is sent until you press a start button.'));
    const steps = plan?.steps ?? [], step = steps.find(s => s.state === 'running');
    const asking = !step && steps.some(s => s.state === REPORTS);
    const over = steps.filter(s => !['waiting', 'running', REPORTS].includes(s.state)).length, sounding = plan?.goal === 'sound';
    const word = now.stopping ? 'Stopping' : run.starting ? 'Starting' : run.pause ? (step ? 'Pausing after this step' : 'Paused') : 'Running';
    this.element.replaceChildren(
      el('b', {className: 'live'}, `${sounding ? 'Sounding' : 'Campaign'}: ${word}`),
      el('span', {}, run.pause && run.why ? `${run.why} ` : '', step ? `Now: ${stepName(step)}. ` : asking ? 'The radio is free; the reports come next. ' : '', `${over} of ${steps.length} steps done. `,
        run.page ? 'It goes on if you close this page.' : 'It was started in a terminal.'),
      el('span', {className: 'buttons'},
        el('button', {type: 'button', disabled: now.stopping, onclick: () => this.act('pause', {id: run.id, pause: !run.pause})}, run.pause ? 'Go on' : 'Pause'),
        step && el('button', {type: 'button', disabled: now.stopping, onclick: () => this.act('skip', {id: run.id, step: step.id})}, 'Skip this step'),
        el('button', {type: 'button', className: 'stop', onclick: () => this.act('stop', {})}, now.stopping ? 'Stop at once' : 'Stop')));
  }
}

/** `vara-chat` as "VARA chat", and `hear-ft8` as "FT8"; the beacons are a plain word. */
export const signalName = name => name === 'hear-beacons' ? 'beacons'
  : name.replace('hear-', '').toUpperCase().replace('-CHAT', ' chat').replace(/^(FREEDV|RADEV2)$/, 'RADE V2').replace(/^PACEV1$/, 'PACE V1');
const stepName = s => s.do === 'sound' ? `${s.signal.startsWith('hear-') ? 'Listen for' : 'Sound with'} ${signalName(s.signal)} on ${s.band_m} m`
  : `Call ${s.call ?? ''} on ${s.band_m} m, ${MODE_NAMES[s.mode] ?? s.mode}`;

/** A plan as a list of steps, with what each would send, what it came to, and the order to change. */
function steps(plan, {running, order, skip} = {}) {
  const sends = new Map(plan.sends.map(s => [`${s.signal}|${s.band_m}`, s]));
  const waiting = plan.steps.filter(s => s.state === 'waiting');
  return el('ol', {className: 'steps'}, plan.steps.map(s => {
    const send = s.do === 'sound' && s.state === 'waiting' ? sends.get(`${s.signal}|${s.band_m}`) : null, at = waiting.indexOf(s);
    const move = (by, label, sign) => el('button', {type: 'button', ariaLabel: `${label} ${stepName(s)}`, title: label,
      disabled: at + by < 0 || at + by >= waiting.length, onclick: () => {
        const ids = waiting.map(w => w.id); ids.splice(at + by, 0, ...ids.splice(at, 1)); order(ids);
      }}, sign);
    return el('li', {className: `step-${s.state.split(' ')[0]}`},
      el('div', {}, el('b', {}, stepName(s)), el('span', {className: 'state'}, s.state)),
      el('p', {}, s.why ?? '', s.dial_hz ? `. Dial ${mhz(s.dial_hz)} MHz.` : ''),
      send && el('p', {className: send.why_not ? 'warn' : 'send'}, sendWord(send)),
      s.results.map(r => el('p', {className: 'result'}, `${when(r.at)}: ${r.said}`)),
      at >= 0 && order && el('div', {className: 'buttons'}, move(-1, 'Move up', '\u2191'), move(1, 'Move down', '\u2193'),
        el('button', {type: 'button', ariaLabel: `Leave out ${stepName(s)}`, onclick: () => order(waiting.filter(w => w !== s).map(w => w.id))}, 'Leave out')),
      at >= 0 && running && el('div', {className: 'buttons'}, el('button', {type: 'button', ariaLabel: `Skip ${stepName(s)}`, onclick: () => skip(s.id)}, 'Skip')));
  }));
}

export function sendWord(s) {
  if (s.why_not) return `Nothing on ${s.band_m} m: ${s.why_not}`;
  if (!s.times && s.dial_reason) return `${s.dial_reason}. Listens on USB. Sends nothing.`;
  if (!s.times) return `Listens on dial ${mhz(s.dial_hz)} MHz. Sends nothing.`;
  return `Sends \u201c${s.text}\u201d ${s.times === 1 ? 'once' : `${s.times} times`}, ${duration(s.seconds)} each, between ${mhz(s.low_hz)} and ${mhz(s.high_hz)} MHz`
    + (s.dial_reason ? `, USB dial ${s.dial_reason}` : ['ohfd', 'radev2', 'pacev1', 'freedv'].includes(s.signal) ? `, dial ${mhz(s.dial_hz)} MHz USB` : '')
    + (s.power_w ? `, at ${s.power_w} W.` : ', at the power the radio is set to.');
}

/** What a campaign holds itself to. */
export const limitsWord = plan => `At most ${plan.limits.minutes} min, and ${plan.limits.tries} call${plan.limits.tries === 1 ? '' : 's'} to each station, `
  + (plan.power_w ? `at ${plan.power_w} W.` : 'at the power the radio is set to.');

/** What the page shows is what a press starts. `read` gives the choices as the form has them now; a plan made from
    any others is old and cannot be started. The choices go with the press for the station to check. */
export class Draft {
  constructor(read, draw, ask) { Object.assign(this, {read, draw, ask}); this.plan = this.choices = this.last = null; this.turn = 0; }

  /** Drop the plan shown and any on its way. */
  change() { this.turn++; this.plan = null; this.refused = false; this.draw(); }

  async make() {
    this.change();
    const turn = this.turn, choices = this.read(), plan = await this.ask({...choices, ...(this.last ? {replaces: this.last} : {})});
    if (turn !== this.turn) return;
    if (plan) this.last = plan.id;
    this.plan = plan; this.choices = choices; this.refused = !plan;
    this.draw();
  }

  get fresh() { return Boolean(this.plan) && JSON.stringify(this.read()) === JSON.stringify(this.choices); }

  get press() { return this.fresh ? {id: this.plan.id, revision: this.plan.revision, choices: this.choices} : null; }
}

/** How much the soundings of a plan would send, in a line. */
export function total(sends) {
  const real = sends.filter(s => !s.why_not && s.times), count = real.reduce((n, s) => n + s.times, 0);
  return count ? `${count} transmission${count === 1 ? '' : 's'} on ${new Set(real.map(s => s.band_m)).size} band(s), ${duration(real.reduce((n, s) => n + s.times * s.seconds, 0))} on the air in all`
    : 'Nothing is sent';
}

export async function mount(setup) {
  const chosen = new Map(), here = {now: null, open: null};
  const panels = ['sounding', 'campaigns'].map(name => el('section', {id: `${name}Panel`, className: 'plans', hidden: true}));
  document.body.append(...panels);
  const [soundPanel, campaignPanel] = panels;
  const note = el('p', {className: 'answer', role: 'alert', hidden: true});
  const say = (text, bad = false) => { note.textContent = text; note.hidden = !text; note.classList.toggle('warn', bad); };
  const attempt = async (what, ...rest) => {
    say('');
    try { return await what(...rest); } catch (error) { say(error.message, true); return null; }
  };
  const act = async (path, body) => {
    const answer = await attempt(post, path, body);
    if (answer?.detail) say(answer.detail, answer.state === 'failed');
    await poll();
  };
  const bar = new RunBar(act);
  const findings = new Findings(setup, chosen, () => campaign.drawChosen());
  const power = () => el('input', {type: 'number', min: 0, step: 'any', max: setup.clamp_w ?? 1500, placeholder: setup.power_w ? `${setup.power_w}` : 'as set'});
  const report = () => box('Tell PSKReporter whom we hear', {checked: setup.report.on, disabled: !setup.report.can});
  const reportWord = el('small', {}, setup.report.can
    ? `Reporting is ${setup.report.on ? 'on' : 'off'} in the station file. This changes it for one run.`
    : 'Set your callsign and grid in the station file to report.');
  const signalBoxes = sends => el('div', {className: 'choices'}, setup.signals.filter(s => s.ready && s.sends === sends).map(s => el('div', {},
    box(signalName(s.name), {value: s.name, disabled: sends && !setup.transmit}), el('small', {}, `${s.what[0].toUpperCase()}${s.what.slice(1)}.`))),
    sends && !setup.transmit && el('small', {className: 'warn'}, 'Transmitting is off in the station file.'),
    );
  const bandBoxes = marked => el('div', {className: 'ticks'}, setup.bands.map(b => box(`${b} m`, {value: b, checked: marked.includes(b)})));

  /** What the station's list of plans has that belongs on a page. */
  const past = (listed, mine, open) => {
    const rows = listed.filter(mine);
    return rows.length ? el('ul', {className: 'past'}, rows.slice(0, 40).map(p => el('li', {}, el('button', {type: 'button', onclick: () => open(p)},
      when(p.created), el('small', {}, p.goal === 'sound' ? `${p.signals.map(s => `${s.startsWith('hear-') ? 'listened for ' : ''}${signalName(s)}`).join(', ')} on ${p.bands.join(', ')} m`
        : `${TASKS[p.goal] ?? p.goal}: ${p.called} of ${p.calls} called${p.waiting ? `, ${p.waiting} waiting` : ''}`)))))
      : el('p', {className: 'muted'}, 'They are kept here once made.');
  };

  const sound = new class {
    constructor() {
      this.bands = bandBoxes([40, 20]);
      const way = (sends, label) => el('label', {}, el('input', {type: 'radio', name: 'sends', checked: sends === setup.transmit, oninput: () => this.choose(sends)}), label);
      this.sent = signalBoxes(true); this.listened = signalBoxes(false);
      const marked = (setup.transmit ? this.sent : this.listened).querySelector('input[value$=ft8]');
      if (marked) marked.checked = true;
      this.power = power(); this.report = report();
      this.plan = el('div'); this.past = el('div'); this.output = el('pre', {tabIndex: 0, ariaLabel: 'What the run says'});
      this.live = el('div', {hidden: true}, el('h2', {}, 'Now'), this.steps = el('div'), this.output);
      this.form = el('form', {onsubmit: event => event.preventDefault(), oninput: () => this.changed()},
        el('h2', {}, 'New sounding'), el('fieldset', {}, el('legend', {}, 'Bands'), this.bands),
        el('div', {className: 'way', role: 'radiogroup', ariaLabel: 'Send, or only listen'}, way(true, 'Send'), way(false, 'Listen only')),
        this.sent, this.listened, this.watts = el('label', {}, 'Power, W ', this.power), this.report, reportWord.cloneNode(true));
      this.plan.className = 'made';
      this.element = el('div', {className: 'side'}, this.live, el('div', {className: 'new'}, this.form, this.plan), el('h2', {}, 'Past soundings'), this.past);
      this.draft = new Draft(() => this.read(), () => this.show(), body => attempt(post, 'draft', body));
      this.choose(setup.transmit);
    }

    choose(sends) {
      this.sends = sends;
      this.sent.hidden = this.watts.hidden = !sends;
      this.listened.hidden = sends;
    }

    changed() {
      this.draft.change();
      clearTimeout(this.soon);
      this.soon = setTimeout(() => this.work(), 300);
    }

    started() { this.draft.change(); this.plan.replaceChildren(); }

    async work() {
      const {bands, signals} = this.read();
      if (bands.length && signals.length) await this.draft.make();
    }

    read() {
      return {goal: 'sound', bands: ticked(this.bands).map(Number), signals: ticked(this.sends ? this.sent : this.listened),
        power_w: this.sends ? amount(this.power) : null, report: this.report.querySelector('input').checked, minutes: 1440};
    }

    show() {
      const {plan} = this.draft, go = this.plan.querySelector('.go');
      if (this.draft.refused) return this.plan.replaceChildren();
      if (!plan && go && ticked(this.bands).length && ticked(this.sends ? this.sent : this.listened).length) {
        go.disabled = true; go.textContent = 'Working out the new choices';
        return;
      }
      if (!plan) return this.plan.replaceChildren(el('p', {className: 'muted'}, 'Choose bands and a signal to see what goes out before anything does.'));
      const listens = plan.sends.every(s => !s.times), able = plan.sends.some(s => !s.why_not);
      this.plan.classList.toggle('listens', listens);
      this.plan.replaceChildren(el('h2', {}, listens ? 'Listening only: nothing goes out' : 'What will go out'),
        el('ul', {className: 'sends'}, plan.sends.map(s => el('li', {className: s.why_not ? 'warn' : ''}, el('b', {}, `${s.band_m} m ${signalName(s.signal)} `), sendWord(s)))),
        el('p', {}, `${total(plan.sends)}. About ${Math.max(1, Math.round(plan.steps.reduce((n, s) => n + s.minutes, 0)))} min${listens ? '' : ', with the wait for reports'}.`),
        el('button', {type: 'button', className: 'go', disabled: !able, onclick: () => start(plan, this.draft.press)}, listens ? 'Listen now, send nothing' : 'Transmit this sounding now'),
        el('small', {}, 'Once started it goes on if you close this page. Stop ends it from any browser.'));
    }
  }();

  const campaign = new class {
    constructor() {
      this.bands = bandBoxes([80, 40, 30, 20]);
      this.modes = el('div', {className: 'ticks'}, setup.modes.map(m => box(MODE_NAMES[m.name] ?? m.name, {value: m.name, checked: true})));
      this.task = pick('Task', Object.keys(TASKS).filter(t => t in setup.goals).map(t => [t, TASKS[t]]));
      this.minutes = el('input', {type: 'number', min: 1, max: 1440, value: 60}); this.tries = el('input', {type: 'number', min: 1, max: 9, value: 2});
      this.signals = el('div', {}, signalBoxes(true), el('b', {}, 'Listen only'), signalBoxes(false));
      this.power = power(); this.report = report();
      this.chosen = el('div'); this.plan = el('div'); this.past = el('div');
      this.form = el('form', {onsubmit: event => { event.preventDefault(); this.make(); }, oninput: () => this.mark()}, el('h2', {}, 'New campaign'), this.chosen,
        this.task, el('fieldset', {}, el('legend', {}, 'Bands'), this.bands), el('fieldset', {}, el('legend', {}, 'Modes'), this.modes),
        el('label', {}, 'Stop after, minutes ', this.minutes), el('label', {}, 'Calls to each station, at most ', this.tries), el('label', {}, 'Power, W ', this.power),
        el('fieldset', {}, el('legend', {}, 'Sound first (optional)'), this.signals, this.report, reportWord.cloneNode(true)),
        el('button', {}, 'Make the plan'), el('small', {}, 'This only plans. Nothing is sent.'));
      this.element = el('div', {className: 'side'}, this.plan, this.form, el('h2', {}, 'Saved campaigns'), this.past);
      this.old = el('p', {className: 'warn', role: 'status'}, 'The choices have changed since this plan was made. Make it again to start it.');
      this.drawChosen();
      this.draft = new Draft(() => this.read(), () => this.draft.plan ? this.show(this.draft.plan) : this.mark(), body => attempt(post, 'draft', body));
    }

    /** A saved plan stands by itself; any other belongs to the choices it was made from. */
    get stale() { return Boolean(this.made) && !this.made.saved && !(this.made.id === this.draft.plan?.id && this.draft.fresh); }

    mark() {
      this.old.hidden = !this.stale;
      for (const button of this.plan.querySelectorAll('.needsFresh')) button.disabled = this.stale;
    }

    drawChosen() {
      this.chosen.replaceChildren(chosen.size ? el('ul', {className: 'chosen'}, [...chosen.values()].map(p => el('li', {},
        `${p.call}, ${p.band} m ${MODE_NAMES[p.mode] ?? p.mode} `, el('button', {type: 'button', ariaLabel: `Remove ${p.call} on ${p.band} m`, onclick: () => { chosen.delete(p.id); this.drawChosen(); findings.draw(); }}, '\u00d7'))))
        : el('p', {className: 'muted'}, 'The planner chooses from all stations. Tick the ones you want to choose yourself.'),
        el('button', {type: 'button', onclick: () => findings.callHead.scrollIntoView()}, 'Choose stations'));
      if (this.draft) this.mark();
    }

    read() {
      return {goal: this.task.querySelector('select').value, bands: ticked(this.bands).map(Number), modes: ticked(this.modes), peers: [...chosen.keys()],
        minutes: amount(this.minutes) ?? 60, tries: amount(this.tries) ?? 2, power_w: amount(this.power), signals: ticked(this.signals),
        report: this.report.querySelector('input').checked};
    }

    async make() {
      await this.draft.make();
      if (this.draft.plan) this.plan.scrollIntoView({block: 'nearest'});
    }

    show(plan) {
      this.made = plan;
      if (!plan) return this.plan.replaceChildren();
      const running = here.now?.run?.id === plan.id, left = plan.steps.some(s => s.state === 'waiting');
      const order = ids => {
        const by = new Map(plan.steps.map(s => [s.id, s]));
        this.show({...plan, order: ids, steps: [...plan.steps.filter(s => s.state !== 'waiting'), ...ids.map(id => by.get(id))]});
      };
      this.plan.replaceChildren(this.old, el('h2', {}, `${TASKS[plan.goal] ?? plan.goal}, ${when(plan.created)}`),
        plan.progress.stopped_because && !running ? el('p', {className: 'result'}, plan.progress.stopped_because) : '',
        el('p', {}, limitsWord(plan)), el('p', {}, plan.stop),
        plan.steps.length ? steps(plan, {running, order: running ? null : order, skip: id => act('skip', {id: plan.id, step: id})}) : el('p', {className: 'warn'}, 'Choose more bands, modes or stations to get a plan.'),
        ...plan.notes.map(n => el('p', {className: 'muted'}, `${n[0].toUpperCase()}${n.slice(1)}`)),
        ...(running || !left ? [] : [
          el('p', {}, plan.replan && !plan.order ? 'The order changes with the results as they come in.' : 'Your order is kept, whatever the results are.'),
          el('div', {className: 'buttons'}, el('button', {type: 'button', className: 'go needsFresh', onclick: () => start(plan, plan.saved ? agreed(plan) : this.draft.press && {...this.draft.press, ...agreed(plan)})}, 'Start this campaign now'),
            el('button', {type: 'button', className: 'needsFresh', onclick: async () => { const saved = await attempt(post, 'save', agreed(plan)); if (saved) { this.show(saved); say('Saved on the station. Nothing was sent.'); lists(); } }}, 'Save for later'),
            el('button', {type: 'button', onclick: () => this.show(null)}, 'Close')),
          el('small', {}, 'It transmits when you start it. Once started it goes on if you close this page.')]),
        !left && !running ? el('button', {type: 'button', onclick: () => this.show(null)}, 'Close') : '');
      this.mark();
    }
  }();

  const agreed = plan => ({id: plan.id, revision: plan.revision, ...(plan.order ? {order: plan.order} : {})});

  async function start(plan, press) {
    if (!press) return;
    const started = await attempt(post, 'start', press);
    if (!started) return;
    if (plan.goal === 'sound') { sound.started(); folded(true); } else campaign.show(started);
    await poll(); await lists();
  }

  async function lists() {
    const listed = await get('list').catch(() => []);
    sound.past.replaceChildren(past(listed, p => p.sounded || p.goal === 'sound', p => { findings.reopen(p); findings.canvas.scrollIntoView({block: 'nearest'}); }));
    campaign.past.replaceChildren(past(listed, p => p.goal && p.goal !== 'sound', async p => campaign.show(await attempt(get, `one?id=${encodeURIComponent(p.id)}`))));
  }

  let seen = null;
  async function poll() {
    const now = await get('now').catch(() => null);
    if (!now) return bar.element.replaceChildren(el('b', {className: 'warn'}, 'The station console does not answer. A run that was started goes on.'));
    const before = here.now;
    here.now = now;
    bar.draw(now);
    const goal = now.plan?.goal, progress = JSON.stringify([now.run?.id, now.plan?.revision]);
    sound.live.hidden = !(now.run && now.plan && goal === 'sound');
    if (!sound.live.hidden && progress !== seen) sound.steps.replaceChildren(steps(now.plan, {running: true, skip: id => act('skip', {id: now.plan.id, step: id})}));
    if (progress === seen) return;
    if (now.run && now.plan && goal !== 'sound') campaign.show(now.plan);
    else if (before?.run && !now.run && campaign.made?.id === before.run.id)
      campaign.show(await get(`one?id=${encodeURIComponent(before.run.id)}`).catch(() => null));
    if (seen !== null) { await findings.refresh().catch(() => {}); await lists(); }
    seen = progress;
    if (before?.run && !now.run && !sound.draft.plan) sound.work();
  }

  /** On a phone the map comes first once there is something on it, with the form behind a button. */
  const folded = yes => { soundPanel.classList.toggle('folded', yes); fold.textContent = yes ? 'New sounding' : 'Back to the map'; if (yes) findings.map?.invalidateSize(); };
  const fold = el('button', {type: 'button', className: 'fold', onclick: () => { folded(!soundPanel.classList.contains('folded')); soundPanel.scrollTop = 0; }}, 'Back to the map');
  const open = (name, panel, side) => async () => {
    here.open = name;
    panel.replaceChildren(bar.element, note, fold, side, findings.element);
    fold.hidden = name !== 'sounding';
    findings.only.querySelector('input').checked ||= name === 'campaigns';
    await Promise.all([attempt(() => findings.show()), lists(), poll()]);
    if (name === 'sounding' && findings.soundings.length) folded(true);
    if (name === 'sounding' && !sound.draft.plan && !here.now?.run) await sound.work();
  };
  addView('sounding', soundPanel, open('sounding', soundPanel, sound.element));
  addView('campaigns', campaignPanel, open('campaigns', campaignPanel, campaign.element));
  const output = () => {
    const pre = sound.output, low = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    pre.textContent = watch.run?.plan ? watch.lines.join('\n') : '';
    if (low) pre.scrollTop = pre.scrollHeight;
  };
  let leave = null;
  (async function follow() {
    for (let turn = 1;; turn++) {
      await new Promise(done => setTimeout(done, 2000));
      if (document.hidden || panels.every(panel => panel.hidden)) { leave?.(); leave = null; continue; }
      leave ??= watch.follow(output);
      await poll();
      if (turn % 15 === 0) await findings.listen().catch(() => {});
    }
  })();
}

if (typeof document !== 'undefined') {
  fetch('plans/setup').then(answer => answer.ok ? answer.json() : null).catch(() => null).then(setup => {
    if (!setup) return;
    document.head.append(el('link', {rel: 'stylesheet', href: 'sounding.css'}));
    mount(setup);
  });
}
