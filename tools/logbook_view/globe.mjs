// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import {arc, clamp, course, frame, greyLine, paint, place, project, sun, texture, vector, wrap} from './earth.mjs';

const day = 86400, now = () => Math.floor(Date.now()/1000);
const utc = t => new Date(t*1000).toISOString().slice(0,19).replace('T',' ');
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const unique = a => [...new Set(a.filter(Boolean))];
const byTime = (a, b) => b.at - a.at;
const report = r => r.db == null ? '' : `${r.db > 0 ? '+' : ''}${r.db} dB`;
const band = r => r.band ? r.band + ' m' : '';
const facts = a => a.filter(Boolean).map(esc).join(' · ');
const connection = r => ['contact','call','reply'].includes(r.kind);
const dark = () => matchMedia('(prefers-color-scheme:dark)').matches;
const colours = {VARA:'#058878', PACTOR:'#d7592f', ARDOP:'#8455ae', JS8:'#1968ba', FT8:'#ab396b', WSPR:'#936315'};
function colour(mode, alpha=1) {
  let n = 0;
  for (const c of mode) n = n*31 + c.charCodeAt(0);
  return colours[mode] ? colours[mode]+Math.round(alpha*255).toString(16).padStart(2,'0') :
    `hsl(${n%360} 62% 43% / ${alpha})`;
}

export function example(at) {
  const station = {call:'N0EX', grid:'EN53'}, places = {};
  const grids = 'CN87 FN31 EM12 IO91 DM43 CM87 FN42 EM73 DN70 EN91 CN89 EK09 BK29 HP94 JN18 FN25 QN03 EL96 DN31 EM48 IO63 DM79 IM58 GG66 FM18 CN85 EN52 FK68 JO62 EM83 BP51 PM95 DL98 DM04 FN20 IL18 GF05 RE78 - -'.split(' ');
  const modes = Object.keys(colours), bands = [20,40,20,30,15,20], calls = grids.map((_,i) => `N${i%10}X${String.fromCharCode(65+Math.floor(i/10))}`);
  const events = grids.map((g,i) => {
    const call = calls[i], spot = i%7 === 4, mode = modes[i%6];
    if (i%9 === 5) places[call] = g;
    return {at:at-10-i*i*4, sender:spot ? station.call : call, receiver:spot ? call : station.call, mode,
      kind:spot ? 'report' : i%2 ? 'beacon' : 'CQ', band:bands[i%6], db:8-i%26, chat:i%6<4,
      source:spot ? 'PSKReporter' : 'Our receiver', grid:places[call] ? '' : g, located:call};
  });
  for (const [a,b,kind,age] of [[0,1,'contact',18],[2,3,'reply',43],[0,4,'beacon',65],[7,5,'contact',83]]) {
    events.push({at:at-age, sender:calls[a], receiver:calls[b], kind, mode:'VARA', band:20, chat:true,
      source:kind === 'beacon' ? 'Peer heard list' : 'Decoded '+kind, db:-4});
  }
  const entries = Array.from({length:2400}, (_,i) => {
    const k = (i*17+2)%40, t = at-6-i*17800;
    return {id:'example-'+i, started_utc:new Date(t*1000).toISOString(), call:calls[k], grid:grids[k],
      my_grid:i%8 === 2 ? 'EM19' : station.grid, protocol:modes[i%4], band_m:[20,40,15][i%3],
      dial_hz:[14105000,7105000,21078000][i%3], tx_w:25, reached:['connect'], duration_s:110,
      rst_sent:'+03', rst_rcvd:'-07', tx_bytes:480+i, rx_bytes:980+i, speed:{top:'L4'},
      mail:{sent:i%3 === 1 ? 1 : 0, received:i%4 === 3 ? 2 : 0}, application:'CHAT'};
  });
  return {station, places, events, entries};
}

export function contacts(entries, me) {
  return entries.filter(e => e.reached.some(x => x === 'connect' || x === 'qso')).map(e => {
    const [sender, receiver] = e.local_role === 'called' ? [e.call,me] : [me,e.call];
    return {e, at:Date.parse(e.started_utc)/1000, mode:e.protocol.toUpperCase(), band:e.band_m,
      call:e.call, point:place(e.grid), home:e.my_grid_source === 'Station settings' ? null : place(e.my_grid), grid:e.grid, origin:e.grid_source || 'Logbook',
      sender, receiver, located:e.call, kind:'contact', source:'Our logbook', chat:/chat/i.test(e.application),
      moved:!!(e.mail?.sent || e.mail?.received || e.mail?.delivered)};
  }).sort(byTime);
}

export function live(data, log, time, seconds, accepts) {
  const me = data.station.call, home = place(data.station.grid);
  const events = [...data.events, ...log].filter(r => r.at > time-day && r.at <= time).sort(byTime);
  const located = new Map(), stations = new Map(), paths = new Map();
  for (const r of events) {
    if (!r.grid || located.has(r.located) || !place(r.grid)) continue;
    located.set(r.located, {grid:r.grid, origin:r.origin || r.source, fixed:r.at});
  }
  const history = events.filter(r => time-r.at < seconds && accepts(r));
  for (const r of history) {
    for (const call of [r.sender,r.receiver]) {
      if (!call || call === me || stations.has(call)) continue;
      const location = located.get(call) || {grid:data.places[call], origin:'Station list'};
      stations.set(call, {...r, ...location, home, call, point:place(location.grid),
        db:call === r.receiver && connection(r) ? null : r.db,
        kind:call === r.receiver && !connection(r) ? 'listener' : r.kind});
    }
    const own = r.sender === me || r.receiver === me;
    const here = r.e ? r.home : home;
    const from = r.sender === me ? here : stations.get(r.sender)?.point;
    const to = r.receiver === me ? here : stations.get(r.receiver)?.point;
    const working = connection(r);
    const lifetime = r.e?.duration_s ?? 180;
    if (!from || !to || working && time-r.at > lifetime) continue;
    const key = [r.sender,r.receiver,working].join();
    if (!paths.has(key)) paths.set(key,{from,to,own,working,r,count:1});
  }
  return {rows:[...stations.values()], paths:[...paths.values()], history, homes:home ? [home] : []};
}

export function logged(rows) {
  const homes = new Map(), paths = new Map();
  for (const r of rows) {
    if (r.home) homes.set(String(r.home), r.home);
    if (!r.point || !r.home) continue;
    const key = [r.home,r.point].join();
    const path = paths.get(key);
    if (path) path.count++;
    else paths.set(key, {from:r.home, to:r.point, r, own:true, working:false, count:1});
  }
  return {rows, homes:[...homes.values()], paths:[...paths.values()]};
}

function screen(canvas, select) {
  const pen = canvas.getContext('2d'), base = document.createElement('canvas');
  const overlay = canvas.nextElementSibling, dots = overlay.getContext('2d');
  const reduced = matchMedia('(prefers-reduced-motion:reduce)');
  let mask, home, centre = [0,0], zoom = 1, pan = [0,0], flat = false, last = '', timer, pending;
  let animation, scene, hits = [], motion = [], moving = false;
  const pointers = new Map();
  let dragged, first;
  const radius = () => .465*Math.min(canvas.clientHeight,canvas.clientWidth)*zoom;
  function request(quick=false) {
    if (quick) {
      moving = true;
      clearTimeout(timer);
      timer = setTimeout(() => { moving = false; request(); }, 140);
    }
    pending ||= requestAnimationFrame(draw);
  }
  function reset() {
    centre = home || [0,0]; pan = [0,0]; zoom = 1; request();
  }
  function scale(n) {
    const before = zoom;
    zoom = clamp(zoom*n,1,18);
    pan = pan.map(x => x*zoom/before);
    if (zoom === 1) pan = [0,0];
    request(true);
  }
  function drag(dx,dy) {
    const r = radius();
    if (flat) {
      if (zoom > 1) pan = pan.map((p,i) => clamp(p+[dx,dy][i],-r,r));
    } else centre = [clamp(centre[0]+dy*65/r,-90,90),wrap(centre[1]-dx*80/r)];
    request(true);
  }
  canvas.onwheel = e => { e.preventDefault(); scale(Math.exp(-clamp(e.deltaY,-140,140)*.003)); };
  canvas.onkeydown = e => {
    const f = {'+':()=>scale(1.35),'=':()=>scale(1.35),'-':()=>scale(1/1.35), Home:reset,
      ArrowUp:()=>drag(0,40),ArrowDown:()=>drag(0,-40),ArrowLeft:()=>drag(40,0),ArrowRight:()=>drag(-40,0)}[e.key];
    if (f) { e.preventDefault(); f(); }
  };
  const span = () => {
    const [a,b] = pointers.values();
    return Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY);
  };
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,e); first = e; dragged = pointers.size > 1;
  };
  canvas.onpointermove = e => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const before = pointers.size === 2 && span();
    pointers.set(e.pointerId,e);
    if (before) return scale(span()/before);
    if (!dragged && Math.hypot(e.clientX-first.clientX,e.clientY-first.clientY) < 4) return;
    dragged = true; drag(e.clientX-prev.clientX,e.clientY-prev.clientY);
  };
  canvas.onpointercancel = e => pointers.delete(e.pointerId);
  canvas.onpointerup = e => {
    pointers.delete(e.pointerId);
    if (dragged) return;
    const hit = hits.findLast(h => h.path ? pen.isPointInStroke(h.curve,e.offsetX*canvas.width/canvas.clientWidth,
      e.offsetY*canvas.height/canvas.clientHeight) : Math.hypot(h.x-e.offsetX,h.y-e.offsetY) <= h.size);
    if (hit) select(hit);
  };

  function draw() {
    pending = null;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!mask || !scene || !w || !h) return;
    const {model, time, grid, zones, grey, book, seconds, selected} = scene;
    const dpr = Math.min(2,devicePixelRatio), r = radius(), cx = w/2+pan[0], cy = h/2+pan[1];
    canvas.width = w*dpr; canvas.height = h*dpr;
    pen.scale(dpr,dpr);
    const view = frame(centre), solar = sun(time);
    const xy = v => {
      const q = project(view(v),flat);
      return q && [cx+r*q[0],cy+r*q[1]];
    };
    const quick = moving || scene.playing;
    const key = [w,h,r,centre,pan,flat,Math.floor(time/60),quick,dark()].join();
    if (last !== key) {
      const factor = Math.min(quick ? 1 : 3,(moving ? 420 : quick ? 850 : 1400)/Math.max(w,h));
      base.width = Math.ceil(w*factor);
      base.height = Math.ceil(h*factor);
      paint(base,mask,centre,flat,solar,r*factor,dark(),pan[0]*factor,pan[1]*factor);
      base.scaleFactor = factor; last = key;
    }
    const bw = base.width/base.scaleFactor, bh = base.height/base.scaleFactor;
    pen.drawImage(base,(w-bw)/2,(h-bh)/2,bw,bh);
    hits = []; motion = [];
    function disc(x,y,size,fill,edge,width=1) {
      pen.beginPath(); pen.arc(x,y,size,0,2*Math.PI); pen.fillStyle=fill; pen.fill();
      if (edge) { pen.lineWidth=width; pen.strokeStyle=edge; pen.stroke(); }
    }
    function line(points, stroke, width, path) {
      const curve = new Path2D();
      const stride = moving && path && !path.working ? 4 : 1;
      let prev;
      for (let i=0; i<points.length+stride-1; i+=stride) {
        const p = xy(points[Math.min(i,points.length-1)]);
        if (p) {
          if (!prev || flat && Math.hypot(p[0]-prev[0],p[1]-prev[1]) > r*.2) curve.moveTo(...p);
          else curve.lineTo(...p);
        }
        prev = p;
      }
      pen.lineWidth=width; pen.strokeStyle=stroke; pen.stroke(curve);
      if (path) hits.push({path,curve});
    }
    const label = (text,x,y,align='center') => {
      pen.textAlign=align; pen.textBaseline='middle'; pen.lineJoin='round';
      pen.lineWidth=3; pen.strokeStyle='#f3f6ebe8'; pen.strokeText(text,x,y);
      pen.fillStyle='#122f38'; pen.fillText(text,x,y);
    };
    pen.font='11px monospace';
    if (grid || zones) {
      const trace = (count,f) => line(Array.from({length:count+1},(_,i)=>vector(f(i))),'#233f5090',.7);
      if (grid) for (let lat=-80;lat<=80;lat+=10) trace(360,i=>[lat,i-180]);
      for (const step of [grid && 20,zones && 15].filter(Boolean)) {
        for (let lon=-180;lon<180;lon+=step) trace(180,i=>[i-90,lon+(step===15?7.5:0)]);
      }
      if (grid && zoom >= 2) for (let i=0;i<18;i++) for (let j=0;j<18;j++) {
        const p=xy(vector([j*10-85,i*20-170]));
        if (p) label(String.fromCharCode(65+i,65+j),...p);
      }
      if (zones) for (let i=-12;i<12;i++) {
        const p=xy(vector([centre[0],15*i]));
        if (p) label((i>0?'+':'')+i,...p);
      }
    }
    if (grey && home) {
      pen.setLineDash([7,5]); line(greyLine(home,solar),'#ffc963',2); pen.setLineDash([]);
    }
    const daylight = xy(vector(solar));
    if (daylight) {
      disc(...daylight,15,'#ffcd4955'); disc(...daylight,8,'#ffd349','#fff9cf',2);
    }
    const strong = [];
    for (const path of model.paths) {
      const {r:row,working,count} = path;
      if (working || selected && [row.call,row.sender,row.receiver].includes(selected)) { strong.push(path); continue; }
      path.points ||= arc(path.from,path.to);
      line(path.points,book ? colour(row.mode,.81) : '#84adbac0',book ? 1+Math.log2(count)*.6 : 1,path);
    }
    for (const path of strong) {
      path.points ||= arc(path.from,path.to);
      const ours = path.working && path.own;
      line(path.points,'#ffffffb0',ours ? 5 : 3.5);
      line(path.points,ours ? '#dc4a21' : path.working ? '#087467' : colour(path.r.mode),ours ? 3 : 2,path);
      if (path.working) motion.push(path);
    }
    const groups = [], seen = new Set(), bins = new Map();
    for (const row of model.rows) {
      if (!row.point || book && !row.home) continue;
      const key = row.call+row.grid;
      if (seen.has(key)) continue;
      seen.add(key);
      const p = xy(vector(row.point));
      if (!p || p[0]<0 || p[0]>w || p[1]<0 || p[1]>h) continue;
      const [x,y] = p;
      const bin = Math.floor(x/20)+Math.floor(y/20)*10000;
      let group;
      for (const offset of [0,-1,1,-10000,10000,-10001,10001,-9999,9999]) {
        const other = bins.get(bin+offset);
        if (other && Math.hypot(other.x-x,other.y-y)<20) { group=other; break; }
      }
      if (!group) {
        group={x,y,rows:[],size:14};
        groups.push(group);
        bins.set(bin,group);
      }
      group.rows.push(row);
    }
    const occupied = groups.map(g=>[g.x-11,g.y-11,g.x+11,g.y+11]);
    const names = [], origins=[];
    for (const point of model.homes) {
      const p=xy(vector(point));
      if (!p) continue;
      const [x,y] = p;
      occupied.push([x-11,y-11,x+11,y+11]); names.push([scene.me,x,y]); origins.push(p);
    }
    pen.font='bold 12px monospace';
    for (const g of groups) {
      const {x,y,rows} = g, row = rows.find(r=>r.call===selected) || rows[0];
      const many = rows.length>1;
      pen.globalAlpha = book || row.call===selected ? 1 : Math.max(.36,1-.65*(time-row.at)/seconds);
      if (row.call===selected) disc(x,y,14,'#fff7','#d54b22',2);
      disc(x,y,many ? 10 : 5.4,colour(row.mode),'white',1.6);
      if (many) {
        pen.textAlign='center'; pen.textBaseline='middle'; pen.fillStyle='white'; pen.fillText(rows.length,x,y,18);
      } else names.push([row.call,x,y]);
      hits.push(g);
    }
    pen.globalAlpha=1;
    for (const [x,y] of origins) {
      disc(x,y,8,'#fff','#1d3637',2); disc(x,y,4,'#d34826');
    }
    for (const [name,x,y] of names) {
      const width=pen.measureText(name).width;
      for (const [l,t] of [[x+13,y],[x-width-13,y],[x-width/2,y-21],[x-width/2,y+21]]) {
        if (l<3 || t<10 || t>h-10 || l+width>w-3 ||
          occupied.some(([a,b,c,d])=>l<c && l+width>a && t-8<d && t+8>b)) continue;
        occupied.push([l-4,t-8,l+width+4,t+8]); label(name,l,t,'left'); break;
      }
    }
    pen.lineWidth=12;
    cancelAnimationFrame(animation);
    overlay.width = canvas.width; overlay.height = canvas.height;
    dots.scale(dpr,dpr);
    if (motion.length) animate();
    function animate() {
      if (pending || !canvas.clientWidth) return;
      dots.clearRect(0,0,w,h);
      for (const path of motion) {
        const t = reduced.matches ? .65 : performance.now()%3000/3000;
        const u=t*(path.points.length-1), i=Math.floor(u);
        const a=xy(path.points[i]), b=xy(path.points[i+1]);
        if (a && b && Math.hypot(a[0]-b[0],a[1]-b[1])<r*.2) {
          dots.save();
          dots.translate(a[0]+(b[0]-a[0])*(u-i),a[1]+(b[1]-a[1])*(u-i));
          dots.rotate(Math.atan2(b[1]-a[1],b[0]-a[0]));
          dots.beginPath(); dots.moveTo(6,0); dots.lineTo(-5,-4); dots.lineTo(-3,0); dots.lineTo(-5,4); dots.closePath();
          dots.fillStyle='white'; dots.fill(); dots.strokeStyle='#263f3e'; dots.stroke();
          dots.restore();
        }
      }
      if (!reduced.matches) animation = requestAnimationFrame(animate);
    }
  }
  reduced.onchange=()=>request();
  new ResizeObserver(()=>request()).observe(canvas);
  matchMedia('(prefers-color-scheme:dark)').onchange = () => request();
  return {
    load(world) { mask=texture(world); request(); },
    update(next) {
      scene = next;
      if (String(home)!==String(scene.home) || flat!==scene.flat) { home=scene.home; flat=scene.flat; reset(); }
      request();
    },
    reset, scale
  };
}

const markup = `
<link rel="stylesheet" href="globe.css">
<main>
  <header>
    <div><h2 id="who"></h2><span id="example" hidden>Example · 40 invented stations and a sample logbook</span></div>
    <nav>
      <div class="switch"><button id="live">Live</button><button id="book">Logbook</button></div>
      <div class="switch"><button id="sphere">Globe</button><button id="flat" title="True distance and bearing from your station">Flat</button></div>
      <button id="back">Map &amp; log</button>
    </nav>
  </header>
  <div class="filters">
    <select id="age" aria-label="Heard within"><option value="900">Last 15 min</option><option value="3600">Last hour</option>
      <option value="10800" selected>Last 3 hours</option><option value="21600">Last 6 hours</option><option value="86400">Last 24 hours</option></select>
    <select id="band" aria-label="Band"></select><select id="mode" aria-label="Mode"></select>
    <label><input id="chat" type="checkbox"> CHAT only</label>
    <label hidden>From <input id="since" type="date"></label><label hidden>Through <input id="until" type="date"></label>
    <input id="call" type="search" placeholder="Station" aria-label="Station" hidden>
    <label hidden><input id="mail" type="checkbox"> Moved mail</label>
    <span id="warning" role="status"></span>
  </div>
  <div class="layout">
    <article>
      <div class="map">
        <canvas tabindex="0" aria-label="Drag or use arrow keys to turn. Plus and minus zoom. Home resets. Select stations in the list."></canvas><canvas aria-hidden="true"></canvas>
        <div class="zoom"><button id="plus" aria-label="Zoom in">+</button><button id="minus" aria-label="Zoom out">−</button><button id="home">Home</button></div>
      </div>
      <div class="legend"></div>
      <div class="layers">
        <label><input type="checkbox" id="grid"> Maidenhead</label>
        <label><input type="checkbox" id="zones"> UTC zones</label>
        <label title="Great circle from home parallel to the day–night boundary"><input type="checkbox" id="grey"> Grey line</label>
        <small id="sun"></small>
      </div>
    </article>
    <aside>
      <div class="line" id="count"></div>
      <div id="list"></div>
      <div id="detail" hidden></div>
    </aside>
  </div>
  <footer>
    <button id="play">Play</button><input type="range" id="time" min="0" aria-label="Time in UTC">
    <button id="all">Now</button><output for="time"></output>
  </footer>
</main>`;

function distance(home,point) {
  if (!home || !point) return '';
  const {miles,bearing}=course(home,point);
  return miles < .5 ? 'Same locator' : `${Math.round(bearing)%360}° · ${Math.round(miles).toLocaleString()} mi`;
}
function elapsed(age) {
  return age < 60 ? Math.floor(age)+' s ago' : age < 3600 ? Math.floor(age/60)+' min ago' : Math.floor(age/3600)+' h ago';
}
function evidence(r) {
  return `<b>${esc(r.sender)}${r.receiver ? ' → '+esc(r.receiver) : ''}</b><br>
    <small>${facts([r.kind,r.mode,band(r),report(r),r.hz && r.hz/1000+' kHz'])}<br>
    ${facts([r.source,utc(r.at)+' UTC'])}</small>`;
}
function details(row) {
  const e=row.e, ad=e.adif || {};
  const values = [
    ['UTC',utc(row.at)], ['From',facts([row.home ? e.my_grid : 'No logged locator',row.home && e.my_grid_source])],
    ['Frequency',facts([band(row),(e.dial_hz || e.centre_hz) && ((e.dial_hz || e.centre_hz)/1e6).toFixed(6)+' MHz'+(e.dial_hz?' dial':'')])],
    ['Mode',facts([row.mode,e.bw_hz && e.bw_hz+' Hz'])],
    ['Report sent',esc(ad.RST_SENT ?? e.rst_sent)], ['Report received',esc(ad.RST_RCVD ?? e.rst_rcvd)],
    ['Bytes out',esc(e.tx_bytes)], ['Bytes in',esc(e.rx_bytes)], ['Speed',esc(e.speed?.top)],
    ['Power',e.tx_w != null && facts([e.tx_w+(e.tx_w_max?'–'+e.tx_w_max:'')+' W'])],
    ['Duration',e.duration_s && esc(e.duration_s)+' s'],
    ['Mail',row.moved && (e.mail ? esc(e.mail.sent)+' sent · '+esc(e.mail.received)+' received' : 'Exchanged')]
  ];
  const links = (e.audio || []).filter(a=>a.url).map(a=>[a.url,a.label]);
  if (e.viewer) links.push([e.viewer,'Spectrogram']);
  return '<dl>'+values.filter(([,v])=>v).map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('')+'</dl>'+
    links.map(([url,name])=>`<a href="${esc(url)}" target="_blank" rel="noopener">${esc(name)}</a>`).join('');
}

export function mountGlobe(host, bridge) {
  const root=host.attachShadow({mode:'open'});
  root.innerHTML=markup;
  const $=id=>root.getElementById(id), checked=id=>$(id).checked, value=id=>$(id).value;
  const set=(id,v)=>$(id).setAttribute('aria-pressed',String(v));
  const demo=bridge.example, slider=$('time'), detail=$('detail'), list=$('list');
  let data=demo, tag, busy=false, earth, raw, log=[], book=false, flat=false, all=true, clock=now();
  let model, time, filtered=[], selected, playing, page=0, focus, home, panelRows;
  const map=screen(root.querySelector('canvas'),pick);
  $('example').hidden=!demo;
  $('back').hidden=!!demo;
  $('back').onclick=()=>bridge.back();
  const viewport=()=>!host.hidden && !document.hidden;
  function options(id,label,values) {
    const select=$(id), current=value(id);
    const choices=[new Option('All '+label,''),...values.map(v=>new Option(v+(id==='band'?' m':''),v))];
    if ([...select.options].map(o=>o.value).join() !== choices.map(o=>o.value).join()) {
      select.replaceChildren(...choices);
      if (values.some(v=>String(v)===current)) select.value=current;
    }
  }
  function accepts(r) {
    return (!value('mode') || r.mode===value('mode')) && (!value('band') || r.band===+value('band')) &&
      (book || !checked('chat') || r.chat);
  }
  function refresh() {
    if (!data) return;
    const entries=demo?.entries || bridge.entries();
    if (entries!==raw) { raw=entries; log=contacts(entries,data.station.call); }
    const available=book ? log : [...data.events,...log.filter(r=>r.at>clock-day)];
    options('mode','modes',unique(available.map(r=>r.mode)).sort());
    options('band','bands',unique(available.map(r=>r.band)).sort((a,b)=>b-a));
    const since=Date.parse(value('since'))/1000, until=Date.parse(value('until'))/1000+day;
    const find=value('call').trim().toUpperCase();
    if (book) filtered=log.filter(r=>accepts(r) && r.call.toUpperCase().includes(find) &&
      (!checked('mail') || r.moved) && !(r.at<since || r.at>=until));
    slider.max=book ? Math.max(0,filtered.length-1) : day;
    slider.disabled=$('play').disabled=book && !filtered.length;
    if (all) slider.value=slider.max;
    render();
  }
  function render() {
    if (!data) return;
    const index=filtered.length-1-Number(slider.value), current=filtered[index];
    time=book ? current?.at ?? clock : clock-day+Number(slider.value);
    const me=data.station.call;
    model=book ? logged(all ? filtered : filtered.slice(index,index+1)) : live(data,log,time,+value('age'),accepts);
    home=book ? current?.home || (all ? model.homes[0] : null) : place(data.station.grid);
    const grid=book ? (current?.home ? current : filtered.find(r=>r.home))?.e.my_grid : data.station.grid;
    $('who').textContent=[me || 'Station', home ? grid : 'No home locator'].join(' · ');
    $('flat').disabled=$('grey').disabled=!home;
    set('sphere',!flat || !home); set('flat',flat && !!home);
    set('book',book); set('live',!book);
    $('all').textContent=book?'All':'Now'; set('all',all);
    const label=utc(time)+' UTC';
    root.querySelector('output').textContent=label;
    slider.setAttribute('aria-valuetext',label);
    const [lat,lon]=sun(time);
    $('sun').textContent=`Sun ${Math.abs(lat).toFixed(1)}°${lat>=0?'N':'S'} ${Math.abs(lon).toFixed(1)}°${lon>=0?'E':'W'}`;
    const modes=unique(model.rows.map(r=>r.mode));
    root.querySelector('.legend').innerHTML=modes.map(m=>`<span><i style="background:${colour(m)}"></i>${esc(m)}</span>`).join('');
    draw();
    if (!selected) showList();
  }
  function draw() {
    if (model) map.update({model,time,home,playing:!!playing,flat:flat && !!home,book,seconds:+value('age'),me:data.station.call,
      grid:checked('grid'),zones:checked('zones'),grey:checked('grey'),selected:selected?.call});
  }
  const size=60;
  function rowButton(r,i) {
    const when=book ? utc(r.at).slice(0,16) : elapsed(time-r.at);
    return `<button class="row" data-i="${i}"><time>${when}</time>
      <i style="background:${colour(r.mode)}"></i><strong>${esc(r.call)}</strong> ${esc(r.point?r.grid:'—')}
      <small>${facts([band(r),r.mode,book ? r.moved?'Mail':'Contact' : r.kind,
        book ? r.e.adif?.RST_RCVD || r.e.rst_rcvd : report(r),!r.point?'No locator':book && !r.home?'No home locator':r.origin==='Station list'?'Station list':''])}</small></button>`;
  }
  function showList() {
    const rows=model.rows, n=rows.length, unplaced=rows.filter(r=>!r.point || book && !r.home).length;
    const total = book && !all ? filtered.length : n;
    const count = book && !all && n ? (Number(slider.value)+1)+' / '+total : total.toLocaleString();
    $('count').innerHTML=`<strong>${count} ${book?'contact':'station'}${total===1?'':'s'}</strong>
      <small>${unplaced} without locator</small>`;
    page=Math.min(page,Math.max(0,Math.ceil(n/size)-1));
    const html=rows.slice(page*size,(page+1)*size).map((row,i)=>rowButton(row,page*size+i)).join('') ||
      '<div id="empty">'+(book?'No matching contacts.':'No stations heard in this interval.')+'</div>';
    const focused=root.activeElement, current=focused?.dataset?.i, scroll=list.scrollTop;
    list.innerHTML=html+(n>size?`<div class="line"><button id="prev" ${page?'':'disabled'}>Previous</button>
      ${page+1} / ${Math.ceil(n/size)}<button id="next" ${(page+1)*size<n?'':'disabled'}>Next</button></div>`:'');
    if (['prev','next'].includes(focused?.id)) $(focused.id)?.focus({preventScroll:true});
    if (current) list.querySelector(`[data-i="${current}"]`)?.focus({preventScroll:true});
    list.scrollTop=scroll;
  }
  list.onclick=e=>{
    const b=e.target.closest('button');
    if (!b) return;
    if (b.dataset.i!=null) openRow(model.rows[b.dataset.i]);
    else { page+=b.id==='next'?1:-1; list.scrollTop=0; showList(); list.querySelector('button').focus(); }
  };
  function close(redraw=true) {
    selected=null; detail.hidden=true; list.hidden=$('count').hidden=false;
    if (model && redraw) { showList(); draw(); }
  }
  function panel(title,body,row={}) {
    pause();
    if (!selected) focus=root.activeElement;
    selected=row; panelRows=model.rows; draw();
    list.hidden=$('count').hidden=true; detail.hidden=false;
    detail.innerHTML=`<div class="line"><h2>${esc(title)}</h2><button id="close">Back</button></div>${body}`;
    detail.scrollTop=0;
    $('close').onclick=()=>{close(); (list.querySelector(`[data-i="${focus?.dataset.i}"]`) || focus)?.focus();};
    $('close').focus({preventScroll:true});
    detail.scrollIntoView({block:'nearest'});
  }
  root.addEventListener('keydown',e=>{if(e.key==='Escape') $('close')?.click();});
  function pick({path,rows}) {
    if (path) {
      if (book) return openRow(path.r,path.count);
      const {r}=path;
      panel('Path',`<p>${evidence(r)}</p><p>${distance(path.from,path.to)}</p>`+
        model.rows.filter(one=>[r.sender,r.receiver].includes(one.call)).map(r=>rowButton(r,model.rows.indexOf(r))).join(''));
    } else if (rows.length===1) openRow(rows[0]);
    else panel('Nearby stations',rows.map(r=>rowButton(r,model.rows.indexOf(r))).join(''));
  }
  detail.onclick=e=>{
    const b=e.target.closest('[data-i]');
    if (b) openRow(panelRows[b.dataset.i]);
  };
  function openRow(r,count=1) {
    const {call,point,origin}=r;
    let html=`<p>${facts([point?r.grid:'No locator',point && origin,r.fixed && utc(r.fixed)+' UTC'])}</p>
       <h3>${distance(r.home,point)}</h3>`;
    if (book) {
      if (count>1) html+=`<p>${count} contacts on this path. Most recent contact</p>`;
      html+=details(r)+(demo?'':'<p><button id="entry">Open in logbook</button></p>');
      panel(call,html,r);
      if (!demo) $('entry').onclick=()=>bridge.back(r.e.id);
    } else {
      const rows=model.history.filter(v=>v.sender===call || v.receiver===call);
      const heard=name=>new Set(model.history.filter(v=>v.sender===name && v.receiver && !connection(v)).map(v=>v.receiver));
      const us=heard(data.station.call), common=[...heard(call)].filter(c=>us.has(c));
      html+=`<p>Heard both stations · ${esc(common.join(', ') || 'None reported')}</p>`;
      const mode=r.mode.toLowerCase();
      const prepare=!demo && bridge.canCall(mode);
      if (prepare) html+='<button class="primary" id="prepare">Prepare call in CHAT</button>';
      html+='<h3>Heard on</h3>'+unique(rows.map(v=>facts([band(v),v.mode]))).join(' / ')+
        '<h3>Evidence</h3>'+rows.slice(0,60).map(v=>`<p>${evidence(v)}</p>`).join('');
      panel(call,html,r);
      if (prepare) $('prepare').onclick=()=>bridge.prepare(call,mode);
    }
  }
  function pause() { clearInterval(playing); playing=null; $('play').textContent='Play'; draw(); }
  function change() {
    pause(); close(false); all=true; page=0; list.scrollTop=0; clock=now(); refresh();
  }
  function switchTo(history) {
    host.scrollTop=0;
    book=history;
    $('age').hidden=$('chat').parentElement.hidden=book;
    $('call').hidden=!book;
    for (const id of ['mail','since','until']) $(id).parentElement.hidden=!book;
    change();
    if (!book) poll();
  }
  $('book').onclick=()=>switchTo(true); $('live').onclick=()=>switchTo(false);
  $('flat').onclick=()=>{flat=true; render();}; $('sphere').onclick=()=>{flat=false; render();};
  $('plus').onclick=()=>map.scale(1.4); $('minus').onclick=()=>map.scale(1/1.4); $('home').onclick=map.reset;
  for (const id of ['grid','zones','grey']) $(id).onchange=draw;
  root.querySelector('.filters').oninput=change;
  $('all').onclick=change;
  slider.oninput=()=>{pause(); close(false); all=false; render();};
  $('play').onclick=()=>{
    if (!data) return;
    if (playing) return pause();
    close();
    if (all || slider.value===slider.max) {
      const first=[...data.events,...log].reduce((first,r)=>r.at>clock-day && accepts(r) ? Math.min(first,r.at) : first,clock);
      slider.value=book ? 0 : Math.max(0,first-clock+day);
    }
    all=false; render(); $('play').textContent='Pause';
    playing=setInterval(()=>{
      if (!viewport()) return pause();
      slider.value=+slider.value+(book?1:120);
      render();
      if (slider.value===slider.max) pause();
    },book?700:180);
  };
  async function poll() {
    if (busy || !viewport() || !all && data || book && data && earth) return;
    busy=true;
    try {
      if (!earth) {
        const response=await fetch('earth.json');
        map.load(await response.json()); earth=true;
      }
      if (!demo) {
        const response=await fetch('api/globe',{headers:tag?{'If-None-Match':tag}:{}});
        if (response.status!==304) {
          if (!response.ok) throw new Error();
          data=await response.json(); tag=response.headers.get('ETag');
        }
      }
      $('warning').textContent='';
      if (all) {clock=now(); refresh();}
    } catch { $('warning').textContent='Globe unavailable. Retrying…'; }
    finally { busy=false; }
  }
  setInterval(poll,5000);
  return {open:poll, book:()=>switchTo(true), refresh};
}
