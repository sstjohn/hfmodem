// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import {el} from './run.mjs';
import {BINS, BIN_HZ, OURS, UNSEEN, receive} from './receive.mjs';

const CSS = `
.waterfall { position:relative; display:block; user-select:none; -webkit-user-select:none; font:11px var(--mono); color:var(--muted); overflow:hidden; }
.waterfall canvas { display:block; width:100%; background:var(--panel); }
.waterfall.tunes canvas { cursor:crosshair; touch-action:pan-y; }
.waterfall:focus-visible { outline:2px solid var(--accent); outline-offset:-2px; }
.waterfall .over { position:absolute; inset:0 0 auto; pointer-events:none; }
.waterfall .over > * { position:absolute; top:0; height:100%; }
.waterfall .tone { width:0; border-left:1px solid var(--ink); }
.waterfall .tone b { position:absolute; top:2px; left:-8px; width:16px; text-align:center; color:var(--ink); background:var(--bg); border-radius:2px; line-height:14px; }
.waterfall .tone.faint { border-left:1px dashed var(--muted); }
.waterfall .tone.faint b { top:20px; color:var(--muted); font-weight:normal; }
.waterfall .slot { width:0; border-left:1px dotted var(--ink); }
.waterfall .slot span { position:absolute; bottom:1px; left:3px; color:var(--ink); background:color-mix(in srgb,var(--bg) 75%,transparent); padding:0 3px; line-height:14px; white-space:nowrap; }
.waterfall .tx { right:6px; top:4px!important; height:auto!important; color:var(--bg); background:var(--accent); padding:1px 6px; border-radius:2px; }
.waterfall .missing { left:0; right:0; display:grid; place-items:center; text-align:center; padding:0 16px; font:13px var(--sans); }
.waterfall .foot { position:relative; height:21px; border-top:1px solid var(--line); }
.waterfall .foot span { position:absolute; top:4px; transform:translateX(-50%); white-space:nowrap; }
.waterfall .foot .band { top:0; height:4px; background:var(--accent); transform:none; }
.waterfall [hidden] { display:none; }`;

const colour = name => {
  const paint = document.createElement('canvas').getContext('2d', {willReadFrequently: true});
  paint.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  paint.fillRect(0, 0, 1, 1);
  return paint.getImageData(0, 0, 1, 1).data;
};

/** 256 RGBA steps through the given colours. */
export const ramp = stops => {
  const steps = new Uint8ClampedArray(1024);
  for (let i = 0; i < 256; i++) {
    const at = i / 255 * (stops.length - 1), k = Math.min(Math.floor(at), stops.length - 2);
    for (let c = 0; c < 3; c++) steps[4 * i + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * (at - k);
    steps[4 * i + 3] = 255;
  }
  return steps;
};

/** The value `part` of the way up through what `at` gives from `first` to `last`. */
const rank = (at, first, last, part) => {
  const count = new Uint16Array(512);
  for (let k = first; k < last; k++) count[Math.max(0, Math.min(511, Math.round(at(k)) + 256))]++;
  let left = (last - first) * part, v = 0;
  while ((left -= count[v]) > 0) v++;
  return v - 256;
};

/** How far apart the lowest twelfth and the top fifth of `values` lie, once a smooth bend through them is taken out. */
const spread = values => {
  const n = values.length, sums = [0, 0, 0], at = i => 2 * i / (n - 1) - 1;
  // Legendre polynomials, which on even steps are near enough to independent.
  const bends = [() => 1, x => x, x => 1.5 * x * x - .5];
  for (let i = 0; i < n; i++) bends.forEach((bend, d) => { sums[d] += values[i] * bend(at(i)) * (2 * d + 1) / n; });
  const left = i => values[i] - bends.reduce((sum, bend, d) => sum + sums[d] * bend(at(i)), 0);
  return rank(left, 0, n, .8) - rank(left, 0, n, .08);
};

/** Where the noise lies at each frequency.

    `shape` is learned from pauses: rows whose noise lies along it, whatever the receiver's gain. Rows with a wide
    signal in them teach it next to nothing, and nothing narrower than about 600 Hz ever does, so a steady carrier
    and a long transmission both stay in sight. `level` is how far one row's noise lies above or below the shape:
    the edges of the band tell, and where a signal leaves none, the last pauses do. All of it is in the rows' half dB. */
export class Noise {
  static REACH = Math.round(600 / BIN_HZ);
  /** Half dB from the noise's middle down to its lowest twelfth. */
  static BELOW = 5;
  /** The most `spread` of a row with only noise in it. */
  static EVEN = 13;

  constructor() { this.shape = null; this.pauses = this.usual = this.high = this.steady = this.recent = this.low = 0; this.since = 99; this.sure = false; }

  /** At first the noise is taken to be flat within the receiver's filter. */
  begin(row) {
    const top = rank(k => row[k], 0, BINS, .75) - 30, inside = row.filter(v => v >= top);
    const flat = rank(k => inside[k], 0, inside.length, .2) + Noise.BELOW / 2;
    this.shape = Float32Array.from(row, v => v >= top ? flat : v);
  }

  /** Take one row in, and return its level. */
  learn(row) {
    if (!this.shape) this.begin(row);
    const {shape} = this;
    // What the filter holds back lies 15 dB down or more, and is not raised to look like noise.
    this.least = rank(k => shape[k], 0, BINS, .75) - 30;
    const inside = [];
    for (let k = 0; k < BINS; k++) if (shape[k] >= this.least) inside.push(row[k] - shape[k]);
    const found = rank(k => inside[k], 0, inside.length, .08) + Noise.BELOW, over = found - this.usual;
    const even = spread(inside) < Noise.EVEN;
    if (over > 20 && !this.sure && this.pauses < 25) {
      // What little came before was a muted receiver.
      this.sure = true;
      this.shape = null; this.usual = this.pauses = this.high = this.steady = this.recent = 0;
      return this.learn(row);
    }
    this.since++;
    if (over < -20) {
      // The receiver is muted, unless it stays so for ten seconds: then this is the new usual.
      this.since = 0; this.sure = true;
      if (++this.low < 50) return this.usual - 20;
      this.usual = found;
    }
    this.low = 0;
    // Just after a mute the gain is still settling. Otherwise a rise over the whole band is a signal that fills it,
    // until it has gone on for 40 seconds with no gap, or five minutes with them.
    this.high = over > 3 ? this.high + 1 : 0;
    this.steady = over > 3 && found > this.recent - 3 ? this.steady + 1 : 0;
    this.recent += (found - this.recent) * .2;
    const filled = over > 3 && this.since > 4 && this.steady < 200 && this.high < 1500;
    const pause = even && !filled;
    if (pause) {
      this.pauses++;
      this.usual += over * (over < 0 ? .3 : this.high ? .1 : .02);
    }
    const level = filled ? Math.min(found, this.usual + 6 * over / (over + 6)) : found;
    const near = n => Math.max(10, Math.min(this.pauses, n)), up = pause ? near(200) : 1500, down = pause ? near(40) : 1500;
    // One row's noise is ragged, so each frequency learns from the 50 Hz around it.
    let sum = 0;
    for (let k = -6; k < BINS; k++) {
      sum += (row[k + 6] ?? 0) - (row[k - 7] ?? 0);
      if (k < 0) continue;
      const off = sum / (Math.min(BINS - 1, k + 6) - Math.max(0, k - 6) + 1) - found - shape[k];
      shape[k] += off / (off > 0 ? up : down);
    }
    // Neighbours at every 32nd bin, and a straight line between them.
    const around = [];
    for (let k = 0; k <= BINS; k += 32) around.push(rank(i => shape[i], Math.max(0, k - Noise.REACH), Math.min(BINS, k + Noise.REACH), .5) + 6);
    for (let k = 0; k < BINS; k++) {
      const at = k >> 5;
      shape[k] = Math.min(shape[k], around[at] + (around[at + 1] - around[at]) * (k % 32) / 32);
    }
    return level;
  }
}

/** The receiver's spectrum over time, newest at the top, with the scale under it.

    `span` is the audio shown, in Hz. `tones` are lines to mark, [{hz, label, faint}]. With `onTune`, a click
    calls it with the audio frequency in Hz, and the left and right arrow keys step `hz` and call it with {step: true}.
    Put `root` on the page; `open` and `close` start and stop it. All of these can be set at any time. */
export class Waterfall {
  constructor({span = [0, 3000], height = 110, contrast = .5, onTune = null} = {}) {
    if (!document.getElementById('waterfallStyle')) document.head.append(el('style', {id: 'waterfallStyle', textContent: CSS}));
    this.canvas = el('canvas', {height});
    this.canvas.style.height = `${height}px`;
    this.over = el('div', {className: 'over'});
    this.over.style.height = `${height}px`;
    this.foot = el('div', {className: 'foot'});
    this.root = el('div', {className: 'waterfall', ariaLabel: 'Waterfall of the receiver', role: 'img'}, this.canvas, this.over, this.foot);
    this.rows = []; this.noise = new Noise();
    this.onTune = onTune; this._contrast = contrast; this._span = span; this._tones = []; this._hz = null;
    if (onTune) this.tunable();
    this.shows = [['row', e => this.add(e)], ['state', () => this.mark()]];
    this.themes = matchMedia('(prefers-color-scheme:dark)');
    this.repaint = () => { this.colours(); this.draw(); };
    this.mark();
  }

  open() {
    if (this.unwant) return;
    for (const [event, act] of this.shows) receive.addEventListener(event, act);
    this.themes.addEventListener('change', this.repaint);
    this.repaint();
    this.unwant = receive.want('rows');
    this.mark();
  }

  close() {
    if (!this.unwant) return;
    for (const [event, act] of this.shows) receive.removeEventListener(event, act);
    this.themes.removeEventListener('change', this.repaint);
    this.unwant();
    this.unwant = null;
    this.rows = []; this.noise = new Noise();
  }

  get span() { return this._span; }
  set span(span) { this._span = span; this.draw(); this.mark(); }
  get tones() { return this._tones; }
  set tones(tones) { this._tones = tones; this.mark(); }
  get contrast() { return this._contrast; }
  set contrast(contrast) { this._contrast = contrast; this.draw(); }
  get hz() { return this._hz; }
  set hz(hz) { this._hz = hz; if (hz != null) this.root.setAttribute('aria-valuenow', Math.round(hz)); }

  tunable() {
    const {root, canvas} = this;
    root.classList.add('tunes');
    root.tabIndex = 0;
    root.setAttribute('role', 'slider');
    root.setAttribute('aria-label', 'Audio frequency');
    canvas.addEventListener('click', e => {
      const box = canvas.getBoundingClientRect(), [low, high] = this._span;
      this.tune(low + (e.clientX - box.left) / box.width * (high - low));
    });
    root.addEventListener('keydown', e => {
      const by = {ArrowLeft: -10, ArrowRight: 10}[e.key];
      if (!by || this._hz == null) return;
      e.preventDefault();
      this.tune(this._hz + by, {step: true});
    });
  }

  tune(hz, how = {}) {
    this.hz = Math.round(hz);
    this.onTune(this.hz, how);
  }

  colours() {
    const [low, mid, high, plain] = ['--panel', '--accent', '--ink', '--muted'].map(colour);
    this.heard = ramp([low, mid, high]);
    this.ours = ramp([low, plain, high]);
  }

  get bins() { return this._span.map(hz => Math.max(0, Math.min(BINS, Math.round(hz / BIN_HZ)))); }

  add({data, flags}) {
    this.rows.unshift({data, flags, level: flags & OURS ? 0 : this.noise.learn(data)});
    this.rows.length = Math.min(this.rows.length, this.canvas.height);
    const {canvas} = this, paint = canvas.getContext('2d');
    paint.drawImage(canvas, 0, 0, canvas.width, canvas.height - 1, 0, 1, canvas.width, canvas.height - 1);
    this.paint(paint, 0);
  }

  paint(paint, y) {
    const {data, flags, level} = this.rows[y], [first, last] = this.bins, ours = flags & OURS;
    const line = paint.createImageData(last - first, 1), pixels = line.data;
    const steps = ours ? this.ours : this.heard;
    // Levels are half a dB apart. Noise stays by the background, and full colour is 15 to 55 dB above it.
    const {shape, least} = this.noise, range = (55 - 40 * this._contrast) * 2;
    const peak = ours ? data.reduce((a, b) => Math.max(a, b), 0) - range : 0;
    for (let x = 0, k = first; k < last; k++, x += 4) {
      const v = flags & UNSEEN ? 96 : Math.max(0, Math.min(255, (data[k] - (ours ? peak : Math.max(shape[k], least) + level) - 6) / range * 255 + 10)) | 0;
      pixels.set(steps.subarray(4 * v, 4 * v + 4), x);
    }
    paint.putImageData(line, 0, y);
  }

  draw() {
    if (!this.heard) return;
    const [first, last] = this.bins;
    this.canvas.width = last - first;  // This clears it too.
    const paint = this.canvas.getContext('2d');
    for (let y = 0; y < this.rows.length; y++) this.paint(paint, y);
  }

  mark() {
    const [low, high] = this._span, state = receive.state ?? {}, on = !receive.missing;
    const place = (node, hz) => { node.style.left = `${(hz - low) / (high - low) * 100}%`; return node; };
    const inside = ({hz}) => hz >= low && hz <= high;
    const missing = this.unwant ? receive.missing : '';
    this.over.replaceChildren(
      ...(on ? state.slots ?? [] : []).filter(inside).map(({name, hz}) =>
        place(el('div', {className: 'slot'}, el('span', {textContent: name})), hz)),
      ...this._tones.filter(inside).map(({hz, label, faint}) =>
        place(el('div', {className: faint ? 'tone faint' : 'tone'}, el('b', {textContent: label ?? ''})), hz)),
      ...(on && state.transmitting ? [el('div', {className: 'tx', textContent: 'Transmitting'})] : []),
      ...(missing ? [el('div', {className: 'missing', textContent: missing})] : []));
    const step = high - low > 1200 ? 500 : 100, ticks = [];
    for (let hz = Math.ceil((low + step / 2) / step) * step; hz <= high - step / 2; hz += step) {
      ticks.push(place(el('span', {textContent: state.dial_hz ? ((state.dial_hz + hz) / 1000).toFixed(1) : hz}), hz));
    }
    if (on && state.band && state.band.high > low && state.band.low < high) {
      const from = Math.max(low, state.band.low), bar = place(el('i', {className: 'band', title: `Where ${state.band.mode} signals are`}), from);
      bar.style.position = 'absolute';
      bar.style.width = `${(Math.min(high, state.band.high) - from) / (high - low) * 100}%`;
      ticks.push(bar);
    }
    this.foot.replaceChildren(...ticks);
    this.foot.title = state.dial_hz ? 'Frequency in kHz' : 'Audio frequency in Hz; the dial is not known';
  }
}
