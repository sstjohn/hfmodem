// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import {ask, el, watch} from './run.mjs';
import {RATE, receive} from './receive.mjs';
import {Waterfall} from './waterfall.mjs';

/** How far ahead of the ear sound is queued, and how far it may run ahead before some is dropped, in seconds. */
export const LEAD = .2, MOST = .5;

const SAMPLES = Float32Array.from({length: 256}, (_, b) => {
  const y = b / 127.5 - 1;
  return Math.sign(y) * (256 ** Math.abs(y) - 1) / 255;
});

/** One run of sound from `RATE` up to the browser's own rate, with no seam between its parts. */
export class Raise {
  static HALF = 8;

  constructor(rate) { this.step = RATE / rate; this.held = new Float32Array(2 * Raise.HALF); this.at = 0; }

  /** The samples these mu-law bytes complete. The filter holds back the last millisecond. */
  take(bytes) {
    const {HALF} = Raise, input = new Float32Array(this.held.length + bytes.length);
    input.set(this.held);
    for (let i = 0; i < bytes.length; i++) input[this.held.length + i] = SAMPLES[bytes[i]];
    const out = new Float32Array(Math.max(0, Math.ceil((bytes.length - this.at) / this.step)));
    for (let n = 0; n < out.length; n++, this.at += this.step) {
      const whole = Math.floor(this.at), part = this.at - whole;
      let sum = 0;
      for (let k = 1 - HALF; k <= HALF; k++) {
        const x = k - part, turn = Math.PI * x;
        sum += input[whole + HALF + k - 1] * (x ? Math.sin(turn) / turn * (.5 + .5 * Math.cos(turn / HALF)) : 1);
      }
      out[n] = sum;
    }
    this.at = Math.max(0, this.at - bytes.length);  // Rounding may leave it a hair below.
    this.held = input.slice(-2 * HALF);
    return out;
  }
}

/** When each part of the sound is to play. It keeps `LEAD` in hand, starts over after a gap,
    and drops what a network delivers in a heap, so that delay never builds up. */
export class Schedule {
  constructor() { this.source = this.offset = null; this.next = 0; this.dropping = false; }

  /** The time to play `length` samples from `index`, and whether they carry on from the last; or null to drop them. */
  place(source, index, length, now) {
    const at = index / RATE;
    if (source !== this.source || this.offset === null || this.offset + at < now + .02) {
      this.source = source; this.offset = now + LEAD - at; this.next = null; this.dropping = false;
    }
    const ahead = this.offset + at - now;
    this.dropping = ahead > (this.dropping ? LEAD + .05 : MOST);
    if (this.dropping) {
      this.offset -= length / RATE; this.next = null;
      return null;
    }
    const joined = index === this.next;
    this.next = index + length;
    return {when: this.offset + at, joined};
  }
}

class Sound {
  constructor(volume) { this.volume = volume; this.context = this.unwant = null; }

  /** Must be called from a press: a browser lets no page sound without one. */
  start(changed) {
    if (!this.context) {
      const Context = globalThis.AudioContext ?? globalThis.webkitAudioContext;
      if (!Context) throw new Error('This browser cannot play the sound.');
      // Without this an iPhone set to silent plays nothing.
      if (navigator.audioSession) navigator.audioSession.type = 'playback';
      this.context = new Context({latencyHint: 'interactive'});
      this.context.onstatechange = changed;
      this.gain = this.context.createGain();
      this.gain.connect(this.context.destination);
      this.play = e => this.queue(e);
    }
    this.context.resume();
    this.gain.gain.value = this.loudness;
    this.schedule = new Schedule();
    this.unwant ??= receive.want('sound');
    receive.addEventListener('sound', this.play);
  }

  stop() {
    this.unwant?.(); this.unwant = null;
    receive.removeEventListener('sound', this.play);
    this.context?.suspend();
  }

  get on() { return !!this.unwant; }
  /** Taken away by a call, another program or a locked screen; a press brings it back. */
  get held() { return this.on && this.context.state !== 'running'; }
  /** The middle of the slider is as loud as it was received; the top is four times that. */
  get loudness() { return 4 * this.volume ** 2; }

  louder(volume) {
    this.volume = volume;
    this.gain?.gain.setTargetAtTime(this.loudness, this.context.currentTime, .02);
  }

  queue({source, index, data}) {
    const {context, schedule} = this;
    if (context.state !== 'running') { this.schedule = new Schedule(); return; }
    const place = schedule.place(source, index, data.length, context.currentTime);
    if (!place) return;
    if (!place.joined) { this.raise = new Raise(context.sampleRate); this.when = Math.round(place.when * context.sampleRate); }
    const samples = this.raise.take(data);
    if (!samples.length) return;
    if (!place.joined) for (let i = 0; i < 128 && i < samples.length; i++) samples[i] *= i / 128;  // No click.
    const buffer = context.createBuffer(1, samples.length, context.sampleRate), node = context.createBufferSource();
    buffer.getChannelData(0).set(samples);
    node.buffer = buffer;
    node.connect(this.gain);
    node.start(this.when / context.sampleRate);
    this.when += samples.length;
  }
}

const CSS = `
#receive { border-bottom:1px solid var(--line); flex:none; }
#receive[hidden], #receive [hidden] { display:none; }
#receive .row { display:flex; flex-wrap:wrap; align-items:center; gap:6px 12px; padding:6px 20px; font-size:13px; }
#receive button, #receive select { font:13px var(--sans); color:var(--ink); background:var(--bg); border:1px solid var(--line); border-radius:3px; padding:5px 10px; cursor:pointer; }
#receive button:hover { border-color:var(--accent); }
#receive button[aria-pressed=true] { color:var(--accent); border-color:var(--accent); background:var(--accent-bg); }
#receive label { display:flex; align-items:center; gap:6px; color:var(--muted); }
#receive input { width:90px; accent-color:var(--accent); }
#receive .said { color:var(--muted); }
@media (max-width:760px) {
  #receive .row { padding:6px 16px; }
  #receive button, #receive select { min-height:36px; }
  #receive input { width:70px; }
}`;

/** The strip under the page's tabs. */
function mount(panel) {
  const kept = (() => { try { return JSON.parse(localStorage.getItem('station.receive')) ?? {}; } catch { return {}; } })();
  const keep = more => { Object.assign(kept, more); try { localStorage.setItem('station.receive', JSON.stringify(kept)); } catch {} };
  const slider = (name, value, moved) => {
    const input = el('input', {type: 'range', min: 0, max: 1, step: .05, value});
    input.addEventListener('input', () => moved(+input.value));
    return el('label', {hidden: true}, name, input);
  };
  const sound = new Sound(kept.volume ?? .5), picture = new Waterfall({contrast: kept.contrast ?? .5});
  const see = el('button', {type: 'button', textContent: 'Waterfall'}), hear = el('button', {type: 'button', textContent: 'Listen'});
  const contrast = slider('Contrast', picture.contrast, v => { picture.contrast = v; keep({contrast: v}); });
  const volume = slider('Volume', sound.volume, v => { sound.louder(v); keep({volume: v}); });
  const am = el('option', {value: 'am', textContent: 'AM voice'});
  const audio = el('select', {ariaLabel: 'Listening mode', hidden: true},
    el('option', {value: 'raw', textContent: 'As received'}), el('option', {value: 'clean', textContent: 'Clean voice'}), am);
  audio.addEventListener('change', () => { receive.choose(audio.value); draw(); });
  const said = el('span', {className: 'said', role: 'status'});
  const monitor = el('button', {type: 'button', textContent: 'Start the monitor', hidden: true,
    title: 'Receives only, and reads what it can of every mode, until you stop it'});
  let shown = false, lent = false, trouble = '', following = false, unfollow = null;
  document.head.append(el('style', {textContent: CSS}));
  const row = el('div', {className: 'row'}, see, hear, audio, volume, contrast, said, monitor);
  panel.append(row, picture.root);
  panel.hidden = false;

  const draw = () => {
    const on = shown && !lent || sound.on, {state, muted} = receive.state ?? {}, missing = on ? receive.missing : '';
    see.setAttribute('aria-pressed', shown); hear.setAttribute('aria-pressed', sound.on);
    hear.textContent = sound.held ? 'Press to hear' : 'Listen';
    picture.root.hidden = contrast.hidden = !shown;
    volume.hidden = !sound.on;
    am.hidden = !receive.state?.am;
    const choice = receive.mode ?? (receive.state?.wwv ? 'am' : 'raw');
    audio.hidden = !sound.on || !!missing || (receive.state?.wwv && am.hidden && choice !== 'clean');
    audio.value = choice === 'am' && am.hidden ? 'raw' : choice;
    const ours = watch.running && watch.run.what === 'Monitor';
    monitor.hidden = !on || !(ours || !receive.lost && state === 'off' && !watch.running);
    monitor.textContent = ours ? 'Stop the monitor' : 'Start the monitor';
    // The waterfall says for itself what is missing.
    said.textContent = !on ? '' : trouble || (missing ? shown ? '' : missing
      : sound.on && (muted || receive.mode === 'clean' && receive.state?.transmitting) ? 'Muted while we transmit' : '');
    if (on === following) return;
    // Set first, since to follow draws at once.
    following = on;
    if (on) unfollow = watch.follow(draw); else unfollow();
  };
  const show = () => { if (shown && !lent) picture.open(); else picture.close(); draw(); };
  const look = on => { shown = on; keep({waterfall: on}); show(); };
  see.addEventListener('click', () => { trouble = ''; look(!shown); });
  hear.addEventListener('click', () => {
    trouble = '';
    try { if (sound.on && !sound.held) sound.stop(); else sound.start(draw); } catch (error) { trouble = error.message; }
    draw();
  });
  monitor.addEventListener('click', () => {
    trouble = watch.running ? 'Stopping the monitor.' : 'Starting the monitor.';
    draw();
    ask(watch.running ? 'run/stop' : 'receive/monitor', {}).then(() => { trouble = ''; }, error => { trouble = error.message; })
      .finally(() => { watch.look(); draw(); });
  });
  receive.addEventListener('state', draw);
  draw();
  if (kept.waterfall) look(true);
  return {
    /** The sound's controls in `place`, on a view with a waterfall of its own, and no strip; or null to have it back. */
    lend(place) {
      if (lent === !!place) return;
      lent = !!place; panel.hidden = lent;
      if (place) place.append(hear, audio, volume, said); else row.append(see, hear, audio, volume, contrast, said, monitor);
      show();
    },
  };
}

export const strip = globalThis.document && mount(document.getElementById('receive'));
