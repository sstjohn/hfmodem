// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import assert from 'node:assert/strict';
import test from 'node:test';

const {LEAD, MOST, Raise, Schedule} = await import('./listen.mjs');
const {BINS, BIN_HZ, RATE, Receive} = await import('./receive.mjs');
const {Noise, ramp} = await import('./waterfall.mjs');

const mulaw = x => Math.round((Math.sign(x) * Math.log1p(255 * Math.abs(x)) / Math.log(256) + 1) * 127.5);
const tone = (hz, n, from = 0) => Uint8Array.from({length: n}, (_, i) => mulaw(.3 * Math.sin(2 * Math.PI * hz * (from + i) / RATE)));

test('sound is raised to the browser rate with no seam between messages', () => {
  for (const rate of [44100, 48000]) {
    const raise = new Raise(rate), out = [];
    let at = 0;
    for (let n; at < RATE; at += n) { n = [800, 801, 133][at % 3]; out.push(...raise.take(tone(1000, n, at))); }
    assert.ok(Math.abs(out.length - at * rate / RATE) < 2);
    // The filter holds back nine samples.
    const late = (Raise.HALF + 1) / RATE;
    for (let i = 1000; i < out.length; i++) {
      assert.ok(Math.abs(out[i] - .3 * Math.sin(2 * Math.PI * 1000 * (i / rate - late))) < .02, `${rate} ${i}`);
    }
  }
});

test('sound runs on in time, and starts over after a gap or a new program', () => {
  const schedule = new Schedule();
  const first = schedule.place(1, 8000, 800, 10);
  assert.deepEqual(first, {when: 10 + LEAD, joined: false});
  const next = schedule.place(1, 8800, 800, 10.1);
  assert.ok(next.joined && Math.abs(next.when - first.when - .1) < 1e-9);
  const gap = schedule.place(1, 10400, 800, 10.3);
  assert.ok(!gap.joined && Math.abs(gap.when - first.when - .3) < 1e-9);
  const late = schedule.place(1, 11200, 800, 11);
  assert.ok(!late.joined && Math.abs(late.when - 11 - LEAD) < 1e-9);
  assert.equal(schedule.place(2, 0, 800, 11.1).joined, false);
});

test('a heap of late sound is cut back instead of played late', () => {
  const schedule = new Schedule();
  let when = 0, kept = 0;
  for (let i = 0; i < 30; i++) {
    const place = schedule.place(1, i * 800, 800, 5);
    if (place) { kept++; when = place.when; }
  }
  assert.ok(when - 5 <= MOST && kept < 30);
  const place = schedule.place(1, 30 * 800, 800, 5 + when - 5);
  assert.ok(place && place.when - when < MOST);
});

/** `seconds` of rows: noise under a filter from 300 to 2700 Hz, and what `more` adds in dB at a row and frequency. */
function* rows(seconds, more = () => 0) {
  let seed = 1;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let y = 0; y < seconds * 5; y++) {
    yield Uint8Array.from({length: BINS}, (_, k) => {
      const hz = k * BIN_HZ, noise = (random() + random() + random() - 1.5) * 4;
      return 2 * (130 + (hz < 300 || hz > 2700 ? -110 : -70) + noise + more(y, hz));
    });
  }
}
/** What each row shows above its noise, in dB, on average from `low` to `high` Hz. */
const shown = (seconds, more, low, high) => {
  const noise = new Noise();
  return Array.from(rows(seconds, more), row => {
    const level = noise.learn(row);
    let sum = 0, n = 0;
    for (let k = Math.ceil(low / BIN_HZ); k * BIN_HZ < high; k++, n++) sum += row[k] - Math.max(noise.shape[k], noise.least) - level;
    return sum / n / 2;
  });
};
const within = (values, least, most) => values.forEach((v, y) => assert.ok(v > least && v < most, `row ${y}: ${v}`));

test('a change of gain after a mute is not a signal, and a weak signal in it is', () => {
  const gain = y => y < 100 ? 0 : y < 120 ? -40 : 18 * .5 ** (y - 120);
  within(shown(30, gain, 400, 2600).slice(120), -2, 4);
  within(shown(30, (y, hz) => gain(y) + (hz > 1400 && hz < 1600 ? 6 : 0), 1420, 1580).slice(120), 2.5, 11);
  within(shown(24, gain, 0, 3000).slice(100, 120), -200, -3);
});

test('a slope of the noise goes away, and a steady carrier or a long contact stays', () => {
  const slope = hz => hz < 900 ? (900 - hz) / 100 : 0;
  within(shown(60, (_, hz) => slope(hz), 320, 600).slice(200), -2.5, 2.5);
  const more = (_, hz) => slope(hz) + (Math.abs(hz - 1500) < 10 ? 15 : 0) + (hz > 1900 && hz < 2400 ? 10 : 0);
  within(shown(300, more, 1492, 1508).slice(1000), 9, 17);
  within(shown(300, more, 1950, 2350).slice(1000), 6, 12);
});

test('a wide transmission stands out for its whole length, whether or not it leaves an edge', () => {
  for (const [low, high, least] of [[500, 2500, 7], [300, 2700, 1.5]]) {
    const values = shown(120, (y, hz) => y >= 60 && y % 150 >= 35 && hz > low && hz < high ? 12 : 0, low + 50, high - 50);
    within(values.filter((_, y) => y >= 60 && y % 150 >= 36), least, 14);
    within(values.filter((_, y) => y > 20 && (y < 60 || y % 150 < 35)), -4, 1.5);
  }
});

test('noise that has risen for good is noise again within a minute', () => {
  within(shown(120, y => y < 100 ? 0 : 9, 400, 2600).slice(400), -2, 1.5);
});

test('the colours run through those given', () => {
  assert.deepEqual([...ramp([[0, 0, 0], [100, 50, 0], [200, 200, 200]]).slice(0, 4)], [0, 0, 0, 255]);
});

test('the station is asked only while somebody wants it, and again when it goes away', t => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const made = [];
  globalThis.document = {hidden: false};
  globalThis.location = {href: 'http://station:8080/'};
  globalThis.WebSocket = class {
    constructor(at) { made.push(this); this.at = String(at); this.readyState = 0; this.sent = []; }
    open() { this.readyState = 1; this.onopen(); }
    send(text) { this.sent.push(JSON.parse(text)); }
    close() { this.closed = true; }
  };
  const receive = new Receive();
  const end = receive.want('rows'), quiet = receive.want('sound');
  assert.equal(made.length, 1);
  assert.equal(made[0].at, 'ws://station:8080/receive');
  made[0].open();
  assert.deepEqual(made[0].sent.at(-1), {rows: true, sound: true});
  made[0].onmessage({data: '{"state":"off"}'});
  assert.match(receive.missing, /No program/);
  document.hidden = true; receive.update();
  assert.deepEqual(made[0].sent.at(-1), {rows: false, sound: true});
  document.hidden = false;
  t.mock.timers.tick(12001);
  assert.ok(made[0].closed);
  assert.match(receive.missing, /does not answer/);
  t.mock.timers.tick(3001);
  assert.equal(made.length, 2);
  end(); end(); quiet();
  assert.ok(made[1].closed);
  t.mock.timers.tick(60000);
  assert.equal(made.length, 2);
  delete globalThis.document;
});

test('Listen and Waterfall follow the run once, also when the page follows it already', async t => {
  const nothing = new Proxy(() => nothing, {get: (_, name) => name === Symbol.toPrimitive ? () => 0 : nothing, set: () => true});
  const buttons = [], selects = [], labels = [];
  class Element extends EventTarget {
    style = nothing; dataset = {};
    append() {} replaceChildren() {} setAttribute() {} remove() {} getContext() { return nothing; } getBoundingClientRect() { return {width: 0}; }
  }
  const page = {
    document: {head: new Element(), documentElement: new Element(), hidden: false, addEventListener() {},
      getElementById: () => new Element(), createElement: tag => {
        const node = new Element();
        if (tag === 'button') buttons.push(node);
        if (tag === 'select') selects.push(node);
        if (tag === 'span') labels.push(node);
        return node;
      }},
    AudioContext: class { state = 'running'; resume() {} suspend() {} createGain() { return nothing; } },
    getComputedStyle: () => nothing, matchMedia: () => nothing, location: {href: 'http://station.test/'}, ResizeObserver: class { observe() {} },
    WebSocket: class extends EventTarget { close() {} send() {} }, fetch: () => new Promise(() => {}),
  };
  const before = Object.fromEntries(Object.keys(page).map(name => [name, globalThis[name]]));
  Object.assign(globalThis, page);
  t.after(() => Object.assign(globalThis, before));
  const {watch} = await import('./run.mjs');
  await import('./listen.mjs?page');
  const leave = watch.follow(() => {});
  for (const name of ['Listen', 'Waterfall']) {
    const press = () => buttons.find(b => b.textContent === name).dispatchEvent(new Event('click'));
    press();
    assert.equal(watch.watchers, 2, name);
    if (name === 'Listen') {
      const {receive} = await import('./receive.mjs');
      const [mode] = selects;
      const report = (am, wwv) => {
        receive.state = {state: 'on', am, wwv};
        receive.dispatchEvent(new Event('state'));
      };
      report(false, true);
      assert.ok(mode.hidden);
      report(false, false);
      assert.ok(!mode.hidden);
      assert.equal(mode.value, 'raw');
      receive.state.transmitting = true;
      for (const value of ['clean', 'raw']) {
        mode.value = value;
        mode.dispatchEvent(new Event('change'));
        assert.equal(labels.find(node => node.className === 'said').textContent,
          value === 'clean' ? 'Muted while we transmit' : '');
      }
      receive.choose(undefined);
      report(true, false);
      assert.equal(mode.value, 'raw');
      report(true, true);
      assert.ok(!mode.hidden);
      assert.equal(mode.value, 'am');
      for (const value of ['clean', 'raw', 'am']) {
        mode.value = value;
        mode.dispatchEvent(new Event('change'));
        report(true, true);
        assert.equal(receive.asked.am, value === 'am');
        assert.equal(!!receive.asked.clean, value === 'clean');
        assert.equal(mode.value, value);
      }
      report(false, true);
      assert.ok(mode.hidden);
    }
    press();
    assert.equal(watch.watchers, 1, name);
  }
  leave();
});
