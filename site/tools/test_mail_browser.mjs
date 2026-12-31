// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {tabTo} from './test_logbook_browser.mjs';

export async function checkMail(page, shots) {
  const origin = 'http://127.0.0.1', errors = [], replies = [];
  const drafts = new Map(), calls = [];
  const markup = '<a href="https://example.net">Read</a> <img src="map.png">';
  const setup = {direct: ['vara'], systems: ['rp', 'wl'], domain: 'club.example', transmit: true, modes: [{id: 'vara', name: 'VARA', password: true}]};
  const inbox = setup.systems.map((system, i) => ({system, copy: i + 1, to: 'wl:N0TST', proof: 'Sender unverified', mid: '123', subject: 'Forecast', unread: true,
    sender: system === 'wl' ? 'wl:W2XYZ' : 'rp:club.example/ana', date: '2026/12/15 08:00', files: 0}));
  const waiting = {out: true, copy: 3, system: 'chat', form: 'text', to: 'chat:W2XYZ', sender: 'chat:N0TST',
    subject: 'Trail conditions', date: '2026-12-16T14:33:00Z', state: 'May have arrived', pending: true,
    station: 'W2XYZ', attempts: [{at: '2026-12-16T14:35:00Z', outcome: 'unconfirmed', station: 'W2XYZ', mode: 'vara', bytes: 382}]};
  const queue = [waiting, {...waiting, copy: 4, to: 'bbs:N1TEST', state: 'Waiting', station: '', attempts: []}];
  if (shots) {
    Object.assign(inbox[0], {subject: 'Saturday net forecast', to: 'rp:club.example/home', files: 1, proof: 'Account checked during the call'});
    Object.assign(inbox[1], {subject: 'Bridge inspection'});
    for (const [system, sender, subject] of [['chat', 'chat:K1ABC', 'Meet on 40 m'], ['bbs', 'bbs:N1TEST', 'Board hours'],
      ['email', 'jo@example.org', 'Field day supplies']])
      inbox.push({...inbox[1], system, sender, subject, copy: 5 + inbox.length, unread: false, date: '2026/12/14 23:17'});
  }
  page.on('pageerror', e => errors.push(e.message));
  page.setDefaultTimeout(5000);
  await page.setViewportSize({width: 320, height: 690});
  await page.route('**/*', async route => {
    const request = route.request(), url = new URL(request.url());
    if (url.origin !== origin) return route.abort();
    const path = url.pathname.slice(1) || 'index.html';
    if (/^[\w.-]+\.(html|m?js|css)$/.test(path)) {
      const body = await readFile(new URL('../../tools/logbook_view/' + path, import.meta.url));
      const contentType = path.endsWith('js') ? 'text/javascript' : 'text/' + path.split('.').at(-1);
      return route.fulfill({body, contentType});
    }
    const send = json => route.fulfill({json});
    const data = request.postDataJSON();
    switch (path) {
      case 'log.json': return send({entries: []});
      case 'run': return send({run: null});
      case 'mail/setup': return send(setup);
      case 'mail/room': return send({...setup, inbox, drafts: [...drafts.values()], queue, held: queue.slice(1),
        offices: ['club.example', 'field.example'], via: 'rp', older: []});
      case 'mail/routes': return send({plans: [{...waiting, steps: ['CHAT direct W2XYZ on 40 m, 7100100 Hz USB, VARA'], key: [3, 'W2XYZ']}]});
      case 'mail/exchange': calls.push(data); return send({});
      case 'mail/draft': return send(drafts.get(url.searchParams.get('id')));
      case 'mail/message': {
        const row = [...inbox, ...queue].find(r => r.copy === Number(url.searchParams.get('copy')));
        return send({...row, body: row.system === 'chat' ? 'The east trail is open. Meet at the bridge at noon.' : shots ? 'Rain should clear before the net. Please send your report by noon.\n\nAna' : row.system + ' text ' + markup,
          files: row.system === 'rp' ? [{name: 'map.txt', size: 512}] : [], signature: row.system === 'rp' ? 'Signed by ana@club.example' : ''});
      }
      case 'mail/read': return send({});
      case 'mail/respond':
        replies.push(data.copy);
        return send({system: 'room', id: 'TEST00000001', rev: 1, reply: data.copy, files: [],
          recipients: [{role: 'to', net: data.copy === 1 ? 'rp' : 'wl', value: data.copy === 1 ? 'ana' : 'W2XYZ', office: 'club.example'}],
          subject: 'Re: Forecast'});
      case 'mail/plan': return send({ready: true, said: ['Review the call.'], detail: data.direct});
      case 'mail/save':
        drafts.set(data.id, {...data, rev: data.rev + 1});
        return send(drafts.get(data.id));
      case 'mail/stations': return send({bands: [], stations: []});
      default: return route.fulfill({status: 404});
    }
  });
  const fits = async () => assert.ok(await page.evaluate(() =>
    document.documentElement.scrollWidth <= innerWidth &&
    [...document.querySelectorAll('#mailViewPanel .side, #mailViewPanel .open')].every(n => n.scrollWidth <= innerWidth)));
  await page.goto(origin);
  await page.locator('[data-view="mail"]').click();
  const rows = page.locator('#mailViewPanel button.item');
  await rows.first().waitFor();
  await fits();
  assert.match(await rows.first().innerText(), /RadioPost/);
  assert.match(await rows.nth(1).innerText(), /Winlink/);
  const network = page.getByRole('combobox', {name: 'Network'});
  const via = page.getByRole('combobox', {name: 'System'});
  const press = name => page.getByRole('button', {name, exact: true}).click();
  if (shots) {
    for (const width of [390, 1280]) for (const colorScheme of ['light', 'dark']) {
      await page.setViewportSize({width, height: 844});
      await page.emulateMedia({colorScheme});
      const snap = async name => {
        await fits();
        await page.screenshot({path: resolve(shots, name + '-' + width + '-' + colorScheme + '.png')});
      };
      await page.reload();
      await rows.first().waitFor();
      await snap('inbox');
      await rows.first().click();
      await page.getByText(/Rain should clear/).waitFor();
      await snap('read');
      await page.keyboard.press('Escape');
      await press('Outbox (2)');
      await rows.first().click();
      await page.getByText('Attempts', {exact: true}).waitFor();
      await snap('outbox');
      await page.keyboard.press('Escape');
      await page.getByRole('button', {name: /^Inbox/}).click();
      await press('Write');
      await network.selectOption('rp');
      await page.getByLabel('Office', {exact: true}).fill('club.example');
      await page.getByLabel('To name').fill('ana');
      await page.getByLabel('Subject').fill('Saturday net');
      await page.getByLabel('Message', {exact: true}).fill('I can take the first shift at 10.');
      await page.getByText('Saved on the station.').waitFor();
      await page.locator('#mailViewPanel .open').evaluate(n => n.scrollTop = 0);
      await snap('write');
      await page.keyboard.press('Escape');
      drafts.clear();
    }
    return;
  }
  for (const system of setup.systems) {
    if (system === 'rp') await tabTo(page, () => document.activeElement.matches('button.item'));
    else await page.keyboard.press('ArrowDown');
    await page.keyboard.press('Enter');
    await page.getByText(system + ' text ' + markup, {exact: true}).waitFor();
    assert.equal(await page.locator('#mailViewPanel .body :is(a, img)').count(), 0);
    if (system === 'rp') await page.getByText('Signed by ana@club.example').waitFor();
    await fits();
    await page.getByRole('button', {name: 'Reply', exact: true}).click();
    assert.equal(await network.inputValue(), system);
    assert.ok(await network.isDisabled());
    await fits();
    await page.keyboard.press('Escape');
  }
  assert.deepEqual(replies, [1, 2]);
  await press('Write');
  assert.equal(await network.inputValue(), '');
  assert.equal(await page.getByLabel('To callsign').count(), 0);
  await press('Put it in the outbox');
  await page.getByText('Choose a network for each recipient.').waitFor();
  for (const system of ['wl', 'chat', 'bbs', 'email', 'rp']) {
    await network.selectOption(system);
    const label = system === 'rp' ? 'To name' : system === 'email' ? 'To address' : 'To callsign';
    await page.getByLabel(label).fill(system === 'email' ? 'ana@club.example' : 'K1ABC');
    assert.equal(await network.inputValue(), system);
    assert.equal(await page.getByLabel('Office', {exact: true}).count(), Number(system === 'rp'));
    await fits();
  }
  assert.equal(await page.locator('#knownOffices option').count(), 2);
  await page.getByLabel('Office', {exact: true}).fill('field.example');
  await press('Add Cc');
  await network.last().selectOption('chat');
  await page.getByLabel('Cc callsign').fill('W2XYZ');
  await page.getByText('Saved on the station.').waitFor();
  await page.keyboard.press('Escape');
  await press('Drafts (1)');
  await rows.first().click();
  assert.equal(await page.getByLabel('Office', {exact: true}).inputValue(), 'field.example');
  assert.equal(await page.getByLabel('Cc callsign').inputValue(), 'W2XYZ');
  await page.keyboard.press('Escape');
  await press('Held (1)');
  assert.equal(await page.evaluate(() => document.activeElement.textContent), 'Held (1)');
  assert.match(await rows.first().innerText(), /bbs:N1TEST/);
  await press('Outbox (2)');
  await rows.first().click();
  await page.getByText(/VARA · unconfirmed/).waitFor();
  await press('Show the plan');
  await page.getByText(/7100100/).waitFor();
  page.once('dialog', dialog => dialog.dismiss());
  await press('Call W2XYZ');
  assert.deepEqual(calls, []);
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForResponse('**/mail/exchange'), press('Call W2XYZ')]);
  await page.locator('#mailViewPanel .open .run').waitFor({state: 'attached'});
  assert.deepEqual(calls, [{copy: 3, key: [3, 'W2XYZ'], confirmed: true}]);
  await page.keyboard.press('Escape');
  await press('Plan a call');
  await page.getByRole('button', {name: 'Call a gateway'}).click();
  assert.equal(await via.inputValue(), '');
  await via.selectOption('rp');
  await page.getByText(/No listed gateway/).waitFor();
  assert.ok(!await page.getByLabel('Winlink password').isVisible());
  await fits();
  await page.getByRole('button', {name: 'Call on the current frequency'}).click();
  const target = page.getByLabel('Callsign', {exact: true});
  await target.fill('N1TEST');
  await page.getByRole('button', {name: 'Show the plan'}).click();
  await page.getByRole('button', {name: 'Call N1TEST'}).waitFor();
  await target.fill('N2TEST');
  await page.getByRole('button', {name: 'Show the plan'}).waitFor();
  await fits();
  await page.keyboard.press('Escape');
  queue.length = 0;
  setup.queue_incomplete = true;
  setup.notes = ['RadioPost mail is unavailable.'];
  await page.getByRole('button', {name: 'Refresh', exact: true}).click();
  await page.getByRole('button', {name: /Outbox .*some mail cannot be shown/}).click();
  await page.getByText('RadioPost mail is unavailable.').waitFor();
  assert.equal(await page.getByText('Nothing is waiting to be sent.').count(), 0);
  await fits();
  setup.systems = ['wl'];
  setup.notes = [];
  setup.queue_incomplete = false;
  await page.getByRole('button', {name: 'Refresh', exact: true}).click();
  await page.getByText('Nothing is waiting to be sent.').waitFor();
  await page.getByRole('button', {name: 'Write', exact: true}).click();
  assert.equal(await network.inputValue(), '');
  await page.keyboard.press('Escape');
  await press('Plan a call');
  await page.getByRole('button', {name: 'Call a gateway'}).click();
  assert.equal(await via.inputValue(), 'wl');
  await page.getByLabel('Winlink password').waitFor();
  await fits();
  assert.deepEqual(errors, []);
}

if (process.argv[2] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const {chromium} = createRequire(resolve(process.argv[2], 'package.json'))('playwright');
  const browser = await chromium.launch({headless: true});
  try { await checkMail(await browser.newPage(), process.argv[3]); }
  finally { await browser.close(); }
}
