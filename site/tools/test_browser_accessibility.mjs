// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
// Functional checks supplement axe: input must change accessible text and retain focus.
import assert from 'node:assert/strict';

export async function checkGuides(page, baseURL) {
  await page.goto(new URL('start/',baseURL).href);
  for (const width of [1280, 320]) {
    await page.setViewportSize({width, height:900});
    const layout = await page.evaluate(() => {
      const paragraphs = [...document.querySelectorAll('#mail .workbench > div > p')];
      return {
        sizes:paragraphs.map(p=>getComputedStyle(p).fontSize),
        gaps:paragraphs.slice(1).map((p,i)=>p.getBoundingClientRect().top-paragraphs[i].getBoundingClientRect().bottom),
        installFirst:!!(document.querySelector('#install').compareDocumentPosition(document.querySelector('#operate')) & Node.DOCUMENT_POSITION_FOLLOWING)};
    });
    assert.equal(new Set(layout.sizes).size, 1, 'Setup explanation uses consistent paragraph typography');
    assert.ok(layout.gaps.every(gap=>gap>=20), 'Setup paragraphs have visible separation');
    assert.ok(layout.installFirst, 'Installation precedes commands that require hfmodem');
  }
  await page.setViewportSize({width:1280, height:900});
  const go = async mode => {
    await page.goto(new URL(`${mode}/`, `${baseURL.replace(/\/$/, '')}/`).href);
    await page.locator('main').waitFor();
  };
  const image = id => page.locator(`#${id}`).evaluate(canvas => canvas.toDataURL());
  for (const mode of ['pactor', 'vara']) {
    await go(mode);
    const play = page.locator('#wfPlay');
    assert.equal(await play.textContent(), 'Play diagrams', `${mode}: animation starts paused`);
    assert.equal(await play.getAttribute('aria-pressed'), 'false');
    const canvas = mode === 'pactor' ? 'toneCanvas' : 'trellisCanvas';
    const paused = await image(canvas);
    await page.waitForTimeout(120);
    assert.equal(await image(canvas), paused, `${mode}: secondary diagram remains still`);
    await play.click();
    assert.equal(await play.textContent(), 'Pause diagrams');
    assert.equal(await play.getAttribute('aria-pressed'), 'true');
    await page.waitForTimeout(180);
    await play.click();
    assert.equal(await play.getAttribute('aria-pressed'), 'false');
    const stopped = await image(canvas);
    await page.waitForTimeout(120);
    assert.equal(await image(canvas), stopped, `${mode}: page-wide pause includes secondary diagrams`);
    // The contents control must never leave focus on a link in a collapsed panel.
    await page.locator('.page-contents summary').click();
    const link = page.locator('.page-contents a').first();
    const target = (await link.getAttribute('href')).slice(1);
    await link.click();
    assert.equal(await page.locator('.page-contents').getAttribute('open'), null);
    assert.equal(await page.evaluate(() => document.activeElement.id), target);
    if (mode === 'pactor') {
      await page.locator('#slSeg button[data-sl="6"]').click();
      assert.equal(await page.locator('#slSeg button[data-sl="6"]').getAttribute('aria-pressed'), 'true');
      assert.equal(await page.locator('#toneCanvas-data tbody tr').count(), 18);
      assert.match(await page.locator('#toneCanvas-data summary').textContent(), /SL6/);
      await page.locator('#callIn').fill('W9SSJ');
      assert.match(await page.locator('#fskCanvas-data').textContent(), /W9SSJ/);
      assert.match(await page.locator('#fskReadout').textContent(), /57 39 53 53 4a/i);
    } else {
      await page.locator('#callIn').fill('W9SSJ');
      await page.locator('#burstSeg button[data-k="RESP"]').click();
      assert.equal(await page.locator('#burstSeg button[data-k="RESP"]').getAttribute('aria-pressed'), 'true');
      assert.match(await page.locator('#hsCanvas-data summary').textContent(), /W9SSJ/);
      assert.match(await page.locator('#hsReadout').textContent(), /response/i);
      const row = page.locator('#hsCanvas-data tbody tr').first();
      const bin = Number(await row.locator('td').nth(1).textContent());
      const hz = Number(await row.locator('td').nth(0).textContent());
      assert.ok(hz > bin, 'VARA: text equivalent converts bin number to audio frequency');
      await page.locator('#carrierSeg button[data-b="2300"]').click();
      assert.match(await page.locator('#carrierCanvas-data summary').textContent(), /BW2300/);
      await page.locator('#highConstSeg button[data-pos="4"]').click();
      assert.equal(await page.locator('#highConstellation-data tbody tr').count(), 32);
      assert.match(await page.locator('#highConstellation-data summary').textContent(), /32-cross/);
      if (await page.locator('#wfRight').isVisible()) {
        const angle = await page.evaluate(() => wfAngle);
        await page.locator('#wfRight').click();
        assert.ok(await page.evaluate(() => wfAngle) > angle, 'VARA: rotation has a native-button equivalent');
        await page.locator('#wfView').click();
        assert.equal(await page.locator('#wfView').textContent(), 'Show 3D view');
      }
      await page.locator('#hsBins').focus();
      assert.equal(await page.evaluate(() => document.activeElement.id), 'hsBins');
    }
  }

  await go('ardop');
  const before = await image('waterfall');
  await page.waitForTimeout(180);
  assert.equal(await image('waterfall'), before, 'ARDOP: waterfall is initially still');
  assert.equal(await page.locator('#motion').textContent(), 'Play waterfall');
  await page.locator('#mode').selectOption({label: '4FSK.500.100'});
  await page.locator('#symbol-next').click();
  assert.match(await page.locator('#symbol-note').textContent(), /Selected tone \d at [\d.]+ Hz/);
  assert.match(await page.locator('#symbol-status').textContent(), /Selected tone/);
  await page.locator('#repair').click();
  assert.match(await page.locator('#repair-note').textContent(), /Corrects up to \d+ byte errors.*within the Reed/);
  assert.equal(await page.locator('#repair').textContent(), 'Reset errors');
  await page.locator('#next').click();
  for (let i = 0; i < 20 && await page.locator('#next').getAttribute('aria-disabled') !== 'true'; i++) await page.locator('#next').click();
  assert.equal(await page.locator('#next').getAttribute('aria-disabled'), 'true');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'next', 'ARDOP: final step retains focus');
  await page.locator('#exchange-play').click();
  assert.equal(await page.locator('#step-content').getAttribute('aria-live'), 'off');
  await page.locator('#previous').click();
  assert.equal(await page.locator('#step-content').getAttribute('aria-live'), 'polite');
  assert.equal(await page.locator('#exchange-play').textContent(), 'Play exchange');
  assert.equal(await page.locator('#waterfall-data tbody tr').count(), 192);

  await go('compared');
  const masthead = page.locator('header.masthead');
  assert.equal(await masthead.isVisible(),true);
  await page.emulateMedia({media:'print'});
  try {
    assert.equal(await masthead.count(),1);
    assert.equal(await masthead.isVisible(),false,'primary navigation is hidden when printing');
    assert.equal(await page.locator('.site-header').isVisible(),false,'mode navigation is hidden when printing');
    assert.equal(await page.locator('main h1').isVisible(),true,'guide title is printed');
  } finally {
    await page.emulateMedia({media:null});
  }
  assert.equal(await page.locator('.side tbody tr').count(), 14, 'every mail and chat mode is in the side-by-side table');
  for(const width of [320,390]){
    await page.setViewportSize({width,height:900});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`Comparison tables and drawings reflow at ${width}px`);
  }
  await page.setViewportSize({width:1280,height:900});

  await go('sabir');
  await page.locator('#profile').selectOption('fast');
  assert.match(await page.locator('#geometry').textContent(), /56 carriers/);
  assert.match(await page.locator('#spectrum-data summary').textContent(), /fast/);
  assert.ok(await page.locator('#spectrum-data tbody tr').count() > 20);
  return ['pactor','vara','ardop','compared','sabir'];
}
