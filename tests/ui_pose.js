// Browser test for the 3D pose model. Usage: node tests/ui_pose.js <photo-folder> <reference.jpg> <shot-dir>
// Needs the server on 127.0.0.1:8765 and Playwright.
const { chromium } = require('playwright');
const [folder, ref, shots] = process.argv.slice(2);
let bad = 0; const fail = (m) => { console.error('FAIL:', m); bad = 1; };
const ok = (c, m) => (c ? console.log('ok  ', m) : fail(m));
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await (await b.newContext({ viewport: { width: 1400, height: 950 } })).newPage();
  const errors = []; p.on('console', (m) => m.type() === 'error' && errors.push(m.text())); p.on('pageerror', (e) => errors.push(String(e)));
  p.on('dialog', async (d) => { errors.push('dialog: ' + d.message()); await d.dismiss(); });
  await p.goto('http://127.0.0.1:8765');
  const val = (id) => p.$eval('#' + id, (e) => parseFloat(e.value));
  const litPixels = () => p.evaluate(() => { const c = document.getElementById('pose3d'); const t = document.createElement('canvas'); t.width = 120; t.height = 100; const x = t.getContext('2d'); x.drawImage(c, 0, 0, 120, 100); const d = x.getImageData(0, 0, 120, 100).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 20) n++; return n; });
  ok(await p.evaluate(() => !!window.PoseViewer && !!document.getElementById('pose3d')), 'viewer present');
  await p.waitForTimeout(500);
  console.log('viewer supported (WebGL):', await p.evaluate(() => viewer.supported));
  const lit0 = await litPixels(); ok(lit0 > 800, 'mannequin drew pixels (' + lit0 + ')');

  await p.setInputFiles('#file', ref);
  await p.waitForFunction(() => /^We read/.test(document.getElementById('refmsg').textContent), null, { timeout: 30000 });
  const y0 = await val('yaw'); console.log('reference yaw', y0);
  await p.waitForTimeout(300);
  await p.screenshot({ path: shots + '/pose_ref.png' });
  const axesDrawn = await p.evaluate(() => { const c = document.getElementById('refaxes'); const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return true; return false; });
  ok(axesDrawn, 'axes drawn over the reference photo');

  await p.fill('#folder', folder); await p.click('#addfolder'); await p.click('#index');
  await p.waitForFunction(() => /\d+\/\d+/.test(document.getElementById('progtxt').textContent) && document.getElementById('prog').hidden, null, { timeout: 90000 });
  await p.click('#go'); await p.waitForSelector('.card', { timeout: 30000 });
  await p.waitForFunction(() => [...document.querySelectorAll('.card img')].every((i) => i.complete), null, { timeout: 15000 });
  const order = () => p.$$eval('.card', (cs) => cs.map((c) => c._row.path.split('/').pop()));
  const scores = () => p.$$eval('.card', (cs) => cs.map((c) => c._row.score));
  const before = await order(); const sBefore = await scores(); console.log('before:', before.slice(0, 4).join(', '));
  ok(await p.$$eval('.card .delta', (e) => e.every((x) => /off by/.test(x.textContent) || x.textContent === '')), 'cards show deltas');

  // drag the head to the right: yaw must increase, and the slider + ranking follow
  await p.$eval('#pose3d', (c) => c.scrollIntoView({ block: 'center' })); await p.waitForTimeout(300);
  const box = await p.$eval('#pose3d', (c) => { const r = c.getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });
  const headX = box.x + box.w * 0.5, headY = box.y + box.h * 0.25;
  await p.mouse.move(headX, headY); await p.mouse.down(); await p.mouse.move(headX + 80, headY, { steps: 8 }); await p.mouse.up();
  await p.waitForTimeout(700);
  const y1 = await val('yaw'); ok(y1 > y0 + 20, `dragging head right raised yaw ${y0} -> ${y1}`);
  const sAfter = await scores(); ok(sAfter.some((v, i) => Math.abs(v - sBefore[i]) > 0.05) && sAfter.every((v) => v > 0), 'scores re-computed live after posing (and never a hard 0)');
  const after = await order(); console.log('after: ', after.slice(0, 4).join(', '));
  // slider -> model sync
  await p.$eval('#pitch', (e) => { e.value = 40; e.dispatchEvent(new Event('input')); });
  await p.waitForTimeout(300); ok((await litPixels()) > 800, 'model still rendering after slider change');
  // nodding via drag: dragging up looks up (pitch +)
  const p0 = await val('pitch'); await p.mouse.move(headX, headY); await p.mouse.down(); await p.mouse.move(headX, headY - 40, { steps: 6 }); await p.mouse.up(); await p.waitForTimeout(300);
  ok((await val('pitch')) > p0 + 10 || (await val('pitch')) >= 64, 'dragging up looks up');
  // presets + mirror
  await p.selectOption('#preset', 'Profile right'); await p.waitForTimeout(300); ok((await val('yaw')) > 60, 'preset Profile right => yaw > 60');
  await p.click('#mirrorpose'); await p.waitForTimeout(200); ok((await val('yaw')) < -60, 'mirror flips yaw');
  await p.click('#resetpose'); await p.waitForTimeout(300); ok(Math.abs((await val('yaw')) - y0) <= 1, 'reset returns to the photo estimate');
  // hover ghost
  await p.hover('.card >> nth=1'); await p.waitForTimeout(250); await p.screenshot({ path: shots + '/pose_hover.png' });
  // views
  await p.click('[data-view=side]'); await p.waitForTimeout(250); ok((await litPixels()) > 800, 'side view renders');
  await p.click('[data-view=top]'); await p.waitForTimeout(250); ok((await litPixels()) > 500, 'top view renders'); await p.click('[data-view=photo]');
  // fix flow: correct one photo's pose, see it applied, then clear it
  const target = await p.$eval('.card >> nth=2', (c) => c._row.path);
  await p.click('.card >> nth=2 >> [data-a=fix]'); ok(await p.isVisible('#fixbar'), 'fix bar shown');
  await p.selectOption('#preset', 'Profile left'); await p.click('#fixsave'); await p.waitForTimeout(900);
  ok(!(await p.isVisible('#fixbar')), 'fix bar closed after saving');
  const fixed = await p.$$eval('.card', (cs, t) => { const c = cs.find((x) => x._row.path === t); return c && { manual: c._row.manual, yaw: c._row.yaw, tag: !!c.querySelector('.tag.manual') }; }, target);
  ok(fixed && fixed.manual && fixed.yaw < -60 && fixed.tag, 'override applied to that photo: ' + JSON.stringify(fixed));
  await p.screenshot({ path: shots + '/pose_full.png' });
  await p.click('.card:has(.tag.manual) [data-a=fix]'); await p.waitForTimeout(700);
  ok((await p.$$('.tag.manual')).length === 0, 'Clear fix removes the override');
  await p.setViewportSize({ width: 390, height: 900 }); await p.waitForTimeout(300); await p.screenshot({ path: shots + '/pose_mobile.png' });
  if (errors.length) fail('console errors: ' + errors.join(' || '));
  console.log(bad ? 'UI POSE TEST FAILED' : 'UI POSE TEST OK'); process.exitCode = bad; await b.close();
})();
