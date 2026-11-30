// Browser test for the photo studio and the engine list. Usage: node tests/ui_studio.js <photo-folder> <reference.jpg> <shot-dir>
const { chromium } = require('playwright');
const [folder, ref, shots] = process.argv.slice(2);
let bad = 0; const fail = (m) => { console.error('FAIL:', m); bad = 1; };
const ok = (c, m) => (c ? console.log('ok  ', m) : fail(m));
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await (await b.newContext({ viewport: { width: 1400, height: 950 } })).newPage();
  const errors = []; p.on('console', (m) => m.type() === 'error' && errors.push(m.text())); p.on('pageerror', (e) => errors.push(String(e)));
  p.on('dialog', async (d) => { errors.push('dialog: ' + d.message()); await d.dismiss(); });
  await p.goto('http://127.0.0.1:8765');
  await p.setInputFiles('#file', ref); await p.waitForFunction(() => /^We read/.test(document.getElementById('refmsg').textContent), null, { timeout: 30000 });
  await p.fill('#folder', folder); await p.click('#addfolder'); await p.click('#index');
  await p.waitForFunction(() => /\d+\/\d+/.test(document.getElementById('progtxt').textContent) && document.getElementById('prog').hidden, null, { timeout: 90000 });
  await p.click('#go'); await p.waitForSelector('.card', { timeout: 30000 });
  const hash = () => p.evaluate(() => { const i = document.getElementById('st_prev'); const c = document.createElement('canvas'); c.width = 32; c.height = 32; const x = c.getContext('2d'); x.drawImage(i, 0, 0, 32, 32); const d = x.getImageData(0, 0, 32, 32).data; let h = 0; for (let k = 0; k < d.length; k += 4) h = (h * 31 + d[k] + 3 * d[k + 1] + 7 * d[k + 2]) >>> 0; return h; });
  // run an action, then wait until the server has sent a NEW preview image (slow renders must not make the test flaky)
  const act = async (fn) => {
    const before = await p.$eval('#st_prev', (i) => i.src);
    await fn();
    await p.waitForFunction((b) => { const i = document.getElementById('st_prev'); return i.src !== b && i.complete && i.naturalWidth > 0; }, before, { timeout: 15000 }).catch(() => {});
    await p.waitForTimeout(200);
  };
  const settled = async () => { await p.waitForTimeout(500); await p.waitForFunction(() => { const i = document.getElementById('st_prev'); return i.complete && i.naturalWidth > 0; }); };
  const slide = (label, v) => p.$eval('#st_tools', (t, a) => { const s = [...t.querySelectorAll('.sl')].find((d) => d.querySelector('span').textContent.startsWith(a[0])).querySelector('input'); s.value = a[1]; s.dispatchEvent(new Event('input')); }, [label, v]);
  const pick = (label, v) => p.$eval('#st_tools', (t, a) => { const s = [...t.querySelectorAll('.sl')].find((d) => d.querySelector('span').textContent.startsWith(a[0])).querySelector('select'); s.value = a[1]; s.dispatchEvent(new Event('change')); }, [label, v]);
  const val = (label) => p.$eval('#st_tools', (t, l) => +[...t.querySelectorAll('.sl')].find((d) => d.querySelector('span').textContent.startsWith(l)).querySelector('input').value, label);
  const size = () => p.$eval('#st_prev', (i) => [i.naturalWidth, i.naturalHeight]);

  await p.click('.card >> nth=1 >> [data-a=studio]');
  ok(await p.isVisible('#studio'), 'studio opens'); await settled();
  await act(() => p.click('#st_tools button:has-text("Reset all")'));       // a previous run may have left a saved recipe for this photo
  console.log('preview size', await size());
  const h0 = await hash();
  await act(() => slide('Rotate', 12)); const h1 = await hash(); ok(h1 !== h0, 'rotate slider changes the preview');
  await act(() => p.click('#st_tools button:has-text("Reset all")')); ok((await hash()) === h0, 'reset returns to the original look');
  await act(() => p.check('#st_tools label:has-text("Flip horizontally") input')); const h2 = await hash(); ok(h2 !== h0, 'flip changes the preview');
  await act(() => slide('Exposure', 1)); ok((await hash()) !== h2, 'exposure changes the preview');
  await act(() => pick('Aspect', '1:1')); const sq = await size(); ok(Math.abs(sq[0] - sq[1]) <= 1, 'aspect 1:1 gives a square preview ' + sq);

  await act(() => p.click('#st_tools button:has-text("Auto-match")'));
  const am = await size();
  const refSize = await p.evaluate(() => new Promise((res) => { const i = new Image(); i.onload = () => res([i.naturalWidth, i.naturalHeight]); i.src = document.getElementById('st_ref').src; }));
  ok(Math.abs(am[0] / am[1] - refSize[0] / refSize[1]) < 0.02, `auto-match output has the reference's proportions ${am} vs ${refSize}`);
  ok(await p.isVisible('#st_ref'), 'reference shown through the photo after auto-match');
  await p.screenshot({ path: shots + '/studio_automatch.png' });
  const c0 = await hash(); await act(() => slide('Colour match', 1)); ok((await hash()) !== c0, 'colour match changes the preview');
  const n0 = await hash(); await act(() => slide('Nudge ←→', 0.1)); ok((await hash()) !== n0, 'nudge moves the photo');

  await pick('Long side', '1080');
  await p.click('#st_tools button:has-text("Save to exports")');
  await p.waitForFunction(() => /^Saved \d+×\d+/.test(document.getElementById('st_msg').textContent), null, { timeout: 30000 });
  const msg = await p.textContent('#st_msg'); ok(/Saved \d+×\d+: /.test(msg), msg);

  await p.keyboard.press('Escape'); ok(!(await p.isVisible('#studio')), 'Esc closes the studio'); await p.waitForTimeout(1300);
  await p.click('.card >> nth=1 >> [data-a=studio]'); await settled();
  ok((await val('Nudge ←→')) > 0.05, 'recipe (alignment + nudge) was remembered when reopening');
  await p.keyboard.press('Escape');

  ok((await p.$$('#engines input')).length >= 7, 'engine checklist has all engines');
  await p.route('**/api/engines/test', (r) => r.fulfill({ json: { duckduckgo: { ok: true, count: 1, ms: 120, error: '' }, bing: { ok: false, count: 0, ms: 50, error: 'blocked' } } }));
  await p.click('#engtest'); await p.waitForTimeout(500);
  ok((await p.$eval('#dot_duckduckgo', (e) => e.className)).includes('ok') && (await p.$eval('#dot_bing', (e) => e.className)).includes('bad'), 'Test engines colours the dots');
  if (errors.length) fail('console errors: ' + errors.join(' || '));
  console.log(bad ? 'UI STUDIO TEST FAILED' : 'UI STUDIO TEST OK'); process.exitCode = bad; await b.close();
})();
