// Headless browser smoke test. Usage: node tests/ui_smoke.js <photo-folder> <reference.jpg> <shot-dir>
// Requires the server running on 127.0.0.1:8765 (python -m posefinder --no-browser).
const { chromium } = require('playwright');
const [folder, ref, shots] = process.argv.slice(2);
const fail = (m) => { console.error('FAIL:', m); process.exitCode = 1; };
(async () => {
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1300, height: 900 } });
  const p = await ctx.newPage();
  const errors = [];
  p.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  p.on('pageerror', (e) => errors.push(String(e)));
  p.on('dialog', async (d) => { errors.push('dialog: ' + d.message()); await d.dismiss(); });
  await p.goto('http://127.0.0.1:8765');
  await p.setInputFiles('#file', ref);
  await p.waitForFunction(() => /^We read/.test(document.getElementById('refmsg').textContent), null, { timeout: 30000 }).catch(() => fail('reference not analysed: ' + errors));
  const yaw = await p.inputValue('#yaw');
  console.log('reference yaw slider =', yaw, '|', await p.textContent('#refmsg'));
  await p.fill('#folder', '"' + folder + '"'); await p.click('#addfolder');
  if ((await p.locator('#folders li').count()) !== 1) fail('folder not added (quotes should be stripped)');
  await p.click('#index');
  await p.waitForFunction(() => /\d+\/\d+/.test(document.getElementById('progtxt').textContent) && document.getElementById('prog').hidden, null, { timeout: 60000 }).catch(() => fail('index never finished'));
  console.log('index text:', (await p.textContent('#progtxt')).trim());
  await p.click('#go');
  await p.waitForSelector('.card', { timeout: 30000 }).catch(async () => fail('no cards; notes: ' + (await p.locator('#notes').textContent())));
  if (process.exitCode) { await b.close(); return; }
  await p.waitForFunction(() => [...document.querySelectorAll('.card img')].every((i) => i.complete && i.naturalWidth > 0), null, { timeout: 15000 }).catch(() => fail('thumbnails did not all load'));
  const cards = await p.locator('.card').count();
  const first = await p.locator('.card .score').first().textContent();
  console.log('cards:', cards, 'top:', first, '| mirrored tags:', await p.locator('.tag:not(.low)').count());
  const scores = (await p.locator('.card .score').allTextContents()).map((t) => parseInt(t));
  if (scores.some((s, i) => i && s > scores[i - 1])) fail('results not sorted by score');
  await p.screenshot({ path: shots + '/results_light.png' });
  // export button
  await p.locator('.card [data-a=export]').first().click();
  await p.waitForFunction(() => document.querySelector('[data-a=export]').textContent.includes('Saved'), null, { timeout: 5000 }).catch(() => fail('export did not confirm'));
  // criteria toggle: gaze + body on, mirror off -> still works
  await p.check('#c_gaze'); await p.check('#c_body'); await p.uncheck('#mirror'); await p.click('#go');
  await p.waitForFunction(() => !document.getElementById('go').disabled, null, { timeout: 30000 });
  if ((await p.locator('.tag:not(.low)').count()) !== 0) fail('mirror tags shown with mirror off');
  // web source with no key/offline must produce a note, not a crash
  await p.check('#engines input[value=duckduckgo]'); await p.fill('#query', 'test'); await p.click('#go');
  await p.waitForFunction(() => !document.getElementById('go').disabled, null, { timeout: 60000 });
  console.log('web notes:', (await p.locator('#notes p').allTextContents()).join(' | ') || '(none)');
  // dark + narrow
  await p.emulateMedia({ colorScheme: 'dark' }); await p.screenshot({ path: shots + '/results_dark.png' });
  await p.setViewportSize({ width: 390, height: 800 }); await p.screenshot({ path: shots + '/mobile.png' });
  const overflow = await p.evaluate(() => document.documentElement.scrollWidth > innerWidth + 2);
  if (overflow) console.log('NOTE: page scrolls horizontally at 390px (desktop-first layout)');
  if (errors.length) fail('console errors: ' + errors.join(' || '));
  console.log(process.exitCode ? 'UI SMOKE FAILED' : 'UI SMOKE OK');
  await b.close();
})();
