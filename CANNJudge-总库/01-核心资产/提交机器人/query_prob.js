const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const SID = process.argv[2];
(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, channel: 'chrome' });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(6000);
  const raw = await page.evaluate(async (sid) => {
    const r = await fetch(`/api/submissions/${sid}`, { credentials: 'include' });
    return await r.text();
  }, SID);
  const j = JSON.parse(raw); const s = j.data || j;
  // dump problem object & testcase-ish fields
  console.log('=== problem ===');
  console.log(JSON.stringify(s.problem, null, 1).slice(0, 3000));
  console.log('=== result[] full (first 3) ===');
  console.log(JSON.stringify((s.result || []).slice(0, 3), null, 1).slice(0, 3000));
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
