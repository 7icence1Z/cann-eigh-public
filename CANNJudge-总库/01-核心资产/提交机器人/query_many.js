const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const SIDS = process.argv.slice(2);
(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, channel: 'chrome' });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(5000);
  for (const sid of SIDS) {
    const raw = await page.evaluate(async (s) => {
      const r = await fetch(`/api/submissions/${s}`, { credentials: 'include' });
      return await r.text();
    }, sid);
    let j;
    try { j = JSON.parse(raw); } catch (e) { console.log(`### ${sid}\nPARSE FAIL: ${raw.slice(0, 300)}\n`); continue; }
    const s = j.data || j;
    console.log(`### ${sid}`);
    console.log(`status=${s.status} createdAt=${s.createdAt || s.createTime || s.time}`);
    const res = s.result || [];
    console.log(`result(${res.length}):`);
    for (const r of res) console.log(`  cid=${r.testcase_id} t=${r.time} pr=${r.precision_ratio} st=${r.testcase_status} sc=${r.score}`);
    if (res.length && res[0]) console.log('case0 keys: ' + Object.keys(res[0]).join(','));
    console.log('');
    await page.waitForTimeout(2000);
  }
  await ctx.close();
})().catch(e => console.log('FAIL ' + (e.message || e).split('\n')[0]));
