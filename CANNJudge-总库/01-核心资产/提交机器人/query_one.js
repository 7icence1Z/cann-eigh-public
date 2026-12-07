const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const SID = process.argv[2];
(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, channel: 'chrome' });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(5000);
  const raw = await page.evaluate(async (sid) => {
    const r = await fetch(`/api/submissions/${sid}`, { credentials: 'include' });
    return await r.text();
  }, SID);
  let j;
  try { j = JSON.parse(raw); } catch (e) { console.log('PARSE FAIL: ' + raw.slice(0, 800)); await ctx.close(); return; }
  const s = j.data || j;
  console.log('status:', s.status, '| id:', s._id || s.id);
  console.log('createdAt:', s.createdAt || s.createTime || s.time);
  console.log('result count:', (s.result || []).length);
  for (const r of (s.result || [])) {
    console.log(`${r.testcase_id} | t=${r.time} | pr=${r.precision_ratio} | st=${r.testcase_status} | score=${r.score}`);
  }
  if ((s.result || []).length) {
    console.log('case keys:', Object.keys(s.result[0]).join(','));
    console.log('full case0:', JSON.stringify(s.result[0]).slice(0, 1500));
  }
  console.log('msg:', (s.msg || '').slice(0, 600));
  await ctx.close();
})().catch(e => console.log('FAIL ' + (e.message || e).split('\n')[0]));
