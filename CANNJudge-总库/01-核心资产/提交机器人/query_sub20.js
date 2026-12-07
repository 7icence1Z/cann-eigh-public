const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const UID = '6ac76e33694b590c3cc8aa1d';
(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, channel: 'chrome' });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(5000);
  const raw = await page.evaluate(async (uid) => {
    const r = await fetch(`/api/submissions/user/${uid}?withCount=1&skip=0&limit=20&order=desc&strict=1`, { credentials: 'include' });
    return await r.text();
  }, UID);
  let j;
  try { j = JSON.parse(raw); } catch (e) { console.log('PARSE FAIL: ' + raw.slice(0, 800)); await ctx.close(); return; }
  const arr = j.data || j.list || j.submissions || [];
  console.log('total entries:', arr.length, '| count field:', j.count);
  for (const s of arr) {
    const t = s.createdAt || s.createTime || s.time;
    const st = s.status || s.judgeStatus;
    const res = (s.result || []).map(r => `${r.testcase_id}:t=${r.time},pr=${r.precision_ratio},s=${r.testcase_status}`);
    console.log('---');
    console.log('id:', s._id || s.id, '| time:', t, '| status:', st, '| msg#:', (s.msg || '').length);
    console.log(res.join(' | '));
  }
  await ctx.close();
})().catch(e => console.log('FAIL ' + (e.message || e).split('\n')[0]));
