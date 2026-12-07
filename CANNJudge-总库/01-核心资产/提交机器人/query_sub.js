const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const UID = '6ac76e33694b590c3cc8aa1d';

(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, {
    headless: true, channel: 'chrome',
  });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit',
    { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(6000);

  const raw = await page.evaluate(async (uid) => {
    const r = await fetch(`/api/submissions/user/${uid}?withCount=1&skip=0&limit=5&order=desc&strict=1`,
      { credentials: 'include' });
    return await r.text();
  }, UID);

  let out;
  try {
    const j = JSON.parse(raw);
    const arr = j.data || j.list || j.submissions || [];
    out = arr.map(s => ({
      id: s._id || s.id,
      createdAt: s.createdAt || s.createTime || s.time,
      status: s.status || s.judgeStatus,
      result: (s.result || []).map(r => ({
        cid: r.testcase_id, time: r.time, pr: r.precision_ratio,
        st: r.testcase_status, score: r.score,
      })),
      resultMsg: (s.result || []).map(r => (r.msg || '').slice(0, 400)).join('\n---\n').slice(0, 1500),
    }));
  } catch (e) {
    out = { parseError: String(e), head: raw.slice(0, 2000) };
  }
  console.log(JSON.stringify(out, null, 1).slice(0, 6000));
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
