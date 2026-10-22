// 只读：拉本人提交历史（cannjudge /api/submissions/user/<uid>），列出 lstsq 今天提交
const { chromium } = require('playwright');
const PORT = process.env.CDP_PORT || '9340';
const UID = process.env.UID || '6ac76e33694b590c3cc8aa1d';
(async () => {
  const b = await chromium.connectOverCDP(`http://127.0.0.1:${PORT}`);
  const ctx = b.contexts()[0];
  const page = ctx.pages().find(p => p.url().includes('cannjudge')) || ctx.pages()[0] || await ctx.newPage();
  const r = await page.evaluate(async (uid) => {
    const res = await fetch(`/api/submissions/user/${uid}?withCount=1&skip=0&limit=40&order=desc&strict=1`, { credentials: 'include', cache: 'no-store' });
    return { status: res.status, body: await res.text() };
  }, UID);
  const j = JSON.parse(r.body);
  const list = j.data || j.rows || j.list || (Array.isArray(j) ? j : []);
  console.log('http=' + r.status + ' count=' + (j.count ?? list.length) + ' got=' + list.length);
  for (const s of list) {
    const res = s.result || [];
    const avg = res.length ? (res.reduce((a, x) => a + (x.precision_ratio || 0), 0) / res.length) : 0;
    const sum = res.reduce((a, x) => a + (x.time || 0), 0);
    console.log(`${s.create_time || ''} pid=${(s.problem_id || '').slice(-6)} sid=${s._id} st=${s.status} avg_pr=${avg.toFixed(6)} n=${res.length} sum_t=${sum.toFixed(1)}`);
  }
  await b.close();
})();
