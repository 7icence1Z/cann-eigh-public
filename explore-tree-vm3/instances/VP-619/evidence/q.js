const { chromium } = require('playwright');
const PORT = process.env.CDP_PORT || '9340';
const SID = process.argv[process.argv.length - 1];
(async () => {
  const b = await chromium.connectOverCDP(`http://127.0.0.1:${PORT}`);
  const ctx = b.contexts()[0];
  const page = ctx.pages().find(p => p.url().includes('cannjudge')) || ctx.pages()[0];
  const r = await page.evaluate(async (sid) => {
    const res = await fetch(`/api/submissions/${sid}`, { credentials: 'include', cache: 'no-store' });
    return await res.text();
  }, SID);
  const j = JSON.parse(r);
  const d = j.data || j;
  const rs = d.result || d.cases || d.testcases || [];
  const rows = rs.map((c, i) => ({ i, pr: c.pr ?? c.precision_ratio, t: c.time ?? c.cost_time ?? c.costTime, st: c.status ?? c.st }));
  const times = rows.map(x => x.t).filter(x => typeof x === 'number');
  console.log(JSON.stringify({ sid: SID, status: d.status, keys: Object.keys(d), rows, sum_time: times.reduce((a, b) => a + b, 0), n: times.length }));
  await b.close();
})();
