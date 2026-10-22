// 只读：列出本用户在该题下的提交历史（用于取 R=16 / V228 基线 per-case time）
const { chromium } = require('playwright');
const PORT = process.env.CDP_PORT || '9340';
const TARGET = process.argv[process.argv.length - 1];
(async () => {
  const b = await chromium.connectOverCDP(`http://127.0.0.1:${PORT}`);
  const ctx = b.contexts()[0];
  const page = ctx.pages().find(p => p.url().includes('cannjudge')) || ctx.pages()[0];
  const r = await page.evaluate(async (u) => {
    const res = await fetch(u, { credentials: 'include', cache: 'no-store' });
    return { status: res.status, body: await res.text() };
  }, TARGET);
  console.log('HTTP=' + r.status);
  console.log(r.body.slice(0, 6000));
  await b.close();
})();
