const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const SID = process.argv[2];

(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, {
    headless: true, channel: 'chrome',
  });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit',
    { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(6000);

  const raw = await page.evaluate(async (sid) => {
    const r = await fetch(`/api/submissions/${sid}`, { credentials: 'include' });
    return await r.text();
  }, SID);

  try {
    const j = JSON.parse(raw);
    const s = j.data || j;
    const keys = Object.keys(s);
    console.log('KEYS:', keys.join(','));
    console.log('STATUS:', s.status);
    const res = s.result || [];
    console.log('RESULT count:', res.length);
    for (const r of res) {
      console.log('--- case', r.testcase_id, '| status', r.testcase_status, '| time', r.time,
        '| pr', r.precision_ratio, '| score', r.score);
      if (r.msg) console.log('MSG:', String(r.msg).slice(0, 2000));
    }
    // 顶层可能还有 log / error 字段
    for (const k of ['log', 'error', 'message', 'stdout', 'stderr', 'compileLog', 'runLog']) {
      if (s[k]) console.log(`FIELD ${k}:`, String(s[k]).slice(0, 2000));
    }
  } catch (e) {
    console.log('PARSE ERR', String(e));
    console.log(raw.slice(0, 3000));
  }
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
