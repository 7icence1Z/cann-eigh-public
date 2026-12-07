const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const SID = process.argv[2];

(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, channel: 'chrome' });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit',
    { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(6000);
  const raw = await page.evaluate(async (sid) => {
    const r = await fetch(`/api/submissions/${sid}`, { credentials: 'include' });
    return { code: r.status, body: await r.text() };
  }, SID);
  console.log('HTTP', raw.code);
  try {
    const j = JSON.parse(raw.body);
    const s = j.data || j;
    console.log('status:', s.status, '| can_view_code:', s.can_view_code);
    for (const k of ['host_cpp', 'kernel_cpp', 'tiling_h', 'tiling_key_h']) {
      if (s[k]) {
        const v = typeof s[k] === 'string' ? s[k] : JSON.stringify(s[k]);
        console.log(`\n===== ${k} (${v.length}B) =====`);
        console.log(v.slice(0, 4000));
      }
    }
    if (!s.host_cpp && !s.kernel_cpp) console.log('NO CODE FIELDS. keys:', Object.keys(s).join(','));
  } catch (e) {
    console.log('PARSE ERR', String(e));
    console.log(raw.body.slice(0, 800));
  }
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
