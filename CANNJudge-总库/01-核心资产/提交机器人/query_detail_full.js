const { chromium } = require('playwright');
const fs = require('fs');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const SID = process.argv[2] || '6acb447a694b590c3c09299b';
const OUT = 'C:\\Users\\汪子恒\\cannjudge-bot\\_sub_detail_full.json';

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

  fs.writeFileSync(OUT, raw);
  console.log('saved', raw.length, 'chars ->', OUT);

  const j = JSON.parse(raw);
  const s = j.data || j;

  // 分析 problem 字段
  if (s.problem) {
    console.log('\n=== problem keys:', Object.keys(s.problem).join(','));
    for (const k of Object.keys(s.problem)) {
      const v = s.problem[k];
      const str = typeof v === 'object' ? JSON.stringify(v) : String(v);
      console.log(`  problem.${k} (${typeof v}, ${str.length} chars): ${str.slice(0, 500)}`);
    }
  }
  // group 字段
  if (s.group) {
    console.log('\n=== group:', JSON.stringify(s.group).slice(0, 1000));
  }
  // files 字段
  if (s.files) {
    console.log('\n=== files:', JSON.stringify(s.files).slice(0, 1000));
  }
  // theory_score / valid
  console.log('\n=== theory_score:', s.theory_score, 'valid:', s.valid);
  // result[0] 的全字段
  if (s.result && s.result[0]) {
    console.log('\n=== result[0] keys:', Object.keys(s.result[0]).join(','));
    console.log(JSON.stringify(s.result[0]).slice(0, 1500));
  }
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
