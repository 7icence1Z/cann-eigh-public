const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const SID = process.argv[2];
const OUTDIR = 'C:\\Users\\汪子恒\\cannjudge-bot\\_others';

(async () => {
  if (!SID) { console.log('usage: node query_other.js <submissionId>'); return; }
  const ctx = await chromium.launchPersistentContext(PROFILE, {
    headless: true, channel: 'chrome',
  });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit',
    { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(6000);

  const raw = await page.evaluate(async (sid) => {
    const r = await fetch(`/api/submissions/${sid}`, { credentials: 'include' });
    return r.status + '|' + await r.text();
  }, SID);

  const idx = raw.indexOf('|');
  const status = raw.slice(0, idx);
  const body = raw.slice(idx + 1);
  console.log('HTTP', status, 'len', body.length);

  if (!fs.existsSync(OUTDIR)) fs.mkdirSync(OUTDIR);
  fs.writeFileSync(path.join(OUTDIR, SID + '.json'), body);

  try {
    const j = JSON.parse(body); const s = j.data || j;
    console.log('status:', s.status, 'can_view_code:', s.can_view_code);
    if (s.kernel_cpp) {
      fs.writeFileSync(path.join(OUTDIR, SID + '_kernel.cpp'), s.kernel_cpp);
      fs.writeFileSync(path.join(OUTDIR, SID + '_host.cpp'), s.host_cpp || '');
      fs.writeFileSync(path.join(OUTDIR, SID + '_tiling.h'), s.tiling_h || '');
      fs.writeFileSync(path.join(OUTDIR, SID + '_tiling_key.h'), s.tiling_key_h || '');
      console.log('kernel len:', s.kernel_cpp.length, '-> saved to _others/');
    } else {
      // 顶层没有源码——可能在 files[] 里
      if (s.files) {
        for (const f of s.files) {
          if (f.content && (f.path.includes('linalg_eigh') || f.path.includes('tiling'))) {
            const fn = SID + '_' + f.path.replace(/[/\\]/g, '_');
            fs.writeFileSync(path.join(OUTDIR, fn), f.content);
            console.log('saved(file):', f.path, f.content.length, 'editable=', f.editable);
          }
        }
      }
    }
  } catch (e) { console.log('parse err', String(e)); console.log(body.slice(0, 500)); }
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
