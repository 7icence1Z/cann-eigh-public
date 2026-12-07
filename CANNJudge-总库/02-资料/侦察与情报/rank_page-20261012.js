const { chromium } = require('playwright');
const fs = require('fs');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, channel: 'chrome' });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/ranking',
    { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(9000);
  const rows = await page.evaluate(() =>
    Array.from(document.querySelectorAll('tr')).map(tr =>
      Array.from(tr.querySelectorAll('th,td')).map(td => td.innerText.replace(/\s+/g,' ').trim()).join(' | ')
    ).filter(r => r.length > 3));
  fs.writeFileSync('C:\\Users\\汪子恒\\cannjudge-bot\\_ranking_snapshot.md',
    '# eigh 榜单快照 ' + new Date().toISOString() + '\n\n' + rows.join('\n'));
  const pass = rows.filter(r => r.includes('| Pass |'));
  console.log('总行数', rows.length, '| Pass 行数', pass.length);
  console.log(pass.map(r => r.split('|').slice(0,6).join('|')).join('\n'));
  await ctx.close();
})().catch(e => console.log('FAIL ' + (e.message||e).split('\n')[0]));
