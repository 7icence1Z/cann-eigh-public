/**
 * cannjudge 提交器 v2 —— 键盘注入（window.monaco 不可用，走 view-lines + insertText）
 * 用法: node submit2.js [--dry]
 */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const BOT = 'C:\\Users\\汪子恒\\cannjudge-bot';
const URL = 'https://cannjudge.cn/public/2026_electronic/eigh/submit';
const DRY = process.argv.includes('--dry');

const FILES = JSON.parse(fs.readFileSync(path.join(BOT, '_payload.json'), 'utf8'));

(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, {
    headless: true, channel: 'chrome',
    permissions: ['clipboard-read', 'clipboard-write'],
  });
  const page = await ctx.newPage();
  // [diag] 网络监听：抓 POST 大小与非 2xx/3xx 响应（413 诊断用）
  page.on('request', req => {
    if (req.method() === 'POST') {
      const pd = req.postData();
      console.log(`  [net>] POST ${req.url().slice(0, 100)} body=${pd ? pd.length : 0}B`);
    }
  });
  page.on('response', res => {
    if (res.status() >= 400) {
      console.log(`  [net!] ${res.status()} ${res.request().method()} ${res.url().slice(0, 110)}`);
    }
  });
  await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(12000);

  for (const [fp, content] of Object.entries(FILES)) {
    // 1) 切文件（不要求可见：attached + evaluate click）
    const sel = `[data-file="${fp}"]`;
    await page.waitForSelector(sel, { state: 'attached', timeout: 40000 });
    const ro = await page.evaluate((s) => document.querySelector(s).className, sel);
    if (/is-readonly/.test(ro || '')) { console.log(`  [skip readonly] ${fp}`); continue; }
    await page.evaluate((s) => document.querySelector(s).click(), sel);
    await page.waitForTimeout(3000);

    // 2) 注入：聚焦 Monaco 的隐藏 textarea -> Ctrl+A -> insertText
    const focused = await page.evaluate(() => {
      const ta = document.querySelector('.monaco-editor textarea.inputarea')
              || document.querySelector('.monaco-editor textarea');
      if (ta) { ta.focus(); return 'textarea'; }
      const vl = document.querySelector('.monaco-editor .view-lines');
      if (vl) { vl.click(); return 'view-lines'; }
      return null;
    });
    await page.waitForTimeout(800);
    await page.keyboard.press('Control+A');
    await page.waitForTimeout(500);
    await page.keyboard.insertText(content);
    await page.waitForTimeout(3000);

    // 3) 回读校验（Ctrl+A / Ctrl+C -> clipboard，最可靠）
    let got = '';
    try {
      await page.evaluate(() => { navigator.clipboard.writeText(''); });
      await page.keyboard.press('Control+A');
      await page.waitForTimeout(300);
      await page.keyboard.press('Control+C');
      await page.waitForTimeout(600);
      got = await page.evaluate(() => navigator.clipboard.readText());
    } catch (e) { got = ''; }
    // 兜底：渲染行
    if (!got || got.length < 10) {
      got = await page.evaluate(() =>
        [...document.querySelectorAll('.view-lines .view-line')].map(l => l.innerText).join('\n'));
    }
    const norm = (x) => x.replace(/\u00a0/g, ' ').replace(/\s+/g, ' ').trim();
    const a = norm(got).slice(0, 120), b = norm(content).slice(0, 120);
    const ok = a === b && norm(got).length >= norm(content).length * 0.9;
    console.log(`  [${ok ? 'OK' : 'MISMATCH'}] ${fp}  注入 ${content.length}B / 回读 ${got.length}B` +
                (ok ? '' : ''));
    if (!ok) {
      console.log('    回读前120: ' + JSON.stringify(a).slice(0, 140));
      console.log('    期望前120: ' + JSON.stringify(b).slice(0, 140));
    }
  }

  if (DRY) { console.log('\n[DRY RUN] 不提交'); await ctx.close(); return; }

  // 4) 提交
  console.log('\n>>> 点击「提交代码」…');
  await page.evaluate(() => {
    const b = document.querySelector('[data-action="submit-code"]');
    if (b) b.click(); else throw new Error('submit-code 按钮未找到');
  });
  await page.waitForTimeout(6000);
  const msg = await page.evaluate(() => document.body.innerText.replace(/\s+/g,' ').slice(-600));
  console.log('页面反馈: ' + msg);
  await page.waitForTimeout(4000);
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
