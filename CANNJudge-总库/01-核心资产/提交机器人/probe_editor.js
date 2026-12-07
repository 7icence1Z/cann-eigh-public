/**
 * probe_editor.js — 探查提交页各文件编辑器内容长度（不注入、不提交）
 */
const { chromium } = require('playwright');

const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const URL = 'https://cannjudge.cn/public/2026_electronic/eigh/submit';

(async () => {
  const ctx = await chromium.launchPersistentContext(PROFILE, {
    headless: true, channel: 'chrome',
    permissions: ['clipboard-read', 'clipboard-write'],
  });
  const page = await ctx.newPage();
  await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(12000);

  const files = await page.evaluate(() =>
    [...document.querySelectorAll('[data-file]')].map(e => ({
      fp: e.getAttribute('data-file'),
      cls: e.className,
    })));
  console.log('file tabs:', JSON.stringify(files, null, 1));

  for (const f of files) {
    try {
      await page.evaluate((fp) => document.querySelector(`[data-file="${fp}"]`).click(), f.fp);
      await page.waitForTimeout(2500);
      await page.evaluate(() => {
        const ta = document.querySelector('.monaco-editor textarea.inputarea')
                || document.querySelector('.monaco-editor textarea');
        if (ta) ta.focus();
      });
      await page.waitForTimeout(500);
      await page.evaluate(() => navigator.clipboard.writeText(''));
      await page.keyboard.press('Control+A');
      await page.waitForTimeout(300);
      await page.keyboard.press('Control+C');
      await page.waitForTimeout(800);
      const got = await page.evaluate(() => navigator.clipboard.readText());
      console.log(`[${f.fp}] clip_len=${got.length}B  head=${JSON.stringify(got.slice(0, 120))}`);
    } catch (e) {
      console.log(`[${f.fp}] ERR ${e.message.split('\n')[0]}`);
    }
  }
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
