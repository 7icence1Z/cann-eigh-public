/**
 * probe3_dumpall.js — dump 提交页全部文件内容到 _platform_files.json
 */
const { chromium } = require('playwright');
const fs = require('fs');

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
    [...document.querySelectorAll('[data-file]')].map(e => e.getAttribute('data-file')));
  console.log('tabs:', files.join(' | '));

  const dump = {};
  for (const fp of files) {
    try {
      await page.evaluate((f) => document.querySelector(`[data-file="${f}"]`).click(), fp);
      await page.waitForTimeout(2000);
      await page.evaluate(() => {
        const ta = document.querySelector('.monaco-editor textarea.inputarea')
                || document.querySelector('.monaco-editor textarea');
        if (ta) ta.focus();
      });
      await page.waitForTimeout(400);
      await page.evaluate(() => navigator.clipboard.writeText(''));
      await page.keyboard.press('Control+A');
      await page.waitForTimeout(250);
      await page.keyboard.press('Control+C');
      await page.waitForTimeout(700);
      const got = await page.evaluate(() => navigator.clipboard.readText());
      dump[fp] = got;
      console.log(`  [${fp}] ${got.length} chars`);
    } catch (e) {
      console.log(`  [${fp}] ERR ${e.message.split('\n')[0]}`);
    }
  }
  fs.writeFileSync('C:\\Users\\汪子恒\\cannjudge-bot\\_platform_files.json',
                   JSON.stringify(dump), 'utf8');
  console.log('saved _platform_files.json');
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
