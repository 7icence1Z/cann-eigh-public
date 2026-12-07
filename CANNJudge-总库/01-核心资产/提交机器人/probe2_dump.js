/**
 * probe2_dump.js — dump 内核编辑器全文到本地（分析 783KB 污染结构）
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

  await page.evaluate(() =>
    document.querySelector('[data-file="op_kernel/linalg_eigh.cpp"]').click());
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
  await page.waitForTimeout(1200);
  const got = await page.evaluate(() => navigator.clipboard.readText());
  fs.writeFileSync('C:\\Users\\汪子恒\\cannjudge-bot\\_dump_editor.txt', got, 'utf8');
  console.log(`dumped ${got.length}B to _dump_editor.txt`);
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
