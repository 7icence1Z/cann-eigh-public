/**
 * query_list.js — 列出最近 N 条提交（ID | 时间 | 状态）
 * 用法: node query_list.js [N=10]
 * 时间从 ObjectId 前 4 字节（Unix 秒）解析，Asia/Shanghai 显示。
 *
 * 注: Playwright 的 page.evaluate 只接受单参数 → 参数打包为对象传递。
 */
const { chromium } = require('playwright');
const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const UID = '6ac76e33694b590c3cc8aa1d';
const N = parseInt(process.argv[2] || '10', 10);

let ctx = null;
(async () => {
  ctx = await chromium.launchPersistentContext(PROFILE, { headless: true, channel: 'chrome' });
  const page = await ctx.newPage();
  await page.goto('https://cannjudge.cn/public/2026_electronic/eigh/submit', { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(5000);
  const raw = await page.evaluate(async (args) => {
    const r = await fetch(`/api/submissions/user/${args.uid}?withCount=1&skip=0&limit=${args.n}&order=desc&strict=1`, { credentials: 'include' });
    return await r.text();
  }, { uid: UID, n: N });
  let j;
  try { j = JSON.parse(raw); } catch (e) { console.log('PARSE FAIL: ' + raw.slice(0, 300)); return; }
  const arr = j.data || j.list || j.submissions || [];
  for (const s of arr) {
    const id = s._id || s.id || '';
    let t = '?';
    if (/^[0-9a-f]{24}$/.test(id)) {
      const ts = parseInt(id.slice(0, 8), 16) * 1000;
      t = new Date(ts).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false });
    }
    console.log(`ID ${id} | ${t} | ${s.status || s.judgeStatus || '?'}`);
  }
})().catch(e => console.log('FAIL ' + (e.message || e).split('\n')[0]))
  .finally(async () => { try { if (ctx) await ctx.close(); } catch (e) {} process.exit(0); });
