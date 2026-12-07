/**
 * submit3_direct.js — 直连提交（绕过 Monaco；直接 POST /api/submissions/submit）
 * 用法: node submit3_direct.js [--dry]
 * 背景: Monaco 注入被 auto-indent 污染（18.8K→783K），body 达 1.62MB 遭 nginx 413。
 *       本脚本在已登录页面上下文中直接 fetch 提交 API：payload=干净源码。
 */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const PROFILE = 'C:\\Users\\汪子恒\\cannjudge-bot\\profile';
const BOT = 'C:\\Users\\汪子恒\\cannjudge-bot';
const SRC = path.join(BOT, 'src');
const PROBLEM_ID = '6ab0ff0ab0477ec41e34ea53';
const URL = 'https://cannjudge.cn/public/2026_electronic/eigh/submit';
const DRY = process.argv.includes('--dry');

(async () => {
  const read = (p) => fs.readFileSync(path.join(SRC, p), 'utf8');
  const payload = {
    problemId: PROBLEM_ID,
    userId: null, // 运行时从页面会话取
    tiling_h: read('op_kernel/linalg_eigh_tiling.h'),
    tiling_key_h: '// TilingKey模板定义的头文件\n' + read('op_kernel/tiling_key_linalg_eigh.h'),
    host_cpp: read('op_host/linalg_eigh.cpp'),
    kernel_cpp: read('op_kernel/linalg_eigh.cpp'),
  };
  console.log(`payload: kernel=${payload.kernel_cpp.length} host=${payload.host_cpp.length} tiling=${payload.tiling_h.length} key=${payload.tiling_key_h.length}`);

  const ctx = await chromium.launchPersistentContext(PROFILE, {
    headless: true, channel: 'chrome',
  });
  const page = await ctx.newPage();
  await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(8000);

  const uid = await page.evaluate(async () => {
    for (const u of ['/api/users/me', '/api/users/profile', '/api/user/info']) {
      try {
        const r = await fetch(u, { credentials: 'include' });
        if (r.ok) {
          const d = await r.json();
          const id = (d.data && (d.data._id || d.data.id)) || d._id || d.id;
          if (id) return id;
        }
      } catch (e) {}
    }
    for (const s of [localStorage, sessionStorage]) {
      for (let i = 0; i < s.length; i++) {
        const v = String(s.getItem(s.key(i)) || '');
        const m = v.match(/"(?:_id|id|userId)"\s*:\s*"([0-9a-f]{24})"/);
        if (m) return m[1];
      }
    }
    return null;
  });
  console.log('user_id =', uid);
  if (!uid) { console.log('FAIL: 无法获取 user_id（可能未登录）'); await ctx.close(); return; }
  payload.userId = uid;

  if (DRY) {
    console.log(`[DRY] payload JSON 大小 = ${JSON.stringify(payload).length}B，不提交`);
    await ctx.close();
    return;
  }

  const out = await page.evaluate(async (p) => {
    try {
      const r = await fetch('/api/submissions/submit', {
        method: 'POST', credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(p),
      });
      return { status: r.status, body: (await r.text()).slice(0, 800) };
    } catch (e) { return { status: -1, body: String(e) }; }
  }, payload);
  console.log(`提交响应: HTTP ${out.status}`);
  console.log('响应体: ' + out.body.replace(/\s+/g, ' '));
  await ctx.close();
})().catch((e) => console.log('FAIL ' + (e.message || e).split('\n')[0]));
