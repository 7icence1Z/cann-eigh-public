/**
 * CANNJudge 自动提交机器人（Windows 侧）
 *
 * 用法：
 *   node submit.js login                 首次：打开浏览器，你手动 GitCode 登录，登录态存进 ./profile
 *   node submit.js submit <题目URL> <源码目录>   自动：注入源码 → 点「提交代码」→ 抓结果
 *   node submit.js submit <题目URL> <源码目录> --watch   提交后轮询结果
 *
 * 说明：
 *   - 用 channel:'chrome' 复用系统已装 Chrome，不额外下载 Chromium
 *   - 登录态持久化在 ./profile，之后 headless 也能跑（夜间无人值守）
 */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const PROFILE = path.join(__dirname, 'profile');
const STATE = path.join(__dirname, 'state.json');

async function launch(headless) {
  return chromium.launchPersistentContext(PROFILE, {
    headless,
    channel: 'chrome',
    viewport: { width: 1440, height: 900 },
    args: ['--disable-blink-features=AutomationControlled'],
  });
}

// 收集要提交的文件（只取官方工程需要的）
function readSources(srcDir) {
  const want = [
    'op_host/linalg_eigh.cpp',
    'op_kernel/linalg_eigh.cpp',
    'op_kernel/linalg_eigh_tiling.h',
    'op_kernel/tiling_key_linalg_eigh.h',
  ];
  const out = [];
  for (const rel of want) {
    const p = path.join(srcDir, rel);
    if (fs.existsSync(p)) out.push({ path: rel, content: fs.readFileSync(p, 'utf8') });
  }
  return out;
}

(async () => {
  const [cmd, ...rest] = process.argv.slice(2);

  if (cmd === 'login') {
    const ctx = await launch(false);          // headful：你能看到窗口
    const page = await ctx.newPage();
    await page.goto('https://cannjudge.cn/', { waitUntil: 'domcontentloaded' });
    console.log('\n>>> 浏览器已打开。请在窗口里用 GitCode 登录。');
    console.log('>>> 脚本会自动轮询登录状态（最长 10 分钟），登录成功后自动保存并退出。\n');
    const deadline = Date.now() + 10 * 60 * 1000;
    let ok = false;
    while (Date.now() < deadline) {
      await page.waitForTimeout(3000);
      try {
        const r = await page.evaluate(async () => {
          const x = await fetch('/api/groups', { credentials: 'include' });
          return x.status;
        });
        if (r === 200) { ok = true; break; }
        process.stdout.write('.');
      } catch { process.stdout.write('x'); }
    }
    console.log('');
    if (ok) {
      console.log('★ 登录成功！登录态已保存到', PROFILE);
      console.log('  之后可直接运行:  node submit.js submit "<题目URL>" "<src目录>"');
    } else {
      console.error('!! 超时未见登录成功。可重跑 node submit.js login');
    }
    await ctx.close();
    return;
  }

  if (cmd === 'submit') {
    const [url, srcDir] = rest;
    const watch = rest.includes('--watch');
    if (!url || !srcDir) { console.error('用法: node submit.js submit <题目URL> <源码目录>'); process.exit(1); }
    const files = readSources(srcDir);
    if (!files.length) { console.error('源码目录里没找到目标文件:', srcDir); process.exit(1); }
    console.log('待提交文件:', files.map((f) => `${f.path}(${f.content.length}B)`).join(', '));

    const ctx = await launch(true);
    const page = await ctx.newPage();
    let lastResponse = null;
    page.on('response', async (r) => {
      if (r.url().includes('/api/submissions/submit')) {
        try { lastResponse = { status: r.status(), body: await r.text() }; } catch {}
      }
    });
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    // 等 Monaco 就绪
    await page.waitForFunction(() => window.monaco && window.monaco.editor.getModels().length > 0, { timeout: 60000 });
    await page.waitForTimeout(1500);

    // 注入：按 uri.path == fileKey 找到 model 并 setValue
    const injected = await page.evaluate((files) => {
      const models = window.monaco.editor.getModels();
      const log = [];
      for (const f of files) {
        const m = models.find((mm) => (mm.uri.path || '').replace(/^\//, '') === f.path);
        if (m) { m.setValue(f.content); log.push('OK ' + f.path); }
        else { log.push('MISS ' + f.path + ' (现有: ' + models.map(x=>x.uri.path).join('|') + ')'); }
      }
      return log;
    }, files);
    console.log('注入结果:\n  ' + injected.join('\n  '));
    if (injected.some((l) => l.startsWith('MISS'))) { console.error('有文件未匹配到 model，中止'); await ctx.close(); process.exit(2); }

    // 点击提交
    await page.click('[data-action="submit-code"]');
    await page.waitForTimeout(6000);

    // 抓 toast 提示
    const toast = await page.evaluate(() => {
      const t = document.querySelector('.toast-root');
      return t ? t.innerText.trim() : '(无 toast)';
    });
    console.log('页面提示:', toast);
    console.log('submit 接口:', lastResponse ? `${lastResponse.status} ${(lastResponse.body||'').slice(0,300)}` : '(未捕获)');
    if (lastResponse && lastResponse.body) {
      try { fs.writeFileSync(STATE, lastResponse.body); } catch {}
    }
    await ctx.close();
    return;
  }

  console.log('用法: node submit.js login | node submit.js submit <题目URL> <源码目录> [--watch]');
})();
