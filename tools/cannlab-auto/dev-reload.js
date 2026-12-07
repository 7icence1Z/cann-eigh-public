#!/usr/bin/env node
// 重载 WebIDE 页面（终端输入失效时的恢复手段），然后等待其重新可用。
// 用法：node dev-reload.js --target <ws> [--wait 25]
const WebSocket = require('ws');

function arg(name, def) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}
function connect(url) {
  return new Promise((res, rej) => {
    const ws = new WebSocket(url);
    ws.once('open', () => res(ws));
    ws.once('error', rej);
  });
}
function call(ws, method, params = {}) {
  return new Promise((res, rej) => {
    const id = ++call.n;
    const t = setTimeout(() => rej(new Error('timeout ' + method)), 20000);
    function on(raw) {
      let m; try { m = JSON.parse(raw.toString()); } catch { return; }
      if (m.id !== id) return;
      clearTimeout(t); ws.off('message', on);
      m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result || {});
    }
    ws.on('message', on);
    ws.send(JSON.stringify({ id, method, params }));
  });
}
call.n = 0;

(async () => {
  const ws = await connect(arg('--target'));
  const state = await call(ws, 'Runtime.evaluate', { expression: 'document.readyState', returnByValue: true });
  console.log('READY_BEFORE=' + state.result.value);
  await call(ws, 'Page.reload', { ignoreCache: false });
  console.log('RELOAD=sent');
  ws.close();
  const wait = Number(arg('--wait', '25'));
  await new Promise(r => setTimeout(r, wait * 1000));
  console.log('WAITED=' + wait + 's');
})().catch(e => { console.error('ERROR=' + e.message); process.exit(1); });
