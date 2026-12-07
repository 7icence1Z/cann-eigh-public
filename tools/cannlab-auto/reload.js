#!/usr/bin/env node
// Reload a page target via CDP (Page.reload with cache bypass).
const WebSocket = require('ws');
function arg(n, d) { const i = process.argv.indexOf(n); return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : d; }
function connect(t) { return new Promise((res, rej) => { const w = new WebSocket(t); w.once('open', () => res(w)); w.once('error', rej); }); }
let n = 0;
function call(ws, method, params = {}) {
  return new Promise((res, rej) => {
    const id = ++n; const timer = setTimeout(() => rej(new Error('timeout ' + method)), 30000);
    const on = raw => { let m; try { m = JSON.parse(raw.toString()); } catch { return; } if (m.id !== id) return; clearTimeout(timer); ws.off('message', on); m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result || {}); };
    ws.on('message', on); ws.send(JSON.stringify({ id, method, params }));
  });
}
(async () => {
  const t = arg('--target'); if (!t) throw new Error('missing --target');
  const ws = await connect(t);
  try {
    if (process.argv.includes('--hard')) {
      await call(ws, 'Page.enable');
      await call(ws, 'Network.enable');
      await call(ws, 'Network.clearBrowserCache');
    }
    await call(ws, 'Page.reload', { ignoreCache: true });
    console.log('RELOADED');
  } finally { ws.close(); }
})().catch(e => { console.error('ERROR=' + e.message); process.exit(1); });
