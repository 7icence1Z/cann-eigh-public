#!/usr/bin/env node
// Trusted mouse click at viewport coordinates via CDP Input.dispatchMouseEvent.
// Usage: node click.js --target <ws> --x 883 --y 1083 [--double]
const WebSocket = require('ws');

function arg(name, def = undefined) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}

function connect(t) {
  return new Promise((res, rej) => {
    const ws = new WebSocket(t);
    ws.once('open', () => res(ws));
    ws.once('error', rej);
  });
}

function call(ws, method, params = {}) {
  return new Promise((res, rej) => {
    const id = ++call.n;
    const timer = setTimeout(() => rej(new Error('timeout ' + method)), 20000);
    const on = raw => {
      let m; try { m = JSON.parse(raw.toString()); } catch { return; }
      if (m.id !== id) return;
      clearTimeout(timer); ws.off('message', on);
      m.error ? rej(new Error(JSON.stringify(m.error))) : res(m.result || {});
    };
    ws.on('message', on);
    ws.send(JSON.stringify({ id, method, params }));
  });
}
call.n = 0;

(async () => {
  const target = arg('--target');
  const x = Number(arg('--x', '0'));
  const y = Number(arg('--y', '0'));
  if (!target) throw new Error('missing --target');
  const ws = await connect(target);
  try {
    await call(ws, 'Page.bringToFront');
    await new Promise(r => setTimeout(r, 200));
    const base = { x, y, button: 'left', buttons: 1, clickCount: 1, pointerType: 'mouse' };
    await call(ws, 'Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, buttons: 0, pointerType: 'mouse' });
    await new Promise(r => setTimeout(r, 60));
    await call(ws, 'Input.dispatchMouseEvent', { type: 'mousePressed', ...base });
    await new Promise(r => setTimeout(r, 70));
    await call(ws, 'Input.dispatchMouseEvent', { type: 'mouseReleased', ...base, buttons: 0 });
    console.log(`CLICKED=${x},${y}`);
  } finally { ws.close(); }
})().catch(e => { console.error('ERROR=' + e.message); process.exit(1); });
