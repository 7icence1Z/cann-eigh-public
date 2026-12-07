#!/usr/bin/env node
// 往 WebIDE 终端打「文字」，用真实按键事件（Input.dispatchKeyEvent type:'char'），
// 而不是 Input.insertText —— 后者在页面重载后会被 xterm.js 忽略（只有回车能进）。
// 用法：node typekey.js --target <ws> --text "命令" [--enter 1]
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

const sleep = ms => new Promise(r => setTimeout(r, ms));

// 复用 dev-key.js 的焦点逻辑：聚焦 active terminal 的 helper textarea
const FOCUS = `(() => {
  const xs = [...document.querySelectorAll('.xterm')].filter(x =>
    x.offsetWidth > 300 && x.offsetHeight > 80 &&
    x.closest('.terminal-wrapper')?.classList.contains('active'));
  if (!xs.length) return 'no-xterm';
  const t = xs.find(x => /\\b(bash|zsh|sh)\\b/i.test(
    x.querySelector('.xterm-helper-textarea')?.getAttribute('aria-label') || ''))
    || xs.sort((a, b) => (b.offsetWidth * b.offsetHeight) - (a.offsetWidth * a.offsetHeight))[0];
  const ta = t.querySelector('.xterm-helper-textarea');
  if (ta) ta.focus();
  t.click();
  return ta ? 'focused' : 'clicked';
})()`;

async function sendChar(ws, ch) {
  const code = ch.charCodeAt(0);
  // 可打印 ASCII 用 char 事件；换行单独处理
  await call(ws, 'Input.dispatchKeyEvent', {
    type: 'char', text: ch, unmodifiedText: ch, key: ch,
  });
  await sleep(2);
}

(async () => {
  const ws = await connect(arg('--target'));
  await call(ws, 'Page.bringToFront');
  const r = await call(ws, 'Runtime.evaluate', { expression: FOCUS, returnByValue: true });
  console.log('FOCUS=' + r.result.value);

  const text = arg('--text', '');
  for (const ch of text) await sendChar(ws, ch);
  console.log('TYPED=' + text.length + ' chars');

  const enter = Number(arg('--enter', '1'));
  for (let i = 0; i < enter; i++) {
    await call(ws, 'Input.dispatchKeyEvent', {
      type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r',
    });
    await call(ws, 'Input.dispatchKeyEvent', {
      type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13,
    });
    await sleep(250);
  }
  console.log('ENTER=' + enter);
  ws.close();
})().catch(e => { console.error('ERROR=' + e.message); process.exit(1); });
