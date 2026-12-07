#!/usr/bin/env node
// 先聚焦 active terminal，再用 Input.insertText 一次性插入文本（快），
// 插入后用 Runtime 校验 helper textarea 里是否真的出现了该文本；没出现则退回逐字符按键。
// 用法：node pastekey.js --target <ws> --text "..." [--enter 1]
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
    const t = setTimeout(() => rej(new Error('timeout ' + method)), 30000);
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

const FOCUS = `(() => {
  const xs = [...document.querySelectorAll('.xterm')].filter(x =>
    x.offsetWidth > 300 && x.offsetHeight > 80 &&
    x.closest('.terminal-wrapper')?.classList.contains('active'));
  if (!xs.length) return 'no-xterm';
  const t = xs.find(x => /\\b(bash|zsh|sh)\\b/i.test(
    x.querySelector('.xterm-helper-textarea')?.getAttribute('aria-label') || ''))
    || xs.sort((a, b) => (b.offsetWidth * b.offsetHeight) - (a.offsetWidth * a.offsetHeight))[0];
  const ta = t.querySelector('.xterm-helper-textarea');
  if (ta) { ta.focus(); return 'focused'; }
  t.click(); return 'clicked';
})()`;

// 读 helper textarea 当前内容长度，用来判断 insertText 是否生效
const LEN = `(() => {
  const xs = [...document.querySelectorAll('.xterm')].filter(x =>
    x.offsetWidth > 300 && x.offsetHeight > 80 &&
    x.closest('.terminal-wrapper')?.classList.contains('active'));
  if (!xs.length) return -1;
  const t = xs.sort((a, b) => (b.offsetWidth * b.offsetHeight) - (a.offsetWidth * a.offsetHeight))[0];
  const ta = t.querySelector('.xterm-helper-textarea');
  return ta ? (ta.value || '').length : -1;
})()`;

(async () => {
  const ws = await connect(arg('--target'));
  await call(ws, 'Page.bringToFront');
  const r = await call(ws, 'Runtime.evaluate', { expression: FOCUS, returnByValue: true });
  console.log('FOCUS=' + r.result.value);
  await sleep(120);

  const text = arg('--text', '');
  const before = (await call(ws, 'Runtime.evaluate', { expression: LEN, returnByValue: true })).result.value;

  await call(ws, 'Input.insertText', { text });
  await sleep(150);
  const after = (await call(ws, 'Runtime.evaluate', { expression: LEN, returnByValue: true })).result.value;

  let mode = 'insertText';
  if (after - before < text.length * 0.9) {
    // 退路：逐字符按键
    mode = 'keychar';
    for (const ch of text) {
      await call(ws, 'Input.dispatchKeyEvent', { type: 'char', text: ch, unmodifiedText: ch, key: ch });
      await sleep(1);
    }
  }
  console.log('MODE=' + mode + ' before=' + before + ' after=' + after + ' want=' + text.length);

  const enter = Number(arg('--enter', '1'));
  for (let i = 0; i < enter; i++) {
    await call(ws, 'Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
    await call(ws, 'Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
    await sleep(200);
  }
  console.log('ENTER=' + enter);
  ws.close();
})().catch(e => { console.error('ERROR=' + e.message); process.exit(1); });
