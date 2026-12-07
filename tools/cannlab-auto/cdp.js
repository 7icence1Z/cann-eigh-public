#!/usr/bin/env node
// Small, agent-neutral Chrome DevTools Protocol client for CANNLab WebIDE.
// It deliberately uses only the local `ws` package and the browser session.

const fs = require('fs');
const http = require('http');
const WebSocket = require('ws');

function arg(name, def = undefined) {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : def;
}

function required(name) {
  const v = arg(name);
  if (!v) throw new Error(`missing ${name}`);
  return v;
}

function jsonGet(url) {
  return new Promise((resolve, reject) => {
    http.get(url, res => {
      let body = '';
      res.setEncoding('utf8');
      res.on('data', x => { body += x; });
      res.on('end', () => {
        try { resolve(JSON.parse(body)); } catch (e) { reject(e); }
      });
    }).on('error', reject);
  });
}

function connect(target) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(target);
    ws.once('open', () => resolve(ws));
    ws.once('error', reject);
  });
}

function call(ws, method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++call.nextId;
    const timer = setTimeout(() => {
      ws.off('message', onMessage);
      reject(new Error(`CDP timeout: ${method}`));
    }, Number(arg('--timeout', '30000')));
    function onMessage(raw) {
      let msg;
      try { msg = JSON.parse(raw.toString()); } catch { return; }
      if (msg.id !== id) return;
      clearTimeout(timer);
      ws.off('message', onMessage);
      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
      else resolve(msg.result || {});
    }
    ws.on('message', onMessage);
    ws.send(JSON.stringify({ id, method, params }));
  });
}
call.nextId = 0;

async function evaluate(ws, expression) {
  const result = await call(ws, 'Runtime.evaluate', {
    expression,
    awaitPromise: true,
    returnByValue: true,
    userGesture: true
  });
  const value = result?.result?.value;
  if (result?.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  return value;
}

function emit(key, value) {
  process.stdout.write(`${key}=${typeof value === 'string' ? value : JSON.stringify(value)}\n`);
}

async function main() {
  const command = process.argv[2];
  if (command === 'targets') {
    emit('TARGETS', await jsonGet(`http://127.0.0.1:${arg('--port', '9222')}/json/list`));
    return;
  }

  const target = required('--target');
  const ws = await connect(target);
  try {
    if (command === 'type' || command === 'new-terminal') await call(ws, 'Page.bringToFront');
    if (command === 'eval') {
      const expression = arg('--expr') || fs.readFileSync(required('--file'), 'utf8');
      emit('RESULT_JSON', await evaluate(ws, expression));
    } else if (command === 'new-terminal') {
      await call(ws, 'Input.dispatchKeyEvent', { type: 'keyDown', key: 'P', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 10 });
      await call(ws, 'Input.dispatchKeyEvent', { type: 'keyUp', key: 'P', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 10 });
      await new Promise(r => setTimeout(r, 1000));
      await call(ws, 'Input.insertText', { text: 'Terminal: Create New Terminal' });
      await new Promise(r => setTimeout(r, 700));
      await call(ws, 'Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
      await call(ws, 'Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
      emit('NEW_TERMINAL', 'requested');
    } else if (command === 'type') {
      const text = arg('--text', '');
      const focus = `(() => { const xs=[...document.querySelectorAll('.xterm')].filter(x=>x.offsetWidth>300&&x.offsetHeight>80&&x.closest('.terminal-wrapper')?.classList.contains('active')); if(!xs.length)return 'no-xterm'; const t=xs.find(x=>/\\b(bash|zsh|sh)\\b/i.test(x.querySelector('.xterm-helper-textarea')?.getAttribute('aria-label')||'')) || xs.sort((a,b)=>(b.offsetWidth*b.offsetHeight)-(a.offsetWidth*a.offsetHeight))[0]; const ta=t.querySelector('.xterm-helper-textarea'); if(ta)ta.focus(); t.click(); return ta ? 'focused' : 'clicked'; })()`;
      emit('FOCUS', await evaluate(ws, focus));
      await call(ws, 'Input.insertText', { text });
      await call(ws, 'Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
      await call(ws, 'Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
      emit('SENT', text.length);
    } else if (command === 'read') {
      const remote = required('--path');
      const hash = arg('--oss-hash', 'oss-daf0db3081fcfed4685fca5a25e45200a831d8a9');
      const url = `https://127.0.0.1/${hash}/vscode-remote-resource?path=${encodeURIComponent(remote)}&tkn=&cb=${Date.now()}`;
      const value = await evaluate(ws, `(async()=>{try{const r=await fetch(${JSON.stringify(url)},{credentials:'include',cache:'no-store'});return {status:r.status,body:await r.text()};}catch(e){return {error:String(e)};}})()`);
      emit('TEXT_JSON', value);
    } else if (command === 'download') {
      const remote = required('--path');
      const hash = arg('--oss-hash', 'oss-daf0db3081fcfed4685fca5a25e45200a831d8a9');
      const url = `https://127.0.0.1/${hash}/vscode-remote-resource?path=${encodeURIComponent(remote)}&tkn=&cb=${Date.now()}`;
      const value = await evaluate(ws, `(async()=>{try{const r=await fetch(${JSON.stringify(url)},{credentials:'include',cache:'no-store'});const b=new Uint8Array(await r.arrayBuffer());let s='';for(let i=0;i<b.length;i+=0x8000)s+=String.fromCharCode(...b.subarray(i,i+0x8000));return {status:r.status,base64:btoa(s),bytes:b.length};}catch(e){return {error:String(e)};}})()`);
      emit('BINARY_JSON', value);
    } else {
      throw new Error('commands: targets | eval | type | read | download');
    }
  } finally {
    ws.close();
  }
}

main().catch(e => { console.error(`ERROR=${e.message}`); process.exit(1); });
