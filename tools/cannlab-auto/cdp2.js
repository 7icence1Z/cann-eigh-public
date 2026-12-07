#!/usr/bin/env node
// Extension client for the CANNLab WebIDE, kept separate from cdp.js so that
// the original tool is never modified. Adds what cdp.js lacks:
//   - arbitrary key combos (Ctrl+C to unstick a terminal is the main use)
//   - explicit terminal selection by index
//   - a built-in dump of the visible xterm rows (saves making throwaway JS files)
//
// Usage:
//   node cdp2.js keys  --target <ws> --combo ctrl+c
//   node cdp2.js send  --target <ws> --text "ls" [--index N] [--noenter]
//   node cdp2.js rows  --target <ws> [--index N]
//   node cdp2.js focus --target <ws> --index N
//   node cdp2.js tabs  --target <ws>            (list terminal labels/sizes)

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
  if (result && result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  return result && result.result ? result.result.value : undefined;
}

function emit(key, value) {
  process.stdout.write(`${key}=${typeof value === 'string' ? value : JSON.stringify(value)}\n`);
}

// Focus the idx-th visible xterm; idx = -1 means "the largest one".
function focusExpr(idx, withText) {
  return `(function(){
    var xs=[].slice.call(document.querySelectorAll('.xterm')).filter(function(x){return x.offsetWidth>0&&x.offsetHeight>0;});
    if(!xs.length) return 'no-visible-xterm';
    var idx=${idx};
    var t = (idx>=0 && idx<xs.length) ? xs[idx] : xs.sort(function(a,b){return (b.offsetWidth*b.offsetHeight)-(a.offsetWidth*a.offsetHeight);})[0];
    var ta=t.querySelector('.xterm-helper-textarea');
    if(ta){ta.focus();}
    t.click();
    ${withText ? "if(ta){ta.dispatchEvent(new ClipboardEvent('paste'));}" : ''}
    return JSON.stringify({w:t.offsetWidth,h:t.offsetHeight,rows:t.querySelectorAll('.xterm-rows .xterm-row').length,focused:!!ta});
  })()`;
}

function rowsExpr(idx) {
  return `(function(){
    var xs=[].slice.call(document.querySelectorAll('.xterm')).filter(function(x){return x.offsetWidth>0&&x.offsetHeight>0;});
    if(!xs.length) return 'no-visible-xterm';
    var idx=${idx};
    var t = (idx>=0 && idx<xs.length) ? xs[idx] : xs.sort(function(a,b){return (b.offsetWidth*b.offsetHeight)-(a.offsetWidth*a.offsetHeight);})[0];
    var rs=t.querySelectorAll('.xterm-rows .xterm-row');
    var out=[];
    for(var i=0;i<rs.length;i++){var s=(rs[i].textContent||'').replace(/\\s+$/,'');if(s.length)out.push(s);}
    return JSON.stringify({w:t.offsetWidth,nrows:rs.length,lines:out.slice(-14)});
  })()`;
}

const KEYMAP = {
  'c': { key: 'c', code: 'KeyC', vk: 67 },
  'd': { key: 'd', code: 'KeyD', vk: 68 },
  'p': { key: 'p', code: 'KeyP', vk: 80 },
  'w': { key: 'w', code: 'KeyW', vk: 87 },
  'l': { key: 'l', code: 'KeyL', vk: 76 },
  'a': { key: 'a', code: 'KeyA', vk: 65 },
  'enter': { key: 'Enter', code: 'Enter', vk: 13 },
  'escape': { key: 'Escape', code: 'Escape', vk: 27 },
  'esc': { key: 'Escape', code: 'Escape', vk: 27 },
  'tab': { key: 'Tab', code: 'Tab', vk: 9 },
  'backspace': { key: 'Backspace', code: 'Backspace', vk: 8 }
};

async function main() {
  const command = process.argv[2];
  const target = required('--target');
  const ws = await connect(target);
  try {
    const idx = Number(arg('--index', '-1'));
    // Chrome throttles background tabs: without this the terminal eats keystrokes
    // and only executes them minutes later, which looks exactly like a dead shell.
    try { await call(ws, 'Page.bringToFront'); } catch { /* not supported on every target */ }
    if (command === 'keys') {
      const combo = required('--combo').toLowerCase().split('+').map(s => s.trim());
      let text = combo[combo.length - 1];
      let modifiers = 0;
      let ctrl = false;
      for (const m of combo.slice(0, -1)) {
        if (m === 'ctrl' || m === 'control') { modifiers |= 2; ctrl = true; }
        else if (m === 'shift') { modifiers |= 8; }
        else if (m === 'alt') { modifiers |= 1; }
        else if (m === 'meta' || m === 'cmd') { modifiers |= 4; }
      }
      const k = KEYMAP[text] || { key: text, code: 'Key' + text.toUpperCase(), vk: text.toUpperCase().charCodeAt(0) };
      emit('FOCUS', await evaluate(ws, focusExpr(idx, false)));
      const base = {
        key: ctrl ? k.key.toLowerCase() : k.key,
        code: k.code,
        windowsVirtualKeyCode: k.vk,
        nativeVirtualKeyCode: k.vk,
        modifiers
      };
      await call(ws, 'Input.dispatchKeyEvent', Object.assign({ type: 'rawKeyDown' }, base));
      await call(ws, 'Input.dispatchKeyEvent', Object.assign({ type: 'keyUp' }, base));
      emit('SENT_KEY', JSON.stringify(base));
    } else if (command === 'send') {
      const text = arg('--text', '');
      emit('FOCUS', await evaluate(ws, focusExpr(idx, false)));
      if (text.length) await call(ws, 'Input.insertText', { text });
      if (process.argv.indexOf('--noenter') < 0) {
        await call(ws, 'Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
        await call(ws, 'Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
      }
      emit('SENT', text.length);
    } else if (command === 'rows') {
      emit('ROWS', await evaluate(ws, rowsExpr(idx)));
    } else if (command === 'focus') {
      emit('FOCUS', await evaluate(ws, focusExpr(idx, false)));
    } else if (command === 'tabs') {
      emit('TABS', await evaluate(ws, `JSON.stringify([].slice.call(document.querySelectorAll('.xterm')).map(function(x,i){
        var w=x.closest('.terminal-wrapper');
        var ta=x.querySelector('.xterm-helper-textarea');
        return {i:i,w:x.offsetWidth,h:x.offsetHeight,active:!!(w&&w.classList.contains('active')),label:(ta?(ta.getAttribute('aria-label')||''):'').split('\\n')[0]};
      }))`));
    } else if (command === 'eval') {
      const expression = arg('--expr') || fs.readFileSync(required('--file'), 'utf8');
      emit('RESULT_JSON', await evaluate(ws, expression));
    } else {
      throw new Error('commands: keys | send | rows | focus | tabs | eval');
    }
  } finally {
    ws.close();
  }
}

main().catch(e => { console.error('ERROR=' + String(e).replace(/\s+/g, ' ').slice(0, 400)); process.exit(1); });
