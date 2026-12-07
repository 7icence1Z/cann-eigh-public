// 在 code-server WebIDE 终端里输入一条命令并读回输出
// 用法: node cdp-term.cjs <targetId> "<command>" [waitMs]
const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const [tid, cmd, waitMsRaw] = process.argv.slice(2);
const waitMs = parseInt(waitMsRaw || '3000', 10);
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + tid, { perMessageDeflate: false });
let id = 0; const pending = new Map();
function call(method, params) {
  const i = ++id; pending.set(i, method);
  ws.send(JSON.stringify({ id: i, method, params }));
  return i;
}
ws.on('open', async () => {
  call('Runtime.enable', {});
  const focus = await new Promise(res => { pending.set(++id, 'focus'); ws.send(JSON.stringify({ id, method: 'Runtime.evaluate',
    params: { expression: `(() => { const x = document.querySelector('.xterm'); if (!x) return 'no-xterm'; x.click(); const ta = document.querySelector('.xterm-helper-textarea'); if (ta) ta.focus(); return 'focused'; })()`, returnByValue: true } }));
    setTimeout(() => res(null), 800); });
  call('Input.insertText', { text: cmd });
  call('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  call('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  setTimeout(() => {
    call('Runtime.evaluate', { expression: `(() => { const rows=[...document.querySelectorAll('.xterm-rows > div')]; return rows.slice(-40).map(r=>r.innerText).join('\\n'); })()`, returnByValue: true });
    setTimeout(() => { ws.close(); }, 1500);
  }, waitMs);
});
ws.on('message', m => {
  const d = JSON.parse(m.toString());
  if (d.id && pending.get(d.id) === 'focus') { console.log('FOCUS:', JSON.stringify(d.result?.result?.value)); }
  else if (d.id && !pending.get(d.id) && d.result?.result?.value !== undefined) {
    console.log('TAIL:\n' + d.result.result.value);
  }
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
