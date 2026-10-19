// 逐字符键入（最可靠的 xterm 输入法）
const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const fs = require('fs');
const [tid, cmdFile, waitMs] = process.argv.slice(2);
const cmd = fs.readFileSync(cmdFile, 'utf8').replace(/\r?\n$/, '');
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + tid, { perMessageDeflate: false });
let id = 0;
const send = (m, p) => ws.send(JSON.stringify({ id: ++id, method: m, params: p }));
const sleep = ms => new Promise(r => setTimeout(r, ms));
function evalExpr(expression) {
  return new Promise(res => {
    const my = ++id;
    const h = m => { const d = JSON.parse(m.toString()); if (d.id === my) { ws.removeListener('message', h); res(d.result?.result?.value); } };
    ws.on('message', h);
    ws.send(JSON.stringify({ id: my, method: 'Runtime.evaluate', params: { expression, returnByValue: true } }));
  });
}
ws.on('open', async () => {
  const info = await evalExpr(`(() => {
    const vis = [...document.querySelectorAll('.xterm')].filter(x => x.offsetWidth > 300 && x.offsetHeight > 80);
    if (!vis.length) return 'no-xterm';
    const t = vis[vis.length - 1];
    const ta = t.querySelector('.xterm-helper-textarea');
    if (ta) ta.focus();
    return 'focused:' + (document.activeElement === ta);
  })()`);
  console.log('term:', info);
  await sleep(400);
  for (const ch of cmd) {
    send('Input.dispatchKeyEvent', { type: 'keyDown', text: ch, unmodifiedText: ch, key: ch });
    send('Input.dispatchKeyEvent', { type: 'keyUp', key: ch });
    await sleep(8);
  }
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  console.log('typed len=' + cmd.length);
  await sleep(parseInt(waitMs || '3000', 10));
  ws.close();
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
