// 在 WebIDE 里 Ctrl+P 打开文件并读 Monaco 文本
const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const [tid, filePath] = process.argv.slice(2);
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + tid, { perMessageDeflate: false });
let id = 0;
const send = (method, params) => ws.send(JSON.stringify({ id: ++id, method, params }));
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
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'p', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 2 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'p', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 2 });
  await sleep(1200);
  send('Input.insertText', { text: filePath });
  await sleep(1500);
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  await sleep(2500);
  const txt = await evalExpr(`(() => {
    const lines = [...document.querySelectorAll('.view-lines .view-line')];
    return lines.map(l => l.innerText).join('\\n').slice(0, 6000);
  })()`);
  console.log(txt === undefined ? 'READ_FAIL' : txt);
  ws.close();
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
