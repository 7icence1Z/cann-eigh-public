const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const tid = process.argv[2];
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + tid, { perMessageDeflate: false });
let id = 0;
const send = (m, p) => ws.send(JSON.stringify({ id: ++id, method: m, params: p }));
const sleep = ms => new Promise(r => setTimeout(r, ms));
function ev(expression) {
  return new Promise(res => {
    const my = ++id;
    const h = m => { const d = JSON.parse(m.toString()); if (d.id === my) { ws.removeListener('message', h); res(d.result?.result?.value); } };
    ws.on('message', h);
    ws.send(JSON.stringify({ id: my, method: 'Runtime.evaluate', params: { expression, returnByValue: true } }));
  });
}
ws.on('open', async () => {
  // Ctrl+Shift+P
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'P', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 10 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'P', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 10 });
  await sleep(1500);
  console.log('quickopen:', await ev(`(() => { const q=document.querySelector('.quick-input-widget'); return q?getComputedStyle(q).display:'none'; })()`));
  send('Input.insertText', { text: 'Terminal: Create New Terminal' });
  await sleep(1500);
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  await sleep(3000);
  console.log('xterms:', await ev(`JSON.stringify([...document.querySelectorAll('.xterm')].filter(x=>x.offsetWidth>100).map(x=>({w:x.offsetWidth,h:x.offsetHeight})))`));
  ws.close();
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
