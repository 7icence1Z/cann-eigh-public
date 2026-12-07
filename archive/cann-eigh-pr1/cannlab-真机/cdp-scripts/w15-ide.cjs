// 在 WebIDE 里：终端执行命令 → Ctrl+P 打开文件 → 读 Monaco 文本
// 用法: node w15-ide.cjs <targetId> <cmd> <filePath>
const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const [tid, cmd, filePath] = process.argv.slice(2);
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + tid, { perMessageDeflate: false });
let id = 0;
const send = (method, params) => ws.send(JSON.stringify({ id: ++id, method, params }));
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function evalExpr(expression) {
  return new Promise(res => {
    const my = ++id;
    const h = m => {
      const d = JSON.parse(m.toString());
      if (d.id === my) { ws.removeListener('message', h); res(d.result?.result?.value); }
    };
    ws.on('message', h);
    ws.send(JSON.stringify({ id: my, method: 'Runtime.evaluate', params: { expression, returnByValue: true, awaitPromise: true } }));
  });
}

ws.on('open', async () => {
  // 1) 终端聚焦并输入命令
  console.log('focus:', await evalExpr(`(() => { const x=document.querySelector('.xterm'); if(!x) return 'no-xterm'; x.click(); const t=document.querySelector('.xterm-helper-textarea'); if(t) t.focus(); return 'ok'; })()`));
  await sleep(300);
  send('Input.insertText', { text: cmd });
  await sleep(300);
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  console.log('cmd sent');
  await sleep(6000);

  // 2) Ctrl+P 打开文件
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'p', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 2 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'p', code: 'KeyP', windowsVirtualKeyCode: 80, modifiers: 2 });
  await sleep(1200);
  send('Input.insertText', { text: filePath });
  await sleep(1500);
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  await sleep(3000);

  // 3) 读 Monaco 文本
  const txt = await evalExpr(`(() => {
    const lines = [...document.querySelectorAll('.view-lines .view-line')];
    const t = lines.map(l => l.innerText).join('\\n');
    return t.slice(0, 4000) || ('EMPTY; tabs=' + [...document.querySelectorAll('.tab')].map(x=>x.innerText).slice(0,5).join('|'));
  })()`);
  console.log('FILE_TEXT:\n' + txt);
  ws.close();
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
