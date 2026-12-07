// 可靠地向 WebIDE 终端发送命令：Esc 关闭浮层 → 鼠标点击终端 → 输入 → Enter
const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const fs = require('fs');
const [tid, cmdFile, waitMs] = process.argv.slice(2);
const cmd = fs.readFileSync(cmdFile, 'utf8').replace(/\r?\n$/, '');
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
  // 1) Esc 关掉 quick open
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  await sleep(600);
  // 2) 取主终端的坐标并点击
  const rect = await evalExpr(`(() => {
    const xs = [...document.querySelectorAll('.xterm')].filter(x => x.offsetWidth > 300 && x.offsetHeight > 100);
    if (!xs.length) return null;
    const r = xs[0].getBoundingClientRect();
    return { x: Math.round(r.x + r.width / 2), y: Math.round(r.y + r.height - 20) };
  })()`);
  console.log('rect:', JSON.stringify(rect));
  if (rect) {
    send('Input.dispatchMouseEvent', { type: 'mousePressed', x: rect.x, y: rect.y, button: 'left', clickCount: 1 });
    send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: rect.x, y: rect.y, button: 'left', clickCount: 1 });
    await sleep(500);
  }
  const act = await evalExpr(`document.activeElement ? (document.activeElement.tagName + '.' + (document.activeElement.className||'').toString().slice(0,30)) : 'none'`);
  console.log('active:', act);
  // 3) 输入并回车
  send('Input.insertText', { text: cmd });
  await sleep(400);
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  console.log('sent len=' + cmd.length);
  await sleep(parseInt(waitMs || '3000', 10));
  ws.close();
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
