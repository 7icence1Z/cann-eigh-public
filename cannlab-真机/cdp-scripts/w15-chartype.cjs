const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const fs = require('fs');
const [tid, cmdFile] = process.argv.slice(2);
const cmd = fs.readFileSync(cmdFile, 'utf8').replace(/\r?\n$/, '');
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
  const ready = await ev(`(() => {
    const vis=[...document.querySelectorAll('.xterm')].filter(x=>x.offsetWidth>100);
    if(!vis.length) return 'no-term';
    const t=vis[vis.length-1]; const b=t.getBoundingClientRect();
    return JSON.stringify({x:Math.round(b.x+b.width/2), y:Math.round(b.y+b.height/2)});
  })()`);
  console.log('term:', ready);
  let p = null;
  try { p = JSON.parse(ready); } catch (e) {}
  if (p) {
    send('Input.dispatchMouseEvent', { type: 'mousePressed', x: p.x, y: p.y, button: 'left', clickCount: 1 });
    send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: p.x, y: p.y, button: 'left', clickCount: 1 });
    await sleep(500);
  }
  for (const ch of cmd) {
    send('Input.dispatchKeyEvent', { type: 'char', text: ch, unmodifiedText: ch, key: ch });
    await sleep(12);
  }
  send('Input.dispatchKeyEvent', { type: 'char', text: '\r', key: 'Enter' });
  console.log('chars sent', cmd.length);
  await sleep(3000);
  console.log('ta.value len:', await ev(`(() => { const v=[...document.querySelectorAll('.xterm')].filter(x=>x.offsetWidth>100); const t=v[v.length-1]; const ta=t&&t.querySelector('.xterm-helper-textarea'); return ta?ta.value.length:-1; })()`));
  ws.close();
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
