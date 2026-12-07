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
  // 1) 关掉所有残留弹窗（Escape + 点关闭按钮）
  send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
  await sleep(800);
  console.log('close:', await ev(`(() => { const b=document.querySelector('button.connection-method-modal__close'); if(b){b.click(); return 'closed';} return 'no-close-btn'; })()`));
  await sleep(800);
  // 2) 点行内「关机」
  console.log('stop:', await ev(`(() => {
    const rows=[...document.querySelectorAll('.table-row')];
    const row=rows.find(r=>r.innerText.includes('DevEnvC_Mkwfh'));
    if(!row) return 'no-row';
    const b=[...row.querySelectorAll('button')].find(b=>b.innerText.trim()==='关机');
    if(!b) return 'no-stop:'+JSON.stringify([...row.querySelectorAll('button')].map(x=>x.innerText.trim()));
    b.click(); return 'clicked';
  })()`));
  await sleep(1500);
  console.log('dlg:', await ev(`(() => { const d=[...document.querySelectorAll('[class*=dialog],[class*=modal]')].map(x=>(x.innerText||'').slice(0,120)).filter(Boolean); return d[0]||'none'; })()`));
  // 3) 确认
  console.log('confirm:', await ev(`(() => {
    const btns=[...document.querySelectorAll('button')].filter(b=>b.innerText.trim()==='关机'&&b.offsetParent);
    if(!btns.length) return 'no-confirm:'+[...document.querySelectorAll('button')].map(b=>b.innerText.trim()).filter(Boolean).slice(-6).join(',');
    btns[btns.length-1].click(); return 'confirmed';
  })()`));
  await sleep(2500);
  ws.close();
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
