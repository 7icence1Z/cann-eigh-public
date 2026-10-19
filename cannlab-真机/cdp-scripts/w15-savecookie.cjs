// 把 WebIDE 页面的 cookie 写入文件（不打印内容）
const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const fs = require('fs');
const tid = process.argv[2];
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + tid, { perMessageDeflate: false });
ws.on('open', () => {
  ws.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression: 'document.cookie', returnByValue: true } }));
});
ws.on('message', m => {
  const d = JSON.parse(m.toString());
  if (d.id === 1) {
    const c = (d.result && d.result.result && d.result.result.value) || '';
    fs.writeFileSync('/tmp/w15/webide.cookie', c, { mode: 0o600 });
    console.log('cookie_written len=' + c.length);
    ws.close();
  }
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
