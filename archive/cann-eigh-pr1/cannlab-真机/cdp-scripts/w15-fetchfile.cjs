// 通过 WebIDE 页面内 fetch 读远端文件（走 127.0.0.1 shim）
const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const [tid, remotePath] = process.argv.slice(2);
const HASH = 'oss-daf0db3081fcfed4685fca5a25e45200a831d8a9';
const enc = encodeURIComponent(remotePath);
const expr = `(async () => {
  try {
    const r = await fetch('https://127.0.0.1/${HASH}/vscode-remote-resource?path=${enc}&tkn=', { credentials: 'include' });
    const t = await r.text();
    return { status: r.status, len: t.length, body: t.slice(0, 12000) };
  } catch (e) { return { err: String(e) }; }
})()`;
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + tid, { perMessageDeflate: false });
ws.on('open', () => ws.send(JSON.stringify({ id: 1, method: 'Runtime.evaluate', params: { expression: expr, returnByValue: true, awaitPromise: true } })));
ws.on('message', m => {
  const d = JSON.parse(m.toString());
  if (d.id === 1) {
    const v = d.result?.result?.value;
    if (!v) { console.log('READ_FAIL', JSON.stringify(d.result)); }
    else if (v.err) { console.log('ERR', v.err); }
    else { console.log(`status=${v.status} len=${v.len}`); console.log(v.body); }
    ws.close();
  }
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
