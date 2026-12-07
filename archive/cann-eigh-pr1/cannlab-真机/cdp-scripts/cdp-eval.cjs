const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const fs = require('fs');
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + process.argv[2], { perMessageDeflate: false });
const expr = fs.readFileSync(process.argv[3], 'utf8');
let id = 0;
ws.on('open', () => ws.send(JSON.stringify({ id: ++id, method: 'Runtime.evaluate',
  params: { expression: expr, awaitPromise: true, returnByValue: true, userGesture: true } })));
ws.on('message', (m) => { const d = JSON.parse(m.toString());
  if (d.id === id) { console.log(JSON.stringify(d.result, null, 2)); ws.close(); } });
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
