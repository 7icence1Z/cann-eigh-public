const WebSocket = require('/mnt/c/Users/汪子恒/AppData/Roaming/npm/node_modules/rea-agents/node_modules/ws');
const ws = new WebSocket('ws://127.0.0.1:9222/devtools/page/' + process.argv[2], { perMessageDeflate: false });
const id = 1;
ws.on('open', () => {
  const params = {
    expression: `(() => {
      const btns = [...document.querySelectorAll('button.connection-method-modal__item')];
      if (!btns.length) return 'no-item-btn';
      const b = btns.find(x => (x.innerText || '').includes('Web IDE')) || btns[0];
      b.click();
      return 'clicked:' + (b.innerText || '').replace(/\\n/g, ' ').slice(0, 40);
    })()`,
    returnByValue: true,
    userGesture: true
  };
  ws.send(JSON.stringify({ id, method: 'Runtime.evaluate', params }));
});
ws.on('message', m => {
  const d = JSON.parse(m.toString());
  if (d.result && d.result.result && d.result.result.value !== undefined) {
    console.log('CLICK3:', JSON.stringify(d.result.result.value));
    setTimeout(() => ws.close(), 12000);
  }
});
ws.on('error', e => { console.error('ERR', e.message); process.exit(1); });
