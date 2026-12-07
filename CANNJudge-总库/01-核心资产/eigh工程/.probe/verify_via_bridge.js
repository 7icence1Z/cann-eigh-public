// 端到端验证：把真实 sustech schema（顶层 anyOf）经桥 127.0.0.1:7789 发出。
// 期望：桥归一化后 → 上游 HTTP 200（修复前为 400）。
const http = require('http');
const { spawn } = require('child_process');
const fs = require('fs');

function handshake(c) {
  return new Promise((resolve) => {
    const env = { ...process.env, ...(c.env || {}) };
    const p = spawn(c.command, c.args || [], { env, stdio: ['pipe', 'pipe', 'pipe'] });
    let buf = '', settled = false;
    const fin = (r) => { if (settled) return; settled = true; clearTimeout(t); try { p.kill(); } catch (_) {} resolve(r); };
    const t = setTimeout(() => fin({ error: 'timeout' }), 25000);
    p.stdout.on('data', (d) => {
      buf += d.toString(); let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (!line) continue;
        let m; try { m = JSON.parse(line); } catch (_) { continue; }
        if (m.id === 1) {
          p.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
          p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }) + '\n');
        }
        if (m.id === 2) fin({ tools: (m.result && m.result.tools) || [] });
      }
    });
    p.stderr.on('data', () => {});
    p.on('error', (e) => fin({ error: e.message }));
    p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'e2e', version: '1' } } }) + '\n');
  });
}

function postViaBridge(tools, label) {
  return new Promise((resolve) => {
    const body = JSON.stringify({
      model: 'claude-haiku-5-5', max_tokens: 16,
      messages: [{ role: 'user', content: 'hi' }], tools,
    });
    const req = http.request({
      host: '127.0.0.1', port: 7789, path: '/v1/messages', method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-api-key': process.env.OPENCODE_GO_API_KEY,
        'authorization': 'Bearer ' + process.env.OPENCODE_GO_API_KEY,
        'x-opencode-session': 'e2e-' + Date.now(),
        'content-length': Buffer.byteLength(body),
      },
    }, (r) => {
      const cs = []; r.on('data', (c) => cs.push(c));
      r.on('end', () => {
        const txt = Buffer.concat(cs).toString('utf8');
        console.log(`### ${label} -> HTTP ${r.statusCode}`);
        console.log('    ' + txt.slice(0, 170).replace(/\n/g, ' '));
        resolve();
      });
    });
    req.on('error', (e) => { console.log(`### ${label} -> ERR ${e.message}`); resolve(); });
    req.end(body);
  });
}

(async () => {
  const cfg = JSON.parse(fs.readFileSync('/home/wzh/go/cannjudge/eigh/.probe/plugins.json', 'utf8'));
  const r = await handshake(cfg.mcpServers['sustech']);
  if (r.error) { console.log('SUSTECH_ERR', r.error); return; }
  const tool = (r.tools || []).find((t) => t.name === 'sustech_online_search');
  if (!tool) { console.log('TOOL_NOT_FOUND'); return; }

  console.log('原 schema 顶层键: [' + Object.keys(tool.inputSchema).join(',') + ']');
  await postViaBridge([{ name: 'sustech_online_search', description: 'probe', input_schema: tool.inputSchema }], '经桥（应 200 = 修复生效）');
  // 混入正常工具，确认真实场景
  await postViaBridge([
    { name: 'sustech_online_search', description: 'probe', input_schema: tool.inputSchema },
    { name: 'Read', description: 'ok', input_schema: { type: 'object', properties: { p: { type: 'string' } } } },
  ], '经桥 + 混合工具（应 200）');
})();
