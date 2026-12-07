// 用真实 sustech_online_search schema 验证：原样必 400，归一化后必 200。
const https = require('https');
const { spawn } = require('child_process');
const fs = require('fs');

function handshake(name, c) {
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
    p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'v', version: '1' } } }) + '\n');
  });
}

function flattenTopUnion(s) {
  const k = ['anyOf', 'oneOf', 'allOf'].find((x) => Array.isArray(s[x]));
  if (!k) return s;
  const props = {};
  for (const b of s[k]) if (b && typeof b === 'object') Object.assign(props, b.properties || {});
  const out = { type: 'object', properties: props };
  if (s.description) out.description = s.description;
  return out;
}

function post(inputSchema, label) {
  return new Promise((resolve) => {
    const body = JSON.stringify({
      model: 'claude-haiku-5-5', max_tokens: 16,
      messages: [{ role: 'user', content: 'hi' }],
      tools: [{ name: 'sustech_online_search', description: 'probe', input_schema: inputSchema }],
    });
    const req = https.request({
      host: 'opencode.ai', path: '/zen/go/v1/messages', method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-api-key': process.env.OPENCODE_GO_API_KEY,
        'authorization': 'Bearer ' + process.env.OPENCODE_GO_API_KEY,
        'x-opencode-session': 'verify-' + Date.now(),
        'content-length': Buffer.byteLength(body),
      },
    }, (r) => {
      const cs = []; r.on('data', (c) => cs.push(c));
      r.on('end', () => {
        const txt = Buffer.concat(cs).toString('utf8');
        console.log(`### ${label} -> HTTP ${r.statusCode}`);
        console.log('    ' + txt.slice(0, 180).replace(/\n/g, ' '));
        resolve();
      });
    });
    req.on('error', (e) => { console.log(`### ${label} -> ERR ${e.message}`); resolve(); });
    req.end(body);
  });
}

(async () => {
  const cfg = JSON.parse(fs.readFileSync('/home/wzh/go/cannjudge/eigh/.probe/plugins.json', 'utf8'));
  const r = await handshake('sustech', cfg.mcpServers['sustech']);
  if (r.error) { console.log('SUSTECH_ERR', r.error); return; }
  const tool = (r.tools || []).find((t) => t.name === 'sustech_online_search');
  if (!tool) { console.log('TOOL_NOT_FOUND'); return; }

  const orig = tool.inputSchema;
  console.log('原 schema 顶层键: [' + Object.keys(orig).join(',') + ']');
  await post(orig, 'A 原样(sustech 真实 schema)');
  await post(flattenTopUnion(orig), 'B 归一化(顶层 anyOf→type:object+合并 properties)');
  await post({ type: 'object', properties: { a: { type: 'string' } } }, 'C 对照(普通 object)');
})();
