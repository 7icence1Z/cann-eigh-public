// 只读 dump：取出 sustech_online_search 的 inputSchema，打印完整 JSON（截断 3000 字符）。
const { spawn } = require('child_process');

function handshake(name, c, toolName) {
  return new Promise((resolve) => {
    const env = { ...process.env, ...(c.env || {}) };
    const p = spawn(c.command, c.args || [], { env, stdio: ['pipe', 'pipe', 'pipe'] });
    let buf = '', settled = false;
    const finish = (r) => { if (settled) return; settled = true; clearTimeout(t); try { p.kill(); } catch (_) {} resolve(r); };
    const t = setTimeout(() => finish({ error: 'timeout' }), 25000);
    p.stdout.on('data', (d) => {
      buf += d.toString();
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (!line) continue;
        let m; try { m = JSON.parse(line); } catch (_) { continue; }
        if (m.id === 1) {
          p.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
          p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }) + '\n');
        }
        if (m.id === 2) finish({ tools: (m.result && m.result.tools) || [] });
      }
    });
    p.stderr.on('data', () => {});
    p.on('error', (e) => finish({ error: e.message }));
    p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'dump', version: '1' } } }) + '\n');
  });
}

(async () => {
  const cfg = JSON.parse(require('fs').readFileSync('/home/wzh/go/cannjudge/eigh/.probe/plugins.json', 'utf8'));
  const c = cfg.mcpServers['sustech'];
  const r = await handshake('sustech', c);
  if (r.error) { console.log('ERR', r.error); return; }
  const tool = (r.tools || []).find((t) => t.name === 'sustech_online_search');
  if (!tool) { console.log('TOOL_NOT_FOUND'); return; }
  const s = JSON.stringify(tool.inputSchema, null, 1);
  console.log('--- sustech_online_search inputSchema (完整) ---');
  console.log(s.slice(0, 3000));
  console.log('--- 长度:', s.length, '---');
})();
