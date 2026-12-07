// 只读枚举：向 .mcp.json 里的每个 MCP server 拉 tools/list，
// 检查 inputSchema 顶层是否含 oneOf/allOf/anyOf 或 type 非 object。
// 安全约束：只打印【工具名 + 顶层键名 + 分支数】，不打印任何 schema 值/描述/token。
const { spawn } = require('child_process');
const fs = require('fs');

const CFG = '/mnt/c/Users/汪子恒/.mcp.json';
const TIMEOUT_MS = 25000;

let servers;
try {
  servers = JSON.parse(fs.readFileSync(CFG, 'utf8')).mcpServers || {};
} catch (e) {
  console.log('CFG_READ_ERR', e.message);
  process.exit(0);
}

function handshake(name, c) {
  return new Promise((resolve) => {
    const env = { ...process.env, ...(c.env || {}) };
    let p;
    try {
      p = spawn(c.command, c.args || [], { env, stdio: ['pipe', 'pipe', 'pipe'] });
    } catch (e) {
      return resolve({ name, error: 'spawn:' + e.message });
    }
    let buf = '';
    let settled = false;
    const finish = (r) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try { p.kill(); } catch (_) {}
      resolve(r);
    };
    const timer = setTimeout(() => finish({ name, error: 'timeout' }), TIMEOUT_MS);

    p.stdout.on('data', (d) => {
      buf += d.toString();
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line) continue;
        let m;
        try { m = JSON.parse(line); } catch (_) { continue; }
        if (m.id === 1) {
          // initialize 响应 → 发 initialized + tools/list
          try {
            p.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');
            p.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'tools/list', params: {} }) + '\n');
          } catch (_) {}
        }
        if (m.id === 2) {
          finish({ name, tools: (m.result && m.result.tools) || [] });
        }
      }
    });
    p.stderr.on('data', () => {});           // 丢弃，不打印
    p.on('error', (e) => finish({ name, error: 'proc:' + e.message }));
    p.on('exit', () => finish({ name, error: 'exited-before-list' }));

    try {
      p.stdin.write(JSON.stringify({
        jsonrpc: '2.0', id: 1, method: 'initialize',
        params: { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'schema-probe', version: '1' } },
      }) + '\n');
    } catch (_) {}
  });
}

(async () => {
  const names = Object.keys(servers);
  console.log('MCP_SERVERS=' + names.length);
  let grandTotal = 0;
  const allBad = [];

  for (const n of names) {
    const r = await handshake(n, servers[n]);
    if (r.error) { console.log(`\n## ${n} :: ERROR ${r.error}`); continue; }
    const tools = r.tools || [];
    grandTotal += tools.length;
    const bad = [];
    for (const t of tools) {
      const s = t.inputSchema || t.input_schema || {};
      const top = Object.keys(s);
      const uni = ['oneOf', 'allOf', 'anyOf'].filter((k) => k in s);
      if (uni.length) {
        bad.push({ n: t.name, top, why: uni.map((k) => `${k}(${(s[k] || []).length})`).join('+') });
      } else if (s.type !== 'object') {
        bad.push({ n: t.name, top, why: 'type=' + String(s.type) });
      }
    }
    allBad.push(...bad.map((b) => ({ ...b, server: n })));
    console.log(`\n## ${n} :: tools=${tools.length} suspect=${bad.length}`);
    for (const b of bad) console.log(`   - ${b.n} | top=[${b.top.join(',')}] | ${b.why}`);
  }

  console.log(`\n=== TOTAL tools=${grandTotal} suspect=${allBad.length} ===`);
})();
