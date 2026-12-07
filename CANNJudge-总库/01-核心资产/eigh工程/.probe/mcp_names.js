// 只读：列出 .mcp.json 的 server 名（不打印任何 key/token 值）
const fs = require('fs');
const p = '/mnt/c/Users/汪子恒/.mcp.json';
let d;
try { d = JSON.parse(fs.readFileSync(p, 'utf8')); }
catch (e) { console.log('READ_ERR', e.message); process.exit(0); }

const servers = d.mcpServers || {};
console.log('SERVER_COUNT=' + Object.keys(servers).length);
for (const [name, cfg] of Object.entries(servers)) {
  const cmd = cfg.command || cfg.url || cfg.type || '?';
  const args = Array.isArray(cfg.args) ? cfg.args.length : 0;
  const envKeys = cfg.env ? Object.keys(cfg.env) : [];
  console.log(`- ${name} | cmd=${cmd} | args=${args} | envKeys=[${envKeys.join(',')}]`);
}
// 同时检查 mcpServers 之外是否还有别的顶层键（如 projects）
console.log('TOP_KEYS=' + Object.keys(d).join(','));
