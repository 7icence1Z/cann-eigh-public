// 只读：扫描所有候选 CC config dir，列出其 .claude.json 的 mcpServers 键名与 projects 下的 mcpServers。
// 不打印任何 key/token 值。
const fs = require('fs');
const os = require('os');

const dirs = [
  '/home/wzh/.cache/claude-go',
  '/home/wzh/go/cc-zen',
  '/home/wzh/.cache/claude',
  '/home/wzh/.claude',
  '/home/wzh/go/cc',
  '/home/wzh/.config/claude',
];

for (const d of dirs) {
  const f = d + '/.claude.json';
  if (!fs.existsSync(d)) { console.log(`DIR_MISSING ${d}`); continue; }
  if (!fs.existsSync(f)) { console.log(`DIR ok, NO .claude.json: ${d}`); continue; }
  let j;
  try { j = JSON.parse(fs.readFileSync(f, 'utf8')); }
  catch (e) { console.log(`PARSE_ERR ${f}: ${e.message}`); continue; }

  const topMcp = j.mcpServers ? Object.keys(j.mcpServers) : [];
  console.log(`\n=== ${d} ===`);
  console.log(`  top mcpServers(${topMcp.length}): ${topMcp.join(', ') || '-'}`);
  const pr = j.projects || {};
  for (const [k, v] of Object.entries(pr)) {
    const mcp = (v && v.mcpServers) ? Object.keys(v.mcpServers) : [];
    const other = v && typeof v === 'object'
      ? Object.keys(v).filter(x => x !== 'mcpServers' && /mcp|plugin|tool/i.test(x)) : [];
    if (mcp.length || other.length) {
      console.log(`  project[${k}] mcpServers(${mcp.length})=${mcp.join(',') || '-'} other=[${other.join(',')}]`);
    }
  }
  // 顶层 plugin 相关
  const pk = Object.keys(j).filter(x => /plugin|mcp|tool/i.test(x));
  console.log(`  topKeys(tool-related): ${pk.join(', ')}`);
}
