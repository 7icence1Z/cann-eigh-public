// 只读：提取 CC 项目级 .claude 配置里的 mcp / plugin / tool 相关键名（不打印值）
const fs = require('fs');
const path = require('path');

const files = [
  '/mnt/c/Users/汪子恒/.claude/settings.json',
  '/mnt/c/Users/汪子恒/.claude/settings.local.json',
  '/mnt/c/Users/汪子恒/.claude.json',
];

for (const f of files) {
  if (!fs.existsSync(f)) { console.log(`MISSING ${f}`); continue; }
  let d;
  try { d = JSON.parse(fs.readFileSync(f, 'utf8')); }
  catch (e) { console.log(`PARSE_ERR ${f}: ${e.message}`); continue; }

  console.log(`\n=== ${f} ===`);
  console.log('top keys: ' + Object.keys(d).join(', '));

  if (d.mcpServers && typeof d.mcpServers === 'object') {
    console.log('mcpServers: ' + Object.keys(d.mcpServers).join(', '));
  }
  if (d.enabledPlugins) console.log('enabledPlugins: ' + JSON.stringify(d.enabledPlugins).slice(0, 300));
  if (d.enabledMcpjsonServers) console.log('enabledMcpjsonServers: ' + JSON.stringify(d.enabledMcpjsonServers).slice(0, 300));
  if (d.disabledMcpjsonServers) console.log('disabledMcpjsonServers: ' + JSON.stringify(d.disabledMcpjsonServers).slice(0, 300));
  if (d.permissions && typeof d.permissions === 'object') {
    console.log('permissions keys: ' + Object.keys(d.permissions).join(', '));
  }
  // projects 段（claude.json 特有）
  if (d.projects && typeof d.projects === 'object') {
    for (const [k, v] of Object.entries(d.projects)) {
      const ks = v && typeof v === 'object' ? Object.keys(v) : [];
      const mcp = v && v.mcpServers ? Object.keys(v.mcpServers) : [];
      console.log(`  project ${k}: keys=[${ks.join(',')}] mcpServers=[${mcp.join(',')}]`);
    }
  }
}
