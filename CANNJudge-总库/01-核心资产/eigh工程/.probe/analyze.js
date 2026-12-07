// 只读分析：扫描 .probe 下的 req-*.json，输出聚合统计（不打印任何原文/值）。
// 用法: node analyze.js <dir>
const fs = require('fs');
const path = require('path');

const DIR = process.argv[2] || '/home/wzh/go/cannjudge/eigh/.probe';
const files = fs.readdirSync(DIR).filter(f => /^req-.*\.json$/.test(f));

if (!files.length) { console.log('NO_REQ_FILES in ' + DIR); process.exit(0); }

const rows = [];
for (const f of files) {
  const p = path.join(DIR, f);
  const raw = fs.readFileSync(p);
  let j = null;
  try { j = JSON.parse(raw.toString('utf8')); } catch (_) {}
  rows.push({ f, bytes: raw.length, j });
}

rows.sort((a, b) => b.bytes - a.bytes);

console.log(`FILES=${rows.length}`);
console.log('--- by size (top 5) ---');
for (const r of rows.slice(0, 5)) {
  const j = r.j || {};
  const tools = Array.isArray(j.tools) ? j.tools.length : 'n/a';
  const msgs = Array.isArray(j.messages) ? j.messages.length : 'n/a';
  console.log(`${r.f} | ${r.bytes}B | model=${j.model || '?'} | tools=${tools} | messages=${msgs} | topKeys=[${Object.keys(j).join(',')}]`);
}

// 取最大的那个做工具分析
const big = rows.find(r => r.j && Array.isArray(r.j.tools));
if (!big) { console.log('NO_TOOLS_IN_ANY_REQUEST'); process.exit(0); }

const tools = big.j.tools;
console.log(`\n=== 分析最大请求: ${big.f} (${big.bytes}B) tools=${tools.length} ===`);

// 前缀分组
const groups = {};
const plainNames = [];
for (const t of tools) {
  const n = t.name || '(unnamed)';
  const m = n.match(/^mcp__([^_]+(?:_[^_]+)*?)__(.+)$/);
  if (m) {
    const key = 'mcp__' + m[1] + '__';
    groups[key] = groups[key] || [];
    groups[key].push(m[2]);
  } else {
    plainNames.push(n);
  }
}
console.log('--- mcp 前缀分组 ---');
for (const [k, v] of Object.entries(groups)) console.log(`  ${k} : ${v.length}`);
console.log(`--- 非 mcp 前缀工具 (${plainNames.length}) ---`);
console.log('  ' + plainNames.join(', '));

// 违规检查
const bad = [];
for (let i = 0; i < tools.length; i++) {
  const t = tools[i];
  const s = t.input_schema || t.inputSchema || {};
  const top = Object.keys(s);
  const uni = ['oneOf', 'allOf', 'anyOf'].filter(k => k in s);
  if (uni.length) bad.push(`[${i}] ${t.name} | top=[${top.join(',')}] | ${uni.map(k => k + '(' + (s[k] || []).length + ')').join('+')}`);
  else if (s.type !== 'object') bad.push(`[${i}] ${t.name} | top=[${top.join(',')}] | type=${String(s.type)}`);
}
console.log(`\n=== 违规工具: ${bad.length} ===`);
for (const b of bad) console.log('  ' + b);
