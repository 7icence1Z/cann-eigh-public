// 只读：列出 pi-ai catalog 里候选 provider 的模型 id（用于给 dsh 换默认模型）
const fs = require('fs');
const D = '/home/wzh/.cache/dsh/profiles/web/node_modules/.pnpm/@earendil-works+pi-ai@0.82.1_ws@8.21.3_zod@4.4.3/node_modules/@earendil-works/pi-ai/dist/providers/data';

for (const name of ['zai.json', 'kimi-coding.json', 'moonshotai-cn.json', 'deepseek.json']) {
  const p = D + '/' + name;
  if (!fs.existsSync(p)) { console.log(`MISSING ${name}`); continue; }
  let d;
  try { d = JSON.parse(fs.readFileSync(p, 'utf8')); } catch (e) { console.log(`ERR ${name}: ${e.message}`); continue; }
  console.log(`\n=== ${name} ===`);
  for (const [api, models] of Object.entries(d)) {
    const ids = Object.keys(models || {});
    console.log(`  [${api}] (${ids.length}): ${ids.slice(0, 12).join(', ')}`);
  }
}
