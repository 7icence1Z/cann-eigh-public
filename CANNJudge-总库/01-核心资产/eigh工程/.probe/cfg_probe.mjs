// 只读探针：打印 webllm-gateway config.json 的结构（键名+类型，不打印密钥值）
import fs from 'fs';

const p = '/home/wzh/go/webllm-gateway/config.json';
const SECRET = /key|token|secret|password|auth/i;

let d;
try { d = JSON.parse(fs.readFileSync(p, 'utf8')); }
catch (e) { console.log('READ_ERR', e.message); process.exit(0); }

function show(o, pre = '', depth = 0) {
  if (depth > 3) return;
  if (Array.isArray(o)) {
    console.log(`${pre}[array len=${o.length}]`);
    if (o.length) show(o[0], pre + '  - ', depth + 1);
    return;
  }
  if (o && typeof o === 'object') {
    for (const [k, v] of Object.entries(o)) {
      if (v && typeof v === 'object') {
        console.log(`${pre}${k}/`);
        show(v, pre + '  ', depth + 1);
      } else {
        const val = SECRET.test(k) ? `<redacted len=${String(v).length}>` : JSON.stringify(v);
        console.log(`${pre}${k} = ${val}`);
      }
    }
  }
}
show(d);

// 找 opencode 相关 provider 的定义位置
const txt = fs.readFileSync(p, 'utf8');
console.log('\n--- 含 "opencode" 的键路径 ---');
const hits = [...txt.matchAll(/"([^"]*opencode[^"]*)"/gi)].map(m => m[1]);
console.log(hits.length ? [...new Set(hits)].join(', ') : '(none)');
console.log('--- 含 "session" 的键 ---');
const s2 = [...txt.matchAll(/"([^"]*session[^"]*)"/gi)].map(m => m[1]);
console.log(s2.length ? [...new Set(s2)].join(', ') : '(none)');
console.log('--- 含 "header" 的键 ---');
const s3 = [...txt.matchAll(/"([^"]*header[^"]*)"/gi)].map(m => m[1]);
console.log(s3.length ? [...new Set(s3)].join(', ') : '(none)');
