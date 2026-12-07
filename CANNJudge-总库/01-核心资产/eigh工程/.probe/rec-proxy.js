// rec-proxy：把 7791 的请求体落盘，然后原样转发到 7789（zen-bridge）。
// 只写文件 + 转发；不打印任何请求体内容。
const http = require('http');
const fs = require('fs');
const path = require('path');

const DIR = process.argv[2] || '/home/wzh/go/cannjudge/eigh/.probe';
const UP_HOST = '127.0.0.1';
const UP_PORT = parseInt(process.env.REC_UPSTREAM_PORT || '7789', 10);
const PORT = parseInt(process.env.REC_PORT || '7791', 10);

fs.mkdirSync(DIR, { recursive: true });

const server = http.createServer((req, res) => {
  const chunks = [];
  req.on('data', (c) => chunks.push(c));
  req.on('end', () => {
    const body = Buffer.concat(chunks);
    const url = req.url || '/';
    const ts = Date.now();
    if (body.length > 0) {
      const safe = url.replace(/[^A-Za-z0-9_.-]/g, '_').slice(0, 40);
      const name = `req-${ts}-${safe}.json`;
      try { fs.writeFileSync(path.join(DIR, name), body); } catch (e) {}
      console.log(`[rec] ${new Date().toISOString()} ${req.method} ${url} ${body.length}B -> ${name}`);
    } else {
      console.log(`[rec] ${new Date().toISOString()} ${req.method} ${url} 0B`);
    }

    const h = { ...req.headers };
    h.host = `${UP_HOST}:${UP_PORT}`;
    const p = http.request({ host: UP_HOST, port: UP_PORT, path: url, method: req.method, headers: h }, (ur) => {
      try { res.writeHead(ur.statusCode, ur.headers); } catch (_) {}
      ur.pipe(res);
    });
    p.on('error', (e) => {
      console.log(`[rec] upstream-error ${e.message}`);
      try { res.writeHead(502, { 'content-type': 'application/json' }); res.end('{"error":"rec-proxy-upstream"}'); } catch (_) {}
    });
    p.end(body);
  });
});

server.listen(PORT, UP_HOST, () => {
  console.log(`[rec] listening on ${UP_HOST}:${PORT} -> ${UP_HOST}:${UP_PORT} | dir=${DIR}`);
});
