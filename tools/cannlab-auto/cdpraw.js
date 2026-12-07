// cdpraw.js —— 通用 CDP 调用器（逃生门）。cdp.js / cdp2.js 只封装了几个命令，
// 当 renderer 卡住、或需要 Page.reload / Page.captureScreenshot / Input.* 原始调用时用它。
//
//   node cdpraw.js --target ws://... --method Page.reload --params '{"ignoreCache":true}'
//   node cdpraw.js --target ws://... --shot out.png
//   node cdpraw.js --target ws://... --method Runtime.evaluate --expr '1+1'
//
// 默认 target = 本目录 ../.. 里约定的 box 页面；可用 --target 覆盖。
// 依赖：Node 内置 WebSocket（Node>=22）或全局 ws。这里用内置的 undici WebSocket。
"use strict";
const fs = require("fs");
const path = require("path");

const DEF = "ws://127.0.0.1:9222/devtools/page/51404607B1D3813569CB4FD73560D60C";

function arg(name, dflt) {
  const i = process.argv.indexOf(name);
  if (i < 0) return dflt;
  return process.argv[i + 1];
}

function has(name) {
  return process.argv.indexOf(name) >= 0;
}

let sock;
try {
  sock = require("ws");
} catch (e) {
  sock = null;
}

function connect(url) {
  if (sock) {
    const ws = new sock(url);
    return new Promise((res, rej) => {
      ws.on("open", () => res(ws));
      ws.on("error", rej);
    });
  }
  const WS = globalThis.WebSocket;
  if (!WS) throw new Error("no WebSocket impl (need node>=22 or npm ws)");
  const ws = new WS(url);
  return new Promise((res, rej) => {
    ws.addEventListener("open", () => res(ws));
    ws.addEventListener("error", rej);
  });
}

function send(ws, obj) {
  const s = JSON.stringify(obj);
  if (ws.send) ws.send(s);
  else ws.send(s);
}

async function call(ws, id, method, params, timeoutMs) {
  return new Promise((res, rej) => {
    const t = setTimeout(() => rej(new Error("CDP timeout: " + method)), timeoutMs || 30000);
    const onMsg = (ev) => {
      let data;
      if (ev && ev.data !== undefined) data = ev.data;
      else data = ev;
      let m;
      try {
        m = JSON.parse(typeof data === "string" ? data : data.toString());
      } catch (e) {
        return;
      }
      if (m.id !== id) return;
      clearTimeout(t);
      if (ws.removeEventListener) ws.removeEventListener("message", onMsg);
      else if (ws.off) ws.off("message", onMsg);
      if (m.error) rej(new Error(JSON.stringify(m.error)));
      else res(m.result);
    };
    if (ws.addEventListener) ws.addEventListener("message", onMsg);
    else ws.on("message", onMsg);
    send(ws, { id, method, params: params || {} });
  });
}

(async () => {
  const target = arg("--target", DEF);
  const ws = await connect(target);
  let id = 1;
  try {
    if (has("--shot")) {
      const out = path.resolve(arg("--shot", "shot.png"));
      const r = await call(ws, id++, "Page.captureScreenshot", { format: "png" }, 40000);
      fs.writeFileSync(out, Buffer.from(r.data, "base64"));
      console.log("SHOT=" + out + " bytes=" + fs.statSync(out).size);
    } else if (has("--expr")) {
      const expr = arg("--expr", "1+1");
      const r = await call(ws, id++, "Runtime.evaluate",
        { expression: expr, awaitPromise: true, returnByValue: true }, 40000);
      console.log("EVAL=" + JSON.stringify(r.result && r.result.value));
    } else {
      const method = arg("--method");
      if (!method) throw new Error("need --method / --shot / --expr");
      const params = JSON.parse(arg("--params", "{}"));
      const r = await call(ws, id++, method, params, 40000);
      console.log("RESULT=" + JSON.stringify(r).slice(0, 3000));
    }
  } finally {
    try { ws.close(); } catch (e) { /* ignore */ }
  }
})().catch((e) => {
  console.error("ERROR=" + (e && e.message ? e.message : String(e)));
  process.exit(1);
});
