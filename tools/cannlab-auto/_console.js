(() => {
  const body = (document.body.innerText || '').replace(/\s+/g, ' ');
  const out = [];
  for (const e of document.querySelectorAll('button, a, span, div[role="button"], li')) {
    const t = (e.innerText || '').trim();
    if (!t || t.length > 10) continue;
    if (!/重启|关机|启动|连接|更新|删除|停止|重置|重建/.test(t)) continue;
    const r = e.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) continue;
    out.push({ t, tag: e.tagName, cls: String(e.className).slice(0, 50), x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) });
  }
  const uniq = [];
  const seen = {};
  for (const o of out) { const k = o.t + '@' + o.x + ',' + o.y; if (!seen[k]) { seen[k] = 1; uniq.push(o); } }
  return JSON.stringify({
    url: location.href,
    hasStatus: /运行中|已关机|启动中|准备中/.test(body),
    statusHits: (body.match(/(运行中|已关机|启动中|环境准备中|创建中)/g) || []).slice(0, 8),
    buttons: uniq.slice(0, 25)
  });
})()
