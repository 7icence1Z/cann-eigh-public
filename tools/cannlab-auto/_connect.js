(() => {
  const cands = [...document.querySelectorAll('a,button,span,div')].filter(e => {
    const t = (e.innerText || '').trim();
    if (t !== '连接') return false;
    const r = e.getBoundingClientRect();
    return r.width > 8 && r.height > 8;
  });
  if (!cands.length) {
    const also = [...document.querySelectorAll('*')].filter(e => /连接/.test((e.innerText || '').trim()) && (e.innerText || '').trim().length < 8);
    return JSON.stringify({ err: 'no-connect', near: also.length });
  }
  const el = cands[cands.length - 1];
  const r = el.getBoundingClientRect();
  const info = { tag: el.tagName, cls: String(el.className).slice(0, 90), x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) };
  el.click();
  return JSON.stringify({ ok: 'clicked-connect', info, n: cands.length });
})()
