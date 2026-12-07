(() => {
  const hits = [];
  const all = [...document.querySelectorAll('a, button, li, div[role="button"], .codicon, [title], [aria-label]')];
  for (const e of all) {
    const t = (e.getAttribute('title') || '') + ' | ' + (e.getAttribute('aria-label') || '');
    const cls = (e.className && e.className.baseVal !== undefined) ? e.className.baseVal : (e.className || '');
    if (!/终端|terminal|Terminal|新建|New/i.test(t + ' ' + cls)) continue;
    const r = e.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    hits.push({
      tag: e.tagName,
      cls: String(cls).slice(0, 90),
      title: (e.getAttribute('title') || '').slice(0, 60),
      aria: (e.getAttribute('aria-label') || '').slice(0, 60),
      x: Math.round(r.left + r.width / 2),
      y: Math.round(r.top + r.height / 2),
      w: Math.round(r.width), h: Math.round(r.height)
    });
    if (hits.length > 30) break;
  }
  return JSON.stringify({ n: hits.length, hits });
})()
