(() => {
  const want = (window.__WANT__ || '关机');
  const cand = [];
  for (const e of document.querySelectorAll('button')) {
    const t = (e.innerText || '').trim();
    if (t !== want) continue;
    const r = e.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) continue;
    cand.push({ e, x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) });
  }
  if (!cand.length) return 'NOT_FOUND:' + want;
  const c = cand[0];
  const box = { left: c.x, top: c.y, right: c.x, bottom: c.y, width: 0, height: 0, x: c.x, y: c.y };
  for (const type of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) {
    const ev = new (type.startsWith('pointer') ? PointerEvent : MouseEvent)(type, {
      bubbles: true, cancelable: true, view: window, button: 0, clientX: c.x, clientY: c.y
    });
    c.e.dispatchEvent(ev);
  }
  c.e.click();
  return 'CLICKED:' + want + '@' + c.x + ',' + c.y + ' n=' + cand.length;
})()
