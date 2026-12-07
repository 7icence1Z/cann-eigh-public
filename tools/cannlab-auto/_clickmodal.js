(() => {
  const want = window.__WANT__ || '关机';
  const key = window.__KEY__ || '确认关机实例';
  const cand = [];
  for (const e of document.querySelectorAll('button')) {
    const t = (e.innerText || '').trim();
    if (t !== want) continue;
    const r = e.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) continue;
    let par = e;
    let inModal = false;
    for (let i = 0; i < 6 && par; i++) {
      par = par.parentElement;
      if (par && (par.innerText || '').indexOf(key) >= 0) { inModal = true; break; }
    }
    cand.push({ e, x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2), inModal });
  }
  const pick = cand.filter(c => c.inModal);
  if (!pick.length) return 'NO_MODAL_BTN:' + want + ' total=' + cand.length;
  const c = pick[pick.length - 1];
  for (const type of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) {
    const ev = new (type.startsWith('pointer') ? PointerEvent : MouseEvent)(type, {
      bubbles: true, cancelable: true, view: window, button: 0, clientX: c.x, clientY: c.y
    });
    c.e.dispatchEvent(ev);
  }
  c.e.click();
  return 'CLICKED_MODAL:' + want + '@' + c.x + ',' + c.y + ' n=' + pick.length;
})()
