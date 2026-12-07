(() => {
  const plus = [...document.querySelectorAll('a.action-label, a.codicon, a')]
    .find(e => /codicon-plus/.test(String(e.className)) && /新建终端/.test(e.getAttribute('aria-label') || ''));
  if (!plus) return JSON.stringify({ err: 'no-plus' });
  plus.click();
  return JSON.stringify({ ok: 'clicked-plus' });
})()
