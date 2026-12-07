(() => {
  const body = document.body.innerText || '';
  const notes = [...document.querySelectorAll('.notification-list-item, .monaco-dialog-box, .monaco-alert, [class*="notification"], [class*="banner"]')]
    .map(e => (e.innerText || '').replace(/\s+/g, ' ').trim())
    .filter(s => s && s.length < 400)
    .slice(0, 12);
  const links = [...document.querySelectorAll('a')].map(a => a.innerText.trim()).filter(Boolean).slice(0, 25);
  return JSON.stringify({
    url: location.href,
    title: document.title,
    bodyLen: body.length,
    tail: body.replace(/\s+/g, ' ').slice(-1400),
    notes,
    links
  });
})()
