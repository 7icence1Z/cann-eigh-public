(() => {
  const out = {};
  const xs = [...document.querySelectorAll('.xterm')];
  out.n_xterm = xs.length;
  out.detail = xs.map((x, i) => {
    const ta = x.querySelector('.xterm-helper-textarea');
    const rows = x.querySelector('.xterm-rows');
    const wrap = x.closest('.terminal-wrapper');
    return {
      i,
      aria: ta ? ta.getAttribute('aria-label') : null,
      w: x.offsetWidth,
      h: x.offsetHeight,
      active: !!(wrap && wrap.classList.contains('active')),
      focused: document.activeElement === ta,
      tail: rows ? rows.textContent.replace(/\s+/g, ' ').slice(-700) : null
    };
  });
  const act = document.activeElement;
  out.active_el = act ? (act.tagName + ':' + (act.className || '')) : null;
  const tabs = [...document.querySelectorAll('.tabs-container .tab, .tab')].slice(0, 12);
  out.tabs = tabs.map(t => (t.textContent || '').trim().slice(0, 40));
  return JSON.stringify(out);
})()
