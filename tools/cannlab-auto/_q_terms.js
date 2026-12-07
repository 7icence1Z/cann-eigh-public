JSON.stringify([].slice.call(document.querySelectorAll('.xterm')).map(function (x, i) {
  var ta = x.querySelector('.xterm-helper-textarea');
  var w = x.closest('.terminal-wrapper');
  return {
    i: i,
    w: x.offsetWidth,
    h: x.offsetHeight,
    active: !!(w && w.classList.contains('active')),
    label: ta ? ta.getAttribute('aria-label') : '',
    tail: (x.textContent || '').slice(-220)
  };
}));
