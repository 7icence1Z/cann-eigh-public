
(() => {
  const CMD = "echo T9_OK > /mnt/workspace/_t9.txt; echo RC=True";
  const xs = [...document.querySelectorAll('.xterm')].filter(x => x.offsetWidth > 300 && x.offsetHeight > 80);
  const info = xs.map((x, i) => ({
    i,
    aria: (x.querySelector('.xterm-helper-textarea') || {}).ariaLabel || '',
    w: x.offsetWidth, h: x.offsetHeight,
    active: !!(x.closest('.terminal-wrapper') || {classList:{contains:()=>false}}).classList.contains('active')
  }));
  // A live pty shows its aria-label as "<name>，bash"; a dead one shows just "<name>".
  let t = null, pick = -1;
  for (let i = 0; i < xs.length; i++) {
    if (/bash|zsh|fish|sh$/i.test((info[i].aria || '').replace(/[\s\u3000]/g, ''))) { t = xs[i]; pick = i; break; }
  }
  if (!t) {
    for (let i = xs.length - 1; i >= 0; i--) {
      const w = xs[i].closest('.terminal-wrapper');
      if (w && w.classList.contains('active')) { t = xs[i]; pick = i; break; }
    }
  }
  if (!t && xs.length) { t = xs[xs.length - 1]; pick = xs.length - 1; }
  if (!t) return JSON.stringify({ err: 'no-xterm', info });
  const ta = t.querySelector('.xterm-helper-textarea');
  if (!ta) return JSON.stringify({ err: 'no-textarea', info, pick });
  ta.focus();
  ta.value = CMD;
  ta.dispatchEvent(new InputEvent('input', { bubbles: true, cancelable: true, data: CMD, inputType: 'insertText' }));
  ta.value = '';
  const kd = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
  ta.dispatchEvent(new KeyboardEvent('keydown', kd));
  ta.dispatchEvent(new KeyboardEvent('keypress', kd));
  ta.dispatchEvent(new KeyboardEvent('keyup', kd));
  return JSON.stringify({ ok: true, pick, info, cmdLen: CMD.length });
})()
