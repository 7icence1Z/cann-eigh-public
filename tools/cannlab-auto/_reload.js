(() => {
  try {
    localStorage.setItem('dsh_reload_marker', String(Date.now()));
  } catch (e) {}
  location.reload();
  return 'RELOAD_SENT';
})()
