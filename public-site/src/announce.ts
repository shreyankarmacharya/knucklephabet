/* A screen reader only announces a live region when its text changes, so the region is emptied first and filled a moment
   later. The same words said twice are then announced twice. */
export function announcer(id: string) {
  let timer = 0;
  return (text: string) => {
    const el = document.getElementById(id);
    if (!el) return;
    window.clearTimeout(timer);
    el.textContent = "";
    if (text) timer = window.setTimeout(() => (el.textContent = text), 50);
  };
}
