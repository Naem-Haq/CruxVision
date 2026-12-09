const menu = document.querySelector('#route');
const mode = document.querySelector('#mode');
const holds = [...document.querySelectorAll('polygon')];
const selected = () => holds.filter(p => !p.classList.contains('off')).map(p => Number(p.dataset.id));
const marked = role => holds.filter(p => p.classList.contains(role)).map(p => Number(p.dataset.id));
function refresh() {
  const starts = marked('start'), ends = marked('finish');
  document.querySelector('output').textContent =
    selected().length + ' selected · Start ' + (starts.join(', ') || 'unset') +
    ' · Finish ' + (ends.join(', ') || 'unset');
  document.querySelector('#save').disabled = !selected().length;
}
menu.onchange = () => {
  for (const p of holds) {
    p.classList.remove('start', 'finish');
    p.classList.toggle('off', !!menu.value && p.dataset.c !== menu.value);
  }
  mode.value = 'route';
  refresh();
};
for (const p of holds) p.onclick = () => {
  if (mode.value === 'route') {
    p.classList.remove('start', 'finish');
    p.classList.toggle('off');
  } else {
    p.classList.remove('off', mode.value === 'start' ? 'finish' : 'start');
    p.classList.toggle(mode.value);
  }
  refresh();
};
document.querySelector('#save').onclick = () => {
  const route = {wall_id: document.body.dataset.wall, hold_ids: selected(),
                 start_ids: marked('start'), finish_ids: marked('finish')};
  const a = document.createElement('a');
  a.download = 'route.json';
  a.href = 'data:application/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(route));
  a.click();
};
menu.onchange();
