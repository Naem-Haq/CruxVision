const $ = selector => document.querySelector(selector);
const menu = $('#route'), mode = $('#mode'), svg = $('svg');
const holds = [...document.querySelectorAll('polygon')];
const original = holds.length;
const historyStack = [];
let corner = null;
const ids = filter => holds.filter(filter).map(p => Number(p.dataset.id));
function snapshot() {
  return {
    wall_id: document.body.dataset.wall,
    hold_ids: ids(p => !p.classList.contains('off')),
    start_ids: ids(p => p.classList.contains('start')),
    finish_ids: ids(p => p.classList.contains('finish')),
    manual: holds.slice(original).map(p => ({id:Number(p.dataset.id),polygon:p.pointsArray}))
  };
}
function remember() {
  historyStack.push([menu.value,snapshot()]);
  if (historyStack.length > 100) historyStack.shift();
}
function refresh(message='') {
  const r = snapshot();
  $('output').textContent = r.hold_ids.length+' selected · Start '+(r.start_ids.join(', ')||'unset')+
    ' · Finish '+(r.finish_ids.join(', ')||'unset');
  $('#save').disabled = !r.hold_ids.length;
  $('#undo').disabled = !historyStack.length;
  $('#hint').textContent = message || (mode.value==='add' ?
    'Tap two opposite corners of a missing hold.' : 'Tap a hold to toggle it. Cyan marks starts and pink marks finishes.');
}
function addManual(id,points) {
  const p=document.createElementNS('http://www.w3.org/2000/svg','polygon');
  p.dataset.id=String(id);
  p.pointsArray=points;
  p.setAttribute('points',points.map(pair=>pair.join(',')).join(' '));
  const title=document.createElementNS(p.namespaceURI,'title');
  title.textContent='#'+id+' manually added';
  p.appendChild(title);
  svg.appendChild(p);
  holds.push(p);
  bind(p);
}
function restore(r) {
  const {width,height}=svg.viewBox.baseVal;
  const manual=r.manual??[];
  const valid=new Set(holds.slice(0,original).map(p=>Number(p.dataset.id)));
  if (r.wall_id!==document.body.dataset.wall || !Array.isArray(manual)) throw Error('Choose a route saved from this wall.');
  for (const h of manual) {
    if (!Number.isSafeInteger(h.id)||h.id<1||valid.has(h.id)||!Array.isArray(h.polygon)||h.polygon.length!==4||
        !h.polygon.every(v=>Array.isArray(v)&&v.length===2&&v.every(Number.isInteger)&&v[0]>=0&&v[1]>=0&&v[0]<width&&v[1]<height))
      throw Error('Invalid manual hold.');
    valid.add(h.id);
  }
  if (![r.hold_ids,r.start_ids,r.finish_ids].every(a=>Array.isArray(a)&&a.every(i=>valid.has(i))) ||
      [...r.start_ids,...r.finish_ids].some(i=>!r.hold_ids.includes(i)) ||
      r.start_ids.some(i=>r.finish_ids.includes(i))) throw Error('Invalid route selection.');
  holds.splice(original).forEach(p=>p.remove());
  for (const h of manual) addManual(h.id,h.polygon);
  for (const p of holds) {
    const id=Number(p.dataset.id);
    p.classList.toggle('off',!r.hold_ids.includes(id));
    p.classList.toggle('start',r.start_ids.includes(id));
    p.classList.toggle('finish',r.finish_ids.includes(id));
  }
  corner=null;
  mode.value='route';
  refresh();
}
function filterColour() {
  for (const p of holds) {
    p.classList.remove('start','finish');
    p.classList.toggle('off',!!menu.value && p.dataset.c!==menu.value);
  }
  corner=null;
  mode.value='route';
  refresh();
}
menu.onchange=()=>{historyStack.push([menu.dataset.previous||'',snapshot()]);menu.dataset.previous=menu.value;filterColour();};
mode.onchange=()=>{corner=null;refresh();};
function bind(p) {
  p.onclick=()=>{
    if (mode.value==='add') return;
    remember();
    if (mode.value==='route') {
      p.classList.remove('start','finish');
      p.classList.toggle('off');
    } else {
      p.classList.remove('off',mode.value==='start'?'finish':'start');
      p.classList.toggle(mode.value);
    }
    refresh();
  };
}
holds.forEach(bind);
svg.onclick=e=>{
  if (mode.value!=='add') return;
  const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const x=Math.round(pt.x),y=Math.round(pt.y);
  if (x<0||y<0||x>=svg.viewBox.baseVal.width||y>=svg.viewBox.baseVal.height) return;
  if (!corner) {corner=[x,y];refresh('Tap the opposite corner.');return;}
  const [a,b]=corner;
  if (Math.abs(x-a)<2||Math.abs(y-b)<2) {refresh('Choose a larger rectangle.');return;}
  remember();
  addManual(Math.max(0,...ids(()=>true))+1,[[a,b],[x,b],[x,y],[a,y]]);
  corner=null;
  mode.value='route';
  refresh('Added the hold. Use Start or Finish to mark it.');
};
$('#undo').onclick=()=>{
  if (!historyStack.length) return;
  const [colour,r]=historyStack.pop();
  menu.value=menu.dataset.previous=colour;
  restore(r);
};
$('#load').onchange=async e=>{
  const file=e.target.files[0];
  if (!file) return;
  try {
    const r=JSON.parse(await file.text());
    const previous=[menu.value,snapshot()];
    restore(r);
    historyStack.push(previous);
    menu.value=menu.dataset.previous='';
    refresh('Restored saved route.');
  } catch(error) {refresh(error.message);}
  e.target.value='';
};
$('#save').onclick=()=>{
  const a=document.createElement('a');
  a.download='route.json';
  a.href='data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(snapshot()));
  a.click();
};
filterColour();
