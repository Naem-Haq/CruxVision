const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const controls = {'#route': {value:'blue'}, '#mode': {}, '#save': {}, output:{}};
const holds = ['blue','blue','red'].map((c,i) => {
  const values = new Set();
  return {dataset:{id:String(i+1),c},classList:{
    contains:k=>values.has(k), remove:(...keys)=>keys.forEach(k=>values.delete(k)),
    toggle:(k,on=!values.has(k))=>on?values.add(k):values.delete(k)
  }};
});
let saved;
const document = {body:{dataset:{wall:'wall-a'}},querySelector:k=>controls[k],
  querySelectorAll:()=>holds,createElement:()=>({click(){
    saved=JSON.parse(decodeURIComponent(this.href.split(',')[1]));
  }})};
vm.runInNewContext(fs.readFileSync(__dirname+'/route.js','utf8'),{document});
function tap(mode,i){controls['#mode'].value=mode;holds[i].onclick();controls['#save'].onclick();}
tap('start',0);tap('start',1);tap('finish',2);
assert.deepEqual(saved,{wall_id:'wall-a',hold_ids:[1,2,3],start_ids:[1,2],finish_ids:[3]});
tap('finish',1);assert.deepEqual(saved.start_ids,[1]);
tap('route',2);assert.deepEqual(saved.finish_ids,[2]);
controls['#route'].onchange();controls['#save'].onclick();
assert.deepEqual(saved,{wall_id:'wall-a',hold_ids:[1,2],start_ids:[],finish_ids:[]});
