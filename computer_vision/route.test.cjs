const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');

function element(c,id) {
  const values = new Set();
  return {dataset:{id:String(id),c},appendChild(){},remove(){},setAttribute(){},
    classList:{contains:k=>values.has(k),remove:(...keys)=>keys.forEach(k=>values.delete(k)),
      toggle:(k,on=!values.has(k))=>on?values.add(k):values.delete(k)}};
}
function editor() {
  const controls={'#route':{value:'blue',dataset:{}},'#mode':{},'#save':{},output:{},
    '#undo':{},'#load':{},'#hint':{},svg:{viewBox:{baseVal:{width:100,height:100}},
    getScreenCTM:()=>({inverse(){}}),appendChild(){}}};
  const holds=['blue','blue','red'].map((c,i)=>element(c,i+1));
  let saved;
  const document={body:{dataset:{wall:'wall-a'}},querySelector:k=>controls[k],
    querySelectorAll:()=>holds,createElementNS:()=>element(),createElement:()=>({click(){
      saved=JSON.parse(decodeURIComponent(this.href.split(',')[1]));
    }})};
  class DOMPoint {constructor(x,y){this.x=x;this.y=y;}matrixTransform(){return this;}}
  vm.runInNewContext(fs.readFileSync(__dirname+'/route.js','utf8'),{document,DOMPoint});
  return {controls,tap(mode,i){controls['#mode'].value=mode;holds[i].onclick();},
    save(){controls['#save'].onclick();return saved;},
    load(r){return controls['#load'].onchange({target:{files:[{text:async()=>JSON.stringify(r)}]}});}};
}
test('multiple endpoints, reassignment, removal and undo',()=>{
  const {controls,tap,save}=editor();
  tap('start',0);tap('start',1);tap('finish',2);
  assert.deepEqual(save(),{wall_id:'wall-a',hold_ids:[1,2,3],start_ids:[1,2],finish_ids:[3],manual:[]});
  tap('finish',1);assert.deepEqual(save().start_ids,[1]);
  tap('route',2);assert.deepEqual(save().finish_ids,[2]);
  controls['#route'].onchange();assert.deepEqual(save().hold_ids,[1,2]);
  controls['#undo'].onclick();assert.deepEqual(save().finish_ids,[2]);
});
test('manual hold survives export and import, wrong wall is rejected',async()=>{
  const {controls,save}=editor();
  controls['#mode'].value='add';
  controls.svg.onclick({clientX:10,clientY:20});
  controls.svg.onclick({clientX:30,clientY:40});
  const route=save();
  assert.deepEqual(route.manual,[{id:4,polygon:[[10,20],[30,20],[30,40],[10,40]]}]);
  const second=editor();
  await second.load(route);
  assert.deepEqual(second.save(),route);
  await second.load({...route,wall_id:'different'});
  assert.match(second.controls['#hint'].textContent,/this wall/);
  assert.deepEqual(second.save(),route);
  controls['#undo'].onclick();assert.deepEqual(save().manual,[]);
});
