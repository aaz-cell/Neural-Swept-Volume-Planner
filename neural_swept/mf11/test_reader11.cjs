// Local integration test. Only run this on output from the trusted reader11.py.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {JSDOM} = require("jsdom");
const filename = process.argv[2];
const page = new JSDOM(fs.readFileSync(filename,"utf8"), {
  runScripts: "dangerously", // Trusted generated script; no loading of external resources.
  url: "https://localhost.invalid/",
});
const win = page.window;
const get = id => win.document.getElementById(id);
const tests = JSON.parse(get("db").textContent).tests;
const select = (id,k) => {
  const el=get(id);
  el.value=String(k);
  assert.equal(el.value,String(k));
  el.dispatchEvent(new win.Event("change"));
};
function checkSummary(t,active=t.data){
  assert.equal(get("banner").hidden,true);
  const arms = ["armA","armB"].map(x=>5+t.methods.indexOf(get(x).value));
  assert.ok(arms.every(x=>x>=5));
  const success=arms.map(k=>active.filter(r=>r[k][0]===1).length);
  const both=active.filter(r=>r[arms[0]][0]*r[arms[1]][0]).length;
  const text=get("scores").textContent;
  success.forEach(n=>assert.ok(text.includes(n+" / "+active.length+" 通过")));
  assert.ok(text.includes("仅 A 成功 "+(success[0]-both)));
  assert.ok(text.includes("仅 B 成功 "+(success[1]-both)));
  assert.ok(text.includes("共同成功 "+both));
  assert.equal(get("cost").rows.length,3);
  for(let j=0;j<2;j++){
    const avg=active.reduce((a,r)=>a+r[arms[j]][2],0)/active.length;
    assert.ok(Math.abs(avg-Number(get('cost').rows[j+1].cells[1].textContent))<0.005001);
  }
  assert.ok(!text.includes('NaN'));
}
for(let i=0;i<tests.length;++i) {
  const t=tests[i];
  select("protocol",i);
  assert.equal(get("armA").value,t.default[0]);
  checkSummary(t);
  get("swap").click();
  checkSummary(t);
  select("armB",t.methods[0]);
  checkSummary(t);
  const r=t.data[0];
  select("dataset",r[1]);
  checkSummary(t,t.data.filter(x=>x[1]===r[1]));
  select("map",r[2]);
  select("body",r[3]);
  checkSummary(t,t.data.filter(x=>x[1]===r[1]&&x[2]===r[2]&&x[3]===r[3]));
  get("all").click();
  checkSummary(t);
  if(r[4]){
    select("ledger",r[4]);
    checkSummary(t,t.data.filter(x=>x[4]===r[4]));
    get("all").click();
  }
  select("verdict","");
  assert.equal(get("prev").disabled,true);
  get("next").click();
  assert.match(get("count").textContent,/^11–/);
  get("prev").click();
  get("search").value=r[0];
  get("search").dispatchEvent(new win.Event("input"));
  assert.ok(get("tasktable").textContent.includes(r[0]));
  get("search").value="</script><img>";
  get("search").dispatchEvent(new win.Event("input"));
  assert.equal(get("extract").disabled,true);
}
const diagnosis=JSON.parse(get("db").textContent).history;
if(diagnosis){
  const t=tests[0];
  assert.equal(t.tag,"jointcover_original");
  select("protocol",0);
  assert.equal(get("diagnosis").hidden,false);
  for (const code of ["verified","interior","knot"]){
    select("inputStatus",code);
    const expected=t.data.filter(r=>diagnosis.rows[r[0]][0]===code);
    checkSummary(t,expected);
    if(code==="verified")assert.ok(get("witnessed").textContent.includes("A 0　B 0"));
    get("all").click();
  }
  select("legacyStatus","interior");
  checkSummary(t,t.data.filter(r=>diagnosis.rows[r[0]][1]==="interior"));
  select("protocol",tests.findIndex(x=>x.tag==="maps2_window_fresh"));
  assert.equal(get("diagnosis").hidden,true);
}
let clips=0;
for(let j=0;j<12;j++){
  select("casepick",j);
  assert.ok(get("track").getAttribute("src").startsWith("data:image/png;base64,"));
  if(!get("play").hidden){
    ++clips;
    get("play").click();
    assert.ok(get("track").getAttribute("src").startsWith("data:image/gif;base64,"));
    get("play").click();
  }
}
assert.equal(clips,4);
assert.equal(win.document.querySelectorAll('script[src],iframe,link').length,0);
console.log(filename,tests.length,"cohorts, 12 cases, 4 clips, controls, denominators and means OK");
win.close();
