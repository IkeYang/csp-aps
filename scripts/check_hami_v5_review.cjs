'use strict';
// Exercise the real local console. Never start, stop, or mutate an external feed.
const {chromium}=require('playwright');
const assert=require('node:assert/strict'), fs=require('node:fs'),path=require('node:path');
const {createHash}=require('node:crypto');
const url=(process.env.HAMI_V5_URL||'http://127.0.0.1:8766/').replace(/\/$/,'')+'/';
const out=process.env.HAMI_V5_BROWSER_DIR||'results/hami_v5/acceptance/review';
if(!['127.0.0.1','localhost','[::1]'].includes(new URL(url).hostname))throw Error('Only local test servers are supported');
fs.mkdirSync(out,{recursive:true});
const file=name=>path.join(out,name);
const report={errors:[],marks:[]};
const save=()=>fs.writeFileSync(file('review.json'),JSON.stringify(report,null,2)+'\n');
const mark=(step,values={})=>{report.marks.push({step,...values});save();console.log(step)};
async function get(endpoint){
 const r=await fetch(url+'api/v5/'+endpoint);assert(r.ok,endpoint+' '+r.status);return r.json()
}
const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function run(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE_PATH,
  args:process.env.HAMI_BROWSER_NATIVE?['--ignore-gpu-blocklist','--enable-gpu','--enable-webgl','--use-gl=angle','--use-angle=vulkan','--enable-features=Vulkan','--use-vulkan=native','--disable-vulkan-surface']:['--use-angle=swiftshader','--enable-webgl','--enable-unsafe-swiftshader']});
 const p=await browser.newPage({viewport:{width:1440,height:900}});
 p.setDefaultTimeout(16000);
 p.on('pageerror',err=>report.errors.push(err.stack||String(err)));
 const find=sel=>p.locator(sel),click=sel=>find(sel).click(),val=sel=>find(sel).innerText();
 const shot=name=>p.screenshot({path:file(name+'.png'),animations:'disabled'});
 const scrollTop=()=>p.evaluate(()=>window.scrollTo(0,0));
 const chosen=async()=>JSON.parse(await find('#case-pick').getAttribute('data-selection'));
 const download=async(selector,name)=>{
  const [f]=await Promise.all([p.waitForEvent('download'),click(selector)]);await f.saveAs(file(name));
  return fs.readFileSync(file(name));
 };
 const waitPair=async(t=112,branch='aps',against='hold',fixed=t)=>{
  await p.waitForFunction(([t,b,a,h])=>{
   const g=id=>document.getElementById(id);
   const l=g('pair-left')?.dataset,r=g('pair-right')?.dataset;
   return l?.branch===a&&r?.branch===b&&+r.time===t&&+l.time===h&&!g('case-content').hasAttribute('aria-busy')
  },[t,branch,against,fixed])
 };
 try{
  await p.goto(url);await p.waitForFunction(()=>HamiApp.visual?.s.kks.length&&HamiApp.frame?.quality==='good');
  const dataset=(await get('status')).dataset;report.dataset=dataset;
  const vectors=await p.evaluate(()=>{
   const C=HamiScene.core,fn=(fd,afd,check=.95,mask,flags)=>{
    const f={fd,afd,flags,validMask:mask,s:{grid:[1,fd.length]},ratio:fd.map((q,i)=>afd[i]>0?q/afd[i]:NaN),margin:fd.map((q,i)=>afd[i]*check-q)};
    return ['fd','margin','ratio','afd','material'].map(layer=>C.extreme(f,layer).index)
   };
   return [fn([900,700],[1000,700]),fn([900,98],[1000,100],.9),fn([1,1],[1,1],.75,[0,0]),
    fn([90,1],[100,0],.83,[1,1],[0,1]),fn([0,2],[0,2],.85,[0,1],[1,0]),C.color('margin',0)]
  });
  assert.deepEqual(vectors,[[0,1,1,1,null],[0,1,1,1,null],[null,null,null,null,null],[1,1,1,1,null],[1,1,1,1,null],[255,201,101]]);
  const separated=await p.evaluate(()=>{
   const f={fd:[955,98],afd:[1000,100],margin:[-5,-3],ratio:[.955,.98],s:{grid:[1,2]}};
   return ['margin','ratio'].map(k=>HamiScene.core.extreme(f,k).index)
  });
  assert.deepEqual(separated,[0,1]);mark('nondefault-reserve-index-zero-and-invalid',{vectors,separated});
  const selections=[];
  for(const name of ['margin','fd','afd','ratio']){
   await find('#layer').selectOption(name);await click('#hotspot-button');
   const r=await p.evaluate(()=>({expected:HamiScene.core.extreme(HamiApp.visual,HamiApp.layer).index,
     layer:HamiApp.layer,pick:HamiApp.pick,frame:HamiApp.visual.raw.id}));
   assert.equal(r.pick.cell,r.expected);assert.equal(r.frame,r.pick.frame);assert.equal(r.layer,name);selections.push(r);
  }
  await click('#pick-follow');const locked=await p.evaluate(()=>HamiApp.pick.cell);
  await find('#layer').selectOption('margin');assert.equal(await p.evaluate(()=>HamiApp.pick.cell),locked);
  await find('#heat-map').press('ArrowRight');
  const [cell,na]=await p.evaluate(()=>[HamiApp.pick.cell,HamiApp.visual.s.grid[1]]);
  assert.equal(cell,locked%na===na-1?locked-na+1:locked+1);
  await click('#all-contributors');assert.match(await val('#drawer'),/其余合计/);await shot('contributions');
  await p.keyboard.press('Escape');await p.waitForFunction(()=>!document.getElementById('drawer').open);
  mark('select-lock-keyboard-contributors',{selections,cell,focus:await p.evaluate(()=>document.activeElement.id)});
  await click('#panel-marks [data-panel="0"]');
  await click('#show-salt-trend');await find('#salt-downstream').waitFor();
  const salt=await val('#panel-history');
  assert.match(salt,/E1 .*W8/s);assert.equal(await find('#panel-history tbody tr').count(),8);
  await shot('live-salt');await p.keyboard.press('Escape');mark('E1-downstream-history',{salt});
  const ev=await get('evidence');
  await click('[data-page=config]');await find('#config-page a[href="#config/evidence"]').first().click();
  await find('#evidence-filter').waitFor();
  assert.equal(await find('#evidence-table tbody tr').count(),ev.rows.length);
  await shot('inputs');await find('#evidence-filter').selectOption({index:1});
  assert((await find('#evidence-table tbody tr').count())<ev.rows.length);
  const csv='panel,u,value,type,unit\n'+ev.panels.flatMap(s=>[0,1].map(u=>s+','+u+',900,absolute,kW/m2\n')).join('');
  const manifest={protocol:'incident-afd/2',area:'receiver_surface',height:'relative_0_1',unit:'kW/m2',temperature:'panel_mean_C',
   flow:'branch_kg_s',interpolation:'panel_linear',tube:'unsupported',lateral:'unsupported',direction:'unsupported',history:'unsupported',
   source:'research',version:'TEST-UI',signedBy:'',alpha:.9,basis:'absorbed',validFrom:'2020-01-01T00:00:00Z',
   validUntil:'2040-01-01T00:00:00Z',temperatureC:[290,565],flowKgS:[100,426.8],sha256:createHash('sha256').update(csv).digest('hex')};
  const form='#afd-preflight ';
  await find(form+'[name=manifest]').setInputFiles({name:'example.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(manifest))});
  await find(form+'[name=csv]').setInputFiles({name:'example.csv',mimeType:'text/csv',buffer:Buffer.from(csv)});
  await find(form+'[name=temperatureC]').fill('300');await find(form+'[name=flowKgS]').fill('420');
  await click(form+'button');await find('#preflight-values tbody tr').first().waitFor();assert.equal(await find('#preflight-values tbody tr').count(),16);
  assert.match(await val('#preflight-values'),/1,000.000/);const compatible=await val('#preflight-note');
  await find(form+'[name=flowKgS]').fill('5');await click(form+'button');
  await p.waitForFunction(()=>document.querySelector('#preflight-note').innerText.includes('不可用'));
  assert.equal(await find('#preflight-values tbody tr').count(),0);
  mark('preflight-read-only',{records:ev.rows.length,compatible,invalid:await val('#preflight-note')});
  await click('#config-page a[href="#day/study"]');await find('#study-form').waitFor();
  if((await get('studies')).items.some(x=>x.id==='baseline')){
   const baseline=await get('studies/baseline');
   await find('#study-static tbody tr').first().waitFor();
   assert.equal(await find('#study-static tr [data-study]').count(),baseline.static.length);
   await scrollTop();await shot('study');
   const scan=find('#study-report details').filter({hasText:'七高度与假设限值扫描'});
   assert.equal(await scan.count(),2);
   await scan.first().locator('summary').click();await scan.first().scrollIntoViewIfNeeded();
   assert.equal(await scan.first().locator('tbody tr').count(),baseline.meta?.E1?.scan?.length||15);
   await shot('study-scan');await scan.first().locator('summary').click();
   for(const [k,v] of Object.entries({panel:'W1',background:'field',mode:'B'}))await find('[data-filter='+k+']').selectOption(v);
   const rows=find('#study-static [data-study]');assert.equal(await rows.count(),3);
   await rows.last().click();await find('#drawer[open]').waitFor();await shot('study-one');
   assert.match(await val('#drawer'),/复核|复算/);await p.keyboard.press('Escape');
   const zip=await download('#study-report a[download]','comparison.zip');assert.equal(zip.toString('ascii',0,2),'PK');
   mark('compare-evidence',{count:baseline.static.length,zip:createHash('sha256').update(zip).digest('hex')})
  }
  if(process.env.HAMI_REVIEW_JOB==='1'){
   await click('#study-form button');await find('[data-cancel]').first().waitFor();await find('[data-cancel]').first().click();
   await p.waitForFunction(()=>document.querySelector('#study-list').textContent.includes('已取消'));mark('background-cancellation')
  }
  await p.goto(url+'#cases/B/112');await waitPair();
  const base=await get('cases/B'),frame=code=>get('cases/B/frame?time=112&side=after&branch='+code);
  const [aps,hold]=await Promise.all([frame('aps'),frame('hold')]);
  const actual=await val('#pair-result');
  if(aps.dense?.valid){
   assert.match(actual,/E1.*W3/);assert.match(await val('#pair-status'),/17 → 0/);
   assert.match(await val('#pair-left'),/-1\.857/);assert.match(await val('#pair-right'),/\+126\.174/);
   assert.match(await val('#pair-right'),/\+11\.348/);
  }
  await scrollTop();await shot('case-112');const pair=await download('#pair-export','pair.csv');
  assert.equal(pair.toString().trim().split('\n').length,3);mark('same-point',{actual,origin:await val('#pair-origin')});
  await click('#pair-right [data-extreme]');
  let sel=await chosen();assert.equal(sel.side,'right');assert.equal(sel.branch,'aps');assert.equal(sel.frame,aps.id);
  await find('#pair-right canvas').press('ArrowLeft');const next=await chosen();assert.notEqual(next.cell,sel.cell);
  await click('#pair-left [data-index="0"]');sel=await chosen();assert.equal(sel.side,'left');assert.equal(sel.branch,'hold');
  await click('#case-downstream');
  await p.waitForFunction(()=>document.querySelector('#case-trend-legend').innerText.includes('W8'));
  assert.equal(await find('#case-trend-metric').inputValue(),'panelOutlet');
  const history=await val('#case-trend-legend');assert.match(history,/E1/);
  await shot('archive-salt');mark('E1-and-W8',{history,reading:await val('#case-trend-readout')});
  await click('#pair-lock');await waitPair();
  await click('#case-split');await waitPair();await find('#case-canvas2').waitFor();
  const ids=base.geometry.ids,ao=Buffer.from(aps.on,'base64'),ho=Buffer.from(hold.on,'base64');
  const index=ao.findIndex((v,i)=>!v&&ho[i]);
  const mirror=async(i,side,branch)=>{
   await find('#mirror-pane').selectOption(side);await find('#mirror-key').fill(String(ids[i]));await find('#mirror-key').press('Enter');
   const s=await chosen();assert.equal(s.i,i);assert.equal(s.kks,base.geometry.kks[i]);assert.equal(s.side,side);assert.equal(s.branch,branch);
   return {index:i,side,branch,on:(branch==='aps'?ao:ho)[i],readout:await val('#case-pick')}
  };
  const observations=[await mirror(0,'right','aps')];
  if(index>=0){
   observations.push(await mirror(index,'right','aps'));assert.match(observations.at(-1).readout,/未投入/);
   await find('#case-stage').scrollIntoViewIfNeeded();await p.waitForTimeout(600);await shot('right-off');
   await click('#pair-swap');await waitPair(112,'hold','aps');assert.equal(await find('#case-pick').isVisible(),false);
   observations.push(await mirror(index,'right','hold'));assert.match(observations.at(-1).readout,/在投/);
   await find('#case-stage').scrollIntoViewIfNeeded();await p.waitForTimeout(600);await shot('right-on');
   observations.push(await mirror(index,'left','aps'));assert.match(observations.at(-1).readout,/未投入/);
   await click('#pair-swap');await waitPair();
  }else if(aps.dense?.valid)assert.fail('expected a withdrawn mirror');
  mark('mirror-sides-index-zero',{observations});
  await mirror(Math.max(0,index),'right','aps');await click('#pair-next');await waitPair(113,'aps','hold');
  sel=await chosen();assert.equal(sel.side,'right');assert.equal(sel.branch,'aps');assert.equal(sel.requested,113);
  await click('#case-play');await p.waitForTimeout(1750);await click('#case-play');
  await p.waitForFunction(()=>!document.querySelector('#case-content').hasAttribute('aria-busy'));
  sel=await chosen();assert.equal(sel.branch,'aps');assert.equal(sel.side,'right');
  assert.equal(sel.frame,await find('#pair-right').getAttribute('data-id'));mark('play-pause-preserves-frame',{requested:sel.requested,actual:sel.actual});
  if(await find('#pair-cloud').count()){
   await click('#pair-cloud');await waitPair(112,'aps','aps',104);await scrollTop();await shot('pinned');
   await click('#pair-swap');await waitPair(104,'aps','aps',112);await click('#pair-swap');await waitPair(112,'aps','aps',104);
   await click('#same-clock');await waitPair();mark('before-after-swapped')
  }else{await p.reload();await waitPair()}
  // Hold a real response without editing its contents. A new request must win.
  let delayed=false;
  await p.route('**/api/v5/cases/B/frame?**',async r=>{
   if(new URL(r.request().url()).searchParams.get('time')==='113'){
    delayed=true;const res=await r.fetch();await pause(1700);await r.fulfill({response:res}).catch(()=>{});
   }else await r.continue()
  });
  await click('#pair-next');await p.waitForTimeout(125);await click('#pair-next');await waitPair(114);
  await p.waitForTimeout(1900);await waitPair(114);assert(delayed);mark('late-previous-response-discarded');
  await p.unroute('**/api/v5/cases/B/frame?**');
  await p.route('**/api/v5/cases/B/frame?**',r=>new URL(r.request().url()).searchParams.get('branch')==='hold'?r.abort():r.continue());
  await click('#pair-next');await p.waitForFunction(()=>document.querySelector('#pair-result').innerText.includes('不可比'));
  assert(await find('#pair-export').isDisabled());assert.equal(await find('#pair-left').getAttribute('data-id'),'');
  await scrollTop();await shot('archive-unavailable');await p.unroute('**/api/v5/cases/B/frame?**');
  await click('#pair-prev');await waitPair(114);mark('missing-archive-clears-and-recovers');
  await p.reload();await waitPair();await click('#cases-page a[href="#monitor"]');await p.waitForFunction(()=>HamiApp.visual?.raw.kind==='current');
  await p.goBack();await waitPair();await p.goForward();await p.waitForFunction(()=>HamiApp.visual?.raw.kind==='current');
  mark('history-and-reload');
  assert.deepEqual(report.errors,[]);report.pass=true
 }catch(err){
  report.failed=String(err);report.page=await p.locator('body').innerText().then(s=>s.slice(0,2400)).catch(()=>null);
  await shot('failed').catch(()=>{});throw err
 }finally{save();await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});

