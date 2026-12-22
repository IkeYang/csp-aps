'use strict';
// Desktop/mobile usability smoke, full case catalogue and sealed live capture.
const {chromium}=require('playwright');
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');

(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE_PATH,
  args:process.env.HAMI_BROWSER_NATIVE?['--ignore-gpu-blocklist','--enable-gpu','--enable-webgl','--use-gl=angle','--use-angle=vulkan','--enable-features=Vulkan','--use-vulkan=native','--disable-vulkan-surface']:['--use-angle=swiftshader','--enable-webgl','--enable-unsafe-swiftshader']});
 const url=(process.env.HAMI_V5_URL||'http://localhost:8770/').replace(/\/$/,'')+'/',api=url+'api/v5';
 const get=async p=>{
  const r=await fetch(api+p);assert(r.ok,p+' '+r.status);return r.json()
 };
 const out=process.env.HAMI_V5_BROWSER_DIR||'results/hami_v5/acceptance/product-browser';
 fs.mkdirSync(out,{recursive:true});
 const errors=[],results={desktop:{},mobile:{},cases:[],capture:{},errors};
 const newPage=async settings=>{
  const page=await browser.newPage(settings);
  page.on('pageerror',e=>errors.push(String(e)));
  page.setDefaultTimeout(17000);return page
 };
 const awaitMonitor=async page=>{
  await page.waitForFunction(()=>HamiApp.frame?.quality==='good'&&document.querySelector('#field-canvas')?.dataset.renderer);
  await page.waitForFunction(()=>HamiApp.frame?.assessment?.state&&document.querySelectorAll('#metrics .m-value').length===4);
 };
 const geometry=page=>page.evaluate(()=>{
  const box=id=>{const a=document.getElementById(id).getBoundingClientRect();return [a.top,a.bottom].map(Math.round)};
  return {width:window.innerWidth,scrollWidth:document.documentElement.scrollWidth,height:window.innerHeight,
    scene:box('stage'),salt:box('salt-branches'),assessment:box('assessment'),glance:box('mobile-basis')};
 });
 try{
  const desktop=await newPage({viewport:{width:1440,height:900}});
  await desktop.goto(url);await awaitMonitor(desktop);
  results.desktop=await geometry(desktop);
  assert(results.desktop.scrollWidth<=1440);assert(results.desktop.salt[0]<900);
  assert((await desktop.locator('#source-button').innerText()).includes('虚拟实时'));
  await desktop.screenshot({path:path.join(out,'monitor-desktop.png')});
  await desktop.locator('#camera').selectOption('overhead');
  await desktop.waitForFunction(()=>HamiApp.viewer?.options.sectors===true);
  await desktop.locator('#camera').selectOption('hero');
  await desktop.waitForFunction(()=>HamiApp.viewer?.options.sectors===false);
  results.overheadSectorOverlay=true;
  await desktop.locator('#basis-button').click();await desktop.locator('#drawer-title').getByText('APS 研判依据').waitFor();
  await desktop.locator('#drawer-close').click();
  await desktop.locator('#hotspot-button').click();
  await desktop.locator('#pick-details').getByText(/贡献镜/).first().waitFor();
  const profile=desktop.getByRole('button',{name:/横向/});
  await profile.click();await desktop.locator('#drawer-title').getByText(/横向/).waitFor();
  await desktop.screenshot({path:path.join(out,'receiver-profile.png')});
  await desktop.locator('#drawer-close').click();

  const catalog=(await get('/cases')).cases;
  assert.equal(catalog.length,9);assert.equal(catalog.reduce((a,c)=>a+c.steps.length,0),24);
  await desktop.locator('[data-page=cases]').click();await desktop.locator('a.case-tile').first().waitFor();
  assert.equal(await desktop.locator('a.case-tile').count(),9);
  for(const item of catalog){
   await desktop.evaluate(id=>{location.hash='#cases/'+id},item.id);
   await desktop.getByRole('heading',{name:item.title,exact:true}).waitFor();
   const steps=desktop.locator('#case-steps [data-step]');
   assert.equal(await steps.count(),item.steps.length);
   if(item.run)await desktop.waitForFunction(()=>!!document.querySelector('#case-canvas')?.dataset.renderer);
   for(const [i,s] of item.steps.entries()){
    await steps.nth(i).click();
    await desktop.locator('#case-steps').getByRole('heading',{name:s.title,exact:true}).waitFor();
    if(item.id==='B'&&i===2){
     const audit=await get('/cases/B/frame?time=112&branch=aps');
     assert.equal(audit.point.position.cell,43032);
     assert(Math.abs(audit.point.margin-126.174489)<.001);
     await desktop.locator('#case-split').click();
     await desktop.locator('#case-audit').getByText('慢泵原热点', {exact:false}).waitFor();
     await desktop.waitForFunction(()=>document.querySelectorAll('#case-audit tbody tr').length===2);
     const rows=desktop.locator('#case-audit tbody tr');
     assert.equal(await rows.count(),2);
     const text=await desktop.locator('#case-audit').innerText();
     assert(text.includes('126.174')&&text.includes('-1.857'));
     results.denseCell={id:audit.id,cell:audit.point.position.cell,margin:audit.point.margin,
      holdMargin:(await get('/cases/B/frame?time=112&branch=hold')).point.margin};
     await desktop.screenshot({path:path.join(out,'case-dense-cell-112s.png')});
    }
   }
   if(item.id==='B')await desktop.waitForFunction(()=>document.querySelector('#case-canvas2')?.dataset.renderer);
   results.cases.push({id:item.id,steps:item.steps.length,replay:Boolean(item.run)});
  }
  const phone=await newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
  await phone.goto(url);await awaitMonitor(phone);
  results.mobile=await geometry(phone);
  assert(results.mobile.scrollWidth<=390);
  assert(results.mobile.glance[0]<results.mobile.scene[0]&&results.mobile.glance[1]<844);
  await phone.screenshot({path:path.join(out,'monitor-phone.png')});
  await phone.locator('#mobile-basis').tap();await phone.locator('#drawer-title').getByText('APS 研判依据').waitFor();
  await phone.close();

  const window0=(await get('/clips')).window;
  assert(window0.length>=20);
  await desktop.locator('[data-page=render]').click();
  const captureForm=desktop.locator('#capture-form');
  await captureForm.locator('input[name=duration]').fill('12');
  await captureForm.locator('input[name=back]').fill('3');
  await captureForm.getByRole('button',{name:/封存并预览/}).click();
  await desktop.waitForFunction(()=>location.hash.startsWith('#render/V5C-')&&document.querySelector('#clip-canvas')?.dataset.renderer);
  const id=(await desktop.evaluate(()=>location.hash)).split('/')[1],clip=await get('/clips/'+id);
  const tail=await get('/clips/'+id+'/frame?time=12');
  await desktop.locator('#clip-time').fill('12');
  await desktop.waitForFunction(seq=>document.querySelector('#clip-clock')?.textContent.includes('#'+seq),tail.seq);
  await desktop.locator('#keep-camera').click();
  assert((await desktop.locator('#camera-count').innerText()).includes('1 个'));
  await desktop.screenshot({path:path.join(out,'render-clip.png'),fullPage:true});
  await desktop.locator('[data-page=monitor]').click();await awaitMonitor(desktop);
  const window1=(await get('/clips')).window;
  assert(window1.last.seq>clip.lastSeq&&window1.session===clip.session);
  results.capture={id,firstSeq:clip.firstSeq,lastSeq:clip.lastSeq,tail:tail.id,runtime:window1.last.seq,
                   session:clip.session,sha:clip.sha};
  assert.deepEqual(errors,[]);
 }finally{
  fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(results,null,2)+'\n');
  await browser.close();
 }
 console.log(JSON.stringify(results,null,2));
})().catch(e=>{console.error(e);process.exitCode=1});
