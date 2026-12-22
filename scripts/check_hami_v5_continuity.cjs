const {chromium}=require('playwright'),fs=require('node:fs'),assert=require('node:assert/strict');
const directory=process.env.HAMI_V5_BROWSER_DIR||'results/hami_v5/acceptance';
fs.mkdirSync(directory,{recursive:true});
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE_PATH,args:process.env.HAMI_BROWSER_NATIVE?['--ignore-gpu-blocklist','--enable-gpu','--enable-webgl','--use-gl=angle','--use-angle=vulkan','--enable-features=Vulkan','--use-vulkan=native','--disable-vulkan-surface']:['--use-angle=swiftshader','--enable-webgl','--enable-unsafe-swiftshader']});
 const url=(process.env.HAMI_V5_URL||'http://localhost:8766/').replace(/\/$/,'')+'/',api=url+'api/v5';
 const get=async p=>(await (await fetch(api+p)).json());
 let marks=[],errors=[];
 try{
 const page=await browser.newPage({viewport:{width:1440,height:950}});
 page.on('pageerror',e=>errors.push(e.message));page.setDefaultTimeout(22000);
 await page.goto(url);await page.waitForFunction(()=>document.querySelector('#field-canvas').dataset.renderer);
 let one=(await get('/status')).virtual;
 marks.push({stage:'open',...one});
 await page.close();await new Promise(r=>setTimeout(r,6100));
 const replacement=await browser.newPage({viewport:{width:1440,height:950}});
 replacement.on('pageerror',e=>errors.push(e.message));replacement.setDefaultTimeout(22000);
 await replacement.goto(url);await replacement.waitForFunction(()=>document.querySelector('#field-canvas').dataset.renderer);
 let two=(await get('/status')).virtual;
 marks.push({stage:'reopen',...two});assert.equal(one.session,two.session);assert(two.seq-one.seq>=6);
 await replacement.locator('[data-page=cases]').click();await replacement.getByRole('link',{name:/云散前，泵还没跟上/}).click();
 await replacement.waitForFunction(()=>document.querySelector('#case-canvas')?.dataset.renderer);
 await replacement.locator('#case-play').click();
 const before=(await get('/status')).virtual;
 await replacement.locator('#source-button').click();
 await replacement.locator('#toggle-feed').click();
 await replacement.waitForFunction(()=>document.querySelector('#case-live-status')?.textContent.includes('中断'));
 let pause=(await get('/current'));assert.equal(pause.assessment.state,'invalid');assert.equal(pause.quality,'missing');
 await replacement.waitForTimeout(2500);
 assert.equal((await get('/current')).seq,pause.seq);
 await replacement.locator('#toggle-feed').click();
 await replacement.waitForFunction(()=>document.querySelector('#case-live-status')?.textContent.includes('持续采样'));
 await replacement.locator('#drawer-close').click();
 assert((await replacement.locator('#case-time').innerText()).includes('归档帧'));
 await replacement.getByRole('link',{name:'返回当前监视'}).click();
 await replacement.waitForFunction(()=>HamiApp.frame?.quality==='good'&&HamiApp.visual?.raw?.kind==='current');
 const recovered=(await get('/status')).virtual;
 assert(recovered.seq>before.seq);
 marks.push({stage:'case_pause_recover',before:before.seq,paused:pause.seq,after:recovered.seq});
 await replacement.locator('[data-page=config]').click();
 const prior=new Set((await get('/actions')).batches.map(x=>x.id));
 await replacement.locator('#test-feedback').click();
 let action=null;
 for(let i=0;i<90&&!action;i++){
  const batches=(await get('/actions')).batches;
  action=batches.find(x=>!prior.has(x.id)&&x.counts.missing&&x.counts.rejected);
  if(!action)await replacement.waitForTimeout(500);
 }
 assert(action,'虚拟反馈任务未在限定时间内出现');
 const shortId=action.id.replace(/^VT-[a-z0-9]+-/,'虚拟 ');
 await replacement.locator('#action-body tr').filter({hasText:shortId}).locator('button').click();
 await replacement.locator('#action-detail').getByText('缺回执',{exact:true}).waitFor({timeout:12000});
 assert((await replacement.locator('#action-detail').innerText()).includes('拒动'));
 assert(action&&!action.complete);assert.equal(action.counts.request,12);assert.equal(action.counts.ack,10);assert.equal(action.counts.position,9);
 marks.push({stage:'missing_ack_and_rejected',counts:action.counts,complete:action.complete});
 await replacement.screenshot({path:directory+'/v5-actions.png',fullPage:true});
 await replacement.locator('#source-button').click();
 await replacement.getByRole('button',{name:/只读汇总/}).click();
 await replacement.locator('[data-page=monitor]').click();
 await replacement.waitForFunction(()=>HamiApp.frame?.source==='file');
 await replacement.waitForFunction(()=>document.querySelector('#assessment')?.innerText.includes('当前无法评估'),null,{timeout:8000});
 assert((await replacement.locator('#assessment').innerText()).includes('当前无法评估'));
 await replacement.screenshot({path:directory+'/v5-file.png',fullPage:true});
 const out={marks,errors,at:new Date().toISOString()};console.log(JSON.stringify(out,null,2));
 fs.writeFileSync(directory+'/continuity-browser.json',JSON.stringify(out,null,2)+'\n');
 assert.deepEqual(errors,[])
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
