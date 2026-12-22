const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
 const browser=await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_EXECUTABLE_PATH});
 try{
  const errors=[];
  const page=await browser.newPage({viewport:{width:1440,height:950}, offline:true});
  page.on('pageerror', e=>errors.push(e.message));
  const ref=pathToFileURL('/mnt/data/YLX/APS/哈密一期-孪生值班台.html').href;
  const out=process.cwd()+'/results/hami_v5/acceptance';
  await page.goto(ref);
  await page.locator('#predict').waitFor();
  assert.match(await page.locator('#predict').innerText(),/建议保持/);
  await page.screenshot({path:out+'/prototype-desktop.png',fullPage:true});
  await page.getByText('查看依据',{exact:true}).click();
  assert(await page.locator('#drawer').isVisible());
  if(await page.locator("#close").isVisible()) await page.locator('#close').click();
  await page.locator('#nav').getByText('动作追踪').click();
  assert((await page.locator('#log').innerText()).length>20);
  await page.locator('#nav').getByText('案例中心').click();
  assert.equal(await page.locator('#cards .card').count(),9);
  const visited=await page.evaluate(()=>{
    let n=0;
    for(let i=0;i<cases.length;i++) for(let j=0;j<cases[i].steps.length;j++){lesson(i,j);n++;}
    lesson(0,2);return n;
  });
  assert.equal(visited,24);
  await page.locator('#source').click();
  await page.getByRole('button',{name:'模拟断流'}).click();
  if(await page.locator("#close").isVisible()) await page.locator('#close').click();
  assert.match(await page.locator('#strip').innerText(),/监视后台/);
  await page.locator('#nav').getByText('运行监视').click();
  assert.match(await page.locator('#predict').innerText(),/无法评估/);
  await page.locator('#source').click();
  await page.getByRole('button',{name:'恢复虚拟流',exact:true}).last().click();
  if(await page.locator("#close").isVisible()) await page.locator('#close').click();
  assert.match(await page.locator('#predict').innerText(),/建议保持/);
  const narrow=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:1,isMobile:true,hasTouch:true,offline:true});
  await narrow.goto(ref);
  await narrow.screenshot({path:out+'/prototype-mobile.png',fullPage:true});
  console.log(JSON.stringify({cases:9,steps:visited,desktop:[1440,950],mobile:[390,844],pageErrors:errors,
   mobileOverflow:await narrow.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth)},null,2));
  assert.deepEqual(errors,[]);
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exit(1)});
