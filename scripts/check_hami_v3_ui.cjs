/** Browser acceptance for the local V3 server. Runs real jobs. No plant connection. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const root=path.resolve(process.env.HAMI_V3_OUT||'results/hami_v3');
const dest=path.join(root,'validation');
const port=Number(process.argv[2]||8765);
const base='http://127.0.0.1:'+port;
const notice='模拟 AFD，仅用于研究，未经哈密厂方核准';
const checks=[], errors=[];
async function main(){
  fs.mkdirSync(dest,{recursive:true});
  const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE_PATH||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:940},locale:'zh-CN',acceptDownloads:true});
  page.setDefaultTimeout(90000);
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{
    if(![base,'blob:'+base,'data:','file:'].some(prefix=>r.url().startsWith(prefix)))errors.push('external '+r.url());
  });
  const loc=s=>page.locator(s);
  async function ready(){await page.waitForSelector('#go:enabled');}
  async function dualCsv(button){
    const [file]=await Promise.all([page.waitForEvent('download'),button.click()]);
    assert.equal(await file.failure(),null);
    const lines=fs.readFileSync(await file.path(),'utf8').trim().split(/\r?\n/);
    const left=lines[0].split(',').indexOf('left');
    assert.deepEqual(lines.slice(1).map(line=>Number(line.split(',')[left])),[-5,45]);
    for(const line of lines.slice(1))assert.ok(line.includes('S3-P1') && line.includes(notice));
  }
  async function inspectEvent(){
    for(const name of ['云散前','云散起始','首批生效','最高利用率','A 路峰温','B 路峰温','窗口结束']){
      const btn=loc('#jumps button').filter({hasText:name});
      assert.equal(await btn.count(),1,name);
      await btn.click();
      assert.equal(await loc('#seek').inputValue(),await btn.getAttribute('data-idx'));
    }
    await loc('#jumps button').filter({hasText:'最高利用率'}).click();
    assert.equal(await loc('#focus button').count(),3);
    for(const btn of await loc('#focus button').all()){
      const panel=(await btn.locator('b').innerText()).split(' ')[0];
      await btn.click();
      assert.ok((await loc('#selected').innerText()).startsWith(panel+' · '));
    }
  }
  async function setPreset(code,expected){
    await loc('[data-code="'+code+'"]').click();
    await ready();
    assert.ok((await loc('#desc').innerText()).includes(code));
    assert.equal(await loc('#values b').nth(1).innerText(),Number(expected).toFixed(3));
  }
  async function run(code,label){
    const previous=await loc('#runID').innerText();
    await ready();
    await loc('#go').click();
    await page.waitForFunction(previous=>{
      const current=document.querySelector('#runID').innerText;
      return current && current!==previous;
    },previous,{timeout:240000});
    const id=(await loc('#runID').innerText()).split('　')[0];
    const item=path.join(root,'runs',id.slice(0,-4),id);
    const summary=JSON.parse(fs.readFileSync(path.join(item,'summary.json'),'utf8'));
    assert.equal(summary.scenario,code);
    assert.ok((await loc('#resultHead').innerText()).includes(code));
    assert.ok((await loc('#twopoint').textContent()).includes('-5'));
    assert.ok((await loc('#twopoint').textContent()).includes('45'));
    assert.equal(await loc('#layers button').count(),5);
    assert.ok((await loc('.notice').innerText()).includes(notice));
    for(const btn of await loc('#layers button').all())await btn.click();
    await loc('#map').click({position:{x:80,y:92}});
    assert.match(await loc('#selected').innerText(),/工作线.*复核线.*主要来源/);
    checks.push({label,id,scenario:code,mode:summary.mode,scenario_id:summary.scenario_id,
      plan:summary.plan_id,mask:summary.mask_id,power:summary.power_mw,count:summary.online,
      feasible:summary.feasible,initial:summary.initial,reason:summary.reason,reference:summary.reference,
      event_init:summary.event_status?.initial_id,initial_over:summary.event_status?.initial_over});
    console.log(label,id,summary.scenario,summary.power_mw,summary.reason);
    return checks.at(-1);
  }
  try{
    await page.goto(base+'/afd');
    await ready();
    assert.equal(await loc('#presets button').count(),6);
    assert.equal(await loc('[data-code="S3-P0"]').getAttribute('aria-pressed'),'true');
    assert.deepEqual(await loc('#values b').allInnerTexts(),['50.0%','1000.000','938.000','950.000']);
    assert.deepEqual(await loc('#circuit button').allInnerTexts(),[
      'E1','E2','E3','E4','W5','W6','W7','W8','W1','W2','W3','W4','E5','E6','E7','E8']);
    await setPreset('S1-P3',735);
    await loc('#advanced summary').click();
    await loc('#scope').selectOption('E1');
    await ready();
    assert.deepEqual(await loc('#circuit .applied').allInnerTexts(),['E1']);
    await loc('#circuit button').filter({hasText:'W1'}).click();
    await ready();
    assert.match(await loc('#panelHint').innerText(),/B 路.*背景 S3-P0/);
    assert.equal(await loc('#values b').nth(1).innerText(),'1000.000');
    await loc('#circuit button').filter({hasText:'E1'}).click();
    await ready();
    assert.equal(await loc('#values b').nth(1).innerText(),'735.000');
    await loc('#source').selectOption('csv');
    await loc('#upload').setInputFiles({name:'missing-top.csv',mimeType:'text/csv',
      buffer:Buffer.from('panel,u,value,unit,type\nE1,0,900,kW/m2,absolute\n')});
    await loc('#feedback').filter({hasText:'缺少屏底或屏顶'}).waitFor();
    assert.ok(await loc('#go').isDisabled());
    await loc('#upload').setInputFiles('cases/hami_v3/profile_example.csv');
    await ready();
    assert.equal(await loc('#values b').nth(1).innerText(),'1000.000');
    page.once('dialog',d=>d.accept('验收 E1 绝对值'));
    await loc('#save').click();
    await ready();
    await loc('#reset').click();
    await loc('#custom').selectOption({label:'验收 E1 绝对值'});
    await ready();
    assert.match(await loc('#desc').innerText(),/CSV.*absolute.*E1/);
    await loc('#advanced summary').click();
    await setPreset('S3-P0',1000);
    const first=await run('S3-P0','prototype');
    await setPreset('S1-P3',735);
    assert.ok(await loc('#change').isVisible());
    assert.ok((await loc('#resultHead').innerText()).includes('S3-P0'));
    const strict=await run('S1-P3','strict');
    assert.notEqual(strict.mask,first.mask);
    const dl=page.waitForEvent('download');
    await loc('#exports a[href$="mirrors.csv"]').click();
    const file=await dl;
    assert.equal((await file.failure()),null);
    const csv=fs.readFileSync(await file.path(),'utf8');
    assert.ok(csv.includes(strict.scenario_id)&&csv.includes(strict.id));
    assert.equal(csv.trim().split('\n').length,14501);
    await dualCsv(loc('#exports a[href$="dual_check.csv"]'));
    await setPreset('S5-P3',1365);
    await run('S5-P3','wide');
    await loc('#runlist tr').filter({hasText:first.id}).locator('button').click();
    await page.waitForFunction(id=>document.querySelector('#runID').textContent.startsWith(id),first.id);
    await ready();
    assert.equal(await loc('#values b').nth(1).innerText(),'1000.000');
    await loc('#batch summary').click();
    await loc('#all25').click();
    assert.ok((await loc('#count').innerText()).includes('25'));
    await loc('#batch summary').click();
    await loc('[data-mode=dynamic]').click();
    await setPreset('S3-P0',1000);
    const dyn=await run('S3-P0','dynamic');
    await inspectEvent();
    await setPreset('S1-P3',735);
    const fresh=await run('S1-P3','new_initial');
    assert.notEqual(dyn.event_init,fresh.event_init);
    await loc('#initial').selectOption('fixed_old');
    await loc('#reference').selectOption(dyn.id);
    const stress=await run('S1-P3','pressure');
    assert.equal(stress.event_init,dyn.event_init);
    assert.equal(stress.initial_over,true);
    assert.equal(fresh.initial_over,false);
    assert.equal(stress.reference,dyn.id);
    const offline=path.join(root,'runs',dyn.id.slice(0,-4),dyn.id,'replay.html');
    await page.goto(require('node:url').pathToFileURL(offline).href);
    await loc('#map').waitFor();
    assert.ok((await loc('#resultHead').innerText()).includes('S3-P0'));
    assert.ok((await loc('#runID').innerText()).includes(dyn.id));
    await inspectEvent();
    await dualCsv(loc('#exports button').filter({hasText:'双点验算'}));
    await loc('#seek').fill('3');
    assert.ok((await loc('#cue').innerText()).includes('DNI'));
    assert.ok((await loc('#outcome').innerText()).includes(notice));
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(dest,'browser_cases.json'),JSON.stringify(checks,null,2));
    fs.writeFileSync(path.join(dest,'browser_checks.json'),JSON.stringify({
      passed:true,ids:checks.map(c=>c.id),browser:browser.version(),scenarios:6,combinations:25,
      dirty:true,restored:true,static_export:14500,layers:5,offline:true,narrow_width:390,
      circuit_order:true,local_background:true,invalid_csv:true,custom_reload:true,
      dual_csv_online_offline:true,jumps:7,focus:3,errors},null,2));
    console.log('PASS',checks.length);
  }catch(e){
    await page.screenshot({path:path.join(dest,'browser_failure.png')});
    console.error(e,errors);
    process.exitCode=1;
  }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
