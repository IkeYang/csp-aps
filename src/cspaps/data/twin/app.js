'use strict';
const $=id=>document.getElementById(id),all=(css,el=document)=>[...el.querySelectorAll(css)];
const escapeHTML=x=>String(x??'—').replace(/[<>&"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const esc=escapeHTML,fmt=(x,n=2)=>x==null||!Number.isFinite(+x)?'—':Number(x).toFixed(n),int=x=>x==null?'—':Number(x).toLocaleString('zh-CN',{maximumFractionDigits:0});
const pct=(x,n=1)=>x==null?'—':fmt(+x*100,n)+'%',signed=(x,n=2)=>x==null?'—':(x>0?'+':'')+fmt(x,n);
const set=(id,x)=>$(id).textContent=x??'—',html=(id,x)=>$(id).innerHTML=x,show=(id,b=true)=>$(id).hidden=!b;
const option=(v,label)=>`<option value="${esc(v)}">${esc(label)}</option>`;
const options=(id,map,selected)=>{html(id,Object.entries(map).map(([v,label])=>option(v,label)).join(''));if(selected!=null)$(id).value=selected};
const clone=x=>JSON.parse(JSON.stringify(x)),wait=ms=>new Promise(r=>setTimeout(r,ms));
const glyphs={
 cube:'M12 2 21 7v10l-9 5-9-5V7l9-5Zm0 20V12m9-5-9 5-9-5',calendar:'M4 5h16v16H4zM8 3v4m8-4v4M4 10h16M8 14h1m3 0h1m3 0h1M8 17h1m3 0h1',
 compare:'M4 20V10h4v10zm6 0V4h4v16zm6 0V7h4v13z',film:'M3 4h18v16H3zM7 4v16m10-16v16M3 9h4m10 0h4M3 15h4m10 0h4M7 12h10',
 history:'M3 12a9 9 0 1 1 2.64 6.36M3 7v5h5m4-5v5l4 2',save:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 help:'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Zm0-4v-.1M9.5 9a2.5 2.5 0 1 1 3.8 2.14c-1 .63-1.3 1-1.3 2.36',
 sliders:'M4 6h16M4 12h16M4 18h16M8 4v4m8 2v4m-5 2v4',undo:'M5 8V3m0 5h5M5 8a8 8 0 1 1-1 8',
 cloud:'M6 18h12a4.5 4.5 0 0 0 .1-9 6.5 6.5 0 0 0-12.5 1A4 4 0 0 0 6 18Z',
 pump:'M4 18a9 9 0 1 1 16 0ZM12 14l5-6M6 11l1 1m5-7v2',right:'m9 6 6 6-6 6',
 leftPanel:'M3 4h18v16H3zM9 4v16',rightPanel:'M3 4h18v16H3zM15 4v16',
 camera:'M3 7h5l1-2h6l1 2h5v12H3zM12 10a3 3 0 1 0 0 6 3 3 0 0 0 0-6',
 dual:'M3 5h8v14H3zm10 0h8v14h-8z',expand:'m9 3H3v6m12-6h6v6M9 21H3v-6m12 6h6v-6',
 plus:'M12 5v14M5 12h14',minus:'M5 12h14',home:'m3 11 9-8 9 8v9h-7v-6h-4v6H3z',
 rays:'m5 17 14-13M9 20 19 4 3 13m11 7 5-16',sectors:'M12 3v18M3 12h18M5.6 5.6l12.8 12.8M18.4 5.6 5.6 18.4M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0',
 search:'M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13Zm5 12 4.5 4.5',photo:'M4 4h16v16H4zM4 16l5-6 4 5 2-2 5 5M15 8h1',
 pulse:'M2 12h5l3-7 4 14 3-7h5',target:'M12 2v4m0 12v4M2 12h4m12 0h4M19 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0M12 11v2',
 tune:'M4 7h5m5 0h6M4 17h10m5 0h1M9 7a2.5 2.5 0 1 1 5 0 2.5 2.5 0 1 1-5 0m5 10a2.5 2.5 0 1 1 5 0 2.5 2.5 0 1 1-5 0',
 run:'M8 5v14l11-7z',play:'M8 5v14l11-7z',pause:'M8 5v14M16 5v14',prev:'M6 5v14M18 5 9 12l9 7z',next:'M18 5v14M6 5l9 7-9 7z',x:'M5 5l14 14M19 5 5 19'
};
const svg=k=>`<svg viewBox="0 0 24 24" fill="${['run','play','prev','next'].includes(k)?'currentColor':'none'}" stroke="currentColor" stroke-width="${k==='pause'?4:1.65}" stroke-linecap="round" stroke-linejoin="round"><path d="${glyphs[k]}"/></svg>`;
all('[data-icon]').forEach(e=>e.innerHTML=svg(e.dataset.icon));
const T=Twin3D,offline=!!BOOT.offline,defaults=BOOT.defaults,book=BOOT.book;
const pumps={constant:'恒流',fast:'快速响应',normal:'正常响应',slow:'慢速响应',custom:'自定义曲线'};
const cams={'1':'镜场俯瞰','2':'低空穿行','3':'塔区环绕','4':'反射光路','5':'管屏近景','6':'云影跟随','7':'扇区动作','8':'热流特写',free:'自由机位'};
const layers={material:'材质',fd:'FD',afd:'AFD',ratio:'利用率',margin:'余量'},titles={aps:'智能 APS',hold:'原方案保持',conservative:'模拟保守',fixed:'分批原时机'};
const S={s:null,id:null,branch:'aps',sec:0,ix:0,layer:'fd',camera:null,playing:false,rays:true,sectors:false,mirror:null,spot:null,panel:0,dual:false,place:false,busy:false,ticket:0,draft:clone(defaults),ref:null,dirty:false};
const branch=()=>S.s.branches[S.branch],current=()=>branch().frames[S.ix];
const at=(b,t)=>b.frames[T.index(b.frames,t,v=>v.t)];
const decision=()=>{let a=branch().decisions;return a.length&&S.sec>=a[0].issue?a[T.index(a,S.sec,v=>v.issue)]:null};
const labelTime=t=>(t==null?'—':fmt(t,Number.isInteger(t)?0:2)+' s');
function bj(time,t=0){return new Date(Date.parse(time.replace(/\+08:00$/,'Z'))+Math.round(t*1000)).toISOString().slice(11,19)}
function toast(msg,error=false){set('toast',msg);$('toast').className=error?'warn':'';show('toast');clearTimeout(toast.timer);toast.timer=setTimeout(()=>show('toast',false),4500)}
function fail(e){console.error(e);toast(e.message||String(e),true)}
const guard=fn=>async(...args)=>{try{return await fn(...args)}catch(e){fail(e)}};
const on=(id,fn,ev='click')=>$(id).addEventListener(ev,guard(fn));
function modal(title,content,foot='',sub='哈密一期  /  APS 4.0',size=''){
 pause();set('modalTitle',title);set('modalSub',sub);$('drawer').className=size;
 html('content',content);html('drawerFoot',foot);show('drawerFoot',!!foot);show('overlay');$('content').scrollTop=0;$('close').focus()
}
function dismiss(){show('overlay',false);html('content','');html('drawerFoot','');all('nav button').forEach(e=>e.classList.toggle('selected',e.dataset.nav==='live'))}
const button=(id,label,style='secondary')=>`<button id="${id}" class="${style}">${esc(label)}</button>`;
const table=(heads,rows)=>'<div class="tableWrap"><table><thead><tr>'+heads.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+(v??'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const info=rows=>'<div class="readGrid">'+rows.map(([k,v])=>'<div><span>'+esc(k)+'</span><strong>'+esc(v)+'</strong></div>').join('')+'</div>';
const pill=(t,k='good')=>'<span class="'+k+'">'+esc(t)+'</span>';
function download(name,data,type='text/plain;charset=utf-8'){
 const link=document.createElement('a');link.download=name;link.href=URL.createObjectURL(data instanceof Blob?data:new Blob([data],{type}));link.click();setTimeout(()=>URL.revokeObjectURL(link.href),4000)
}
const csv=(name,rows)=>download(name,'\ufeff'+rows.map(row=>row.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n'),'text/csv;charset=utf-8');
async function api(url,data){
 if(offline)throw Error('离线归档不能访问计算服务');
 const r=await fetch('/twin/'+url,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{cache:'no-store'});
 if(!r.ok)throw Error((await r.json().catch(()=>({}))).message||'本地服务请求失败 '+r.status);return r.json()
}
function cover(title,note='',error=false){
 pause();html('cover',(error?'':'<div class="loader"></div>')+'<strong>'+esc(title)+'</strong><small>'+esc(note)+'</small>'+(error&&S.s?button('oldRun','返回已归档的上次结果'):''));
 show('cover');if($('oldRun'))on('oldRun',()=>{show('cover',false);restore();paint()})
}
async function unpack(bin,signature,id,scenario){
 if(typeof DecompressionStream==='undefined'||!crypto.subtle)throw Error('需要支持本机 SHA-256 和 gzip 的浏览器，请用新版 Chrome 或 Edge');
 const bytes=await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
 const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
 if(hash!==signature)throw Error('热图或镜单摘要与归档不一致');
 const s=JSON.parse(new TextDecoder().decode(bytes));
 if(s.id!==id||s.version!==BOOT.version||scenario&&s.scenario.id!==scenario)throw Error('运行编号或限值版本不匹配');
 return T.decode(s)
}
async function load(id,initial=false){
 const ticket=++S.ticket;cover('载入三维镜场','校验运行编号、镜单与限值摘要');
 try{
  let meta=null,bin,sig;
  if(offline){sig=BOOT.offline.sha;bin=T.arr(BOOT.offline.compressed,Uint8Array)}
  else{
   const [m,r]=await Promise.all([api('manifest/'+id),fetch('/twin/scene/'+id,{cache:'no-store'})]);meta=m;sig=m.files['scene.json'];
   if(!r.ok||r.headers.get('X-Run-Id')!==id||m.id!==id||r.headers.get('X-Scene-Sha')!==sig||r.headers.get('X-Scenario-Id')!==m.scenario_id)throw Error('场景响应与本次计算不一致');
   bin=await r.arrayBuffer()
  }
  const s=await unpack(bin,sig,id,meta?.scenario_id);
  const review=verifyRefinement(offline?BOOT.offline.refinement:s.origin==='V4'?await api('refinement/'+id):null,id,sig);
  if(ticket!==S.ticket)return;
  Object.assign(S,{s,id,meta,sig,review,branch:'aps',sec:s.start,ix:0,mirror:null,spot:null,panel:0,ref:null,place:false,cache:null,dual:false});
  S.camera=T.cam('3',T.frame(s,current()));$('camera').value='3';
  const single=s.start===s.end;show('secondary',false);show('syncBar',false);$('stage').classList.remove('dual','placing');
  $('branch').disabled=false;$('viewBoth').classList.remove('selected');
  $('viewBoth').disabled=single||(!s.motion&&!branch().decisions.length);
  set('decisionMore',s.motion?'轨迹详情':'研判详情');
  for(let k of ['seek','prev','next','play','speed'])$(k).disabled=single;
  titles.aps=s.motion?'改瞄轨迹':s.pacing?'分批重排':'智能 APS';titles.fixed=s.motion?'到位切换':'分批原时机';
  options('sync',s.motion?{timing:'改瞄轨迹对照',plan:'原方案与 APS',branches:'双策略回放'}:{forecast:'未来预测',plan:'原方案与 APS',branches:'双策略回放',...(s.pacing?{timing:'分批时机对照'}:{})},s.motion?'timing':'forecast');
  options('against',Object.fromEntries(['hold','conservative','aps','fixed'].filter(k=>s.branches[k]).map(k=>[k,titles[k]])),'hold');
  $('stage').classList.remove('timing');
  options('branch',Object.fromEntries(Object.keys(s.branches).map(k=>[k,s.origin==='V4'?titles[k]:s.branches[k].summary.title])),'aps');
  $('seek').min=s.start;$('seek').max=s.end||1;$('seek').step='any';
  set('total','/ '+labelTime(s.end));set('runID',s.id);$('runID').title=sig;
  show('baseCheck',!!s.static?.checks?.length&&!!(s.static.single||s.static.fixed_from));
  S.fine=null;set('meta',[s.scenario.code,s.scenario.id,s.cfg.time.slice(0,10),s.origin==='V4'?BOOT.weather[s.cfg.weather]+' · '+pumps[s.cfg.pump]:'V3 · '+s.origin,'16 屏 / 2 路'].join('   ·   '));
  if(!offline)window.history.replaceState(null,'','/?run='+encodeURIComponent(id));
  restore();events();show('cover',false);show('inspect',false);show('callout',false);
  go(initial&&s.origin==='V4'&&s.cfg.weather!=='clear'?Math.min(75,s.end):s.start);
 }catch(e){if(ticket===S.ticket)cover('无法载入本次计算',e.message,true);throw e}
}
async function job(kind,data){
 if(S.busy)return;S.busy=true;dismiss();cover('准备本地仿真','输入冻结后将封存一份独立结果');lock(true);
 try{
  const {job}=await api(kind,data);let x;
  do{await wait(600);x=await api('job/'+job);if(x.job!==job)throw Error('任务编号变更');cover(kind==='day'?'正在生成静态日计划':'计算与全场复核',x.message)}while(x.running);
  if(x.failed||x.result!==job)throw Error(x.message||'计算未完成');
  if(kind==='day'){show('cover',false);await dayView(job)}
  else if(kind==='slew'){
    await load(job);if(S.s.motion?.source!==data.id||S.s.motion?.source_sha!==data.sha)throw Error('改瞄轨迹与主事件不匹配');
    Slew.open()
  }
  else if(kind==='timeline'){
    await load(job);if(S.s.pacing?.pace!==data.pace)throw Error('分批时钟已更改');
    showTiming()
  }
  else if(kind==='pace'){
    if(S.id!==data.id||S.sig!==data.sha)throw Error('已切换场景，重排记录保存在原事件下');
    show('cover',false);await ExecutionStudy.open(data.trial,true,job)
  }
  else if(kind==='execute'){
    if(S.id!==data.id||S.sig!==data.sha)throw Error('分批试算已保存在原事件，请重新打开原归档');
    show('cover',false);await ExecutionStudy.open(job)
  }
  else if(kind==='refine'){
    if(S.id!==data.id||S.sig!==data.sha)throw Error('已切换场景，复核结果保留在原归档');
    S.review=verifyRefinement(await api('refinement/'+S.id),S.id,S.sig);show('cover',false);signal();refinementView()
  }
  else await load(job)
 }catch(e){cover('本次无法评估',e.message,true);throw e}
 finally{S.busy=false;lock(false)}
}
function lock(active){
 all('#left select,#left input,#left button').forEach(v=>v.disabled=active||offline&&!['afdMore','advanced','reset','baseCheck'].includes(v.id));
 $('run').disabled=active||offline;
 if(!active&&S.s)AfdStudy.emitter(readCfg());
}

function fill(cfg){
 S.draft={...clone(defaults),...clone(cfg)};const [l,p]=cfg.scenario.split('-');
 $('time').value=cfg.time.replace(/\+08:00$/,'');$('dni').value=cfg.dni;
 options('level',Object.fromEntries(Object.entries(book.severity).map(([v,n])=>[v,v+' · '+n])),l);
 options('profile',Object.fromEntries(Object.entries(book.profiles).map(([v,n])=>[v,v+' '+n])),p);
 let scope=Array.isArray(cfg.scope)?cfg.scope.join('|'):cfg.scope;
 options('scope',{all_panels:'全 16 屏',...Object.fromEntries(BOOT.panels.map(k=>[k,k+' 屏'])),...(scope.includes('|')?{[scope]:scope.replaceAll('|',' + ')}:{})},scope);
 options('weather',BOOT.weather,cfg.weather);options('pump',pumps,cfg.pump);
 for(let k of ['mode','modifier'])$(k).value=cfg[k];
}
function restore(){
 fill(S.s?.cfg||defaults);S.dirty=false;S.ref=null;S.place=false;$('stage').classList.remove('placing');show('callout',false);config();lock(false)
}
function readCfg(){
 let c=clone(S.draft);
 for(let k of ['time','mode','weather','pump','modifier'])c[k]=$(k).value;
 c.dni=+$('dni').value;c.scenario=$('level').value+'-'+$('profile').value;
 let scope=$('scope').value;c.scope=scope.includes('|')?scope.split('|'):scope;
 if(c.pump==='constant'){delete c.pump_period;delete c.pump_phase}
 if(c.pump!=='custom'){[c.pump_delay,c.up,c.down]=BOOT.pumps[c.pump];c.targets=[]}
 return c
}
function config(){
 const c=readCfg(),[l,p]=c.scenario.split('-'),a=c.source==='synthetic'?book.severity[l]:c.mean_kw;
 AfdStudy.emitter(c);
 set('civil',c.time?c.time.replace('T',' ').slice(0,19):'请选择北京时间');
 const mini=$('profileChart'),ctx=mini.getContext('2d'),W=mini.width,H=mini.height;
 ctx.clearRect(0,0,W,H);ctx.strokeStyle='#2e4355';ctx.lineWidth=1;
 for(let j=0;j<5;j++){ctx.beginPath();ctx.moveTo(j*W/4,3);ctx.lineTo(j*W/4,H-3);ctx.stroke()}
 const profile=u=>{let x=2*u-1;return p==='P0'?1:p==='P1'?1+c.beta*x:p==='P2'?1-c.beta*x:p==='P3'?1+c.beta*.5*(1-3*x*x):1-c.beta*.5*(1-3*x*x)};
 if(c.source!=='csv'){
   ctx.beginPath();for(let j=0;j<=W;j++){const v=H/2-(profile(j/W)-1)*H*2.15;j?ctx.lineTo(j,v):ctx.moveTo(j,v)}
   ctx.strokeStyle='#63e1d3';ctx.lineWidth=2.2;ctx.stroke();ctx.lineTo(W,H);ctx.lineTo(0,H);ctx.fillStyle='#56e3db15';ctx.fill()
 }
 set('afdRead',c.source==='csv'?'CSV':fmt(a,0));$('afdMini').title='基础曲线预览 · 横轴为屏底至屏顶，相对高度 0–1';
 all('[data-case]').forEach(e=>e.classList.toggle('selected',!c.guard_inventory&&!c.pump_period&&c.weather==='break'&&!c.boost&&c.pump===BOOT.cases[e.dataset.case].pump&&c.scenario==='S3-P0'&&c.modifier==='flow'&&c.delay===8));
 set('configText',S.s?.motion&&!S.dirty?'改瞄轨迹回放 · 新仿真重算主工况':S.s?.pacing&&!S.dirty?'分批回放 · 新仿真从主工况重新计算':S.s?.static?.fixed_from&&!S.dirty?'固定旧镜单回放 · 重新运行将重算起点':S.ref?'已选日计划 · '+c.time.slice(11,19):S.dirty?'输入已修改 · 运行后更新画面':S.s?.origin&&S.s.origin!=='V4'?'V3 原始归档 · 再运行将按 V4 重算':({E1:'E1',near:'近邻三区',all:'全场可撤'}[c.dispatch]||c.dispatch)+(c.guard_inventory?' 调度 · 多库存复核 · ':' 调度 · 全场复核 · ')+c.dt+' s 步长'+(c.pump_period?' · 泵 '+c.pump_period+' s':''));
 $('configText').classList.toggle('pending',S.dirty);show('notice',S.dirty&&!!S.s);
 if(S.dirty&&S.s)set('notice','当前显示已归档的 '+S.s.scenario.code+' · 新参数尚未计算');
}
function modify(staticChange=false){
 S.dirty=true;if(staticChange)S.ref=null;config()
}
function runNow(){const cfg=readCfg();if(!cfg.time||!cfg.dni)throw Error('请填写北京时间与晴空 DNI');return job('run',{cfg,ref:S.ref})}
function go(t,ix=null){
 if(!S.s)return;const b=branch();
 S.sec=T.clamp(+t,S.s.start,S.s.end);S.ix=ix??T.index(b.frames,S.sec,x=>x.t);
 if(ix!=null)S.sec=b.frames[S.ix].t;paint()
}
function pause(){
 S.playing=false;S.prev=null;html('play','<i>'+svg('play')+'</i>');$('play').title='播放';
 if(S.raf)cancelAnimationFrame(S.raf)
}
function togglePlay(){
 if(S.playing){pause();paint();return}
 if(!S.s||S.s.end===S.s.start)return;
 if(S.sec>=S.s.end)go(S.s.start);S.playing=true;html('play','<i>'+svg('pause')+'</i>');$('play').title='暂停';
 let from=performance.now(),start=S.sec;
 const tick=t=>{
   if(!S.playing)return;
   let time=start+(t-from)*.001*parseFloat($('speed').value);
   if(S.sec>=S.s.end){pause();return}
   if(!S.prev||t-S.prev>29){
     S.prev=t;let i=T.index(branch().frames,time,x=>x.t);
     if(i!==S.ix||time>=S.s.end||S.flying)go(time)
   }
   S.raf=requestAnimationFrame(tick)
 };
 S.raf=requestAnimationFrame(tick)
}
function events(){
 const b=branch(),items=[];
 if(S.s.origin==='V4'&&!['clear','custom'].includes(S.s.cfg.weather))items.push([12,'云影进入']);
 const add=(t,title)=>{if(t!=null&&t>=S.s.start&&t<=S.s.end)items.push([t,title])};
 let first=b.commands[0];if(first){add(first.request,'首批请求');add(first.effective,'首批生效')}
 if(S.s.motion&&S.branch==='aps'){
  items.length=0;
  const [out,back]=b.commands;
  for(const [t,label] of [[out.start,'上移'],[out.effective,'到位'],[back.start,'回瞄'],[b.summary.tight_s,'最紧格'],[back.effective,'恢复']])add(t,label)
 }
 else if(S.s.pacing&&S.branch==='aps'){
  items.length=0;
  for(const [k,name] of [['fixed','原时机'],['aps','重排']]){
    const r=S.s.branches[k];
    if(r.commands.length)add(r.commands[0].effective,name+'首批');
    const h=r.summary;
    add(h.peak_a>=h.peak_b?h.peak_a_s:h.peak_b_s,name+'温峰')
  }
 }
 else if(S.s.branches.hold?.summary.first!=null)add(Math.ceil(S.s.branches.hold.summary.first*1000)/1000,'原方案越线');
 else if(b.summary.first!=null)add(b.summary.first,'首次越线');
 if(b.commands.length>1&&!S.s.motion)add(b.commands.at(-1).effective,'末批生效');
 if(items.length<4)add(b.summary.tight_s,'余量最低');
 html('events',items.sort((a,b)=>a[0]-b[0]).map(([t,k])=>`<button data-t="${t}">${esc(k)} <b>${labelTime(t)}</b></button>`).join(''));
 all('[data-t]',$('events')).forEach(e=>e.onclick=()=>{pause();let t=+e.dataset.t;go(branch().frames.find(v=>v.t>=t)?.t??t)})
}
function switchBranch(k){
 if(!S.s.branches[k])return;S.branch=k;$('branch').value=k;S.cache=null;events();go(S.sec)
}
function camTo(name,instant=false){
 if(!S.f)return;
 const dest=T.cam(name,S.f,S.mirror??firstE1(),S.panel);
 $('camera').value=name==='mirror'?'free':name;
 let old=S.camera,key=++S.anim,start=performance.now();
 if(instant||!old||matchMedia('(prefers-reduced-motion:reduce)').matches){S.camera=dest;draw();return}
 const loop=t=>{if(key!==S.anim)return;let u=T.clamp((t-start)/570);S.camera=T.interpolate(old,dest,u*u*(3-2*u));draw(u<1);if(u<1)requestAnimationFrame(loop)};
 requestAnimationFrame(loop)
}
S.anim=0;
function firstE1(){return S.s.sectors.findIndex((v,i)=>!v&&S.f.c.on[i])<0?0:S.s.sectors.findIndex((v,i)=>!v&&S.f.c.on[i])}
function showTiming(time=null){
 if(!S.s?.pacing)return;
 dismiss();pause();
 const h=S.s.branches.fixed.summary;
 $('metric').value='temp';$('sync').value='timing';
 viewBoth(true);go(time??(h.peak_a>=h.peak_b?h.peak_a_s:h.peak_b_s));camTo('7',true)
}
function timingChanges(track,f){
 if(f.s.motion)return new Set(f.s.motion.indices);
 const changed=new Set();
 for(const cmd of track.commands){
   if(cmd.start>f.r.t||f.r.t>=cmd.effective+1)continue;
   if(!cmd.indices){
     const a=S.s.controls[cmd.before],b=S.s.controls[cmd.action];
     cmd.indices=[];
     for(let i=0;i<a.on.length;i++)if(a.on[i]!==b.on[i]||a.on[i]&&b.on[i]&&(a.pose[2*i]!==b.pose[2*i]||a.pose[2*i+1]!==b.pose[2*i+1]))cmd.indices.push(i)
   }
   for(const i of cmd.indices)changed.add(i)
 }
 return changed
}
function timeBadge(f,name,b){
 if(f.s.motion)return Slew.badge(f,name);
 const a=f.r.temp[0][7],e=f.r.temp[1][7],p=f.s.pacing;
 const done=b.commands.filter(x=>x.effective<=f.r.t).length;
 return '<b>'+esc(name)+'　'+labelTime(f.r.t)+'</b><span>'+int(f.c.count)+' 面 · 已生效 '+done+' / '+b.commands.length+' 批</span>'+
 '<span>W8 '+pill(fmt(a,3)+' °C',a>565?'bad':'good')+'　E8 '+pill(fmt(e,2)+' °C',e>565?'bad':'good')+'</span>'+
 '<span>'+int(p.display_kg)+' kg/屏 · '+int(p.params.capacity)+' 面 / '+p.params.spacing+' s</span>'
}
function changed(f){
 if(S.s.pacing||S.s.motion&&['fixed','aps'].includes(S.branch))return timingChanges(branch(),f);
 let cmd=branch().commands.find(c=>c.request<=f.r.t&&f.r.t<c.effective);
 if(!cmd)cmd=branch().commands.filter(c=>c.effective<=f.r.t&&f.r.t<=c.effective+25).at(-1);
 const result=new Set();
 if(!cmd)return result;
 let a=S.s.controls[cmd.before],b=S.s.controls[cmd.action];
 if(!a||!b)return result;
 for(let i=0;i<a.on.length;i++)if(a.on[i]!==b.on[i]||a.on[i]&&b.on[i]&&(a.pose[2*i]!==b.pose[2*i]||a.pose[2*i+1]!==b.pose[2*i+1]))result.add(i);
 return result
}
function secondFrame(){
 const k=$('sync').value,offset=+$('offset').value,b=S.s.branches[$('against').value];
 if(k==='timing')return [T.frame(S.s,at(S.s.branches.aps,S.f.r.t)),titles.aps];
 if(k==='branches'||k==='plan'){
   const sec=Math.min(S.s.end,S.f.r.t+(k==='plan'?0:offset)),other=k==='plan'?S.s.branches.aps:b;
   return [T.frame(S.s,at(other,sec)),titles[other.branch]+' · 回放']
 }
 const d=decision(),sel=$('against').value==='aps'&&d?.selected;
 if(!d)return [S.f,'无已发布预测'];
 const points=sel?sel.forecast:d.projection;
 const r=points.find(p=>Math.abs(p.t-d.issue-offset)<.01)||points.at(-1);
 return [T.frame(S.s,r),(sel?'本轮建议':'沿用当前方案')+' · '+d.issue+' s 发布']
}
function draw(fast=false){
 if(!S.f||!S.renderer)return;
 const f=S.f,el=$('field'),s=S.s;
 if($('camera').value==='6')S.camera=T.cam('6',f);
 const o={layer:S.layer,rays:S.rays,sectors:S.sectors,top:S.top,mirror:S.mirror,changed:S.changed,fast:fast||S.playing};
 show('leftMark',!!(s.motion&&S.dual&&$('sync').value==='timing'));show('rightMark',!!(s.motion&&S.dual&&$('sync').value==='timing'));
 if(S.dual&&$('sync').value==='timing'){
  const left=T.frame(s,at(s.branches.fixed,f.r.t));S.base=S.renderer.draw(left,S.camera,{...o,changed:timingChanges(s.branches.fixed,left),top:null});
  html('nowBadge',timeBadge(left,s.motion?'到位切换':'原发令时机',s.branches.fixed));if(s.motion)Slew.pointer(left,S.base,'leftMark')
 }else if(S.dual&&$('sync').value==='plan'){
  const left=T.frame(s,at(s.branches.hold,f.r.t));S.base=S.renderer.draw(left,S.camera,{...o,changed:new Set(),top:null});
  html('nowBadge','<b>原方案保持 · 回放</b><span>'+labelTime(left.r.t)+' · '+fmt(left.r.mw,2)+' MW · '+signed(left.r.left)+' kW/m²</span>')
 }else{
  S.base=S.renderer.draw(f,S.camera,o);
  html('nowBadge','<b>'+esc(s.origin==='V4'?titles[S.branch]:'V3 · '+s.origin)+'　'+esc(s.scenario.code)+'</b><span>'+bj(s.cfg.time,f.r.t)+' 北京时间　'+(f.r.side==='before'?'生效前 · ':'')+labelTime(f.r.t)+'　'+(S.dual?signed(f.r.left)+' kW/m²':int(f.shade)+' 面云下在投')+'</span>')
 }
 if(S.dual){
   const [q,title]=secondFrame();S.renderer2??=T.renderer($('future'));
   S.base2=S.renderer2.draw(q,S.camera,{...o,changed:$('sync').value==='timing'?timingChanges(s.branches.aps,q):new Set(),top:null});
   if(s.motion&&$('sync').value==='timing')Slew.pointer(q,S.base2,'rightMark');
   html('futureBadge',$('sync').value==='timing'?timeBadge(q,title,s.branches.aps):'<b>'+esc(title)+'</b><span>'+labelTime(q.r.t)+' · '+fmt(q.r.mw,2)+' MW · '+signed(q.r.left)+' kW/m²</span>')
 }
 const [gx,gy,gz]=S.base.project([0,0,200]),labels=[];
 if(!S.dual&&S.fine&&S.camera.radius<120){
    const a=S.fine.az*Math.PI/180,radius=s.receiver.radius,n=T.polar(a,1,0);
    const pt=T.polar(a,radius+.04,S.fine.z),[x,y,z]=S.base.project(pt);
    const [q,l]=pointValue(s,f.r,S.fine);
    if(z>0&&x>8&&x<el.clientWidth-118&&y>90&&y<el.clientHeight-48&&n[0]*S.base.eye[0]+n[1]*S.base.eye[1]>radius)
      labels.push(`<div class="tag ${l!=null&&q>l?'orange':''}" style="left:${x-5}px;top:${y-14}px"><small><b>${esc(S.fine.panel)}</b>${fmt(S.fine.z,2)} m</small></div>`)
 }
 if(!S.dual&&gz>0&&gx>0&&gx<el.clientWidth-180&&gy>115&&gy<el.clientHeight-85&&S.camera.radius>90){
   labels.push(`<div class="tag" style="left:${gx}px;top:${gy-14}px"><small><b>塔顶</b>峰值 ${fmt(f.r.fd,0)} kW/m²</small></div>`)
 }
 if(!S.dual&&S.sectors)for(let p=0;p<16;p++){
   const a=(p+.5)*Math.PI/8,[x,y,z]=S.base.project(T.polar(a,620+264*Math.cos(a),8));
   if(z>0&&x>0&&x<el.clientWidth-34&&y>95&&y<el.clientHeight-60)labels.push(`<b class="glass" style="padding:3px 6px;position:absolute;left:${x}px;top:${y}px">${s.panels[p]}</b>`)
 }
 html('tags',labels.join(''));set('engine',S.renderer.mode+' · '+int(s.kks.length)+' 面');
 $('needle').style.transform='rotate('+(S.camera.yaw*180/Math.PI-180)+'deg)'
}
function paint(){
 const s=S.s,r=current(),f=S.f=T.frame(s,r);
 S.changed=changed(f);
 if(S.spot!=null||S.fine){
   S.rows=T.contributions(f,S.fine||T.spotOf(s,S.spot));S.top=new Set(S.rows.slice(0,18).map(x=>x.i))
 }else{S.rows=[];S.top=new Set()}
 $('seek').value=S.sec;set('second',labelTime(r.t)+(r.side==='before'?' 前':''));set('clock',bj(s.cfg.time,r.t));
 set('power',fmt(r.mw,2));set('online',int(f.c.count));set('minLeft',r.valid?signed(r.left):'出域');set('util',r.valid?pct(r.ratio,2):'—');
 $('minLeft').className=!r.valid||r.left<0?'bad':r.left<5?'warn':'good';$('util').className=r.ratio>s.check?'bad':'';
 html('routes',['A','B'].map((k,j)=>`<div class="route"><i>${k}</i><span>${fmt(r.flow[j],1)} kg/s</span><strong class="${r.temp[j][7]>565?'bad':r.temp[j][7]>=563?'warn':''}">${fmt(r.temp[j][7])} °C</strong></div>`).join(''));
 signal();heat();draw();plot();inspect();
}
function signal(){
 let f=S.f,d=decision(),b=branch(),r=f.r,a=d?.selected,h=d?.hold;
 let state=!r.valid?'invalid':(r.left<0||r.temp.some(v=>v[7]>565))?'insufficient':d?.state||'hold';
 let label=BOOT.status[state],body='',last='';
 if(!d){
   label=!r.valid?'无法评估':r.left<0?'该帧越线':b.summary.passed?'归档通过':'归档未通过';
   body=S.s.remarks;last=S.s.pacing?'模拟保守方案只复核实际批次':S.s.motion?'原指令复算 · 不重新调度':'仅原始回放 · 无 V4 预测分支';
   if(S.s.motion){const m=S.s.motion;if(label==='归档通过'&&!b.summary.inventory_passed){label='名义通过 · 部分库存未过';state='watch'}body=m.kks.length+' 面 E1 镜 · '+m.duration+' s 单程 · 法向转角 '+fmt(m.angle_min_deg,3)+'° 至 '+fmt(m.angle_max_deg,3)+'°。';last='假设轨迹 · 泵每 '+m.fixed_period+' s 刷新 · 运动段 '+fmt(m.display_dt,5)+' s';}
   if(r.valid&&r.temp.some(v=>v[7]>565))label='当前出口超温'
 }else{
   if(h.first!=null)body=`按当前方案，${esc(h.first_constraint||'约束')}预计在 ${labelTime(h.first)} 触线，距发布 ${fmt(Math.max(0,h.first-d.issue),1)} 秒。`;
   else body=`窗口最小余量 ${signed(h.min_left)} kW/m²，最高出口温度 ${fmt(Math.max(h.peak_a,h.peak_b))} °C。`;
   if(a){
     const n=S.s.controls[a.action]?.count;
     last=`<b>${esc(a.label==='defer'?'暂缓补投':a.label==='return'?'恢复投镜':a.label.startsWith('aim')?'两点改瞄':a.label.startsWith('joint')?'改瞄与撤镜':'选择性撤镜')}</b>　${a.when} s ${a.when===d.issue?'请求':'拟请求'} → ${a.effective} s 生效 · ${int(n)} 面`
   }else last=esc(d.reason);
   if(!h.valid)body='预测状态超出有效域，禁止据此判定通过。';
   if(!r.valid)body='当前热状态无有效限值。';
   if(S.branch!=='aps'&&r.valid&&h.valid)label=(state==='insufficient'||state==='risk')?'预测存在越线':state==='hold'?'本轮预测通过':label;
   if(r.valid&&(r.left<0||r.temp.some(v=>v[7]>565)))label='当前已越线'
 }
 if(S.review?.stats[S.branch]&&!S.review.stats[S.branch].passed&&b.summary.passed){
  state='insufficient';label='固定指令加密复核未过';
  last='画面为原步长实况 · 查看策略对比与失败样本'
 }
 set('issue',d?'预测发布 '+d.issue+' s · 前视 '+(d.end-d.issue)+' s':S.s.motion?'改瞄轨迹复核':S.s.pacing?'分批动作复核':'V3 逐帧复核');
 $('decision').className=state;
 html('signal','<i class="dot"></i>'+esc(label));$('signal').className=({hold:'good',watch:'warn',act:'warn',risk:'bad',insufficient:'bad',invalid:'sub'})[state];
 html('explain',body);html('nextMove',last)
}
function drawMap(canvas,f,layer){
 let ctx=canvas.getContext('2d'),[nz,na]=f.s.grid,k=layer==='material'?'fd':layer;
 const img=new ImageData(new Uint8ClampedArray(T.texture(f,k).buffer),na,nz);
 let tmp=document.createElement('canvas');tmp.width=na;tmp.height=nz;tmp.getContext('2d').putImageData(img,0,0);
 const W=canvas.width,H=canvas.height;ctx.save();ctx.imageSmoothingEnabled=false;ctx.translate(0,H);ctx.scale(1,-1);ctx.drawImage(tmp,0,0,W,H);ctx.restore();
 ctx.fillStyle='#0a152672';for(let i=1;i<16;i++)ctx.fillRect(Math.floor(i*W/16),0,1.3,H)
}
function heat(){
 const {s,f}=S,layer=S.layer==='material'?'fd':S.layer;
 drawMap($('heatmap'),f,layer);
 const spot=S.fine||T.spotOf(s,S.spot??f.spot),[lo,hi]=T.scales[layer],ratio=layer==='ratio';
 $('target').style.left=spot.az/3.6+'%';$('target').style.top=(1-(spot.z-s.receiver.bottom)/s.receiver.height)*100+'%';
 all('#panelNames button').forEach(e=>e.classList.toggle('active',e.textContent===spot.panel));
 const grad=T.ramps[layer].map(([u,...c])=>'rgb('+c.join(',')+') '+u*100+'%').join(',');
 html('colorScale',(ratio?'0%':lo)+'<b style="background:linear-gradient(90deg,'+grad+')"></b>'+(ratio?'100%':hi+' kW/m²'));
 const q=f.r.tight;
 html('tight',q?`<span>最紧格 <b>${esc(q.panel)}</b>　${fmt(q.z_m,2)} m</span><span>${esc(q.grid)} ↗</span>`:'<span>当前无有效最紧格</span>');
 all('[data-layer]').forEach(e=>e.classList.toggle('selected',e.dataset.layer===S.layer))
}
function inspect(){
 if(S.mirror!=null){
   let i=S.mirror,{s,f}=S;
   html('inspect',`<div class="cap">${esc(s.kks[i])} · ${esc(s.panels[s.sectors[i]])} <button id="unpick">×</button></div><div>${f.c.on[i]?f.light[i]<.95?'云下在投':'在投':s.available[i]?'停投':'不可用'}　DNI ${fmt(f.light[i]*s.cfg.dni,1)} W/m²</div><small>${f.c.on[i]?fmt(f.c.pose[2*i],3)+'° / '+fmt(f.c.pose[2*i+1],3)+' m':'无有效瞄准点'}　</small><button class="link" id="toMirror">近看</button>`);
   on('toMirror',()=>camTo('mirror'))
 }else if(S.fine){
   const d=S.fine,top=S.rows[0],sum=S.rows.reduce((v,r)=>v+r.q,0),[q,limit]=pointValue(S.s,S.f.r,d);
   html('inspect',`<div class="cap">${d.panel} · ${fmt(d.az,4)}° / ${fmt(d.z,4)} m<button id="unpick">×</button></div>固定坐标 · FD ${fmt(sum,3)} kW/m²<br>复核余量 <b class="${limit==null?'sub':limit<q?'bad':'good'}">${signed(limit==null?null:limit-q,3)}</b> kW/m²<br><small>${top?'首位贡献 '+esc(S.s.kks[top.i])+' · '+fmt(top.q,3):'该格无有效贡献镜'}</small>`);
 }else if(S.spot!=null){
   let i=S.spot,{f,s}=S,d=T.spotOf(s,i),top=S.rows[0];
   html('inspect',`<div class="cap">${d.panel} · ${fmt(d.az)}° / ${fmt(d.z)} m<button id="unpick">×</button></div>FD ${fmt(f.fd[i])}　AFD ${fmt(f.afd[i])} kW/m²<br><small>${top?'首位贡献 '+esc(s.kks[top.i])+' · '+fmt(top.q,3):'该格无有效贡献镜'}</small><br><button class="link" id="allMirrors">查看剖面与贡献镜 ↗</button>`);
   on('allMirrors',()=>heatDetail(!!S.fine))
 }else{show('inspect',false);return}
 show('inspect');on('unpick',()=>{S.spot=null;S.fine=null;S.mirror=null;paint()})
}
function physicalSpot(s,p,r,L){
 const j=s.panels.indexOf(p.panel),factor=r.factor[j];
 return {az:p.az_deg,z:p.z_m,panel:p.panel,index:p.cell,grid:p.grid,j,base:L!=null&&factor>0?L/factor:null,knots:new Map()}
}
function pointValue(s,r,i){
 if(typeof i==='object'){
   // Recompute the selected fine cell once per observed mirror state.
   if(!i.knots.has(r.action)){
     const c=s.controls[r.action],n=s.kks.length;
     const contribution=T.contributions({s,c,light:new Float64Array(n).fill(1)},i);
     i.knots.set(r.action,s.knots.map((_,k)=>contribution.reduce((sum,v)=>sum+v.q*s.trans[k*n+v.i],0)))
   }
   const q=i.knots.get(r.action),j=Math.min(s.knots.length-2,T.index(s.knots,r.phase)),u=T.clamp((r.phase-s.knots[j])/(s.knots[j+1]-s.knots[j]));
   const factor=r.factor[i.j];
   return [(1-u)*q[j]+u*q[j+1],factor==null||i.base==null?null:s.check*i.base*factor]
 }
 const [nz,na]=s.grid,n=nz*na,j=Math.min(s.knots.length-2,T.index(s.knots,r.phase)),u=T.clamp((r.phase-s.knots[j])/(s.knots[j+1]-s.knots[j])),q=s.controls[r.action].q;
 const v=r.factor[Math.floor((i%na)*16/na)],offset=j-s.controls[r.action].q_first;
 if(offset<0||(offset+2)*n>q.length)throw Error('该帧的格点热图缺失');
 return [q[offset*n+i]*(1-u)+q[(offset+1)*n+i]*u,v==null?null:s.check*s.shape[i]*v]
}
function chart(canvas,series,low,high,t,start,end,unit='',marks=[]){
 const ratio=Math.min(window.devicePixelRatio||1,2),W=canvas.clientWidth,H=canvas.clientHeight;if(!W||!H)return;
 canvas.width=W*ratio;canvas.height=H*ratio;
 const c=canvas.getContext('2d');c.scale(ratio,ratio);const a=61,w=W-a-22,top=18,h=H-top-21;
 const x=u=>a+w*(u-start)/Math.max(.00001,end-start),y=v=>top+h-(v-low)/(high-low)*h;
 c.font='10px "DejaVu Sans Mono", monospace';c.textAlign='right';c.fillStyle='#8097ad';
 c.fillText(unit,a-9,11);
 for(let i=0;i<3;i++){
   let v=low+(high-low)*i/2;c.strokeStyle='#253341';c.beginPath();c.moveTo(a,y(v));c.lineTo(a+w,y(v));c.stroke();
   c.fillText(fmt(v,high-low<15?1:0),a-8,y(v)+3)
 }
 c.textAlign='center';const count=Math.min(12,Math.max(2,Math.floor(w/97)));
 const step=(end-start)/count, decimals=step<0.1?3:step<1?2:step%1>1e-6?1:0;
 for(let j=0;j<=count;j++)c.fillText(fmt(start+step*j,decimals)+(j===count&&canvas.id==='curve'?' s':''),a+w*j/count,H-5);
 for(let [v,k] of marks){
  c.strokeStyle=k;c.setLineDash([3,5]);c.beginPath();c.moveTo(a,y(v));c.lineTo(a+w,y(v));c.stroke()
 }
 c.save();c.beginPath();c.rect(a,top-5,w,h+10);c.clip();
 for(let [pts,color,dash] of series){
  c.strokeStyle=color;c.lineWidth=dash?1.5:1.9;c.setLineDash(dash?[5,4]:[]);c.beginPath();
  let pen=false;
  for(let [t,v] of pts){if(v==null||!isFinite(v)){pen=false;continue}if(!pen)c.moveTo(x(t),y(v));else c.lineTo(x(t),y(v));pen=true}
  c.stroke()
 }
 c.restore();c.setLineDash([]);c.lineWidth=1;
 if(t!=null){
  c.strokeStyle='#f8ca87';c.beginPath();c.moveTo(x(t),top-9);c.lineTo(x(t),H-17);c.stroke();
  c.fillStyle='#ffcb7a';c.beginPath();c.moveTo(x(t)-4,top-10);c.lineTo(x(t)+4,top-10);c.lineTo(x(t),top-4);c.fill();
 }
}
function plot(){
 if(!S.s)return;
 const s=S.s,m=$('metric').value,b=branch(),d=decision(),spot=S.fine??S.spot??S.f.spot;
 const names={margin:['kW/m²','复核余量'],power:['MW','吸收功率'],temp:['°C','A 路','B 路'],flow:['kg/s','A 路','B 路'],count:['面','在投镜数'],dni:['W/m²','平均 DNI'],spot:['kW/m²','FD','复核线']};
 const [unit,...labels]=names[m],colors=['#5bdfd1','#f8bd70'],series=[],legend=[],marks=[];
 let cacheKey=[S.id,S.branch,m,m==='spot'?(S.fine?S.fine.az+'-'+S.fine.z:spot):''].join('/');
 if(!S.cache||S.cache.key!==cacheKey){
   if(m==='dni'&&!s.dniMean)s.dniMean=s.knots.map((_,k)=>s.trans.subarray(k*s.kks.length,(k+1)*s.kks.length).reduce((a,b)=>a+b,0)/s.kks.length*s.cfg.dni);
   const get=r=>{
     if(!r.valid&&m==='margin')return [null];
     if(m==='margin')return [r.left];
     if(m==='power')return [r.mw];
     if(m==='count')return [s.controls[r.action].count];
     if(m==='temp')return r.temp.map(a=>a[7]);
     if(m==='flow')return r.flow;
     if(m==='spot')return pointValue(s,r,spot);
     const j=Math.min(s.knots.length-2,T.index(s.knots,r.phase)),u=T.clamp((r.phase-s.knots[j])/(s.knots[j+1]-s.knots[j]));
     return [(1-u)*s.dniMean[j]+u*s.dniMean[j+1]]
   };
   const rows=b.frames.map(r=>[r.t,...get(r)]);S.cache={key:cacheKey,get,rows}
 }
 const {get,rows}=S.cache;
 if(m==='spot'){const d=S.fine??T.spotOf(s,spot);labels[0]=d.panel+' / '+fmt(d.z,2)+' m · FD'}
 labels.forEach((v,j)=>{series.push([rows.map(r=>[r[0],r[j+1]]),colors[j],false]);legend.push([v,colors[j]])});
 const paired=S.dual&&(s.pacing||s.motion)&&$('sync').value==='timing';
 if(paired&& !['dni','flow'].includes(m)){
   const old=s.branches.fixed.frames;
   const cols=m==='temp'?(s.motion?['到位切换 A','到位切换 B']:['原时机 A','原时机 B']):[s.motion?'到位切换':'原时机'];
   cols.forEach((v,j)=>{const c=['#ff8278','#91a9cd'][j];series.unshift([old.map(r=>[r.t,get(r)[j]]),c,true]);legend.push([v,c,true])})
 }
 if(!paired&&m==='spot'&&S.branch==='aps'&&s.branches.hold){
   series.unshift([s.branches.hold.frames.map(r=>[r.t,pointValue(s,r,spot)[0]]),'#8bacca',false]);legend.push(['原方案 FD','#8bacca'])
 }
 if(!paired&&m==='margin'&&S.branch==='aps'&&s.branches.hold){
   series.unshift([s.branches.hold.frames.map(r=>[r.t,r.valid?r.left:null]),'#708ba8',false]);legend.push(['原方案','#708ba8'])
 }
 if(!paired&&d&&m!=='spot'){
   const predicted=d.projection.filter(r=>r.t<=s.end).map(r=>[r.t,get(r)[0]]);
   series.push([predicted,'#ffb869',true]);legend.push(['保持预测','#ffb869',true])
 }
 if(!paired&&d&&m==='spot'){
   const pts=d.projection.filter(r=>r.t<=s.end).map(r=>[r.t,...pointValue(s,r,spot)]);
   series.push([pts.map(p=>[p[0],p[1]]),'#99eede',true],[pts.map(p=>[p[0],p[2]]),'#f4cb92',true]);
   legend.push(['同格保持预测','#ffcd8b',true])
 }
 let values=series.flatMap(z=>z[0].map(p=>p[1])).filter(v=>v!=null&&Number.isFinite(v));
 if(m==='margin'){values.push(0);marks.push([0,'#ff746d'])}if(m==='temp'){values.push(565);marks.push([565,'#ff746d'])}
 let a=Math.min(...values),bmax=Math.max(...values),pad=Math.max(.5,(bmax-a)*.06);
 chart($('curve'),series,a-pad,bmax+pad,S.sec,s.start,s.end,unit,marks);
 html('chartLegend',legend.map(([v,c,dashed])=>`<span><i style="border-color:${c};border-top-style:${dashed?'dashed':'solid'}"></i>${esc(v)}</span>`).join(''));
 S.chartUnit=unit
}
function viewBoth(force){
 S.dual=force??!S.dual;$('stage').classList.toggle('dual',S.dual);show('secondary',S.dual);show('syncBar',S.dual);$('viewBoth').classList.toggle('selected',S.dual);syncOptions()
}
function syncOptions(){
 const k=$('sync').value;
 const paired=k==='plan'||k==='timing';
 $('stage').classList.toggle('timing',S.dual&&k==='timing');
 if(paired&&S.dual)switchBranch('aps');
 show('against',!paired);show('offset',!paired);
 for(const item of $('against').options)item.disabled=k==='forecast'&&['conservative','fixed'].includes(item.value);
 if(k==='forecast'&&['conservative','fixed'].includes($('against').value))$('against').value='hold';
 $('branch').disabled=S.dual&&paired;draw();plot()
}
function selectSpot(i){
 pause();S.fine=null;S.spot=i;S.mirror=null;S.panel=Math.floor(i%S.s.grid[1]*16/S.s.grid[1]);paint()
}
function mapClick(e){
 let box=e.currentTarget.getBoundingClientRect(),[nz,na]=S.s.grid;
 return Math.floor(T.clamp((e.clientX-box.left)/box.width,0,.999999)*na)+na*Math.floor(T.clamp(1-(e.clientY-box.top)/box.height,0,.999999)*nz)
}
function canvasEvents(id){
 const el=$(id);let drag=null;
 const base=()=>id==='field'?S.base:S.base2;
 function zoom(factor){S.anim++;S.camera.radius=T.clamp(S.camera.radius*factor,3,5100);$('camera').value='free';draw()}
 el.oncontextmenu=e=>e.preventDefault();
 el.onwheel=e=>{if(!S.camera)return;e.preventDefault();zoom(Math.exp(T.clamp(e.deltaY*.001,-.5,.5)))};
 el.onpointerdown=e=>{
  if(!S.camera)return;S.anim++;el.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,c:clone(S.camera),pan:e.shiftKey||e.button!==0,b:base(),moved:false}
 };
 el.onpointermove=e=>{
   if(!drag)return;
   let dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(!drag.moved&&Math.hypot(dx,dy)<4)return;
   drag.moved=true;$('camera').value='free';let c=drag.c;
   if(drag.pan){
     const u=c.radius*2/(drag.b.lens*el.clientHeight);
     S.camera.to=T.add(c.to,T.add(T.mul(drag.b.x,-dx*u),T.mul(drag.b.y,dy*u)))
   }else{
     S.camera.yaw=c.yaw-dx*.006;
     S.camera.pitch=T.clamp(c.pitch+dy*.005,-1.47,1.565)
   }
   draw(true)
 };
 el.onpointercancel=()=>{drag=null};
 el.onpointerup=guard(e=>{
   if(!drag)return;let moved=drag.moved;drag=null;
   if(moved){draw();return}
   const x=e.offsetX,y=e.offsetY,B=base();
   if(S.place){
     const p=T.groundPick(S.s,B,x,y);if(!p||Math.abs(p[0])>3000||Math.abs(p[1])>3000)throw Error('请点选镜区地面');
     S.place=false;show('callout',false);$('stage').classList.remove('placing');
     S.draft=readCfg();S.draft.weather='custom';S.draft.cloud.x=Math.round(p[0]);S.draft.cloud.y=Math.round(p[1]);
     $('weather').value='custom';modify();advanced('cloud');return
   }
   if(id==='future'||(S.dual&&['plan','timing'].includes($('sync').value))){toast('双窗口联动相机，退出对照后可点选镜子和热点');return}
   const hit=T.pick(B,S.s,x,y);
   if(hit.spot!=null)selectSpot(hit.spot);
   else{S.spot=null;S.fine=null;S.mirror=hit.mirror;paint()}
 })
}
function bind(){
 options('camera',cams,'3');options('offset',Object.fromEntries([0,30,60,120,180].map(t=>[t,'+'+t+' s'])),'60');
 html('layers',Object.entries(layers).map(([v,k])=>`<button data-layer="${v}">${k}</button>`).join(''));
 html('panelNames',BOOT.panels.map((v,k)=>`<button data-panel="${k}">${v}</button>`).join(''));
 all('[data-layer]').forEach(e=>e.onclick=()=>{S.layer=e.dataset.layer;heat();draw()});
 all('[data-panel]').forEach(e=>e.onclick=()=>{S.panel=+e.dataset.panel;camTo('5')});
 all('#left select,#left input').forEach(e=>e.onchange=()=>{
   if(e.id==='level'){S.draft.source='synthetic';S.draft.csv=''} 
   modify(!['weather','pump'].includes(e.id))
 });
 all('[data-case]').forEach(e=>e.onclick=()=>preset(e.dataset.case));
 on('play',togglePlay);on('prev',()=>{pause();go(0,Math.max(0,S.ix-1))});on('next',()=>{pause();go(0,Math.min(branch().frames.length-1,S.ix+1))});
 on('speed',()=>{if(S.playing){pause();togglePlay()}},'change');
 on('seek',()=>{pause();go(+$('seek').value)},'input');
 $('seek').onpointermove=e=>{
   if(!S.s||!S.cache)return;
   let frac=e.offsetX/$('seek').clientWidth,t=S.s.start+frac*(S.s.end-S.s.start),r=at(branch(),t);
   set('plotTip',labelTime(r.t)+'　'+S.cache.get(r).map(v=>fmt(v)).join(' / ')+' '+S.chartUnit);
   show('plotTip');$('plotTip').style.left=T.clamp(61+e.offsetX-80,0,$('plot').clientWidth-$('plotTip').offsetWidth)+'px'
 };$('seek').onpointerleave=()=>show('plotTip',false);
 on('branch',()=>switchBranch($('branch').value),'change');on('metric',plot,'change');
 on('camera',()=>{if($('camera').value!=='free')camTo($('camera').value)},'change');
 on('reset',restore);on('run',runNow);on('history',records);on('export',exportsView);on('help',help);
 on('afdMore',()=>AfdStudy.open());on('afdMini',()=>AfdStudy.open());on('afdMini',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();AfdStudy.open()}},'keydown');on('advanced',()=>advanced('pump'));on('moreDemo',demos);on('chooseDay',()=>dayView());
 on('baseCheck',staticDetails);on('decisionMore',()=>S.s.motion?Slew.detail():decisionDetails());on('saltMore',saltDetails);on('heatMore',()=>heatDetail());on('find',findMirror);
 on('heatmap',e=>selectSpot(mapClick(e)));on('tight',()=>{const p=S.f.r.tight;if(!p)return;S.panel=S.s.panels.indexOf(p.panel);camTo('5');heatDetail(true)});
 on('focus',()=>{document.body.classList.toggle('focus');document.body.classList.remove('showLeft','showRight')});
 for(let k of ['Left','Right'])on('fold'+k,()=>{
   let mobile=innerWidth<=(k==='Left'?980:790);
   document.body.classList.remove('show'+(k==='Left'?'Right':'Left'));document.body.classList.toggle((mobile?'show':'no')+k)
 });
 for(let k of ['sectors','rays']){$(k).classList.toggle('selected',S[k]);on(k,()=>{S[k]=!S[k];$(k).classList.toggle('selected',S[k]);draw()})}
 on('home',()=>camTo('3'));on('north',()=>{S.camera.yaw=Math.PI;S.camera.pitch=1.42;$('camera').value='free';draw()});
 for(let [k,u] of [['zoomIn',.78],['zoomOut',1.28]])on(k,()=>{S.camera.radius=T.clamp(S.camera.radius*u,3,5100);$('camera').value='free';draw()});
 on('viewBoth',()=>viewBoth());on('closeBoth',()=>viewBoth(false));for(let k of ['offset','against','sync'])on(k,syncOptions,'change');
 on('snap',()=>{draw();$('field').toBlob(b=>download(S.id+'-'+S.branch+'-'+current().t+'s.png',b))});
 on('cloudPlace',()=>{
   S.place=!S.place;pause();if(S.dual)viewBoth(false);$('stage').classList.toggle('placing',S.place);
   if(S.place){document.body.classList.remove('showLeft');camTo('1');set('callout','点选地面设置云影初始中心 · Esc 取消')}
   show('callout',S.place)
 });
 on('cams',cameraStudio);on('runID',exportsView);
 all('nav button').forEach(e=>e.onclick=guard(async()=>{
  if(e.dataset.nav==='live'){dismiss();return}
  all('nav button').forEach(b=>b.classList.toggle('selected',e===b));
  if(e.dataset.nav==='compare')compare();else if(e.dataset.nav==='day')await dayView();else await movies()
 }));
 on('close',dismiss);on('overlay',e=>{if(e.target===$('overlay'))dismiss()});
 document.addEventListener('keydown',e=>{
   if(e.key==='Escape'){
     if(!$('overlay').hidden)dismiss();else{document.body.classList.remove('focus','full','showLeft','showRight');S.place=false;show('callout',false);$('stage').classList.remove('placing');if(S.dual)viewBoth(false)}
     return
   }
   if(!S.f||!$('overlay').hidden||['INPUT','TEXTAREA','SELECT','BUTTON'].includes(e.target.tagName))return;
   if(e.code==='Space'){e.preventDefault();togglePlay();return}
   if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();$(e.key==='ArrowRight'?'next':'prev').click();return}
   const d={w:S.base.d,s:T.mul(S.base.d,-1),a:T.mul(S.base.x,-1),d:S.base.x,q:[0,0,-1],e:[0,0,1]}[e.key.toLowerCase()];
   if(d){$('camera').value='free';S.camera.to=T.add(S.camera.to,T.mul(d,Math.max(.4,S.camera.radius*.04)));draw()}
 });
 canvasEvents('field');canvasEvents('future');
 new ResizeObserver(()=>{if(S.s){draw();plot()}}).observe($('primary'));
 document.addEventListener('pointerdown',e=>{if(!e.target.closest('aside,#foldLeft,#foldRight,#overlay'))document.body.classList.remove('showLeft','showRight')});
}

function preset(name){
 const c=clone(defaults),params=BOOT.cases[name];fill({...c,...params,cloud:{...c.cloud,...params.cloud}});
 modify(true);dismiss();toast('已填入演示工况，点击运行 APS 仿真')
}
async function demos(){
 const names={A:['恒流保持','同一片云，流量不变，无预排补投'],B:['慢泵云散','相同云轨迹，降流后缓慢恢复'],C:['恒流与补投','在云影下预排临时投镜'],D:['慢恢复与补投','同时启用流量修正和预排补投'],'E-time':['动作赶不上','请求到生效延迟 145 秒'],'E-space':['E1 调节能力','大范围云影，检查全撤 E1 的能力边界'],short:['短时云遮','快速经过，检查是否可零动作'],clear:['晴空运行','静态镜单，恒定分路流量'],G:['多库存校核','五档库存联合筛查，热工步长 0.25 s'],combined:['双点改瞄','温度与流量联合修正，S2-P1'],'W-near':['大云影 · 近邻授权','E1、E2、W1 可撤，检查 900 s 恢复过程'],'W-all':['大云影 · 全场可撤','名义库存，比较原步长与加密结果'],'W-guard':['大云影 · 联合筛选','全场可撤，仅 E1 可改瞄，五档库存联合检查']};
 for(const key of ['P-025','P-1','P-2','P-5','P-15'])names[key]=['固定泵目标刷新 '+BOOT.cases[key].pump_period+' s','沿用 G 工况，热工步长 0.25 s，起始相位 0 s'];
 const saved=(await api('history')).showcase||{};
 const stories=[['T','分批发令','同一组镜，调整撤镜和恢复时机'],['M','回瞄途中','同一格热流，对照两种镜面动作']].filter(([k])=>saved[k]);
 const feature=stories.length?'<div class="caseFeatures">'+stories.map(([k,name,copy])=>`<button data-focus="${k}"><small>工程回放　/　${k}</small><b>${name}　↗</b><span>${copy}</span></button>`).join('')+'</div>':'';
 modal('验证工况',feature+'<p>点击工况名称填入参数，再运行新仿真。右侧可以直接打开已复核的原始记录。</p>'+Object.entries(names).map(([v,r])=>`<div class="sampleRow"><button data-loadcase="${v}"><b>${v==='combined'?'改瞄':v}　${r[0]}</b><span>${r[1]}</span></button>${saved[v]?`<button class="secondary" data-replay="${esc(saved[v])}">打开回放 ↗</button>`:''}</div>`).join(''));
 all('[data-replay]').forEach(e=>e.onclick=guard(async()=>{dismiss();await load(e.dataset.replay,true)}));
 all('[data-focus]').forEach(e=>e.onclick=guard(async()=>{
   const k=e.dataset.focus;dismiss();await load(saved[k]);
   if(k==='M')Slew.open();else showTiming()
 }));
 all('[data-loadcase]').forEach(e=>e.onclick=()=>preset(e.dataset.loadcase))
}
function pumpClock(c){
 return c.pump==='constant'?'恒定分路流量':c.pump_period?'泵目标每 '+c.pump_period+' s 刷新，首次在 '+c.pump_phase+' s，纯延迟 '+c.pump_delay+' s':'泵目标刷新周期跟随积分步长，纯延迟 '+c.pump_delay+' s'
}
function advanced(tab){
 const c=readCfg(),n=(k,label,v,extra='')=>`<label>${label}<input type="number" step="any" id="a_${k}" value="${esc(v??c[k])}" ${extra}></label>`;
 const select=(k,label,map,value)=>`<label>${label}<select id="a_${k}">${Object.entries(map).map(([v,name])=>option(v,name)).join('')}</select></label>`;
 const bg=Object.fromEntries(Object.keys(book.severity).flatMap(l=>Object.keys(book.profiles).map(p=>[l+'-'+p,l+'-'+p])));
 const panels=Array.isArray(c.scope)?c.scope:c.scope==='all_panels'?BOOT.panels:[c.scope];
 let fields=`<div class="fields">
 <h3 id="tab_afd">模拟 AFD 与有效域</h3>
 ${select('source','限值来源',{synthetic:'预设场景',custom:'自定义平均值',csv:'CSV 曲线'})}${n('mean_kw','自定义平均值 · kW/m²')}
 ${n('beta','空间曲线 β · 0–0.2')}${select('background','其余管屏场景',bg)}
 ${n('a','温度修正系数 a')}${n('b','流量修正系数 b')}
 <div class="full"><p>作用屏 · 沿圆周顺时针排列</p><div class="flex">${BOOT.panels.map(p=>`<label class="check"><input type="checkbox" class="applied" value="${p}" ${panels.includes(p)?'checked':''}>${p}</label>`).join('')}</div></div>
 <label class="full">CSV 数据 · panel,u,value,type,unit<textarea id="a_csv" placeholder="panel,u,value,type,unit&#10;E1,0,950,absolute,kW/m2&#10;E1,1,1040,absolute,kW/m2">${esc(c.csv)}</textarea></label>
 <p class="full">同一网格按入射量复核。工作线 0.938 × AFD，复核线 0.95 × AFD。动态温流修正的温度取逐屏进出口平均，流量取所在线路分路流量。没有厂方核准表。</p>
 <h3 id="tab_pump">泵响应与初态</h3>
 ${select('pump','泵响应',pumps)}${n('inventory','等效盐量 · kg/屏')}
 <label class="full check"><input type="checkbox" id="a_guard" ${c.guard_inventory?'checked':''}>调度时联合校核五档盐库存</label>
 <p class="full">每档 1,500 至 2,500 kg，每隔 250 kg。另含输入的名义库存。启用后，每次提出的镜单须在所有档位复核通过。关闭时按名义库存调度，仍单独列出同一镜单的五档复核。</p>
 ${n('A','A 路流量 · kg/s',c.flow[0])}${n('B','B 路流量 · kg/s',c.flow[1])}
 ${n('pump_delay','纯延迟 · s')}${n('up','增流速率 · kg/s²')}${n('down','降流速率 · kg/s²')}
 ${select('initial','初始逐屏出口温度',{steady:'静态稳态',manual:'手工指定'})}
 ${n('pump_period','目标刷新周期 · s',c.pump_period??0,'min="0" max="60"')}${n('pump_phase','首次刷新时间 · s',c.pump_phase??0,'min="0" max="60"')}
 <p class="full">周期为 0 时，泵目标随积分步长刷新。设定独立周期后，加密复核沿用同一刷新时钟。两项均需为热工步长的整数倍，首次刷新时间须小于周期。首次刷新前沿用初始流量，目标采样后再计纯延迟。</p>
 <label class="full">自定义目标分路流量 · 每行填写秒、A、B，以逗号分开<textarea id="a_targets" placeholder="0,426.8,426.8&#10;60,388,420&#10;120,426.8,426.8">${esc(c.targets.map(r=>r.join(',')).join('\n'))}</textarea></label>
 <label class="full">手工初始温度 · 依次填写 A 路、B 路各八屏，按串联流向<textarea id="a_outlets" placeholder="两行，各 8 个摄氏温度，以逗号分开">${esc(c.initial_outlets.map(r=>r.join(',')).join('\n'))}</textarea></label>
 <h3 id="tab_cloud">云影位置与运动</h3>
 ${select('weather','云影事件',BOOT.weather)}${n('radius','半径 · m',c.cloud.radius)}
 ${n('x','东向坐标 · m',c.cloud.x)}${n('y','北向坐标 · m',c.cloud.y)}
 ${n('speed','平移速度 · m/s',c.cloud.speed)}${n('heading','正北起顺时针方向 · °',c.cloud.heading)}
 ${n('depth','中心遮挡率 · 0–1',c.cloud.depth)}${n('early','实况提前云散 · s')}
 ${n('lookahead','预报提前云散 · s')}${n('tail','事件窗口 · 270–900 s')}
 <p class="full">自定义坐标为起始中心，前 12 秒进入，末 60 秒开始散开。预设事件沿用各自的云边缘时钟，大范围场景固定云带中心并设最小半径。合成云影只用于离线试验。</p>
 <h3>调度与可用镜</h3>
 ${select('dispatch','允许调节范围',{E1:'E1',near:'E1 与 E2、W1（试验）',all:'全场撤镜（试验）'})}${select('dt','热工步长',{'1':'1 s','0.5':'0.5 s','0.25':'0.25 s'})}
 ${n('delay','请求至生效 · s')}${n('reserve','模拟保守预撤比例 · 0–1')}
 ${n('warning','关注余量 · kW/m²')}${n('timeout','单轮计算预算 · s')}
 ${n('age','分路观测数据龄期 · s')}<label class="check"><input type="checkbox" id="a_boost" ${c.boost?'checked':''}>预排云下补投 E1</label>
 <label class="full">禁用镜 · 输入 KKS，空格、逗号或换行分隔<textarea id="a_unavailable">${esc(c.unavailable.join('\n'))}</textarea></label>
 </div>`;
 modal('仿真参数',fields,offline?'':button('applyCfg','应用参数','primary'),'工况编辑  /  单次事件');
 for(let k of ['source','background','pump','initial','weather','dispatch','dt'])$('a_'+k).value=c[k];
 const pumpMode=()=>{
   let name=$('a_pump').value;
   ['pump_delay','up','down'].forEach((v,i)=>{if(name!=='custom')$('a_'+v).value=BOOT.pumps[name][i];$('a_'+v).disabled=offline||name!=='custom'});
   $('a_targets').disabled=offline||name!=='custom';
   for(const k of ['pump_period','pump_phase'])$('a_'+k).disabled=offline||name==='constant'
 };
 $('a_pump').onchange=pumpMode;pumpMode();
 if(offline)all('input,textarea,select',$('content')).forEach(e=>e.disabled=true);
 $('content').scrollTop=$('tab_'+tab).getBoundingClientRect().top-$('content').getBoundingClientRect().top-10;
 if(offline)return;
 on('applyCfg',async()=>{
   let x=clone(c),v=k=>$('a_'+k).value;
   for(let k of ['source','background','pump','initial','weather','dispatch','csv'])x[k]=v(k);
   for(let k of ['inventory','pump_delay','up','down','early','lookahead','tail','dt','delay','reserve','warning','timeout','age','mean_kw','a','b','beta'])x[k]=+v(k);
   for(let k of Object.keys(c.cloud))x.cloud[k]=+v(k);
   delete x.pump_period;delete x.pump_phase;
   if(x.pump!=='constant'&&(+v('pump_period')||+v('pump_phase'))){
     x.pump_period=+v('pump_period');x.pump_phase=+v('pump_phase')
   }
   const parse=text=>text.trim()?text.trim().split(/\n+/).map(line=>line.trim().split(/[，,\s]+/).map(Number)):[];
   x.flow=[+v('A'),+v('B')];x.targets=x.pump==='custom'?parse(v('targets')):[];x.initial_outlets=x.initial==='manual'?parse(v('outlets')):[];
   x.unavailable=v('unavailable').split(/[\s,，]+/).filter(Boolean);x.boost=$('a_boost').checked;x.guard_inventory=$('a_guard').checked;
   const scope=all('.applied:checked').map(e=>e.value);x.scope=scope.length===16?'all_panels':scope.length===1?scope[0]:scope;
   if(x.source!=='csv')x.csv='';
   if(x.age<=15&&x.timeout>0)await api('preview',{cfg:x});
   const staticChange=['flow','scenario','background','modifier','source','a','b','scope','csv','beta','mean_kw','unavailable'].some(k=>JSON.stringify(x[k])!==JSON.stringify(c[k]));
   fill(x);modify(staticChange);dismiss()
 })
}
async function records(){
 let h=await api('history');
 modal('运行记录','<div class="bar"><input id="filter" placeholder="运行编号或场景名">'+button('batchArchives','AFD 批次')+button('v3','载入 V3 归档')+'<a class="secondary" href="/afd">V3 限值试验 ↗</a></div><div id="list"></div>',null,'本地归档  /  每个编号对应独立镜单、时钟和热图','wide');
 let rows=h.rows;
 function showRows(){
   let q=$('filter').value.toLowerCase();
   html('list',table(['运行编号','场景','日期与时间','云影','泵','复核','最小余量',''],rows.filter(a=>Object.values(a).join(' ').toLowerCase().includes(q)).map(a=>[
    esc(a.id),esc((a.case||'')+' '+(a.code||a.scenario)),esc(a.time.replace('T',' ').slice(0,19)),esc(a.origin==='V4'?BOOT.weather[a.weather]:a.mode||a.origin),
    a.origin==='V4'?pumps[a.pump]+(a.pump_period?' · '+a.pump_period+' s':''):'—',a.passed==null?'—':a.passed?pill(a.refined?'加密通过':'原步长通过'):pill(a.valid?(a.refined?'加密未过':'未通过'):'无法评估','bad'),fmt(a.min_left),
    `<button class="link" data-key="${esc(a.id)}" data-legacy="${a.origin==null?1:0}">打开 ↗</button>`
   ])));
   all('[data-key]').forEach(e=>e.onclick=guard(async()=>{dismiss();if(+e.dataset.legacy)await job('import',{id:e.dataset.key});else await load(e.dataset.key,true)}))
 }
 on('batchArchives',AfdStudy.historyView);$('filter').oninput=showRows;showRows();on('v3',async()=>{rows=await api('legacy');$('filter').value='';showRows()})
}
function staticDetails(){
 const s=S.s,m=s.static;
 if(!m?.checks?.length||!(m.single||m.fixed_from))return toast('此归档没有保存三种网格下的静态复核结果');
 const b=m.single,adv=!!m.original_token;
 const balance=(v,ok)=>'<span class="'+(ok?'good':'warn')+'">'+signed(v,3)+'</span>';
 const location=(r,k)=>esc(r[k+'_panel'])+'　'+fmt(r[k+'_az_deg'],3)+'° / '+fmt(r[k+'_z_m'],3)+' m';
 const r=current(),fmtMargin=v=>v==null||!r.valid?'不可用':signed(v,3);
 let body=(S.dirty?'<p class="warn">有参数待计算。这里仍显示已封存的基准方案。</p>':'')+
 info([['晴空基准 · MW',fmt(m.power_mw,4)],['投入镜数',int(m.online)],['E1 投入',int(m.e1)],['E1 高度 · m',m.heights.map(h=>fmt(h,3)).join(' / ')]])+
 (m.fixed_from?'<p>固定归档 '+esc(m.fixed_from.id)+' 的起始镜单 '+esc(m.plan_id)+'。只替换 AFD，保留初始镜姿，再运行调度。</p>':table(['方案','投入镜数','吸收功率 MW','镜单编号'],[
  ['全场单点',int(b.online),fmt(b.power_mw,6),esc(b.plan_id)],
  [adv?'日计划提前切换':m.mode==='dual'?'E1 双点候选择优':'扇区单点',int(m.online),fmt(m.power_mw,6),esc(m.plan_id)],
  ['相对单点',signed(m.online-b.online,0),signed(m.power_mw-b.power_mw,6),'']]))+
 '<h3>全场整镜复核 · 16 屏</h3><p>下表列出逐格求得的最小余量。每格入射 FD 分别与工作线 '+pct(s.work)+' × AFD、复核线 '+pct(s.check)+' × AFD 对照。单位为 kW/m²。</p>'+
 table(['网格','峰值 FD','最大利用率','工作余量','复核余量','吸收 MW','整镜复核'],m.checks.map(v=>[
   esc(v.grid),fmt(v.q,3),pct(v.afd_ratio,3),balance(v.work_left,v.work_pass),balance(v.left,v.check_pass),fmt(v.power_mw,4),v.check_pass?pill('通过'):pill('未通过','bad')]))+
 table(['网格','峰值 FD 坐标','最紧复核坐标'],m.checks.map(v=>[esc(v.grid),location(v,'q'),location(v,'left')]))+
 '<p>工作线为连续求解预留整镜取整空间。工作余量为负时需核对实际整镜复核结果。展示功率和两路稳态盐温采用 192×48 主网格，三种分辨率均参加复核。</p>'+
 '<h3>当前分支 · '+esc(branch().summary.title)+' · '+labelTime(r.t)+(r.side==='before'?' 生效前':'')+'</h3>'+
 info([['最小物理余量',fmtMargin(r.raw)],['最小工作余量',fmtMargin(r.work_left)],['最小复核余量',fmtMargin(r.left)],['全场复核线',!r.valid?'不可用':r.left<0?'已越线':'未越线']])+
 '<p>物理余量为 AFD − FD，三项最小值可能位于不同位置。热工状态另按两路出口和模型有效域检查。'+esc(s.notice)+'。</p>';
 modal('静态基准与约束复核',body,button('baselineCsv','下载网格复核表')+button('switchThermal','查看双路盐温','primary'),s.id+'  /  '+s.scenario.code+'  /  '+m.time.slice(0,19).replace('T',' '),'wide');
 on('switchThermal',saltDetails);
 on('baselineCsv',()=>{let keys=Object.keys(m.checks[0]);csv(s.id+'-static.csv',[['run_id','plan_id','scenario_id','work','check',...keys],...m.checks.map(v=>[s.id,m.plan_id,s.scenario.id,s.work,s.check,...keys.map(k=>v[k])])])})
}
function verifyRefinement(value,id,sig){
 if(!value)return null;
 if(value.id!==id||value.scene_sha!==sig||!value.stats?.aps||!value.steps?.length)throw Error('固定动作复核与所选归档不一致');
 return value
}
function stabilityNote(){
 const r=S.review;
 if(S.s.origin!=='V4')return '';
 if(!r)return '<p class="sub">以下为原步长离散结果。可固定全部镜单和生效时刻，逐次减半步长至 0.0625 s 复核。</p>';
 const a=r.stats.aps,clean=a.passed&&r.stats.conservative.passed;
 const text=a.passed?(r.guard?'联合筛选各档通过':'名义库存通过'):'存在未通过样本';
 return '<p>'+pill('固定动作 · '+text, a.passed?'good':'bad')+'　'+r.origin_step+' → '+r.steps.at(-1)+' s · '+(r.guard?'联合库存':'名义库存')+'最不利峰温 '+fmt(a.peak_c,3)+' °C。'+
 (!clean&&S.s.branches.aps.summary.gain_mwh!=null?'<span class="bad">加密后至少一个比较分支未通过，不计收益。</span>':'')+'</p>'
}
function refinementView(mode='aps'){
 const r=S.review;
 if(!r){
   modal('固定动作加密复核','<p>保持三种分支原有的逐镜指向、动作请求和生效时刻。重新叠加逐镜光斑，逐次减半热工积分步长，检查 16 屏和双路出口。'+esc(pumpClock(S.s.cfg))+'。此操作不改变原始仿真记录。</p>'+
   '<p>同时扫描五档等效盐库存。额外的库存样本仅在开启联合筛选时参与收益判定。</p>',offline?'':button('runRefinement','开始复核','primary'),S.id);
   if(!offline)on('runRefinement',()=>job('refine',{id:S.id,sha:S.sig}));
   return
 }
 let samples=r.records.filter(v=>v.branch===mode),a=r.stats[mode],kg=[...new Set(samples.map(v=>v.kg))].sort((a,b)=>a-b);
 const grid=kg.map(m=>[int(m)+(m===r.inventory?' · 名义':''),...r.steps.map(t=>{
   const q=samples.find(v=>v.dt===t&&v.kg===m);
   return q?'<button class="stepCell '+(!q.valid||q.truncated?'pending':q.passed?'clear':'failed')+'" data-dt="'+t+'" data-mass="'+m+'">'+(q.valid?fmt(Math.max(q.peak_a,q.peak_b),3):'出域')+(q.truncated?' *':'')+'</button>':'—'
 })]);
 modal('固定动作加密复核',
 '<div class="bar"><div class="tabs">'+['hold','conservative','fixed','aps'].filter(k=>r.stats[k]).map(k=>'<button data-track="'+k+'" class="'+(k===mode?'selected':'')+'">'+esc(titles[k])+'</button>').join('')+'</div>'+pill(a.passed?'本分支通过':'本分支未通过',a.passed?'good':'bad')+'</div>'+
 info([['判断口径',r.guard?'各库存联合':'名义库存'],['最不利峰温 · °C',fmt(a.peak_c,3)],['最小复核余量',signed(a.min_left,3)],['判据未过 / 样本',a.failed_count+' / '+a.samples]])+
 '<h3>双路最高出口温度 · °C</h3><p>横向为积分步长，纵向为每屏等效库存。固定同一批镜子和生效时刻。'+esc(pumpClock(S.s.cfg))+'。'+(r.guard?'所有库存行均参加判定。':'非名义库存行仅用于敏感性分析。')+'</p>'+
 table(['kg/屏',...r.steps.map(t=>t+' s')],grid)+
 '<p><span class="good">绿 · 通过</span>　<span class="bad">红 · 超温或越线</span>　<span class="warn">黄 · 出域或截断 *</span>　选中数值查看约束和时刻。</p><div id="stepRead"></div>'+
 '<p>'+(S.s.motion?'运动轨迹与泵刷新时钟保持不变。仅对指定 E1 在投镜计算转动采样。':'天气节点、光学网格和端点切换假设保持不变。')+'加密步长用于检查数值敏感性，仍需校准实际设备。</p>',
 button('backCompare','返回策略对比')+button('refineCsv','下载全部样本','primary'),S.id+'  /  '+titles[mode],'wide');
 const describe=e=>{
  const v=samples.find(q=>q.dt===+e.dataset.dt&&q.kg===+e.dataset.mass);
  all('.stepCell').forEach(c=>c.classList.toggle('marked',c===e));
  html('stepRead','<h3>'+int(v.kg)+' kg/屏　·　'+v.dt+' s　·　'+(!v.valid?'模型出域':v.truncated?'未覆盖恢复':v.passed?'离散复核通过':esc(v.first_constraint)+'　'+labelTime(v.first))+'</h3>'+
    table(['A 路峰温 / 峰时','B 路峰温 / 峰时','余量 kW/m²','复核线超限','出口超温'],[[fmt(v.peak_a,3)+' °C / '+labelTime(v.peak_a_s),fmt(v.peak_b,3)+' °C / '+labelTime(v.peak_b_s),signed(v.min_left,3),labelTime(v.optical_s),labelTime(v.temperature_s)]]))
 };
 all('[data-track]').forEach(e=>e.onclick=()=>refinementView(e.dataset.track));
 all('.stepCell').forEach(e=>e.onclick=()=>describe(e));
 describe($('content').querySelector('[data-mass="'+r.inventory+'"][data-dt="'+r.steps.at(-1)+'"]'));
 on('backCompare',compare);on('refineCsv',()=>{const cols=Object.keys(r.records[0]);csv(S.id+'-refinement.csv',[['run_id','scene_sha','notice',...cols],...r.records.map(v=>[S.id,S.sig,r.notice,...cols.map(k=>v[k])])])})
}
function compare(){
 const s=S.s,keys=['hold','conservative','fixed','aps'].filter(k=>s.branches[k]),r=keys.map(k=>s.branches[k].summary),a=s.branches.aps.summary;
 const data=[['平均投入镜数','mean_online',1],['最少保留镜数','min_online',0],['变更镜数（去重）','changed',0],['动作总面次','total_actions',0],['峰值 FD · kW/m²','peak_fd',2],['最大 AFD 利用率','max_afd',pct],['最小复核余量 · kW/m²','min_left',3],['首次越线 · s','first',3],['首个约束','first_constraint',esc],['复核线超限 · s','optical_s',3],['原始 AFD 超限 · s','raw_s',3],['A 路峰温 · °C','peak_a',3],['B 路峰温 · °C','peak_b',3],['出口超温 · s','temperature_s',3],['吸收热量 · MWh(th)','energy',6],['恢复检查','truncated',v=>v?pill('截断','warn'):'已结束'],['原步长全过程复核','passed',v=>v?pill('模型通过'):pill('未通过','bad')]];
 const eligible=!S.review||S.review.stats.aps.passed&&S.review.stats.conservative.passed;
 const gain=a.gain_mwh!=null&&eligible?info([['相对模拟保守方案 · MWh(th)',signed(a.gain_mwh,4)],['最低保留镜数差',signed(a.min_online-s.branches.conservative.summary.min_online,0)],['出口温度余量 · °C',fmt(565-(S.review?.stats.aps.peak_c??(s.cfg.guard_inventory?Math.max(...s.branches.aps.inventory.flatMap(v=>[v.peak_a,v.peak_b])):Math.max(a.peak_a,a.peak_b))),3)]]):'<p>没有两套可比且完整通过的方案，未计算收益。</p>';
 modal('同一事件的策略对照',gain+stabilityNote()+inventoryNote(a)+table(['指标',...r.map(v=>v.title)],data.map(([label,k,style])=>[label,...r.map(v=>v[k]==null?'—':typeof style==='function'?style(v[k]):fmt(v[k],style))]))+
 `<p>${keys.length>1?'模拟保守方案在云前预撤许可范围内 '+pct(s.cfg.reserve,0)+' 的在投镜，复核通过后恢复。各策略使用相同初态、天气、时窗与分路泵策略。热量是吸收光热量，未折算发电量。':'V3 单一归档，不补造其他分支。'}</p><p>${esc(s.notice)}。${esc(s.remarks)}。</p>`+inventoryTable(s.branches.aps),
 keys.length>1?(s.motion?button('slewHere','改瞄轨迹对照'):s.pacing?button('paceHere','分批时机对照'):(!offline||BOOT.offline.trials?.length)?button('exMore','分批执行复核'):'')+(typeof Slew!=='undefined'&&Slew.supported(s)?button('slewStart','改瞄轨迹复核'):'')+button('refinedMore',S.review?'步长与库存复核':'固定动作加密复核')+button('compare3d','在三维中同步对比','primary'):'',s.id,'wide');
 if($('slewHere'))on('slewHere',()=>Slew.open());
 if($('slewStart'))on('slewStart',()=>Slew.launch());
 if($('paceHere'))on('paceHere',()=>showTiming());
 if($('exMore'))on('exMore',()=>ExecutionStudy.open());
 if($('refinedMore'))on('refinedMore',()=>refinementView());
 if($('compare3d'))on('compare3d',()=>{dismiss();$('sync').value='plan';viewBoth(true)})
}
function followRisk(d){
 const a=d?.fixed;
 if(!a)return toast('此批次未提供同格预测');
 S.fine=physicalSpot(S.s,a.spot,d.projection[0],a.afd[0]);
 S.spot=null;S.mirror=null;S.panel=S.fine.j;S.cache=null;S.layer='margin';
 if(S.dual)viewBoth(false);
 $('metric').value='spot';dismiss();paint();camTo('5')
}
function decisionDetails(){
 const d=decision(),s=S.s,b=branch(),m=b.summary,sel=d?.selected,h=d?.hold;
 let txt=d?info([['保持预测首越线',labelTime(h.first)],['首个约束',h.first_constraint||'未越线'],['预测最小余量',signed(h.min_left,3)],['可选动作数',d.considered]])+
 `<p>${esc(d.label)} · ${esc(d.reason)}。本轮在 ${labelTime(d.issue)} 发布，推演至 ${labelTime(d.end)}，求解与复核耗时 ${fmt(d.elapsed,3)} s。</p>`+
 (d.capability?`<p class="warn">仅作能力边界检查，假设 E1 立即全部撤出。${esc(d.capability.first_constraint||'未发现首次越线')}　${labelTime(d.capability.first)}。</p>`:'')+
 (sel?table(['保持与候选','最小余量','A 路峰温','B 路峰温','窗口热量 MWh(th)'],[h,sel].map((r,i)=>[i?esc(sel.label):'保持',fmt(r.min_left,3),fmt(r.peak_a,3),fmt(r.peak_b,3),fmt(r.energy,5)])):''):'<p>该归档未提供 V4 发布预测。</p>';
 if(h?.checked_kg)txt+='<p>本轮按多档库存联合筛查。余量与峰温为各档最不利值，预测轨迹统一取 '+int(h.witness_kg)+' kg/屏。实况回放取 '+int(s.cfg.inventory)+' kg/屏。</p>';
 if(d?.fixed){
   const p=d.fixed.spot;
   txt+=' <h3>同格预测 · '+esc(p.panel)+' / '+fmt(p.az_deg,4)+'° / '+fmt(p.z_m,4)+' m</h3>'+
    '<p><span class="good">保持 FD</span>　<span class="warn">保持复核线</span>　'+(sel?.fixed?'<span style="color:#80bfff">虚线为建议 FD 与建议复核线</span>':'')+'　'+esc(p.grid)+' 网格</p><canvas id="forecastChart" class="chartDetail" style="height:190px"></canvas>';
 }
 const timing=b.commands.map((v,i)=>[esc(v.label),labelTime(v.request),labelTime(v.delivered),labelTime(v.effective),labelTime(v.ack),int(v.removed),int(v.added),int(v.aimed),`<button class="link" data-command="${i}">定位</button>`]);
 txt+='<h3>实际执行序列</h3>'+(timing.length?table(['候选','请求','送达','生效','确认','撤出','投入','改瞄',''],timing):'<p>此分支没有发出调镜动作。</p>')+'<h3>实际事件复核</h3>'+
 info([['首次越线',labelTime(m.first)],['最紧管屏',m.worst?.panel||'—'],['最低余量时刻',labelTime(m.tight_s)],['原始余量',signed(m.min_raw,3)]])+
 (s.motion?'<p>原改瞄指令保持不变。转动分支从起转时刻按五次平滑运动更新光斑，到位切换分支到达目标前沿用旧光斑。未验证停镜扫掠。</p>':'<p>候选以窗口吸收热量排序，实际只提交当前周期决定。预排动作可以暂缓，未到生效时刻的镜单不会改变光斑。预测窗口内的最紧位置可能与首越线位置不同。</p>');
 if(d)txt+='<h3>逐轮发布记录</h3>'+table(['发布时刻','状态','首个约束','预计越线','建议',''],b.decisions.map((v,i)=>[labelTime(v.issue),esc(v.label),esc(v.hold.first_constraint),labelTime(v.hold.first),esc(v.reason),`<button class="link" data-issue="${i}">查看</button>`]));
 modal('调度研判与执行',txt,d?.fixed?button('trackRisk','在三维中追踪同一格','primary'):'',s.id+'  /  '+b.summary.title,'wide');
 if(d?.fixed){
   let a=d.fixed,q=sel?.fixed,lines=[];
   on('trackRisk',()=>followRisk(d));
   for(let v of [a,q].filter(Boolean)){
     lines.push([v.t.map((t,i)=>[t,v.fd[i]]),v===a?'#63e1d3':'#80bfff',v!==a],
       [v.t.map((t,i)=>[t,v.afd[i]==null?null:s.check*v.afd[i]]),v===a?'#ffc16c':'#daa3fa',v!==a])
   }
   const vals=lines.flatMap(row=>row[0].map(pt=>pt[1])).filter(v=>v!=null);
   chart($('forecastChart'),lines,Math.min(...vals)-10,Math.max(...vals)+10,h.first,d.issue,d.end,'kW/m²')
 }
 all('[data-command]').forEach(e=>e.onclick=()=>{dismiss();go(b.commands[+e.dataset.command].effective);camTo('7')});
 all('[data-issue]').forEach(e=>e.onclick=()=>{go(b.decisions[+e.dataset.issue].issue);decisionDetails()})
}
function inventoryNote(a){
 if(a.inventory_passed==null)return '';
 if(S.s.cfg.guard_inventory)return '<p>同一镜单联合校核各档库存，以下峰温与余量为名义值。各档结果见表末。</p>';
 if(!a.inventory_passed)return '<p class="warn">收益只适用于 '+int(S.s.cfg.inventory)+' kg/屏的名义库存。本次 APS 在其他库存下存在未通过样本。详见表末。</p>';
 return '<p>按名义库存复核，APS 的同一镜单在五档库存下均通过模型检查。</p>'
}
function inventoryTable(b){
 const a=b.inventory;if(!a?.length)return '';
 const result=a.filter(v=>v.passed).length;
 return '<h3>同一镜单 · 全过程库存复核　'+pill(result+' / '+a.length+' 档通过',result===a.length?'good':'warn')+'</h3>'+
 '<p>名义库存为 '+int(S.s.cfg.inventory)+' kg/屏，实况热图与盐温均按本档显示。'+(S.s.cfg.guard_inventory?'本次调度按所有档位联合复核，收益须各档都通过。':'本次调度与收益按名义库存判定。其他档位沿用实际动作与生效时刻，未重新选镜。')+'</p>'+
 table(['盐量 kg/屏','A 路峰温 °C','B 路峰温 °C','复核余量 kW/m²','超温 s','结论'],a.map(v=>[
  int(v.kg)+(v.nominal?' · 名义':''),fmt(v.peak_a,3),fmt(v.peak_b,3),signed(v.min_left,3),fmt(v.temperature_s,3),
  v.passed?pill('通过'):pill(!v.valid?'出域':v.truncated?'截断':'未通过','bad')]))
}
function saltDetails(){
 const r=current(),p=S.s.paths;
 let text=info([['单屏等效盐量',S.s.cfg.inventory+' kg'],['A 路 · kg/s',fmt(r.flow[0],3)],['B 路 · kg/s',fmt(r.flow[1],3)],['端温上限','565 °C']]);
 for(let j=0;j<2;j++){
  const path=p[j?'B':'A'];
  text+='<h3>'+(j?'B':'A')+' 路　'+path.join(' → ')+'</h3>';
  text+=table(['顺序','管屏','入口 °C','出口 °C','升温 °C','AFD 倍率'],path.map((k,i)=>{
    const x=i?r.temp[j][i-1]:290;
    return [i+1,k,fmt(x,3),fmt(r.temp[j][i],3),fmt(r.temp[j][i]-x,3),fmt(r.factor[S.s.panels.indexOf(k)],5)]
  }))
 }
 text+='<p>逐屏串联库存模型以本屏当前出口作为下一屏入口。分路流量仅为分路质量流量，尚无泵转速、单管流速与响应标定。</p>';
 if(r.demand)text+='<h3>泵响应</h3><p>'+esc(pumpClock(S.s.cfg))+'。热工步长 '+S.s.cfg.dt+' s。</p>'+table(['分路 · kg/s','采样目标','延迟目标','实际'],[0,1].map(j=>[j?'B':'A',fmt(r.demand[j]),fmt(r.delayed[j]),fmt(r.flow[j])]));
 text+=inventoryTable(branch());
 modal('双盐路热工状态',text,'',S.id+'  /  '+labelTime(r.t))
}
function heatDetail(fine=false){
 fine=fine===true&&!!S.f.r.tight;
 const f=S.f,s=S.s,[nz,na]=s.grid,i=S.spot??f.spot,r=f.r;
 let chosen=fine?physicalSpot(s,r.tight,r,r.spot_l):T.spotOf(s,i);
 const rows=T.contributions(f,chosen),p=s.panels.indexOf(chosen.panel);
 const start=Math.floor((chosen.z-s.receiver.bottom)/s.receiver.height*nz)*na+p*(na/16),v=Array.from(f.fd.slice(start,start+na/16));
 let delta=Math.max(...v.slice(1).map((u,k)=>Math.abs(u-v[k]))),sum=rows.reduce((a,b)=>a+b.q,0);
 const q=fine?r.spot_q:f.fd[i],L=fine?r.spot_l:f.afd[i];
 modal('展开管屏与逐镜贡献',info([['选中格',chosen.panel+' · '+fmt(chosen.z)+' m'],['入射 FD',fmt(q,3)],['允许 AFD',fmt(L,3)],['物理余量',signed(L==null?null:L-q,3)],['复核余量',signed(L==null?null:s.check*L-q,3)]])+
 `<div class="bar"><span>北起顺时针 · 自底向顶　${fine?esc(r.tight.grid)+' 最紧格':'192×48 展示格'}</span><span class="sub">入射 kW/m² · ${labelTime(r.t)}</span></div>
 <canvas id="spread" width="1152" height="288"></canvas><div class="bar">${s.panels.map((v,k)=>`<button class="link" data-target="${k}">${v}</button>`).join('')}</div>
 <h3>${chosen.panel} 同高度横向剖面</h3>
 <canvas id="profileLine" style="height:145px"></canvas>
 <p>相邻横向网格最大差 ${fmt(delta,2)} kW/m²。横轴是本屏由左到右的网格列号，曲线采用 192×48 展示格。相邻管热应力需要管间距、管壁与约束模型，未纳入优化目标。</p>
 <h3>主要贡献镜 · ${fmt(chosen.az,4)}°</h3>
 <p>对该格逐镜重算合计 ${fmt(sum,6)} kW/m²，热图值 ${fmt(q,6)} kW/m²。点击镜号飞至该镜。</p>`+
 table(['KKS','扇区','瞄准高度 m','局部 DNI','贡献 kW/m²','占比'],rows.slice(0,30).map(a=>[
 `<button data-unit="${a.i}" class="link">${esc(s.kks[a.i])}</button>`,s.panels[s.sectors[a.i]],fmt(f.c.pose[2*a.i+1],3),fmt(f.light[a.i]*s.cfg.dni,1),fmt(a.q,5),pct(a.q/sum,2)])),
 button('spotCsv','导出贡献表')+button('locate','高亮主要贡献镜','primary'),S.id+'  /  '+layers[S.layer],'wide');
 drawMap($('spread'),f,S.layer);let canvas=$('spread'),ctx=canvas.getContext('2d');
 ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(chosen.az/360*canvas.width-5,(1-(chosen.z-s.receiver.bottom)/s.receiver.height)*canvas.height-5,10,10);
 chart($('profileLine'),[[v.map((q,i)=>[i+1,q]),'#66e3d3']],Math.min(...v)-12,Math.max(...v)+12,null,1,v.length,'kW/m²');
 on('spread',e=>{selectSpot(mapClick(e));heatDetail()});
 all('[data-target]').forEach(e=>e.onclick=()=>{S.panel=+e.dataset.target;dismiss();camTo('5')});
 all('[data-unit]').forEach(e=>e.onclick=()=>selectMirror(+e.dataset.unit));
 on('locate',()=>{dismiss();S.spot=fine?null:i;S.fine=fine?chosen:null;S.mirror=null;paint();camTo('1')});
 on('spotCsv',()=>csv(S.id+'-contributors.csv',[['run_id','branch','t_s','side','az_deg','z_m','kks','panel','kw_m2','share'],...rows.map(a=>[S.id,S.branch,r.t,r.side,chosen.az,chosen.z,s.kks[a.i],s.panels[s.sectors[a.i]],a.q,a.q/sum])]))
}
function selectMirror(i){dismiss();S.mirror=i;S.spot=null;S.fine=null;paint();camTo('mirror')}
function findMirror(){
 modal('定位定日镜','<input id="query" style="width:100%" placeholder="输入控制箱 KKS、镜号或扇区"><div class="flex" style="margin-top:12px"><label class="check"><input id="changed" type="checkbox">只看当前请求或刚生效的动作镜</label></div><div id="found"></div>');
 const search=()=>{
  const text=$('query').value.trim().toUpperCase(),s=S.s,f=S.f,rows=[];
  for(let i=0;i<s.kks.length;i++){
    if($('changed').checked&&!S.changed.has(i))continue;
    if(text&&String(s.ids[i])!==text&&!s.kks[i].includes(text)&&s.panels[s.sectors[i]]!==text)continue;
    rows.push([`<button data-focusmirror="${i}" class="link">${esc(s.kks[i])}</button>`,s.ids[i],s.panels[s.sectors[i]],f.c.on[i]?(f.light[i]<.95?'云下在投':'在投'):'停投',f.c.on[i]?fmt(f.c.pose[2*i+1],3):'—',fmt(f.light[i]*s.cfg.dni,1)]);
    if(rows.length>=150)break
  }
  html('found','<p>最多显示前 150 面</p>'+table(['KKS','镜号','扇区','状态','高度 m','DNI'],rows));
  all('[data-focusmirror]').forEach(e=>e.onclick=()=>selectMirror(+e.dataset.focusmirror))
 };
 $('query').oninput=$('changed').onchange=search;search();$('query').focus()
}
function exportsView(){
 if(!S.s)throw Error('请先加载计算结果');
 const names={'mirrors.csv':'静态逐镜基准','motion.csv':'逐镜运动轨迹','sweep.csv':'回瞄余量对照','actions.csv':'投撤与改瞄动作','mirror_actions.csv.gz':'V3 逐镜动作','timeline.csv':'热工与能流时间轴','decisions.csv':'逐轮调度依据','candidates.csv':'候选复核','comparison.csv':'原步长策略记录','inventory.csv':'同镜单多库存复核','input.json':'原始输入','scene.json.gz':'统一场景数据','manifest.json':'版本与校验清单'};
 const files=offline?'':`<a class="filelink" href="/twin/offline/${S.id}"><b>完整离线回放</b><small>自包含 HTML · 无需网络</small></a>`+
 Object.entries(names).filter(([k])=>k==='manifest.json'||S.meta?.files[k]).map(([k,v])=>`<a class="filelink" href="/twin/download/${S.id}/${k}"><b>${v}</b><small>${k}</small></a>`).join('');
 modal('导出与溯源',`<p>${esc(S.s.notice)}。内部研究资料包含 KKS、镜位及模拟参数。</p><div class="cards">${S.review?.outcomes?'<button id="reviewedCsv"><strong>加密判定与收益</strong><small>各分支完整复核 · CSV</small></button>':''}${files}
 <button id="nowCsv"><strong>本帧逐镜状态</strong><small>${esc(S.branch)} · ${labelTime(current().t)} · CSV</small></button>
 <button id="gridCsv"><strong>本帧 16 屏网格</strong><small>FD、AFD、复核线和余量 · CSV</small></button>
 <button id="report"><strong>事件报告</strong><small>策略、动作和边界 · HTML</small></button></div>
 <p style="overflow-wrap:anywhere">SHA-256　${esc(S.sig)}</p>`,'',S.id);
 if($('reviewedCsv'))on('reviewedCsv',()=>{let rows=S.review.outcomes,keys=Object.keys(rows[0]);csv(S.id+'-reviewed.csv',[keys,...rows.map(v=>keys.map(k=>v[k]))])});
 on('nowCsv',()=>{
   const s=S.s,f=S.f,c=f.c;
   csv(S.id+'-'+S.branch+'-'+f.r.t+'-mirrors.csv',[['run_id','scenario_id','branch','second','side','kks','sector','available','on','dni','az','z','east','north','up','nx','ny','nz','notice'],...s.kks.map((k,i)=>[S.id,s.scenario.id,S.branch,f.r.t,f.r.side,k,s.panels[s.sectors[i]],s.available[i],c.on[i],f.light[i]*s.cfg.dni,c.on[i]?c.pose[2*i]:'',c.on[i]?c.pose[2*i+1]:'',...T.pos(s.xyz,i),...T.mirror(f,i).normal,s.notice])])
 });
 on('gridCsv',()=>{
   const {s,f}=S;
   csv(S.id+'-'+S.branch+'-'+f.r.t+'-grid.csv',[['run_id','scenario_id','branch','second','side','panel','az_deg','z_m','fd','afd','check','raw','margin','valid'],...Array.from(f.fd,(v,i)=>{
    const p=T.spotOf(s,i);return [S.id,s.scenario.id,S.branch,f.r.t,f.r.side,p.panel,p.az,p.z,v,f.afd[i],s.check*f.afd[i],f.afd[i]-v,f.margin[i],f.r.valid]
   })])
 });
 on('report',exportEvent)
}
function exportEvent(){
 const {s,sig,review}=S,r=current();
 const section=(title,view)=>{
   view();
   const copy=$('content').cloneNode(true);
   all('canvas',copy).forEach(canvas=>{
     const image=document.createElement('img');
     image.src=$(canvas.id).toDataURL('image/png');image.alt=canvas.id==='slewChart'?'回瞄时的全场最小余量':'发布时刻的同格预测曲线';canvas.replaceWith(image)
   });
   all('button',copy).forEach(b=>b.hasAttribute('data-slew')?b.replaceWith(b.textContent):b.remove());
   return '<h2>'+esc(title)+'</h2>'+copy.innerHTML
 };
 const parts=[section('同一事件的策略对照',compare),
   section(branch().summary.title+' · '+labelTime(r.t)+(r.side==='before'?' 生效前':'')+(s.motion?' · 改瞄轨迹复核':' · 调度研判'),s.motion?Slew.detail:decisionDetails)];
 if(s.static?.checks?.length&&(s.static.single||s.static.fixed_from))parts.push(section('静态基准与整镜约束',staticDetails));
 if(review){
   const axes=[...new Set(review.records.map(v=>v.kg))].sort((a,b)=>a-b);
   parts.push('<h2>固定动作加密复核</h2><p>下表为双路出口最高温度，单位 °C。'+(review.guard?'所有库存行均参与判定。':'仅名义库存参与判定，其余行用于敏感性分析。')+'标记 * 的样本未通过或恢复不完整。</p>');
   for(const k of ['hold','conservative','fixed','aps'].filter(k=>review.stats[k])){
    let group=review.records.filter(v=>v.branch===k);
    parts.push('<h3>'+esc(titles[k])+'</h3>'+table(['kg/屏',...review.steps.map(t=>t+' s')],axes.map(m=>[int(m)+(m===review.inventory?' · 名义':''),...review.steps.map(t=>{
     const q=group.find(v=>v.dt===t&&v.kg===m);
     if(!q)return '—';
     return '<span class="'+(q.passed?'good':'bad')+'">'+(q.valid?fmt(Math.max(q.peak_a,q.peak_b),3):'出域')+(q.passed?'':' *')+'</span>'
    })])))
   }
 }
 parts.push('<h2>复算依据</h2><p>以入射 kW/m² 同格对照，热量按吸收口径累计。泵与端点动作均为模拟假设，连续扫掠、管壁温度与应力待验证。现场保护独立保留。</p>'+
   '<p>'+(s.origin==='V4'?esc(pumpClock(s.cfg))+'。'+(s.motion?'主事件步长 '+s.cfg.dt+' s，轨迹复算步长 '+s.motion.steps.join('、'):'热工步长 '+s.cfg.dt)+' s。<br>':'')+'静态镜单　'+esc(s.static?.plan_id)+'<br>场景 SHA-256　'+esc(sig)+(review?'<br>加密复核摘要　'+esc(review.seal):'')+'</p>'+
   '<details><summary>本次归档配置</summary><pre>'+esc(JSON.stringify(s.cfg,null,2))+'</pre></details>');
 const style=`*{box-sizing:border-box}body{max-width:1070px;margin:36px auto;padding:0 24px;color:#153345;font:15px/1.65 "Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}header{border-top:5px solid #00877e;padding-top:16px}header b{letter-spacing:.14em;color:#007d78;font-size:12px}h1{font-size:32px;margin:7px 0}h2{font-size:23px;margin-top:38px;border-bottom:1px solid #9db7c7;padding-bottom:8px}h2,h3{break-after:avoid}h3{margin-top:24px}img{background:#0d1924;print-color-adjust:exact;width:100%;padding:12px;border-radius:6px;break-inside:avoid}td,th{padding:7px;border-bottom:1px solid #d5e0e6;text-align:right}th{background:#edf5f6}td:first-child,th:first-child{text-align:left}table{width:100%;border-collapse:collapse;font-size:14px}tr,.readGrid{break-inside:avoid}.readGrid{display:flex;flex-wrap:wrap;gap:12px}.readGrid div{flex:1;background:#eff6f7;padding:12px;min-width:145px}.readGrid span{font-size:12px;color:#496578;display:block}.readGrid strong{font-size:20px}.bad{color:#bc3a29}.warn{color:#945104}.good{color:#007667}.tableWrap{overflow:auto}p,pre{overflow-wrap:anywhere}pre{white-space:pre-wrap}@media print{body{margin:0;padding:0;font-size:11pt}table{font-size:9pt}.tableWrap{overflow:visible}.readGrid strong{font-size:13pt}@page{margin:16mm;size:A4}}`;
 download(S.id+'-report.html','<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>哈密一期 APS 事件报告</title><style>'+style+'</style><header><b>HAMI　 /　 APS 4.0　　 内部研究</b><h1>哈密一期 APS 事件报告</h1><p>'+esc(S.id)+' · '+esc(s.scenario.code)+' / '+esc(s.scenario.id)+' · '+esc(s.cfg.time)+'</p><p>'+esc(s.notice)+'。'+esc(s.remarks)+'</p></header>'+parts.join('')+'</html>','text/html;charset=utf-8');
 dismiss()
}
async function dayView(id){
 const h=await api('history');let a=h.days;
 id=id||a[0]?.id;let d=id?await api('day/'+id):null;
 const m=d?.margin;
 let top=`<div class="bar"><label>按左侧基准参数生成　<b>${esc(readCfg().time.slice(0,10))} · ${esc(readCfg().scenario)}</b></label><div class="flex"><label>点间预留目标 <select id="bufferDay" style="width:auto">${[...new Set([0,2,5,m?.target??0])].map(v=>option(v,v+' kW/m²')).join('')}</select></label>${button('buildDay','生成该日计划','primary')}</div></div>
 <p>以输入时刻的晴空 DNI 标定当日辐照曲线。北京时间每 15 分钟一个基准点，临界段加密。选中时刻后可继承该镜单并更改云影和泵响应。</p>`;
 if(d){
  top+=`<select id="days">${a.map(v=>option(v.id,v.date+'  /  '+v.scenario+'  /  点间目标 '+fmt(v.target||0,1)+'  /  '+v.id)).join('')}</select>
  <div style="height:14px"></div>`+info([['基准点',d.reference_count],['加密后',d.rows.length],['累计点间检查',d.checks],['提前切换区间',d.repairs?.length||0],['未解决检查点',d.unresolved]])+
  `<div class="bar"><span>${d.accepted?pill('离散检查通过'):pill('仍有未通过区间','bad')}　${esc(d.date)}</span>
  <div class="flex"><a class="link" id="dayMirrorList" href="/twin/download/${id}/schedule.zip">逐镜方案 ↓</a>${['day','intervals','clock',...(d.repairs?.length?['corrections']:[])].map((k,i)=>`<a class="link" href="/twin/download/${id}/${k}.csv">${['计划表','点间复核','全天时钟','切换记录'][i]} ↓</a>`).join('')}</div></div>
  <div id="dayMargin">${m?`<p>起点及点间最小复核余量　<strong class="${!d.accepted?'bad':m.shortfalls||m.tight.min_left<2?'warn':'good'}">${signed(m.tight.min_left,4)} kW/m²</strong>　${esc(m.tight.panel||'')}　${m.tight.time.slice(11,19)} ${esc(m.tight.side)}　·　额外目标 ${fmt(m.target,1)}　·　${m.shortfalls?pill(m.shortfalls+' 处未达目标','warn'):pill('达到目标')}</p>`:''}</div>
  <div class="columnChart">${d.rows.map((v,i)=>`<button data-row="${i}" style="height:${v.power_mw/4}%;background:${!v.gap_ok?'#dc655d':v.applied?'#f4b462':v.level?'#2d6679':'#43b6ae'}" title="${v.time.slice(11,19)} · ${fmt(v.power_mw)} MW"></button>`).join('')}</div>`+
  table(['北京时间','DNI','E1 高度 m','投入','吸收 MW','起点 / 区间余量','A / B 出口 °C','点间',''],d.rows.map((r,i)=>[r.time.slice(11,19),fmt(r.dni,1),r.e1_heights.split('|').map(v=>fmt(v,2)).join(' / '),int(r.online),fmt(r.power_mw,2),fmt(r.min_left,2)+(m&&i<d.rows.length-1?' / <span class="'+(m.intervals[i].below?'warn':'')+'">'+fmt(m.intervals[i].min_left,3)+'</span>':''),fmt(r.peak_a,1)+' / '+fmt(r.peak_b,1),r.gap_ok?pill(r.applied?'提前切换':'通过'):pill('未通过','bad'),`<button class="link" data-row="${i}">选取 ↗</button>`]))+
  '<p>'+esc(d.method)+'。显示单个时刻的稳态光热结果，未确认启停和连续切换过程。橙色表示提前切换。区间余量取起点、中点与切换前旧单的最小值，单位 kW/m²。额外预留仅用于试算提前切换，原 AFD 复核线不变。</p>'
 }
 modal('静态日计划',top,'','晴空单日  /  基准方案与点间复核','wide');
 $('bufferDay').value=m?.target??0;
 on('buildDay',()=>job('day',{cfg:readCfg(),buffer:+$('bufferDay').value}));
 if(d){
  $('days').value=id;
  on('days',()=>dayView($('days').value),'change');
  all('[data-row]').forEach(el=>el.onclick=()=>{
   let r=d.rows[+el.dataset.row],c=readCfg(),next={...d.cfg,time:r.time,dni:r.dni};
   for(const k of ['pump','pump_period','pump_phase','pump_delay','up','down','targets','weather','cloud','boost','guard_inventory','dt','delay','tail','early','lookahead'])next[k]=c[k];
   fill(next);S.ref={id,token:r.token};modify();dismiss();toast('已选 '+r.time.slice(11,19)+' 的逐镜方案，运行后加载')
  })
 }
}
function help(){
 modal('模型与操作说明',`<h3>镜场导航</h3><p>左键拖动旋转，Shift 拖动或右键拖动平移，滚轮缩放。W、A、S、D 漫游，Q / E 升降。空格播放，左右方向键逐帧，Esc 关闭。点选定日镜查看 KKS，点击管屏或展开图反查热点。</p>
 <h3>AFD 曲线与批量</h3><p>从工况栏打开曲线预览。可对照五档和五种形状，或用回放帧的盐温及流量试算。批量模式可以逐档重算，也可以固定当前归档的起始镜单做压力测试。批次在本机顺序执行，可从记录中重开。离线文件只显示已封存的网格中心值。</p>
 <h3>同一份计算结果</h3><p>播放使用已执行状态，折线的虚线表示当前发布批次对保持当前方案的预测。请求与生效之间继续使用旧镜单，生效时有两条同秒记录，可逐帧对照。双窗口可看同秒原方案与 APS，也可按预测发布时间向后查看。</p>
 <h3>能流与热工</h3><p>利用率为 FD / AFD。复核余量为 0.95 × AFD − FD，另保留物理余量。统计来自三个分辨率的全场校核，塔顶与展开图为 192 × 48 网格。额外指向误差取零，有限太阳及斜率误差形成光斑。盐路按 A、B 各 8 屏交叉串联，热惯性用等效盐量描述。短事件冻结起点的太阳几何，日计划按时刻更新。</p>
 <h3>展示与研究边界</h3><p>按 14,500 面候选镜坐标渲染；镜面为等面积示意五边形，地表由镜位高程插值。远山、云高、塔体细部与停投姿态为示意。橙色高亮表示请求或生效后 25 秒内的动作镜，实际光路仅在生效后改变。云下在投计数采用透过率低于 95%。</p>
 <p>${esc(book.notice)}。未校准真实泵阀、单管应力、扫掠与指令回执。仅限内部离线仿真，不与现场控制系统连接。</p>`)
}
let pathPoints=[];
try{pathPoints=JSON.parse(localStorage.getItem('aps4-cameras')||'[]')}catch{}
function cameraStudio(){
 const write=()=>{try{localStorage.setItem('aps4-cameras',JSON.stringify(pathPoints))}catch{}};
 modal('自定义机位与路径','<p>拖动、漫游或切换镜头后保存当前视角。保存的顺序就是飞行路径，渲染中心也能使用这些机位。</p><div class="bar"><input id="cameraName" maxlength="32" placeholder="机位名称" value="自定义 '+(pathPoints.length+1)+'">'+button('recordCam','保存当前机位','primary')+'</div>'+
 (pathPoints.length?table(['机位','距目标 m','焦距视角',''],pathPoints.map((c,i)=>[esc(c.name),fmt(c.radius,1),fmt(c.fov,1)+'°',`<button class="link" data-move="${i}">定位</button>　<button class="link" data-remove="${i}">移除</button>`])):''),
 button('savePath','导出路径')+(pathPoints.length>1?button('fly','播放路径','primary'):''),S.id);
 on('recordCam',()=>{if(pathPoints.length>=32)throw Error('最多保存 32 个连续机位');pathPoints.push({...clone(S.camera),name:$('cameraName').value});write();cameraStudio()});
 on('savePath',()=>download('hami-path.json',JSON.stringify(pathPoints,null,2)));
 all('[data-remove]').forEach(e=>e.onclick=()=>{pathPoints.splice(+e.dataset.remove,1);write();cameraStudio()});
 all('[data-move]').forEach(e=>e.onclick=()=>{dismiss();$('camera').value='free';S.camera=clone(pathPoints[+e.dataset.move]);draw()});
 if($('fly'))on('fly',()=>{
   dismiss();$('camera').value='free';const start=performance.now(),key=++S.anim;
   const move=now=>{if(key!==S.anim)return;const u=Math.min((now-start)/4000,pathPoints.length-1),i=Math.min(Math.floor(u),pathPoints.length-2);S.camera=T.interpolate(pathPoints[i],pathPoints[i+1],u-i);draw(true);if(u<pathPoints.length-1)requestAnimationFrame(move);else draw()};
   requestAnimationFrame(move)
 })
}
async function movies(request=null){
 const run=S.id;
 const title=S.s.motion?'回瞄途中':S.s.pacing?'分秒之间':'云散之前';
 const pair=S.s.motion?'到位切换与平滑改瞄':S.s.pacing?'原发令时机与分批重排':'原镜单与 APS';
 const shots=Object.entries(cams).slice(0,8).map(([v,n])=>`<label class="check"><input type="checkbox" class="shot" value="${v}" ${['1','3','5','7'].includes(v)?'checked':''}>CAM-0${v}　${n}</label>`).join('');
 modal('Blender 渲染中心',`<div class="filmBudget" id="filmBudget">正在核对本次结果…</div>
 <div id="films"><p class="warn" id="noClips" hidden>此运行编号尚未渲染。</p><div id="filmJobs"></div></div>
 <h3>新建离线任务</h3><div class="fields">
 <label>分支<select id="movieBranch"></select></label>
 <label>镜头编排<select id="story"><option value="custom">选择预设镜头</option>${S.s.origin==='V4'?'<option value="story">《'+title+'》工程分镜</option>':''}${pathPoints.length>1?'<option value="path">我的飞行路径</option>':''}</select></label>
 <label>时长 · 秒<input type="number" id="duration" value="15" min="1" max="120"></label>
 <label>分辨率<select id="width"><option value="1920">1920 × 1080</option><option value="1280">1280 × 720</option><option value="640">640 × 360</option></select></label>
 <label>起始时刻 · s<input type="number" id="movieStart" value="${current().t}"></label>
 <label>播放速度 · 倍<input type="number" id="movieSpeed" value="4" min=".25" max="100"></label>
 <label>帧率<select id="movieFps"><option value="24">24 fps</option><option value="30">30 fps</option><option value="12">12 fps</option></select></label>
 <label>采样<select id="movieSpp"><option value="12">预览 · 12</option><option value="32">精细 · 32</option><option value="48">高质量 · 48</option><option value="64">成片 · 64</option></select></label>
 ${shots}</div><p>自选镜头从指定秒开始，到达事件末端后保持末帧。工程分镜自动使用完整事件，比较${pair}，忽略手工开始秒和倍速。</p>`,
 button('refreshMovies','刷新')+button('render','提交 Blender 渲染','primary'),S.id,'cinema');
 options('movieBranch',Object.fromEntries(Object.keys(S.s.branches).map(k=>[k,titles[k]])),S.branch);
 on('story',()=>{const story=$('story').value==='story';for(let k of ['movieStart','movieSpeed','movieBranch'])$(k).disabled=story;all('.shot').forEach(e=>e.disabled=$('story').value!=='custom');if(story){$('duration').value=S.s.motion||S.s.pacing?48:60;$('movieSpp').value=S.s.motion?'64':'32';$('movieBranch').value='aps'}},'change');
 on('render',()=>queueFilm({id:S.id,sha:S.sig,branch:$('movieBranch').value,style:$('story').value,fps:+$('movieFps').value,samples:+$('movieSpp').value,width:+$('width').value,duration:+$('duration').value,start:+$('movieStart').value,speed:+$('movieSpeed').value,cameras:all('.shot:checked').map(e=>e.value),path:$('story').value==='path'?pathPoints:[]}))
 return Cinema.bind(run,request)
}
async function queueFilm(data){
 const {job}=await api('render',data);dismiss();show('movieDot');toast('已加入独立渲染队列 · '+job);
 try{let r;do{await wait(3000);r=await api('job/'+job)}while(r.running);toast(r.failed?r.message:'渲染任务已结束 · '+r.result,r.failed)}finally{show('movieDot',false)}
}
async function boot(){
 try{
  document.body.classList.toggle('sealed',offline);
  fill(defaults);bind();S.renderer=T.renderer($('field'));
  const p=new URLSearchParams(location.search);
  if(!offline&&p.has('v3')){await job('import',{id:p.get('v3')});return}
  let id=offline?BOOT.offline.id:p.get('run')||(await api('history')).default;
  if(!id){show('cover',false);await runNow();return}
  await load(id,true);
  if(p.has('t')&&Number.isFinite(+p.get('t')))go(+p.get('t'));
  if(Object.hasOwn(S.s.branches,p.get('branch')))switchBranch(p.get('branch'));
  switch(p.get('view')){
   case 'slew':if(S.s.motion)Slew.open(p.has('t')?S.sec:null);else if(Slew.supported(S.s))compare();break;
   case 'timing':if(S.s.pacing)showTiming(p.has('t')?S.sec:null);break;
   case 'compare':compare();break;
   case 'afd':AfdStudy.open();break;
   case 'batch':if(!offline){if(p.has('batch'))await AfdStudy.results(p.get('batch'));else await AfdStudy.historyView()}break;
   case 'static':staticDetails();break;
   case 'day':if(!offline)await dayView(p.get('day'));break;
   case 'review':if(S.s.origin==='V4')refinementView();break;
   case 'execution':if(S.s.origin==='V4')await ExecutionStudy.open(p.get('trial'));break;
   case 'pace':if(S.s.origin==='V4')await ExecutionStudy.open(p.get('trial'),true,p.get('pace'));break;
   case 'movie':if(!offline)await movies({clip:p.get('clip'),frame:p.get('frame')});break;
   case 'risk':{
    const rows=S.s.branches.aps.decisions;
    const d=p.has('issue')?rows.find(v=>v.issue===+p.get('issue')):rows.find(v=>v.selected&&v.hold.first!=null&&v.state==='act')||rows.find(v=>v.fixed);
    followRisk(d);break
   }
  }
 }catch(e){cover('当前场景无法显示',e.message,true);fail(e)}
}
boot();
