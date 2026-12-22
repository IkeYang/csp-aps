'use strict';
const HamiCases=(()=>{
 let catalogue=null,detail=null,which=null,step=0,left=null,right=null,layout=null,branch='aps',
     seconds=0,before=false,moving=false,speed=2,split=false,lastPaint='',selected=null,
     runClock=0,moment=0,pending=false,rerun=false,animation=0,nonce=0,filter='全部',scope=null,
     heatLayer='margin',heatFrame=null,heatCell=null,timelines=new Map(),trendMetric='margin',trendAgainst='hold',trendHover=null,
     jobsTimer=0,trendTicket=0,resizeObserver=null,renderedTrend=null,exampleView='weather',dni=null,dniHistory=null,dniSector=null;
 let mapRequest=null,pin=null,pinPoint=null,linkViews=true,activeSide='right',panes={left:null,right:null};
 let fetchFrame=null,requestedMode='',range=[0,0],railObserver=null;
 const TYPE_FIELDS="HAMI CASE LIBRARY";
 function current(){return (location.hash.split('/')[1]||'').toUpperCase()}
 function requestedSecond(){
  const text=location.hash.split('/')[2];
  return /^\d+(?:\.\d+)?$/.test(text||'')&&Number.isFinite(+text)?+text:null
 }
 function weatherPair(d){
  // The optical archive supplies the last shaded edge, midpoint and
  // restoration on the physical clock. Do not impose the B event clock on
  // cases whose actual clearing, pump parameters or timing differ.
  const tiles=d.groundStrip||[];
  let j=tiles.length-1;
  const lit=v=>Math.abs(v.mean-v.clear)<1.e-3;
  while(j>=0&&lit(tiles[j]))j--;
  if(j<0||j===tiles.length-1)return null;
  let from=tiles[j];
  if(j>0&&tiles[j-1].mean<from.mean)from=tiles[j-1];
  return [from.at,tiles[j+1].at]
 }
 async function displayRequestedPair(A){
  const request=mapRequest;
  if(!request||!heatFrame)return;
  mapRequest=null;
  const frame=heatFrame,epoch=nonce;
  if(branch!=='aps'||seconds!==request.end||before||moving)return;
  try{
   const base=await A.api('/cases/'+which.id+'/frame?time='+request.start+'&side=after&branch=aps');
   if(epoch!==nonce||heatFrame!==frame||moving||location.hash!==request.hash)return;
   dni.openPair(HamiScene.response(base,layout))
  }catch(err){if(epoch===nonce)A.toast(err.message)}
 }
 function leave(){
  fetchFrame?.abort();fetchFrame=null;railObserver?.disconnect();panes={left:null,right:null};
  dni?.destroy();dni=null;dniHistory=null;dniSector=null;mapRequest=null;
  nonce++;trendTicket++;clearTimeout(jobsTimer);resizeObserver?.disconnect();renderedTrend=null;moving=false;pending=false;rerun=false;cancelAnimationFrame(animation);
  left?.close();right?.close();left=null;right=null;which=null;detail=null;heatFrame=null;timelines.clear()
 }
 function health(A){
  const el=A.el('case-live-status');
  if(!el)return;
  const v=A.status?.virtual;
  const file=A.source==='file',ok=A.frame?.quality==='good',state=file?(ok?'监视后台 · 只读汇总持续采样，未做逐镜研判':'监视后台 · 只读数据中断或无效'):!ok?'监视后台 · 虚拟数据中断':v?.paused?'监视后台 · 虚拟数据中断':v?.state==='good'?'监视后台 · 持续采样':'监视后台 · 等待有效数据';
  el.textContent=state;el.className='notice-banner '+(ok&&(file||v?.state==='good')?'neutral':'')
 }
 async function enter(A){
  scope=A;const selection=current(),el=A.el('cases-page');
  if(which?.id===selection&&detail?.run&&left){initialStep(A);return}
  if(which?.id!==selection||!el.children.length){
   leave();which=null;detail=null;
   el.classList.remove('case-open');
   el.innerHTML=A.heading(TYPE_FIELDS,'案例中心','从工程问题出发，查看同一工况下的镜位、热流与盐路响应。')+
     '<div class="notice-banner neutral" id="case-live-status">监视后台 · 持续采样</div><div id="case-content" class="work-stack"><div class="inspector-empty">正在读取封存算例。</div></div>'
  }
  health(A);
  try{
   catalogue=await A.api('/cases');
   if(A.page!=='cases'||current()!==selection)return;
   if(selection){
    which=catalogue.cases.find(x=>x.id===selection)||exampleById(selection);
    if(!which&&/^AFD-[0-9]{8}-[0-9]{6}-[A-F0-9]{6}$/.test(selection))which={id:selection,title:'独立试算',run:selection};
    if(which){step=0;await openCase(A,which);return}
   }
   library(A)
  }catch(err){if(A.page==='cases'&&current()===selection&&A.el('case-content'))A.el('case-content').innerHTML='<div class="inspector-empty">'+A.escape(err.message)+'</div>'}
 }
 function library(A){
  const b=A.el('case-content'),kinds=['全部',...new Set(catalogue.cases.map(x=>x.type))];
  const cards=catalogue.cases.filter(x=>filter==='全部'||x.type===filter);
  b.innerHTML=`<section class="card lesson-intro"><div><h2>用一次云散看懂 APS</h2><p>先看原热点，再比较泵响应和末屏盐温。归档与虚拟实时相互独立。</p></div><div class="work-actions">
    ${catalogue.cases.some(x=>x.id==='B'&&x.run)?'<a class="button primary" href="#cases/B/112">对照光照恢复时刻</a><a class="button" href="#cases/B">从请求开始</a>':'<p>未加载慢泵归档</p>'}
    ${catalogue.cases.some(x=>x.id==='EARLY')?'<a class="button" href="#cases/EARLY">早散失败对照</a>':''}</div></section>`+
   '<div class="afd-profile-card"><div><b>AFD 曲线与工况试算</b><p>从慢泵云散起步，或进入任一三维案例更改模拟限值。</p></div><button type="button" class="button afd-entry" id="trial-new">'+A.icon('activity')+'AFD 曲线设置</button></div><div id="case-examples" class="card"></div><div class="afd-archive" id="trial-records"></div>'+
   '<div class="work-actions"><span class="seg" id="case-filters">'+kinds.map(s=>'<button data-filter="'+A.escape(s)+'" aria-pressed="'+(s===filter)+'">'+s+'</button>').join('')+'</span>'+
   A.pill(catalogue.cases.length+' 个案例 / '+catalogue.cases.reduce((v,x)=>v+x.steps.length,0)+' 个讲解步骤')+'</div><div class="case-library">'+cards.map(x=>
   '<a href="#cases/'+x.id+'" class="case-tile"><span class="case-number">'+String(x.number).padStart(2,'0')+'</span><h3>'+A.escape(x.title)+'</h3>'+
   '<p>'+A.escape(x.question)+'</p><small>'+A.escape(x.type)+' · '+x.steps.length+' 步 '+A.icon('arrow-right')+'</small></a>').join('')+
   '</div><div style="margin-top:8px"><h2 style="font-size:17px">后续案例</h2><p class="muted" style="font-size:12px">以下工况待独立计算和归档。</p></div>'+
   '<div class="case-library">'+catalogue.planned.map(x=>'<div class="case-tile pending"><span class="case-number">'+String(x.number).padStart(2,'0')+'</span><h3>'+A.escape(x.title)+'</h3><p>'+A.escape(x.question)+'</p></div>').join('')+'</div>';
  comparison(A);trialList(A);
  A.el('case-filters').querySelectorAll('button').forEach(btn=>btn.addEventListener('click',()=>{filter=btn.dataset.filter;library(A)}));
 }
 async function openCase(A,data){
  const key=++nonce,p=A.el('case-content');
  p.innerHTML='<div class="work-actions"><a class="button ghost" href="#cases">返回全部案例</a><a class="button" href="#monitor">返回当前监视</a></div><div class="inspector-empty">核对 '+A.escape(data.title)+' 的关联归档。</div>';
  const d=await A.api('/cases/'+encodeURIComponent(data.id));
  if(key!==nonce||A.page!=='cases')return;
  detail=d;
  if(d.lesson){which=data=d.lesson}
  A.el('cases-page').classList.toggle('case-open',!!d.run);
  window.scrollTo(0,0);
  const poster='<div class="case-stage" id="case-stage"><canvas id="case-canvas" aria-label="封存算例三维回放"></canvas><canvas id="case-canvas2" aria-label="同刻对照回放" hidden></canvas>'+
   '<div id="case-optical-key" class="overlay-key"></div><div class="stage-guide"><span id="case-mode">封存仿真</span></div><div class="compare-labels" id="case-compare-labels" hidden><span id="case-label1"></span><span id="case-label2"></span></div><div class="scene-hud" id="case-hud"></div></div>';
  const playCtrl='<div class="case-scene-controls" id="case-controls"><div class="work-actions"><button class="button primary" id="case-play">'+A.icon('play')+'播放</button>'+
   '<select class="select" id="case-branch" aria-label="选择回放策略">'+(d.branches||[]).map(o=>'<option value="'+o.code+'">'+A.escape(o.label)+'</option>').join('')+'</select>'+
   '<button class="button" id="case-split" aria-pressed="false">同步对照</button><select class="select" id="case-speed" aria-label="回放速度"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1">1×</option><option value="2" selected>2×</option><option value="8">8×</option></select>'+
   '<select class="select" id="case-camera" aria-label="案例机位"><option value="hero">全景</option><option value="aerial">航拍</option><option value="low">低空</option><option value="tower">塔顶</option><option value="overhead">俯视</option><option value="mirror">单镜跟踪</option>'+HamiOptics.faceOptions+'<option value="salt">盐路透视</option><option value="free">自由视角</option></select>'+
   '<button class="button ghost" type="button" id="case-optics">光路与选镜</button>'+
   '<select class="select" id="case-side" aria-label="动作生效前后"><option value="after">生效后</option><option value="before">生效前</option></select><span id="case-time" class="muted">等待画面</span></div>'+
   '<input id="case-slider" aria-label="案例时间" type="range" min="'+(d.start||0)+'" max="'+(d.end||360)+'" step="'+(data.id==='M'?.03125:.25)+'" value="'+(d.start||0)+'"><div class="case-event-track" id="case-event-track" aria-label="关键事件时间点"></div></div>';
  p.innerHTML=caseView(A,d,data,poster,playCtrl);
  if(d.run){
   A.el('case-live-slot').append(A.el('case-live-status'));
   void HamiAfd.options(A).then(book=>{
    if(key!==nonce||!A.el('case-source-label'))return;
    A.el('case-source-label').textContent=d.case==='EARLY'?'提前 6 秒 · 原时序与滚动重算':d.lesson?d.source+' · '+HamiAfd.scopeName(d.afd.scope):
      book.weather[d.operation.weather]+' · '+book.pumps[d.operation.pump]+' · '+book.modifiers[d.afd.modifier];
    A.el('case-source-label').title=d.source+' · '+d.run
   }).catch(()=>{});
   layout=HamiScene.layout(d.geometry);
   left=new HamiScene.Viewer(A.el('case-canvas'),{picked:(hit,f)=>picked(A,hit,f,split?'left':'right'),dragged:c=>{A.el('case-camera').value='free';if(linkViews&&split)right?.share(c)}});
   dni=HamiDni.mount(A,A.el('case-stage'),{
    viewers:()=>[left,right],camera:A.el('case-camera'),
    pick:mirror=>followMirror(A,mirror),
    title:data.title,frames:d.groundStrip,start:d.start,end:d.end,seek:t=>jump(A,t),running:()=>moving,
    play:()=>A.el('case-play').click(),
    curve:p=>traceDni(A,p)
   });
   pin=pinPoint=null;linkViews=true;activeSide='right';range=[d.start,d.end];
   step=0;split=false;before=false;lastPaint='';speed=2;seconds=d.start;branch='aps';selected=null;heatLayer='margin';heatFrame=null;heatCell=null;timelines=new Map();trendMetric=d.case==='EARLY'?'temp':'margin';trendAgainst=d.branches.some(x=>x.code==='fixed')?'fixed':'hold';trendHover=null;
   A.el('case-trend-metric').value=trendMetric;
   dniHistory=HamiDni.history(A,A.el('dni-history'),d,{open:dni.open,seek:t=>jump(A,t),
    selected:()=>trendMetric==='dni'?dniSector:null,curve:p=>traceDni(A,p),
    preview:t=>{trendHover=t;void paintTrend(A)}});
   attach(A);bindPair(A);summary(A);actionLedger(A);eventTrack(A);bindHeat(A);bindTrend(A);void paintTrend(A)
  }
  initialStep(A)
 }
 function initialStep(A){
  if(!detail.run){selectStep(A,0);return}
  mapRequest=null;dni?.close();selected=null;heatCell=pin=pinPoint=null;activeSide='right';lastPaint='';
  A.el('pin-clock').setAttribute('aria-pressed','false');A.el('same-clock').setAttribute('aria-pressed','true');
  A.el('pair-pin').textContent='固定左帧';
  const t=requestedSecond();
  const [, , , tag, choice]=location.hash.split('/');
  if(t!=null&&tag==='branch'&&detail.branches?.some(v=>v.code===choice)&&t>=detail.start&&t<=detail.end){
   branch=choice;A.el('case-branch').value=branch;before=false;A.el('case-side').value='after';compareOptions(A);jump(A,t);return
  }
  if(t!=null){
   const parts=location.hash.split('/');
   if(parts[3]==='dni'&&/^\d+(?:\.\d+)?$/.test(parts[4]||'')){
    const start=+parts[4];
    if(start>=detail.start&&start<=detail.end&&t>=detail.start&&t<=detail.end)
     mapRequest={start,end:t,hash:location.hash}
   }
   const i=which.steps.findIndex(s=>s.play?.time===t&&s.play.branch==='aps');
   if(i>=0){selectStep(A,i);return}
   const context=which.steps.reduce((best,s,j)=>s.play?.time<=t&&s.play.time>=(which.steps[best]?.play?.time??-1)?j:best,-1);
   selectStep(A,Math.max(0,context),false);
   branch='aps';A.el('case-branch').value=branch;before=false;A.el('case-side').value='after';compareOptions(A);jump(A,t);return
  }
  const cloud=which.id.startsWith('SIM-')&&detail.operation.weather!=='clear'?
   which.steps.findIndex(s=>s.tag==='云影'||s.tag==='零动作'):-1;
  selectStep(A,Math.max(0,cloud))
 }
 function comparison(A){
  const slot=A.el('case-examples'),groups=catalogue.examples;
  if(!groups?.weather?.length&&!groups?.limits?.length){slot.hidden=true;return}
  const limits=exampleView==='limits',rows=groups[exampleView];
  const intro=limits?'同一次慢泵云散 · 改变 E1 限值曲线与修正方式，按各自限值重算初始镜单。':
   '同一 S3-P0 限值、E1 流量修正与晴空镜单 · 只改变天气和泵响应。';
  slot.innerHTML=`<div class="card-head"><div class="title-cluster"><span class="card-symbol">${A.icon('activity')}</span>
   <div><h2>常见工作情况</h2><p>${intro}</p></div></div>
   <div class="seg"><button type="button" data-example-view="weather" aria-pressed="${!limits}">天气与泵</button>
    <button type="button" data-example-view="limits" aria-pressed="${limits}">AFD 对照</button></div></div>
   <div class="example-cards">${rows.map(x=>{
    const name=limits?x.profile:x.weather,op=limits?x.scenario+' · '+x.modifier:x.weatherNote;
    const action=x.actions?x.actions+' 次动作':'零调镜';
    const outcome=x.held?'保持原单通过':x.first!=null?'原单 '+A.number(x.first,2)+' s 越线':'保持原单未通过';
    return `<a class="example-tile" href="#cases/${x.id}">
     <div><strong>${A.escape(name)}</strong>${A.icon('arrow-right')}</div>
     <p>${A.escape(op)}</p><div><b class="${x.passed?'':'bad'}">${action}</b><span>${x.passed?'APS 通过':'APS 未通过'}</span></div>
     <small class="${x.held?'':'bad'}">${outcome}</small>
     <div class="example-value"><span>最低在投</span><b>${A.number(x.minOnline)} 面</b></div>
     <div class="example-value"><span>吸热差</span><b>${x.gain==null?'不比较':A.signed(x.gain,4)}</b></div>
    </a>`
   }).join('')}</div><p class="example-foot">吸热差为六分钟内动态 APS 相比模拟保守预撤的增量，单位 MWh(th)。任一分支未通过时不比较。所有结果均为模拟工况。</p>`;
  slot.querySelectorAll('[data-example-view]').forEach(b=>b.onclick=()=>{exampleView=b.dataset.exampleView;comparison(A)})
 }
 function exampleById(id){
  return [...(catalogue?.examples?.weather||[]),...(catalogue?.examples?.limits||[])].find(x=>x.id===id)
 }
 function trialList(A){
  clearTimeout(jobsTimer);
  const area=A.el('trial-records'),key=nonce;
  if(!area)return;
  async function fetchJobs(){
   if(!area.isConnected||A.page!=='cases'||nonce!==key)return;
   try{
    const {items}=await A.api('/afd/jobs');
    if(!area.isConnected||A.page!=='cases'||nonce!==key)return;
    const names={complete:'已封存',running:'计算中',queued:'准备中',failed:'未完成'};
    area.innerHTML=items.map(j=>`<div class="afd-job card">
     ${A.pill(names[j.state],j.state==='failed'?'warn':j.state==='complete'?'good':'neutral')}
     <b>${A.escape(j.title)}</b><small>${A.escape(j.id.slice(-6))} · ${A.wall(j.updated)} · ${A.escape(j.state==='complete'?(j.passed?'APS 通过模型复核':'APS 未通过模型复核'):j.message)}</small>
     ${j.state==='complete'?`<a class="text-button accent" href="#cases/${A.escape(j.id)}">查看回放 ${A.icon('arrow-right')}</a>`:''}
     </div>`).join('')||'<small class="muted">还没有独立试算。可从任意带三维记录的案例打开 AFD 曲线设置。</small>';
    if(items.some(x=>['queued','running'].includes(x.state)))jobsTimer=setTimeout(fetchJobs,1800)
   }catch(err){area.textContent=err.message}
  }
  void fetchJobs();
  area.onchange=()=>{clearTimeout(jobsTimer);void fetchJobs()};
  A.el('trial-new').onclick=async()=>{
   try{await HamiAfd.fromCase(A,await A.api('/cases/B'))}catch(err){A.toast(err.message)}
  }
 }
 function caseView(A,d,data,poster,controls){
  const e=A.escape;
  const evidence=A.card('归档依据','时间、策略和画面共用封存结果','shield',`<div class="work-body"><p>${e(data.takeaway)}</p>
    <dl class="details-list"><dt>来源</dt><dd>${e(data.citation)}</dd><dt>参考</dt><dd>${e(data.source)}</dd>
    ${d.run?`<dt>运行编号</dt><dd>${e(d.run)}</dd><dt>AFD 编号</dt><dd>${e(d.scenarioId)}</dd>`:''}
    <dt>结果摘要</dt><dd class="mono">${e(d.sha?.slice(0,24)||'见试验记录')}</dd></dl></div>`);
  const steps=A.card('值班员复盘',data.question,'book','<div class="work-body" id="case-steps"></div>');
  const back='<a class="button ghost" href="#cases">全部案例</a>';
  if(!d.run)return `<div class="work-actions">${back}<a class="button" href="#monitor">返回当前监视</a></div>
    <div class="work-grid">${A.card(data.title,data.question,'book','<div class="work-body" id="case-evidence"></div>')}
     <div class="work-stack">${steps}${evidence}</div></div>`;
  const layerButtons=[['fd','FD'],['afd','AFD'],['ratio','利用率'],['margin','余量']].map(([v,l])=>
    `<button type="button" data-case-layer="${v}" aria-pressed="${v==='margin'}">${l}</button>`).join('');
  const metrics={margin:'全场最小复核余量',spot:'固定格 FD 与复核线',afd:'固定格允许 AFD',panelFD:'单屏峰值 FD',panelMargin:'单屏最小复核余量',panelOutlet:'本屏与下游出口盐温',power:'吸收功率',temp:'两路出口盐温',flow:'两路盐流量',dni:'镜场平均 DNI',online:'在投镜数'};
  const pair=weatherPair(d);
  return `<div class="case-bar">
    ${back}<h1>${e(data.title)}</h1>
    <small id="case-source-label">${e(d.source)}</small>
    <div id="case-live-slot"></div>
    ${pair?`<a id="case-dni-quick" class="button ghost" href="#cases/${e(data.id)}/${pair[1]}/dni/${pair[0]}" title="动态 APS · 地面 DNI ${pair[0]} → ${pair[1]} s">${A.icon('layers')}云散前后</a>`:''}
    <button id="case-afd" class="button afd-entry" type="button">${A.icon('activity')}AFD 曲线设置 <b>${e(d.scenario)}</b></button>
    <a class="button ghost" id="case-to-studio" href="#render/${e(data.id)}">${A.icon('film')}渲染</a>
    <a class="button ghost" href="#monitor">返回当前监视</a>
  </div>
  ${compareDesk(A,d,pair,controls)}
  <div class="case-desk">
   <section class="card case-field">${poster}
    <form class="mirror-lookup" id="mirror-select">
     <button type="button" class="button" aria-pressed="true" id="independent-camera">相机联动</button>
     <select class="select small" id="mirror-pane" aria-label="查镜窗口"><option value="right">右窗</option><option value="left">左窗</option></select>
     <input id="mirror-key" class="select small" required placeholder="镜号或 KKS" aria-label="镜号或 KKS">
     <button class="button" type="submit">跟踪镜面</button>
    </form>
    <div class="case-review-status" id="case-event-status"></div>
   </section>
   <section class="card case-thermal">
    <div class="case-thermal-head"><h2>${A.icon('layers')}管屏热流记录</h2>
     <button id="case-heat-settings" type="button" class="text-button accent">AFD 设置 ${A.icon('settings')}</button></div>
    <div class="case-kpis" id="case-kpis"></div>
    <div class="case-heat-toolbar"><div class="seg" id="case-heat-layers" aria-label="吸热器热流图层">${layerButtons}</div>
     <button type="button" class="text-button accent" id="case-profile">单屏剖面 ${A.icon('arrow-right')}</button></div>
    <div class="case-heat-wrap"><canvas tabindex="0" id="case-heatmap" width="768" height="192" aria-label="吸热器 16 屏展开热流图，屏底在下，屏顶在上"></canvas></div>
    <div class="case-heat-panels" id="case-heat-panels"></div>
    <div class="case-scale" id="case-scale"></div>
    <div class="case-heat-value"><span id="case-heat-value"></span><button id="case-track-cell" type="button" class="text-button accent">跟踪此格</button></div>
    <div class="case-trains" id="case-trains"></div>
   </section>
  </div>
  <div class="pick-details" id="case-pick" hidden></div>
  <section class="card case-chart-card">
   <div class="case-trend-head"><h2>${A.icon('activity')}过程曲线</h2><div class="case-trend-selects">
    <label>指标<select id="case-trend-metric" class="select">${Object.entries(metrics).map(([v,name])=>`<option value="${v}">${name}</option>`).join('')}</select></label>
    <label>对照<select id="case-trend-against" class="select"></select></label>
    <span id="case-weather-compare" hidden>各策略共用天气</span>
    <button type="button" class="text-button accent" id="case-export">${A.icon('download')}记录 CSV</button>
   </div><span id="case-trend-readout" class="muted">—</span></div>
   <div class="case-trend-wrap"><canvas id="case-trend" aria-label="过程曲线，点击或拖动定位，左右键步进" tabindex="0"></canvas>
     <div id="case-trend-tip" class="case-trend-tip" hidden></div></div>
   <div class="case-trend-legend" id="case-trend-legend"></div>
   <section class="dni-history" id="dni-history"></section>
  </section>
  <div class="case-review-grid">
   ${steps}
   ${A.card('动作与风险时间线','选择关键事件，定位请求、生效与下游响应','activity','<div class="work-body case-action-ledger" id="case-action-ledger"></div>')}
  </div>
  ${A.card('如果选择另一种运行方式','同一起始镜单、天气和泵模型 · 仅通过分支参与收益比较','shield','<div id="case-outcomes-side"></div>')}
  ${A.card('全程复核明细','局部热流和出口温度越线分别统计','activity','<div class="table-scroll" id="case-summary"></div>')}
  <div class="work-grid">
   ${A.card('同一热点的逐镜贡献','该表使用多网格复核记录，独立于展开图的显示网格','crosshair','<div class="case-audit" id="case-audit"></div>')}
   ${evidence}
  </div>`
 }
 function compareDesk(A,d,pair,controls){
  const button=(id,text,tip='')=>`<button class="text-button" type="button" id="${id}" title="${tip||text}">${text}</button>`;
  const pane=side=>`<article class="card paired-pane" id="pair-${side}" data-pane="${side}">
   <div class="paired-heading"><h2></h2><span></span></div>
   <div class="paired-reading"></div><div class="panel-marks" aria-label="按屏定位">
    ${d.geometry.panels.map((p,j)=>`<button data-index="${j}" type="button">${A.escape(p)}</button>`).join('')}
   </div>
   <canvas width="768" height="192" tabindex="0" aria-label="${side==='left'?'左':'右'}窗同格对照，方向键选格，回车定位极值"></canvas>
   <div class="paired-facts"></div>
   <div class="paired-detail"><button type="button" data-extreme class="text-button accent"></button><button type="button" data-dump class="text-button">网格 CSV</button></div>
   </article>`;
  return `<section aria-label="两窗策略对比" class="comparison">
   <div class="card comparison-summary">
    <div><div id="pair-kind">核对封存帧</div><h2 id="pair-result">正在读取两窗</h2><div id="pair-status"></div></div>
    <div class="comparison-tools">
     <div class="seg" id="pair-modes"><button id="same-clock" aria-pressed="true" type="button">同刻对比</button><button id="pin-clock" aria-pressed="false" type="button">前后对比</button></div>
     <div>${button('pair-swap','交换左右')}${button('pair-reset','复位')}${button('pair-export','导出对照')}</div>
     <p id="pair-origin"></p>
    </div>
   </div>
   <div class="comparison-tools-row">
    <div id="pair-anchor"></div><button class="text-button accent" type="button" id="pair-lock">固定此格</button>
    <select class="select small" id="pair-layer" aria-label="对照图层">
     ${Object.entries(HamiInspect.layers).filter(([k])=>k!=='material').map(([k,name])=>`<option value="${k}">${name}</option>`).join('')}
    </select>
    <div id="pair-legend" class="aps-legend"></div>
   </div>
   <div class="paired">${pane('left')}${pane('right')}</div>
   <div class="card playback-card">${controls}
    <div class="pair-rail">
     <div class="work-actions">
      ${button('pair-prev','−1 s','后退一秒')}${button('pair-next','+1 s','前进一秒')}
      ${pair?button('pair-cloud',pair.join(' → ')+' s 云散','锁定云散前的左帧'):''}
      ${button('pair-pin','固定左帧')}<span id="pair-range"></span>
     </div>
     <div class="work-actions"><span id="pair-bounds"></span>${button('pair-zoom','局部时间轴')}${button('pair-all','全程')}</div>
    </div>
    <div id="pair-events"></div>
   </div>
   <div id="pair-reason" class="card"></div>
  </section>`
 }
 function bindPair(A){
  const g=A.el,pair=weatherPair(detail);
  const resetPick=()=>{
   selected=null;heatCell=null;pinPoint=null;activeSide='right';g('case-pick').hidden=true;delete g('case-pick').dataset.selection;
   left?.setOptions({top:null,mirror:null,spot:null});right?.setOptions({top:null,mirror:null,spot:null});
  };
  function modes(time=null){
   pin=time;resetPick();
   g('pin-clock').setAttribute('aria-pressed',String(pin!==null));
   g('same-clock').setAttribute('aria-pressed',String(pin===null));
   g('pair-pin').textContent=pin==null?'固定左帧':'左帧 '+A.number(pin,2)+' s · 重新固定';
   g('case-trend-against').disabled=pin!=null;
   if(pin!==null)pinPoint=seconds;
   if(trendAgainst==='none')compareOptions(A)
  }
  g('same-clock').onclick=()=>{modes();jump(A,seconds)};
  g('pin-clock').onclick=g('pair-pin').onclick=()=>{modes(seconds);jump(A,seconds)};
  g('pair-swap').onclick=()=>{
   resetPick();pause(A);
   if(pin!=null){const t=pin;modes(seconds);pinPoint=t;jump(A,t)}
   else if(trendAgainst!=='none'){
    [branch,trendAgainst]=[trendAgainst,branch];g('case-branch').value=branch;compareOptions(A);jump(A,seconds)
   }
  };
  g('pair-reset').onclick=()=>{
   modes();branch=detail.branches.some(b=>b.code==='aps')?'aps':detail.branches[0].code;
   trendAgainst=detail.branches.some(x=>x.code==='fixed')?'fixed':'hold';
   g('case-branch').value=branch;g('case-side').value='after';before=false;compareOptions(A);
   heatLayer='margin';g('pair-layer').value=heatLayer;
   g('case-heat-layers').querySelector('[data-case-layer="margin"]').click();
   g('pair-all').click();lastPaint='';initialStep(A)
  };
  if(pair)g('pair-cloud').onclick=()=>{
   branch='aps';g('case-branch').value=branch;compareOptions(A);before=false;g('case-side').value='after';
   modes(pair[0]);pinPoint=pair[1];jump(A,pair[1])
  };
  g('pair-prev').onclick=()=>jump(A,seconds-1);g('pair-next').onclick=()=>jump(A,seconds+1);
  g('pair-lock').onclick=()=>{
   if(!heatFrame)return;
   if(heatCell!=null||pinPoint!=null){resetPick();lastPaint='';void paint(A);return}
   pinPoint=heatFrame.raw.point?.at??seconds;lastPaint='';void paint(A)
  };
  g('pair-layer').onchange=ev=>g('case-heat-layers').querySelector('[data-case-layer="'+ev.target.value+'"]').click();
  g('pair-export').onclick=()=>exportPair(A);
  g('independent-camera').onclick=ev=>{
   linkViews=!linkViews;ev.currentTarget.setAttribute('aria-pressed',String(linkViews));
   ev.currentTarget.textContent=linkViews?'相机联动':'相机独立';
   if(linkViews&&split&&left?.saved())right?.share(left.saved())
  };
  g('mirror-select').onsubmit=ev=>{
   ev.preventDefault();const side=g('mirror-pane').value,f=panes[side],key=g('mirror-key').value.trim();
   if(!f)return A.toast('该窗缺少有效帧');
   const i=f.s.kks.findIndex((v,j)=>v===key||String(f.s.ids[j])===key);
   if(i<0)return A.toast('当前布局中没有该镜号或 KKS');
   if(!split&&side==='left')g('case-split').click();
   followMirror(A,i,side)
  };
  for(const side of ['left','right']){
   const host=g('pair-'+side),c=host.querySelector('canvas'),frame=()=>panes[side];
   const pick=k=>{if(k!=null&&frame()){pinPoint=null;picked(A,{spot:k},frame(),side);paintPair(A)}};
   c.onclick=ev=>{if(frame())pick(HamiPlots.heatIndex(c,frame(),ev))};
   c.onkeydown=ev=>pick(HamiInspect.key(ev,frame(),heatLayer,heatCell));
   host.querySelectorAll('[data-index]').forEach(b=>b.onclick=()=>pick(HamiScene.core.extreme(frame(),heatLayer,+b.dataset.index).index));
   host.querySelector('[data-extreme]').onclick=()=>pick(HamiScene.core.extreme(frame(),heatLayer).index);
   host.querySelector('[data-dump]').onclick=()=>{const f=frame();if(f)HamiInspect.grid(f,heatLayer,side,{cell:heatCell})}
  }
  g('pair-zoom').onclick=()=>{range=[Math.max(detail.start,seconds-55),Math.min(detail.end,seconds+65)];eventRail(A)};
  g('pair-all').onclick=()=>{range=[detail.start,detail.end];eventRail(A)};
  eventRail(A)
 }
 function eventRail(A){
  const [lo,hi]=range,events=[],pair=weatherPair(detail),e=A.escape;
  const add=(t,title,description,kind='')=>{if(Number.isFinite(t)&&t>=lo&&t<=hi)
   events.push({t,title,description,kind})};
  const aps=detail.branches.find(x=>x.code==='aps'),hold=detail.branches.find(x=>x.code==='hold');
  for(const ev of aps?.events||[]){
   const move=displayAction(ev);
   add(ev.request,'请求',move+' · APS 请求，回执 '+ev.ack+' s','request');
   add(ev.effective,move,'APS 虚拟生效 · 请求 '+ev.request+' s，送达 '+ev.delivered+' s，回执 '+ev.ack+' s','effect')
  }
  if(pair){add(pair[0],'云散前','地面 DNI 变化起点');add(pair[1],'光照恢复','各分支共用天气','sun')}
  if(hold?.peak_a>detail.outletC)add(hold.peak_a_s,'W8 峰温','保持原单 · '+A.number(hold.peak_a,3)+' ℃','danger');
  if(hold?.peak_b>detail.outletC)add(hold.peak_b_s,'E8 峰温','保持原单 · '+A.number(hold.peak_b,3)+' ℃','danger');
  if(!events.length)which.steps.forEach(d=>add(d.play?.time,d.tag,d.title));
  events.sort((a,b)=>a.t-b.t);
  const slider=A.el('case-slider');slider.min=lo;slider.max=hi;slider.value=seconds;
  const host=A.el('pair-events'),lanes=[],W=host.clientWidth||1200;
  host.innerHTML=events.map(x=>{
   const at=(x.t-lo)/(hi-lo),width=134,pixel=Math.max(0,Math.min(W-width,at*W-width/2));
   let row=lanes.findIndex(v=>v+7<=pixel);if(row<0)row=lanes.length;
   lanes[row]=pixel+width;
   return `<button type="button" data-seek="${x.t}" title="${e(x.description)}" class="${x.kind}" style="--at:${at*100}%;--row:${row};--tick:${at*W-pixel}px">
    <i></i><b>${A.number(x.t,Number.isInteger(x.t)?0:2)} s</b> ${e(x.title)}</button>`
  }).join('');
  host.style.setProperty('--lanes',Math.max(1,lanes.length));
  host.querySelectorAll('button').forEach(b=>b.onclick=()=>jump(A,+b.dataset.seek));
  A.el('pair-bounds').textContent=lo+' – '+hi+' s';
  A.el('pair-range').textContent=detail.operation.pump==='slow'?'慢泵 · A / B 分支':'双路泵响应';
 }
 function pairedPoint(f){
  if(!f)return null;
  if(heatCell==null)return f.raw.point;
  const i=heatCell,v=HamiScene.core.spotOf(f.s,i);
  return {position:{panel:v.panel,cell:i,az_deg:v.az,z_m:v.z,grid:[...f.s.grid].reverse().join('×')},
    fd:f.fd[i],afd:f.afd[i],check:f.s.check*f.afd[i],margin:f.margin[i]}
 }
 function compatible(){
  const {left:a,right:b}=panes;if(!a||!b)return false;
  const p=pairedPoint(a)?.position,q=pairedPoint(b)?.position;
  return a.raw.run===b.raw.run&&a.s.id===b.s.id&&a.s.grid.join()===b.s.grid.join()&&
   a.raw.side===b.raw.side&&(pin==null?a.raw.at===b.raw.at:a.raw.branch===b.raw.branch)&&p&&q&&
   p.grid===q.grid&&p.cell===q.cell&&p.az_deg===q.az_deg&&p.z_m===q.z_m&&a.raw.limitValid&&b.raw.limitValid
 }
 function exportPair(A){
  if(!compatible())return A.toast('两窗缺帧、未对时或位置不同，不能相减');
  const rows=[['run','dataset','layout','scenario','mode','pane','branch','frame','request','actual','side','kind','grid','cell','az_deg','z_m','FD','AFD','check','margin','globalMin','globalPanel','globalCell','displayOver','denseOver','KKS','on','palette']];
  for(const [side,f] of Object.entries(panes)){
   const r=f.raw,q=pairedPoint(f),p=q.position,i=selected?.i;
   rows.push([r.run,f.s.dataset,f.s.id,detail.scenarioId,pin==null?'simultaneous':'pinned',side,r.branch,r.id,
    r.requestSecond,r.at,r.side,heatCell==null?'independent':'display',p.grid,p.cell,p.az_deg,p.z_m,q.fd,q.afd,q.check,q.margin,
    r.minMargin,r.limiting?.panel,r.limiting?.cell,r.review?.counts?.check_over,r.dense?.over,i!=null?f.s.kks[i]:null,i!=null?f.c.on[i]:null,HamiColorBook.version])
  }
  HamiInspect.download(HamiInspect.csv(rows),'APS-'+detail.run+'-'+seconds+'-pair.csv')
 }
 function paintPair(A){
  const {right:b,left:a}=panes,n=A.number,e=A.escape,sg=A.signed,g=A.el,ok=compatible(),C=HamiScene.core;
  const pair=weatherPair(detail),aps=[a,b].find(v=>v?.raw.branch==='aps'),hold=[a,b].find(v=>v?.raw.branch==='hold');
  const ref=pairedPoint(b),point=ref?.position,lim=aps?.raw.limiting,ar=aps?.raw.archived.c,rb=b?.raw;
  const primary=pin==null?(aps||b):b;
  const c=primary?.raw?.archived.c;
  const over=f=>f?.raw.review?.counts?.check_over;
  const dense=ok&&a.raw.dense?.valid&&b.raw.dense?.valid;
  const name=v=>detail.branches.find(q=>q.code===v)?.label||v;
  const fail=[a,b].find(v=>v?.raw.branch==='fixed'),recovered=pair&&rb?.at===pair[1];
  g('pair-export').disabled=!ok;g('pair-swap').disabled=!ok;
  g('pair-lock').textContent=pinPoint!=null||heatCell!=null?'解除固定':'固定此格';
  g('pair-lock').disabled=!b||!point;
  g('pair-kind').textContent=(pin!=null?'前后对比 · 左帧固定 '+n(a?.raw.at,2)+' s':'同刻对比')+
    (recovered?' · 光照恢复':'')+' · '+n(rb?.at,2)+' s · '+(rb?.side==='before'?'生效前':'生效后');
  g('pair-origin').textContent=(layout.dataset==='synthetic'?'合成示例':layout.optics==='legacy'?'旧归档 · 未计联合影损':'候选镜位 · 联合影损')+' · 模拟 AFD';
  let headline='两窗不可比，检查归档帧、时钟、屏序和参考格';
  if(ok){
   if(pin!==null)headline=e(name(rb.branch))+' · 同格余量变化 <em>'+sg(ref.margin-pairedPoint(a).margin,3)+' kW/m²</em>';
   else if(fail&&aps){
    const fixed=detail.branches.find(x=>x.code==='fixed'),adaptive=detail.branches.find(x=>x.code==='aps');
    const fp=Math.max(fixed.peak_a,fixed.peak_b),ap=Math.max(adaptive.peak_a,adaptive.peak_b);
    headline='全程出口峰值　固定 '+n(fp,3)+' ℃，滚动 <em>'+n(ap,3)+' ℃</em> · 距筛查线 '+sg(detail.outletC-ap,3)+' ℃'
   }else if(hold&&aps&&pairedPoint(hold)?.margin<0&&pairedPoint(aps)?.margin>=0){
    headline=e(point.panel)+(heatCell==null?' 原热点已缓解':' 选格余量转正')+'，<em>'+e(lim?.panel)+' 余量最小</em>'
   }else if(rb?.at===hold?.raw.at&&c&&Math.max(...hold.raw.archived.c.temp.map(v=>v.at(-1)))>detail.outletC){
    headline='保持分支出口超温 · '+n(Math.max(...hold.raw.archived.c.temp.map(v=>v.at(-1))),3)+' ℃，<em>检查下游滞后</em>'
   }else if(aps?.raw.decision?.first!=null&&aps.raw.decision.first>rb.at){
    headline='保持镜位预计 '+n(aps.raw.decision.first,3)+' s 触线，<em>'+e(aps.raw.decision.label)+'</em>'
   }else if(aps&&activeEvent(aps.raw)?.effective===rb.at){
    headline='动态 APS · '+e(displayAction(activeEvent(aps.raw)))+'，<em>'+e(lim?.panel)+' 余量最小</em>'
   }else headline=e(name(rb.branch))+' · '+e(rb.limiting?.panel)+' 余量最小，<em>'+sg(rb.minMargin,3)+' kW/m²</em>'
  }
  g('pair-result').innerHTML=headline;
  const fact=(label,value,unit='')=>`<div><span>${e(label)}</span><strong>${value} <small>${unit}</small></strong></div>`;
  g('pair-status').innerHTML=ok?fact((dense?'独立密网 '+a.raw.dense.grid:'显示网格 '+[...b.s.grid].reverse().join('×'))+' 越线',
      n(dense?a.raw.dense.over:over(a))+' → '+n(dense?b.raw.dense.over:over(b)),'格')+
    fact((pin==null?e(name(primary.raw.branch)):'右帧')+' · 全场最小',sg(primary.raw.minMargin,3),'kW/m²')+
    fact('A 路流量 / 目标',n(c.flow[0],3)+' / '+n(c.demand?.[0],1),'kg/s'):
    '<p>暂停同格计算，不对缺失值补零。</p>';
  g('pair-anchor').textContent=point?(heatCell!=null?'固定显示格':pinPoint!=null?'固定精核点':'同格精核')+' · '+point.panel+' #'+point.cell+
    ' · 方位 '+n(point.az_deg,4)+'° · 标高 '+n(point.z_m,4)+' m · '+point.grid:'无有效参考点';
  g('pair-legend').innerHTML=C.legend(heatLayer,layout.check,primary?.flags);
  for(const side of ['left','right']){
   const f=panes[side],el=g('pair-'+side),cv=el.querySelector('canvas'),raw=f?.raw;
   el.dataset.time=String(raw?.at??'');
   const q=pairedPoint(f),ext=C.extreme(f,heatLayer),limiting=raw?.limiting;
   const view=split?(side==='left'?left:right):(side==='right'?left:null);
   view?.setOptions({reference:selected?.type==='mirror'?null:q?.position||null,independent:limiting??null});
   const outlet=f?Math.max(...raw.archived.c.temp.map(t=>t.at(-1))):null;
   const negative=raw?.minMargin<0,high=outlet>detail.outletC;
   const state=!f?'缺少匹配帧':!raw.limitValid?'限值无效':raw.review?.counts?.forbidden?'禁照区有光':
     raw.review?.counts?.afd_over?'超过原始 AFD':negative||high?(negative?'复核预留不足':'出口超温'):'该帧通过模型复核';
   el.dataset.id=raw?.id||'';el.dataset.branch=raw?.branch||'';el.dataset.active=String(activeSide===side);
   el.querySelector('h2').textContent=(side==='right'?'右':'左')+' · '+(f?name(raw.branch)+'　'+n(raw.at,2)+' s':'暂不可用');
   el.querySelector('.paired-heading span').innerHTML=A.pill(state,negative||high?'error':raw?.limitValid?'good':'neutral');
   el.querySelector('.paired-reading').innerHTML=q&&raw.limitValid?
    `<span>${e(q.position.panel)} 同格余量</span><strong class="${q.margin<0?'negative':''}">${sg(q.margin,3)}</strong> kW/m²
     <small>全场最低 · ${e(limiting?.panel||'—')} ${sg(raw.minMargin,3)}</small>`:'缺少可比的同格依据';
   el.querySelector('.paired-facts').innerHTML=f?fact('同格入射 FD',n(q?.fd,3),'kW/m²')+fact('同格复核线',n(q?.check,3),'kW/m²')+
       fact('在投镜数',n(raw.online),'面')+fact('最高出口',n(outlet,3),'℃'):'';
   el.querySelectorAll('[data-index]').forEach(t=>{
    t.disabled=!f;
    t.classList.toggle('on',t.textContent===(heatLayer==='margin'?limiting?.panel:ext.index!=null?C.spotOf(f.s,ext.index).panel:null))
   });
   const locator=el.querySelector('[data-extreme]');
   locator.disabled=ext.index==null;
   locator.textContent=ext.index!=null?'定位网格'+HamiInspect.targets[heatLayer]+' · '+C.spotOf(f.s,ext.index).panel:'无有效网格';
   el.querySelector('[data-dump]').disabled=!f;
   HamiPlots.heatmap(cv,f,heatLayer,heatCell??(q?null:ext.index),heatLayer==='margin'?limiting:null,q?.position)
  }
  if(!b){g('pair-reason').textContent='尚未读取可用帧。';return}
  const holdResult=detail.branches.find(x=>x.code==='hold'),base=detail.branches.find(x=>x.code==='conservative');
  const rolling=detail.branches.find(x=>x.code==='aps'),ev=aps&&activeEvent(aps.raw);
  const action=ev?'APS 在 '+n(ev.request,2)+' s 请求，'+n(ev.effective,2)+' s '+displayAction(ev)+'，间隔 '+n(ev.effective-ev.request,2)+' s。':'该时刻未记录 APS 请求。';
  const weather=ok&&pin===null?(a.raw.ground.mean===rb.ground.mean?'两窗气象 DNI 相同，均值 '+n(rb.ground.mean,2)+' W/m²。':'两窗气象不同，不能归因于调镜。'):'';
  const peak=holdResult?.peak_a_s;
  const lag=pair&&peak>pair[1]?'保持分支 W8 在 '+n(peak,2)+' s 达到 '+n(holdResult.peak_a,3)+' ℃，比光照恢复晚 '+n(peak-pair[1],1)+' s。':'';
  const gain=rolling?.passed&&base?.passed?'动态 APS 比通过模型复核的保守预撤多吸收 '+sg(rolling.energy-base.energy,4)+' MWh(th)。':'不具备两条均通过的可行收益基准。';
  g('pair-reason').innerHTML=`<div><h3>请求与光照</h3><p>${e(action+weather)}</p></div>
   <div><h3>出口响应</h3><p>${e(lag)}当前 ${e(name(primary.raw.branch))} · W8 ${n(c.temp[0].at(-1),3)} ℃，E8 ${n(c.temp[1].at(-1),3)} ℃。</p></div>
   <div><h3>可行基准与边界</h3><p>每屏 ${n(detail.operation.inventory)} kg，${e(gain)}降低库存需重算，现场误差未知。</p>
    ${which.id!=='EARLY'&&catalogue.cases.some(x=>x.id==='EARLY')?'<a href="#cases/EARLY" class="text-button accent">早散失败对照</a>':''}</div>
   <p class="pair-note">○ 同一物理位置　◇ 归档全场最小。图面使用 ${[...b.s.grid].reverse().join('×')} 显示格，精核点独立直算。${dense?'密网计数来源 '+e(a.raw.dense.source)+' · SHA-256 '+e(a.raw.dense.sha256.slice(0,16))+'，显示格计数 '+over(a)+' → '+over(b)+'。':e(rb.dense?.reason||'当前帧无独立密网统计。')}</p>`;
  g('pair-events').querySelectorAll('button').forEach(t=>t.classList.toggle('now',Math.abs(+t.dataset.seek-rb.at)<.01));
 }


 function compareOptions(A){
  const list=detail.branches.filter(x=>x.code!==branch);
  if(!list.some(x=>x.code===trendAgainst))trendAgainst=branch==='aps'?(list.some(x=>x.code==='fixed')?'fixed':'hold'):'aps';
  const sel=A.el('case-trend-against');
  sel.innerHTML=list.map(x=>'<option value="'+x.code+'">'+A.escape(x.label)+'</option>').join('')+'<option value="none">不对照</option>';
  sel.value=trendAgainst
 }
 function displayAction(evt){
  return [['removed','撤出'],['added','回投'],['aimed','改瞄']].filter(([k])=>evt[k]).map(([k,v])=>v+' '+evt[k]+' 面').join(' / ')||'换单'
 }
 function activeEvent(raw){
  const row=detail.branches.find(x=>x.code===raw.branch);
  const events=(row?.events||[]).filter(x=>x.request<=raw.at);
  return events.find(x=>x.effective>raw.at||(before&&x.effective===raw.at))||events.at(-1)
 }
 function actionStatus(A,raw){
  const d=raw.decision,ev=activeEvent(raw),at=raw.at,info=A.el('case-event-status');
  const pending=ev&&(ev.effective>at||before&&ev.effective===at);
  const risk=raw.minMargin<0||Math.max(...raw.archived.c.temp.map(t=>t.at(-1)))>detail.outletC;
  const forecast=d&&d.first!=null?'保持时 '+(d.constraint||'约束')+' 预计 '+A.number(d.first,2)+' s 触线':d?.reason;
  const name=risk?'当前越线':!raw.limitValid?'限值无效':d?.label||'执行回放';
  const text=d?'预测发布 '+A.number(d.published,1)+' s · '+forecast:'此分支仅有动作与光热记录';
  const action=ev?displayAction(ev)+' · '+ev.request+' s 请求 → '+ev.effective+' s '+(pending?'预计生效':'生效'):'截至此刻未发出调镜请求';
  info.innerHTML=`<div><b class="${risk?'alert':d?.state==='act'||d?.state==='risk'?'warn':''}">${A.escape(name)}</b>
    <span>${A.escape(text)}</span></div><button type="button" id="case-actions" class="text-button">${A.escape(action)} ${A.icon('arrow-right')}</button>`;
  A.el('case-actions').onclick=()=>openActions(A,raw);
  return ev
 }
 function openActions(A,raw){
  pause(A);
  const row=detail.branches.find(x=>x.code===raw.branch),e=A.escape;
  const rows=row?.events||[];
  A.drawer('模拟动作记录 · '+row.label,`<p>归档时刻 ${A.number(raw.at,2)} s · 全程 ${rows.length} 条动作，回执和生效时间分别记录。</p>
   ${rows.map((x,i)=>`<section class="case-action-detail">
    <h3>${e(displayAction(x))} · ${x.request>raw.at?'后续请求':x.effective>raw.at||before&&x.effective===raw.at?'等待生效':'已模拟生效'}</h3>
    <p>${e(x.reason)}</p><p>请求 ${x.request} s · 送达 ${x.delivered} s · 生效 ${x.effective} s · 回执 ${x.ack} s</p>
    <div class="work-actions"><button type="button" class="button" data-action-idx="${i}" data-side="before">生效前</button>
     <button type="button" class="button" data-action-idx="${i}" data-side="after">生效后</button></div>
    <details><summary>受影响镜单 · ${x.mirrors.length} 面</summary><div class="case-kks">${x.mirrors.map(id=>`<button type="button" data-action-idx="${i}" data-mirror="${id}" class="text-button">${e(layout.kks[id])}</button>`).join('')}</div></details></section>`).join('')||'<p>此分支全程没有调镜请求。</p>'}`);
  A.el('drawer-content').querySelectorAll('[data-action-idx]').forEach(b=>b.onclick=()=>{
   const r=rows[+b.dataset.actionIdx];
   A.el('drawer').close();before=b.dataset.side==='before';A.el('case-side').value=before?'before':'after';
   if(b.dataset.mirror!=null){
    followMirror(A,+b.dataset.mirror)
   }
   jump(A,Math.min(detail.end,r.effective))
  })
 }
 function pause(A){
  moving=false;cancelAnimationFrame(animation);A.el('case-play').innerHTML=A.icon('play')+'播放'
 }
 function attach(A){
  const g=id=>A.el(id),play=g('case-play');
  const quick=g('case-dni-quick');
  if(quick)quick.onclick=ev=>{
   if(quick.hash===location.hash&&!ev.ctrlKey&&!ev.metaKey&&!ev.shiftKey&&!ev.altKey){ev.preventDefault();initialStep(A)}
  };
  play.addEventListener('click',()=>{
   moving=!moving;
   if(moving){if(seconds>=range[1])seconds=range[0];runClock=performance.now();moment=seconds;animate(A)}
   else {cancelAnimationFrame(animation);void paint(A)}
   play.innerHTML=A.icon(moving?'pause':'play')+(moving?'暂停':'播放')
  });
  g('case-slider').oninput=ev=>jump(A,+ev.target.value);
  g('case-branch').onchange=ev=>{
   pause(A);
   // A fixed physical cell follows a deliberate strategy change on the same
   // grid. A selected mirror keeps its identity only on a matching branch.
   if(selected?.type==='spot')selected={...selected,branch:selected.side==='right'||pin!==null?ev.target.value:trendAgainst};
   else{selected=null;heatCell=null}
   branch=ev.target.value;compareOptions(A);
   if(selected?.side==='left'&&pin===null)selected.branch=trendAgainst;
   void paint(A)
  };
  g('case-speed').onchange=ev=>{speed=+ev.target.value;runClock=performance.now();moment=seconds};
  g('case-side').onchange=ev=>{before=ev.target.value==='before';void paint(A)};
  g('case-trend-metric').onchange=ev=>{
   trendMetric=ev.target.value;
   if(needsPoint()&&heatFrame&&heatCell==null){heatCell=HamiScene.core.extreme(heatFrame,heatLayer).index;paintHeat(A)}
   void paintTrend(A)
  };
  g('case-trend-against').onchange=ev=>{
   pause(A);trendAgainst=ev.target.value;
   if(selected?.type==='spot'&&selected.side==='left')selected={...selected,branch:trendAgainst};
   if(split&&trendAgainst==='none')g('case-split').click();
   void paint(A)
  };
  g('case-split').onclick=ev=>{
   split=!split;ev.currentTarget.setAttribute('aria-pressed',String(split));ev.currentTarget.textContent=split?'关闭对照':'同步对照';
   if(split&&trendAgainst==='none'){compareOptions(A);void paintTrend(A)}
   g('case-canvas2').hidden=!split;g('case-compare-labels').hidden=!split;
   if(split&&!right)right=new HamiScene.Viewer(g('case-canvas2'),{dragged:c=>{g('case-camera').value='free';if(linkViews)left?.share(c)},picked:(hit,f)=>picked(A,hit,f,'right')});
   selected=null;heatCell=null;activeSide='right';g('case-pick').hidden=true;delete g('case-pick').dataset.selection;
   if(!split)right?.clear();syncTrendControls(A);void paint(A)
  };
  function layers(){
   const opts={rays:A.rays,saltPaths:A.saltPaths};
   for(const v of [left,right])v?.setOptions(opts);
   g('case-optical-key').innerHTML=HamiOptics.legend(heatFrame,A.rays,A.saltPaths)
  }
  g('case-to-studio').onclick=()=>{
   if(!heatFrame)return;
   const f=panes[activeSide]||heatFrame;
   A.renderFrom={id:which.id,sha:detail.sha,focusId:selected?.type==='mirror'?String(f.s.ids[selected.i]):null,
    face:HamiOptics.faces[g('case-camera').value]?g('case-camera').value:null,
    receiverCell:heatCell,layer:heatLayer,at:f.raw.at,branch:f.raw.branch,
    camera:(split&&activeSide==='right'?right:left)?.saved()}
  };
  g('case-optics').onclick=()=>HamiOptics.dialog(A,heatFrame,selected?.i,layers,(i,face)=>followMirror(A,i,activeSide,face));
  g('case-camera').onchange=ev=>{
   const name=ev.target.value;
   if(name==='mirror'||HamiOptics.faces[name]){
    if(heatFrame){
     const i=HamiOptics.focus(heatFrame,selected?.i??heatFrame.raw.point?.contributors?.[0]?.i);
     if(i>=0)followMirror(A,i,activeSide,name);else A.toast('本帧无有效光源，可按镜号查看停放镜')
    }
   }else{
    if(name==='salt'){A.saltPaths=true;layers()}
    const selectedPoint=pairedPoint(heatFrame)?.position;
    const panel=selectedPoint?layout.panels.indexOf(selectedPoint.panel):0;
    if(linkViews||activeSide==='left'||!split)left?.setCamera(name,0,panel);
    if(split&&(linkViews||activeSide==='right'))right?.setCamera(name,0,panel)
   }
  };
  const trend=g('case-trend');
  trend.onpointerdown=ev=>{trend.setPointerCapture(ev.pointerId);trendHover=trendAt(A,ev);if(trendHover!=null)jump(A,trendHover)};
  trend.onpointermove=ev=>{
   trendHover=trendAt(A,ev);
   if(trend.hasPointerCapture(ev.pointerId)&&trendHover!=null)jump(A,trendHover);
   void paintTrend(A)
  };
  trend.onpointerleave=trend.onpointercancel=()=>{trendHover=null;g('case-trend-tip').hidden=true;void paintTrend(A)};
  trend.onpointerup=ev=>{trendHover=null;g('case-trend-tip').hidden=true;void paintTrend(A)};
  trend.onkeydown=ev=>{
   if(['ArrowLeft','ArrowRight'].includes(ev.key)){ev.preventDefault();jump(A,seconds+(ev.key==='ArrowLeft'?-1:1)*(ev.shiftKey?15:1))}
  };
  g('case-export').onclick=()=>exportTrend(A);
  g('case-heatmap').onkeydown=ev=>{const k=HamiInspect.key(ev,heatFrame,heatLayer,heatCell);if(k!=null)chooseCell(A,k,'spot')};
  g('case-heatmap').onclick=ev=>{
   if(!heatFrame)return;
   const k=HamiPlots.heatIndex(ev.currentTarget,heatFrame,ev);
   chooseCell(A,k,'spot')
  };
  g('case-track-cell').onclick=()=>{if(heatFrame)chooseCell(A,heatCell??HamiScene.core.extreme(heatFrame,heatLayer).index,'spot')};
  g('case-heat-layers').querySelectorAll('[data-case-layer]').forEach(b=>b.onclick=()=>{
   heatLayer=b.dataset.caseLayer;g('pair-layer').value=heatLayer;
   g('case-heat-layers').querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
   left?.setOptions({layer:heatLayer});right?.setOptions({layer:heatLayer});paintHeat(A);paintPair(A)
  });
  g('case-profile').onclick=()=>{if(heatFrame)profile(A)};
  g('case-afd').onclick=g('case-heat-settings').onclick=()=>{
   pause(A);void HamiAfd.fromCase(A,detail,heatFrame,heatCell)
  };
  compareOptions(A)
 }
 function bindHeat(A){
  const area=A.el('case-heat-panels');
  area.innerHTML=layout.panels.map((p,i)=>`<button type="button" data-panel="${i}" title="定位 ${p} 当前图层极值">${p}</button>`).join('');
  area.querySelectorAll('button').forEach(b=>b.onclick=()=>{
   if(heatFrame)chooseCell(A,HamiScene.core.extreme(heatFrame,heatLayer,+b.dataset.panel).index,
     heatLayer==='margin'?'panelMargin':heatLayer==='fd'?'panelFD':heatLayer==='afd'?'afd':'spot')
  })
 }
 function chooseCell(A,k,metric){
  if(k==null||!heatFrame)return;
  heatCell=k;
  if(metric){trendMetric=metric;A.el('case-trend-metric').value=metric}
  picked(A,{spot:k},heatFrame,activeSide);paintHeat(A);paintPair(A);void paintTrend(A)
 }
 function paintHeat(A){
  const f=heatFrame;if(!f)return;
  const canvas=A.el('case-heatmap'),k=heatCell??HamiScene.core.extreme(f,heatLayer).index,s=f.raw.archived.c,n=A.number;
  HamiPlots.heatmap(canvas,f,heatLayer,k,heatLayer==='margin'?f.raw.limiting:null);
  A.el('case-scale').innerHTML=HamiScene.core.legend(heatLayer,f.s.check,f.flags);
  A.el('case-profile').disabled=A.el('case-track-cell').disabled=k==null;
  if(k==null){A.el('case-heat-value').textContent='无有效格';A.el('case-kpis').replaceChildren();A.el('case-trains').replaceChildren();return}
  const values={fd:['FD',f.fd[k]],afd:['AFD',f.afd[k]],ratio:['利用率',100*f.ratio[k]],margin:['复核余量',f.margin[k]]};
  const [label,v]=values[heatLayer],pt=HamiScene.core.spotOf(f.s,k),unit=heatLayer==='ratio'?'%':' kW/m²';
  A.el('case-heat-value').textContent=HamiInspect.source(f,activeSide)+' · '+pt.panel+' · '+(heatCell==null?'图层极值格':'选中格')+' '+label+' '+n(v,2)+unit;
  A.el('case-heat-panels').querySelectorAll('button').forEach((el,i)=>el.setAttribute('aria-pressed',String(f.s.panels[i]===pt.panel)));
  const metrics=[['吸收功率',n(s.mw,2),'MW'],['在投定日镜',n(f.raw.online),'面'],['最小复核余量',A.signed(f.raw.minMargin,2),'kW/m²'],['最大利用率',n(s.ratio==null?null:100*s.ratio,2),'%']];
  A.el('case-kpis').innerHTML=metrics.map(([key,val,u],i)=>`<div><span>${key} <small>${u}</small></span><strong class="${i===2?(f.raw.minMargin<0?'alert':'healthy'):''}">${val}</strong></div>`).join('');
  A.el('case-trains').innerHTML=['A','B'].map((route,i)=>`<div><b>${route} 路</b><span>${n(s.flow[i],1)} kg/s</span>
   <span>${layout.paths[route].at(-1)} 出口</span><strong class="${s.temp[i].at(-1)>detail.outletC?'alert':''}">${n(s.temp[i].at(-1),2)} ℃</strong></div>`).join('')
 }
 function profile(A){
  pause(A);
  const f=heatFrame,[nz,na]=f.s.grid,s=f.raw.archived.c,k=heatCell??HamiScene.core.extreme(f,heatLayer).index,pt=HamiScene.core.spotOf(f.s,k);
  const p=layout.panels.indexOf(pt.panel),span=na/16,col=k%na,rx=layout.receiver;
  const route=Object.entries(layout.paths).find(([,path])=>path.includes(pt.panel));
  const i=route[0]==='A'?0:1,pos=route[1].indexOf(pt.panel);
  const rows=Array.from({length:nz},(_,j)=>{
   const start=j*na+p*span,cells=f.fd.subarray(start,start+span),index=j*na+col;
   return {index,fd:f.fd[index],afd:f.afd[index],check:f.afd[index]*layout.check,peak:Math.max(...cells),u:(j+.5)/nz}
  });
  const seq=route[1].map(name=>name===pt.panel?'<b>'+name+'</b>':name).join(' → ');
  const series=[['该列 FD','fd','#66dcc5'],['同高峰值','peak','#83bcf7'],['允许 AFD','afd','#fac785'],['复核线','check','#f08b73']];
  const ceiling=Math.ceil(Math.max(...rows.flatMap(r=>[r.peak,r.afd]).filter(Number.isFinite))/100)*100||100;
  const x=v=>48+v/ceiling*345,y=u=>248-u*225;
  const graph=`<svg viewBox="0 0 418 285" role="img" aria-label="选中管屏垂直热流剖面">
   ${[0,.25,.5,.75,1].map(u=>`<path d="M48 ${y(u)}H393M${x(u*ceiling)} 23V248" stroke="#293f4e"/>
    <text x="40" y="${y(u)+4}" text-anchor="end">${u*100}%</text>
    <text x="${x(u*ceiling)}" y="267" text-anchor="middle">${u*ceiling}</text>`).join('')}
   ${series.map(([name,key,color])=>rows.every(r=>Number.isFinite(r[key]))?`<polyline fill="none" stroke="${color}" stroke-width="2" stroke-dasharray="${key==='check'?'4 4':'none'}" points="${rows.map(r=>x(r[key])+','+y(r.u)).join(' ')}"/>`:'').join('')}
   <circle cx="${x(f.fd[k])}" cy="${y((Math.floor(k/na)+.5)/nz)}" r="4" fill="#bcffec"/></svg>`;
  A.drawer('管屏剖面 · '+pt.panel,`<p>${A.escape(detail.branches.find(v=>v.code===f.raw.branch).label)} · ${A.number(f.raw.at,2)} s · 高度 ${A.number(pt.z,2)} m</p>
   <div class="case-profile-chart">${graph}</div>
   <div class="afd-key">${series.map(([name,key,color])=>`<span><i style="--key:${color}"></i>${name}</span>`).join('')}</div>
   <p>横轴为入射热流密度 kW/m²，纵轴为管屏相对高度。峰值取同一高度内全部 ${span} 列。</p>
   <h3>${route[0]} 路串联 · 第 ${pos+1} 屏</h3><p class="case-route">${seq}</p>
   <dl class="details-list"><dt>本屏入口 / 出口</dt><dd>${A.number(pos?s.temp[i][pos-1]:detail.inletC,2)} / ${A.number(s.temp[i][pos],2)} ℃</dd>
    <dt>分路流量</dt><dd>${A.number(s.flow[i],2)} kg/s</dd><dt>固定格 FD / AFD</dt><dd>${A.number(f.fd[k],2)} / ${A.number(f.afd[k],2)} kW/m²</dd></dl>
   <div class="work-actions"><button class="button afd-entry" type="button" id="profile-afd">AFD 曲线设置</button><button class="button" id="profile-track">查看此格全过程</button><button class="button" id="profile-downstream">下游温度</button></div>
   <h3>分层热流记录 · kW/m²</h3><div class="table-scroll"><table><thead><tr><th>高度 m</th><th>该列 FD</th><th>同高峰值</th><th>复核线</th></tr></thead>
   <tbody>${rows.reverse().map(r=>`<tr><td><button type="button" class="text-button accent" data-profile-cell="${r.index}">${A.number(rx.bottom+rx.height*r.u,2)}</button></td><td>${A.number(r.fd,2)}</td><td>${A.number(r.peak,2)}</td><td>${A.number(r.check,2)}</td></tr>`).join('')}</tbody></table></div>`);
  A.el('profile-afd').onclick=()=>{A.el('drawer').close();void HamiAfd.fromCase(A,detail,f,k)};
  A.el('profile-downstream').onclick=()=>{A.el('drawer').close();chooseCell(A,k,'panelOutlet');A.el('case-trend').scrollIntoView({block:'center'})};
  A.el('profile-track').onclick=()=>{A.el('drawer').close();chooseCell(A,k,'spot')};
  A.el('drawer-content').querySelectorAll('[data-profile-cell]').forEach(b=>b.onclick=()=>{A.el('drawer').close();chooseCell(A,+b.dataset.profileCell,'spot')})
 }
 const needsPoint=()=>['spot','afd','panelFD','panelMargin','panelOutlet'].includes(trendMetric);
 function traceDni(A,p){
  dniSector=p??null;trendMetric='dni';A.el('case-trend-metric').value=trendMetric;
  void paintTrend(A);A.el('case-trend').scrollIntoView({block:'nearest'})
 }
 function bindTrend(A){
  const canvas=A.el('case-trend');
  resizeObserver=new ResizeObserver(()=>{if(canvas.isConnected)void paintTrend(A)});
  resizeObserver.observe(canvas);
  let railWidth=0;
  railObserver=new ResizeObserver(([v])=>{if(v.contentRect.width>0&&railWidth!==v.contentRect.width){railWidth=v.contentRect.width;eventRail(A)}});
  railObserver.observe(A.el('pair-events'))
 }
 function trendAt(A,ev){
  const r=A.el('case-trend').getBoundingClientRect();if(!detail||r.width<=64)return null;
  return detail.start+Math.min(1,Math.max(0,(ev.clientX-r.left-55)/(r.width-68)))*(detail.end-detail.start)
 }
 function timelineFor(A,code,key){
  const cache=timelines,entry=code+key;
  if(!cache.has(entry)){
   const p=A.api('/cases/'+which.id+'/timeline?branch='+encodeURIComponent(code)+key).catch(err=>{cache.delete(entry);throw err});
   cache.set(entry,p);
   if(cache.size>12)cache.delete(cache.keys().next().value)
  }
  return cache.get(entry)
 }
 function trendSeries(bundle){
  const primary=bundle.branch===(heatFrame?.raw.branch||branch),code=bundle.branch;
  const name=detail.branches.find(b=>b.code===code).label;
  const normal=primary?'#62dfc5':'#90b8f5',accent=primary?'#ffc379':'#bf9bf7';
  const line=(field,postfix,color,dash=false)=>({name:name+postfix,field,rows:bundle.rows,color,dash,code});
  if(trendMetric==='dni'){
   const avg={...line('dni','','#ffcc7b',dniSector!=null),code:'weather',name:'镜位平均 DNI · 各策略共用'};
   return dniSector!=null&&dniHistory?[dniHistory.series(dniSector),avg]:[avg]
  }
  if(trendMetric==='temp'||trendMetric==='flow')return [line(trendMetric+'A',' · A 路',normal,!primary),line(trendMetric+'B',' · B 路',accent,!primary)];
  if(trendMetric==='panelOutlet'){
   const seq=Object.values(layout.paths).find(a=>a.includes(bundle.panel));
   const head=line('panelOutlet',' · '+bundle.panel+' 出口',normal,!primary);
   return seq.at(-1)===bundle.panel?[head]:[head,line('trainOutlet',' · 下游 '+seq.at(-1),accent,true)]
  }
  if(trendMetric==='spot')return [line('spotFD',' · FD',normal),line('spotLimit',' · 复核线',accent,true)];
  return [line(trendMetric==='afd'?'spotAFD':trendMetric,'',normal,!primary)]
 }
 function sampleAt(rows,t){
  let lo=0,hi=rows.length;
  while(lo<hi){
   const mid=(lo+hi)>>1;
   if(before?rows[mid].t<t-1e-7:rows[mid].t<=t+1e-7)lo=mid+1;else hi=mid
  }
  return before&&lo<rows.length&&Math.abs(rows[lo].t-t)<1e-7?rows[lo]:rows[Math.max(0,lo-1)]
 }
 function exportTrend(A){
  if(!renderedTrend)return;
  const {lines,point,unit,metric}=renderedTrend;
  const csv=['run,scenario_id,branch,series,unit,cell_or_panel,second,side,value,layout,activePane,frame,clockMode'];
  for(const line of lines)line.rows.forEach((r,i)=>{
   const side=line.rows[i+1]?.t===r.t?'before':'after';
   csv.push([detail.run,detail.scenarioId,line.code,line.field,unit,line.sector??point??'',r.t,side,r[line.field]??'',layout.id,activeSide,heatFrame?.raw.id,pin==null?'same':'pinned'].join(','))
  });
  const link=document.createElement('a'),url=URL.createObjectURL(new Blob(['\ufeff',csv.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  link.href=url;link.download=detail.run+'-'+metric+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1500)
 }
 function syncTrendControls(A){
  const shared=trendMetric==='dni'&&!split;
  const select=A.el('case-trend-against');
  select.disabled=shared||pin!==null;select.closest('label').hidden=shared;
  A.el('case-weather-compare').hidden=!shared
 }
 async function paintTrend(A){
  if(!detail?.run||A.page!=='cases'||!left)return;
  dniHistory?.render(heatFrame?.raw.at??seconds,trendHover);
  const task=++trendTicket,check=()=>task===trendTicket&&A.page==='cases'&&left;
  const canvas=A.el('case-trend'),tip=A.el('case-trend-tip');if(!canvas)return;
  syncTrendControls(A);
  const cell=needsPoint()?heatCell:null;
  if(needsPoint()&&cell==null)return;
  const panel=cell!=null?HamiScene.core.spotOf(layout,cell).panel:null;
  const single=trendMetric.startsWith('panel'),point=single?panel:cell;
  const key=single?'&panel='+panel:cell!=null?'&cell='+cell:'';
  // The same incident weather belongs to every control branch. Draw it once.
  const codes=trendMetric==='dni'||trendAgainst==='none'||trendAgainst===branch||pin!==null?[branch]:
    activeSide==='left'?[trendAgainst,branch]:[branch,trendAgainst];
  const file=A.el('case-export');
  let results;
  try{
   results=await Promise.all(codes.map(code=>timelineFor(A,code,key)));
  }catch(err){
   if(check()){A.el('case-trend-readout').textContent=err.message;file.disabled=true;renderedTrend=null}
   return
  }
  if(!check())return;
  const lines=results.flatMap(trendSeries);
  const unit=({temp:'℃',panelOutlet:'℃',online:'面',power:'MW',flow:'kg/s',dni:'W/m²'})[trendMetric]||'kW/m²';
  const digits=trendMetric==='online'?0:2;
  renderedTrend={lines,unit,metric:trendMetric,point};file.disabled=false;
  const box=canvas.getBoundingClientRect(),dpr=Math.min(2,devicePixelRatio||1),w=box.width,h=box.height;
  if(w<85||h<60)return;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)}
  const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
  const threshold=['panelMargin','margin'].includes(trendMetric)?0:trendMetric==='temp'?detail.outletC:null;
  const values=lines.flatMap(l=>l.rows.map(r=>r[l.field]).filter(Number.isFinite));
  if(!values.length){A.el('case-trend-readout').textContent='所选工况没有有效记录';return}
  if(threshold!=null)values.push(threshold);
  const lo=Math.min(...values),hi=Math.max(...values),pad=Math.max((hi-lo)*.1,trendMetric==='temp'?1:trendMetric==='online'?20:1);
  const min=lo-pad,max=hi+pad,L=55,R=w-13,T=10,B=h-24;
  const x=t=>L+(t-detail.start)/(detail.end-detail.start)*(R-L),y=v=>B-(v-min)/(max-min)*(B-T);
  c.font='11px system-ui';c.textAlign='right';c.textBaseline='middle';
  const ticks=h>=157?4:3;
  for(let i=0;i<ticks;i++){
   const v=min+(max-min)*i/(ticks-1),yy=y(v);
   c.strokeStyle='#263e4c';c.beginPath();c.moveTo(L,yy);c.lineTo(R,yy);c.stroke();
   c.fillStyle='#91aebe';c.fillText(A.number(v,trendMetric==='online'||hi>1300?0:1),L-6,yy)
  }
  c.textBaseline='top';
  const count=w>930?12:w>540?6:3;
  for(let j=0;j<=count;j++){
   const t=detail.start+(detail.end-detail.start)*j/count,xx=x(t);
   c.textAlign=j===count?'right':j?'center':'left';c.fillText(A.number(t,0)+' s',xx,B+6);
   c.strokeStyle='#1f3340';c.beginPath();c.moveTo(xx,T);c.lineTo(xx,B);c.stroke()
  }
  const events=detail.branches.find(x=>x.code===branch).events||[];
  c.fillStyle='#f7bc7410';for(const v of events.filter((el,i)=>i===0||el.request!==events[i-1].request)){
   c.fillRect(x(v.request),T,Math.max(1,x(Math.min(v.effective,detail.end))-x(v.request)),B-T)
  }
  if(threshold!=null){
   c.strokeStyle='#ff8c79';c.setLineDash([4,4]);c.beginPath();c.moveTo(L,y(threshold));c.lineTo(R,y(threshold));c.stroke()
  }
  for(const line of [...lines].reverse()){
   c.strokeStyle=line.color;c.lineWidth=line.dash?1.55:2;c.setLineDash(line.dash?[5,4]:[]);c.beginPath();
   let open=false;
   for(const r of line.rows){
    const v=r[line.field];if(!Number.isFinite(v)){open=false;continue}
    if(open)c.lineTo(x(r.t),y(v));else{c.moveTo(x(r.t),y(v));open=true}
   }
   c.stroke()
  }
  c.setLineDash([]);const cursor=trendHover??(heatFrame?.raw?.at??seconds);
  const drawCursor=(time,stroke)=>{c.strokeStyle=stroke;c.beginPath();c.moveTo(x(time),T);c.lineTo(x(time),B);c.stroke()};
  if(trendHover!=null)drawCursor(heatFrame?.raw.at??seconds,'#9dc5d966');
  drawCursor(cursor,'#c7d8e6');
  const samples=lines.map(line=>{
   const row=sampleAt(line.rows,cursor),v=row[line.field];
   if(Number.isFinite(v)){c.fillStyle=line.color;c.beginPath();c.arc(x(cursor),y(v),3.2,0,Math.PI*2);c.fill()}
   return {v,t:row.t}
  });
  A.el('case-trend-legend').innerHTML=lines.map((l,i)=>`<span><i style="--trend-color:${l.color};border-top-style:${l.dash?'dashed':'solid'}"></i>${A.escape(l.name)} <b>${A.number(samples[i].v,digits)}</b></span>`).join('')+
    (threshold==null?'':`<span><i class="threshold"></i>${threshold===0?'复核线 0':'筛查线 '+threshold+' ℃'}</span>`);
  A.el('case-trend-readout').textContent=(panel?panel+(single?' · 展开网格':' #'+cell)+' · ':'')+A.number(samples[0].t,2)+' s · '+unit;
  tip.hidden=trendHover==null;
  if(!tip.hidden){
   tip.innerHTML=lines.map((l,i)=>`<div>${A.escape(l.name)}　${A.number(samples[i].t,2)} s　<b style="color:${l.color}">${A.number(samples[i].v,digits)}</b> ${unit}</div>`).join('');
   tip.style.left=Math.max(4,Math.min(w-tip.offsetWidth+10,x(cursor)+23))+'px'
  }
 }
 function animate(A){
  if(!moving||A.page!=='cases'||!which?.run)return;
  const target=moment+(performance.now()-runClock)*speed/1000;
  seconds=Math.min(range[1],Math.round(target*4)/4);
  if(seconds>=range[1]){moving=false;A.el('case-play').innerHTML=A.icon('play')+'播放'}
  const recent=Number(A.el('case-slider').value);
  if(Math.abs(seconds-recent)>.49||!moving){A.el('case-slider').value=seconds;void paint(A)}
  if(moving)animation=requestAnimationFrame(()=>animate(A));
 }
 function jump(A,t){
  moving=false;cancelAnimationFrame(animation);
  if(t<range[0]||t>range[1]){range=[detail.start,detail.end];eventRail(A)}
  seconds=Math.min(detail.end,Math.max(detail.start,t));A.el('case-slider').value=seconds;
  A.el('case-play').innerHTML=A.icon('play')+'播放';void paint(A)
 }
 function clearPair(A,reason){
  heatFrame=null;panes={left:null,right:null};lastPaint='';selected=null;heatCell=null;
  trendTicket++;renderedTrend=null;left?.clear();right?.clear();dni?.clear();
  for(const id of ['case-kpis','case-scale','case-trains','case-hud','case-optical-key','case-trend-legend','case-heat-value','case-event-status','case-audit','case-pick','case-label1','case-label2','case-trend-readout']){
   A.el(id)?.replaceChildren()
  }
  for(const id of ['case-heatmap','case-trend']){
   const cv=A.el(id);if(cv)cv.getContext('2d').clearRect(0,0,cv.width,cv.height)
  }
  for(const id of ['case-time','case-mode'])A.el(id).textContent=reason;
  A.el('case-stage').classList.add('unavailable');A.el('case-pick').hidden=true;delete A.el('case-pick').dataset.selection;A.el('case-export').disabled=true;
  paintPair(A);A.el('pair-result').textContent=reason
 }
 function paintIdentity(){
  return JSON.stringify([which?.id,seconds,branch,before,split,trendAgainst,pin,pinPoint])
 }
 async function paint(A){
  if(A.page!=='cases'||!which?.run||!left)return;
  const stamp=paintIdentity();
  if(stamp===lastPaint&&!pending){paintPair(A);void displayRequestedPair(A);return}
  // Only coalesce clock ticks within one playback. Never publish frames from
  // a previous branch, effective side, split mode, or pinned position.
  const mode=()=>JSON.stringify([which?.id,branch,before,split,trendAgainst,pin,pinPoint]);
  const requestMode=mode();
  if(pending&&moving&&requestedMode===requestMode){rerun=true;return}
  requestedMode=requestMode;rerun=false;
  if(pending)fetchFrame?.abort();
  const controller=fetchFrame=new AbortController(),token=nonce,id=which.id,m=seconds,
    state=before?'before':'after',by=branch,against=pin==null?trendAgainst:branch,otherTime=pin??seconds;
  const valid=()=>token===nonce&&A.page==='cases'&&fetchFrame===controller&&!controller.signal.aborted;
  const fetchOne=(at,code)=>A.api('/cases/'+id+'/frame?time='+at+'&side='+state+'&branch='+code+
    (pinPoint==null?'':'&anchor='+pinPoint),{signal:controller.signal});
  pending=true;A.el('case-content').setAttribute('aria-busy','true');
  A.el('pair-export').disabled=true;
  if(!moving){
   A.el('case-time').textContent='请求 '+A.number(m,3)+' s · 核对中';
   A.el('pair-kind').textContent='请求 '+A.number(m,3)+' s · 核对中';
  }
  const timer=setTimeout(()=>{if(valid()){controller.abort();pending=false;clearPair(A,'归档读取超时，请重试');A.el('case-content').removeAttribute('aria-busy')}},15000);
  try{
   const [one,two]=await Promise.all([fetchOne(m,by),against!=='none'?fetchOne(otherTime,against):null]);
   if(!valid())return;
   if(mode()!==requestMode||paintIdentity()!==stamp&&!moving){rerun=true;return}
   const matches=(r,code,t)=>r&&r.case===id&&r.run===detail.run&&r.branch===code&&r.side===state&&r.requestSecond===t&&r.layout===layout.id;
   if(!matches(one,by,m)||two&&!matches(two,against,otherTime))throw Error('返回的归档帧与分支或时间请求不符');
   const f=HamiScene.response(one,layout),alt=two?HamiScene.response(two,layout):null;
   panes={left:alt,right:f};lastPaint=stamp;
   A.el('case-stage').classList.remove('unavailable');
   if(selected)selected=HamiInspect.bind(selected,panes[selected.side],detail.run,heatLayer);
   if(!selected){
    activeSide='right';heatCell=null;dni?.linkMirror(null);delete A.el('case-pick').dataset.selection;
    A.el('case-pick').hidden=true;left.setOptions({mirror:null,top:null,spot:null});right?.setOptions({mirror:null,top:null,spot:null})
   }
   heatFrame=panes[activeSide]||f;dni.update(heatFrame);void displayRequestedPair(A);
   const ev=actionStatus(A,one);
   if(needsPoint()&&heatCell==null)heatCell=HamiScene.core.extreme(heatFrame,heatLayer).index;
   const firstFrame=!left.frame;
   const setView=(view,v)=>{if(!view||!v)return;
    view.setOptions({layer:heatLayer,rays:A.rays,saltPaths:A.saltPaths,dniMap:dni.overlay,changed:new Set(activeEvent(v.raw)?.mirrors||[])});
    view.set(v)
   };
   setView(left,split?alt:f);
   if(split&&alt&&right){setView(right,f);if(linkViews&&left.saved())right.share(left.saved())}
   const camera=A.el('case-camera');
   if(firstFrame&&camera.value!=='hero')camera.dispatchEvent(new Event('change'));
   if(selected)picked(A,selected.type==='mirror'?{mirror:selected.i}:{spot:selected.cell},heatFrame,selected.side);
   paintHeat(A);paintPair(A);
   const label=x=>detail.branches.find(a=>a.code===x)?.label||x;
   const subtitle=d=>d?label(d.branch)+' · '+A.number(d.at,2)+' s · '+(d.limiting?.panel||'—')+' '+A.signed(d.minMargin,2):'缺帧';
   A.el('case-label1').textContent=subtitle(two);A.el('case-label2').textContent=subtitle(one);
   audit(A,one,two,label);
   A.el('case-time').textContent='归档帧 '+A.number(one.at,id==='M'?5:2)+' / '+detail.end+' s';
   A.el('case-time').title='请求查看 '+A.number(m,3)+' s · 归档帧 '+A.number(one.at,5)+' s · '+(state==='before'?'生效前':'生效后');
   A.el('case-mode').textContent=new Date(Date.parse(detail.time)+28800000+one.at*1000).toISOString().slice(11,19)+' 北京时间 · '+A.number(one.at,2)+' s';
   A.el('case-event-track').querySelectorAll('button').forEach(b=>b.classList.toggle('reached',which.steps[b.dataset.trackStep].play.time<=one.at));
   A.el('case-optical-key').innerHTML=HamiOptics.legend(heatFrame,A.rays,A.saltPaths);
   A.el('case-hud').innerHTML='<span>'+A.escape(label(by))+'</span><span>在投 '+A.number(one.online)+' 面</span><span>全场最小余量 '+A.signed(one.minMargin,2)+' kW/m²</span>';
   if(ev?.mirrors?.length)A.el('case-hud').innerHTML+='<span class="action-highlight">橙色 · 最近请求 '+ev.mirrors.length+' 面</span>';
   void paintTrend(A)
  }catch(err){
   if(valid()){pause(A);clearPair(A,'不可比 · '+err.message)}
  }finally{
   clearTimeout(timer);
   if(fetchFrame===controller&&token===nonce){
    pending=false;A.el('case-content').removeAttribute('aria-busy');
    if(rerun){rerun=false;void paint(A)}
   }
  }
 }

 function audit(A,one,two,label){
  const slot=A.el('case-audit'),q=one.point;
  if(!q){slot.textContent='当前帧缺少有效同格复核数据。';return}
  const p=q.position,title=q.reference==='B-hold'?'慢泵原热点':q.reference==='aps'?'连续轨迹最紧格':'保持分支最紧格';
  const same=two&&(pin!=null||two.at===one.at)&&two.point?.position?.grid===p.grid&&two.point?.position?.cell===p.cell;
  const rows=same?[one,two]:[one];
  slot.innerHTML='<div class="audit-head"><strong>'+A.escape(title)+' · '+p.panel+' #'+p.cell+'</strong><small>'+p.grid+' · 高 '+A.number(p.z_m,3)+' m · kW/m²</small></div>'+
    '<div class="table-scroll"><table><thead><tr><th>分支</th><th>该格 FD</th><th>该格复核线</th><th>该格余量</th><th>全场最小余量</th></tr></thead><tbody>'+
    rows.map(x=>'<tr><td>'+A.escape(label(x.branch))+'</td><td>'+A.number(x.point.fd,3)+'</td><td>'+A.number(x.point.check,3)+'</td><td class="'+(x.point.margin<0?'below':'above')+'">'+A.signed(x.point.margin,3)+'</td><td class="'+(x.minMargin<0?'below':'')+'">'+A.escape(x.limiting?.panel||'—')+' '+A.signed(x.minMargin,3)+'</td></tr>').join('')+
    '</tbody></table></div><div class="audit-foot"><small>'+(two&&!same?'两分支缺少同一时刻的归档帧，暂停比较。':'同格按逐镜光斑重算，全场取封存多网格复核值。')+'</small>'+
    '<button class="text-button accent" id="case-point">定位贡献镜 '+A.icon('crosshair')+'</button></div>';
  A.el('case-point').onclick=()=>{
   const list=q.contributors,first=list[0];if(!first)return;
   selected=null;dni?.linkMirror(null);
   (split?right:left).setOptions({mirror:null,top:new Set(list.map(x=>x.i))});
   if(same&&split)left.setOptions({mirror:null,top:new Set(two.point.contributors.map(x=>x.i))});
   left.setCamera('aerial');if(same&&split)right.setCamera('aerial');
   A.el('case-camera').value='aerial';const I=A.el('case-pick');I.hidden=false;
   I.innerHTML='<b>'+A.escape(p.panel)+' · '+A.escape(label(one.branch))+'</b><span>首位 '+A.escape(layout.kks[first.i])+' · '+A.number(first.q,4)+' kW/m²</span>'+
     '<span class="grow">高亮前 '+list.length+' 面</span><button class="text-button accent" id="case-trace-mirror">跟踪首位</button><button id="clear-case-point" class="icon-button" aria-label="清除反查">'+A.icon('x')+'</button>';
   A.el('case-trace-mirror').onclick=()=>followMirror(A,first.i);
   A.el('clear-case-point').onclick=()=>{dni?.linkMirror(null);I.hidden=true;left.setOptions({top:null,mirror:null});right?.setOptions({top:null,mirror:null})};
  };
 }
 function summary(A){
  const area=A.el('case-summary');
  const rows=detail.branches||[];
  const featured=rows.filter(r=>['aps','hold','conservative','fixed'].includes(r.code));
  A.el('case-outcomes-side').innerHTML='<div class="case-outcomes">'+featured.map(r=>{
   const peak=Math.max(r.peak_a??0,r.peak_b??0),name=r.code==='aps'?'动态 APS':r.code==='hold'?'保持原镜单':r.code==='fixed'?'固定动作':'模拟保守撤镜';
   const tone=r.passed?'good':'risk',verdict=r.passed?'全过程通过本例模型复核':'本例模型复核未通过';
   const delta=r.code==='aps'&&rows.find(x=>x.code==='conservative'&&x.passed&&r.passed)?'相对模拟保守 · 最低在投差 '+A.signed(r.min_online-rows.find(x=>x.code==='conservative').min_online,0)+' 面':'最低在投 '+A.number(r.min_online)+' 面';
   const headline=r.passed?A.number(r.energy,4)+' <small>MWh(th)</small>':A.number(peak,2)+' <small>℃</small>';
   const caption=r.passed?'全程累计吸收热量':'最高出口温度 · 本例模型未通过';
   return '<article class="case-outcome '+tone+'"><div class="case-outcome-top"><b>'+name+'</b>'+A.pill(verdict,r.passed?'good':'warn')+'</div><strong class="case-outcome-energy">'+headline+'</strong><span class="case-outcome-caption">'+caption+'</span><div class="case-outcome-facts"><span>'+delta+'</span>'+(r.passed?'<span>最高出口 '+A.number(peak,2)+' ℃</span>':'<span>该分支不参与收益比较</span>')+'<span>越线 '+A.number(r.optical_s,1)+' s / '+A.number(r.temperature_s,1)+' s</span></div></article>'
  }).join('')+'</div>';
  area.innerHTML='<table><thead><tr><th>分支</th><th>平均在投</th><th>最低在投</th><th>最高出口 ℃</th><th>最大 AFD 利用率</th><th>光热越线 s</th><th>模型复核</th><th>累计吸收 MWh</th></tr></thead><tbody>'+
   rows.map(r=>'<tr><td>'+A.escape(r.label)+'</td><td>'+A.number(r.mean_online)+'</td><td>'+A.number(r.min_online)+'</td><td>'+A.number(Math.max(r.peak_a??0,r.peak_b??0),3)+'</td><td>'+A.number(100*r.max_afd,2)+'%</td><td>'+
    A.number(r.optical_s,2)+' / '+A.number(r.temperature_s,2)+'</td><td>'+A.pill(r.passed?'通过':'未通过',r.passed?'good':'warn')+'</td><td>'+A.number(r.energy,4)+'</td></tr>').join('')+'</tbody></table>';
  const a=rows.find(v=>v.code==='aps'),b=rows.find(v=>v.code==='conservative');
  const foot=document.createElement('div');foot.className='audit-foot';
  foot.textContent='越线时长依次为局部热流复核线和两路出口温度筛查线。'+(a?.passed&&b?.passed?
   '动态 APS 减模拟保守预撤，最低在投差 '+A.signed(a.min_online-b.min_online,0)+' 面，累计吸热差 '+A.signed(a.energy-b.energy,4)+' MWh(th)。':'至少一个对比分支未通过，不比较收益。');
  area.parentNode.append(foot);
 }
 function actionLedger(A){
  const el=A.el('case-action-ledger');
  el.innerHTML='<ol>'+which.steps.map((x,i)=>{
   const when=x.play?(x.play.time===detail.end?'全程结束':A.number(x.play.time,2)+' s'):x.tag;
   const branchName=detail.branches.find(b=>b.code===x.play?.branch)?.label;
   return '<li class="case-action-item"><button type="button" data-ledger-step="'+i+'" class="case-action-jump"><span class="case-action-time">'+A.escape(when)+'</span><span class="case-action-copy"><b>'+A.escape(x.title)+'</b><small>'+A.escape(branchName||x.tag)+' · '+A.escape(x.body)+'</small></span><span class="case-action-arrow">查看</span></button></li>'
  }).join('')+'</ol>';
  el.querySelectorAll('[data-ledger-step]').forEach(b=>b.addEventListener('click',()=>selectStep(A,+b.dataset.ledgerStep)));
 }
 function eventTrack(A){
  const el=A.el('case-event-track'),items=which.steps.map((x,i)=>({x,i,t:x.play?.time})).filter(v=>Number.isFinite(v.t));
  const placed=items.map(({x,i,t})=>{
   return '<button type="button" data-track-step="'+i+'" title="'+A.escape(x.title)+'，'+A.number(t,2)+' 秒"><i></i><span>'+A.escape(x.tag)+'</span></button>'
  });
  el.innerHTML='<span class="case-track-caption">关键时刻</span><div class="case-track-markers">'+placed.join('')+'</div>';
  el.querySelectorAll('[data-track-step]').forEach(b=>b.addEventListener('click',()=>selectStep(A,+b.dataset.trackStep)));
 }
 function followMirror(A,i,side=activeSide,face='mirror'){
  const f=panes[side];if(!f||i==null||i<0)return;
  picked(A,{mirror:i},f,side);
  A.el('case-camera').value=face;
  if(linkViews||side==='left'||!split)left?.setCamera(face,i);
  if(split&&(linkViews||side==='right'))right?.setCamera(face,i)
 }
 function picked(A,hit,f,side=activeSide){
  if(!f||f!==panes[side])return;
  const item=HamiInspect.pick(hit,f,side,detail.run);if(!item)return;
  selected=item;activeSide=side;heatFrame=f;
  const d=A.el('case-pick');d.hidden=false;d.dataset.selection=JSON.stringify(item);
  const i=hit.mirror,k=hit.spot,view=split&&side==='right'?right:left;
  const label=HamiInspect.source(f,side);
  A.el('mirror-pane').value=side;
  dni?.update(f);dni?.linkMirror(i??null);
  const show=split||side==='right';
  const reset={mirror:null,top:null,spot:null};
  left?.setOptions(reset);right?.setOptions(reset);
  if(i!=null){
   heatCell=f.c.on[i]?HamiScene.aimCell(f,i):null;
   if(needsPoint()&&heatCell==null){trendMetric='margin';A.el('case-trend-metric').value=trendMetric}
   d.innerHTML='<b>'+A.escape(label)+' · '+A.escape(f.s.kks[i])+'</b><span>'+A.escape(f.s.panels[f.s.sectors[i]])+' · '+(f.c.on[i]?(f.light[i]<.95?'云下在投':'在投'):'未投入')+' · DNI '+A.number(f.light[i]*f.raw.ground?.clear,1)+' W/m²</span><span class="grow">'+
    (heatCell==null?'无吸热面瞄准':A.number(f.c.pose[i*2],2)+'° / '+A.number(f.c.pose[i*2+1],2)+' m')+'</span>';
   if(show)view?.setOptions({mirror:i,top:null,spot:heatCell})
  }else if(k!=null){
   heatCell=k;
   const point=HamiScene.core.spotOf(f.s,k);
   const ranked=HamiScene.core.contributions(f,point);
   if(show)view?.setOptions({mirror:null,spot:k,top:new Set(ranked.slice(0,12).map(x=>x.i))});
   d.innerHTML='<b>'+A.escape(label)+' · '+A.escape(point.panel)+' #'+k+'</b><span>FD '+A.number(f.fd[k],2)+' · AFD '+A.number(f.afd[k],2)+' · 余量 '+A.signed(f.margin[k],3)+' kW/m²</span><button class="button tiny" id="case-contrib" type="button">贡献镜与分路温度</button>';
   A.el('case-contrib').onclick=()=>{pause(A);A.drawer(point.panel+' · 选格复核',HamiInspect.pointReadout(A,f,k,side,ranked))}
   const flow=document.createElement('button');flow.type='button';flow.className='button tiny';
   flow.id='case-downstream';flow.textContent=point.panel+' 下游温度';
   flow.onclick=()=>{pause(A);chooseCell(A,k,'panelOutlet');A.el('case-trend').scrollIntoView({block:'center'})};
   d.append(flow);
  }
  const btn=document.createElement('button');btn.className='icon-button';btn.setAttribute('aria-label','关闭案例选择');btn.innerHTML=A.icon('x');
  btn.addEventListener('click',()=>{selected=null;heatCell=null;activeSide='right';heatFrame=panes.right;d.hidden=true;delete d.dataset.selection;
    dni?.update(heatFrame);dni?.linkMirror(null);left.setOptions(reset);right?.setOptions(reset);
    if(needsPoint()){trendMetric='margin';A.el('case-trend-metric').value='margin'}paintHeat(A);paintPair(A);void paintTrend(A)});
  d.append(btn);paintHeat(A);paintPair(A);void paintTrend(A)
 }

 function selectStep(A,index,seek=true){
  step=index;const d=which.steps[index],area=A.el('case-steps');
  area.innerHTML='<div class="work-actions" style="margin-bottom:10px">'+which.steps.map((x,j)=>'<button data-step="'+j+'" class="button tiny '+(j===index?'primary':'')+'" aria-pressed="'+(j===index)+'">'+A.escape(x.tag)+'</button>').join('')+'</div>'+
   '<h3>'+A.escape(d.title)+'</h3><p>'+A.escape(d.body)+'</p>'+
    '<dl class="details-list">'+d.stats.map(([a,b])=>'<dt>'+A.escape(a)+'</dt><dd>'+A.escape(b)+'</dd>').join('')+'</dl>'+
   '<div class="inspector-empty">'+A.escape(d.learn)+'</div>'+
    (d.play?.context?'<p style="margin-top:9px">'+A.escape(d.play.context)+'</p>':'');
  area.querySelectorAll('[data-step]').forEach(b=>b.addEventListener('click',()=>selectStep(A,+b.dataset.step)));
  if(!seek)return;
  if(d.play&&detail.run){
   if(pin!==null){pin=pinPoint=null;A.el('same-clock').setAttribute('aria-pressed','true');A.el('pin-clock').setAttribute('aria-pressed','false');A.el('pair-pin').textContent='固定左帧'}
   selected=null;heatCell=null;activeSide='right';branch=d.play.branch;A.el('case-branch').value=branch;before=false;A.el('case-side').value='after';compareOptions(A);jump(A,d.play.time);
   if(A.el('case-stage').getBoundingClientRect().bottom<0)A.el('case-content').scrollIntoView({block:'start'})
  }else if(detail.kind==='evidence'){
   const panel=A.el('case-evidence');
   if(which.id==='ACK'){
    const r=detail.trials[index],parts=r.branches.aps;
    panel.innerHTML='<h3>执行复核 '+A.escape(r.trial)+'</h3><p>每批 '+A.number(r.params.capacity)+' 面，间隔 '+A.number(r.params.spacing)+' 秒。</p>'+
     '<dl class="details-list"><dt>物理模型筛查</dt><dd>'+A.escape(parts.physics===true?'通过':typeof parts.physics==='string'?parts.physics:'请查明细')+'</dd><dt>执行证据</dt><dd>'+
      (parts.execution_ok?'齐全':'不完整')+'</dd><dt>缺回执 / 拒动</dt><dd>'+A.number(parts.missing)+' / '+A.number(parts.rejected)+'</dd><dt>最高出口</dt><dd>'+A.number(parts.peak,3)+' ℃</dd><dt>全过程</dt><dd>'+
     A.pill(parts.passed?'通过':'未通过','warn')+'</dd></dl>';
   }else{
    panel.innerHTML='<div class="work-stack">'+detail.trials.map((r,j)=>'<div class="inspector-empty" style="'+
      (j===(index?1:0)?'border-color:#c99972':'')+'"><b>'+A.escape(r.status)+'</b><p>'+A.escape(r.reason)+'</p><small>'+A.escape(r.id)+'</small></div>').join('')+'</div>'
   }
  }else{
   const panel=A.el('case-evidence');if(panel)panel.innerHTML='<p>跟随基准、点间加密、预留重排三个阶段检查晴空换单。</p><a href="#day" class="button primary">查看实际日计划与余量 '+A.icon('arrow-right')+'</a>'
  }
 }
 return {enter,leave,health}
})();
