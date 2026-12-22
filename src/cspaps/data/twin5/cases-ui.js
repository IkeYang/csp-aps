'use strict';
const HamiCases=(()=>{
 let catalogue=null,detail=null,which=null,step=0,left=null,right=null,layout=null,branch='aps',
     seconds=0,before=false,moving=false,speed=2,split=false,lastPaint='',selected=null,
     runClock=0,moment=0,pending=false,rerun=false,animation=0,nonce=0,filter='全部',scope=null,
     heatLayer='fd',heatFrame=null,heatCell=null,timelines=new Map(),trendMetric='margin',trendAgainst='hold',trendHover=null,
     jobsTimer=0,trendTicket=0,resizeObserver=null,renderedTrend=null,exampleView='weather',dni=null,dniHistory=null,dniSector=null;
 let mapRequest=null;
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
  b.innerHTML='<div class="afd-profile-card"><div><b>AFD 曲线与工况试算</b><p>从慢泵云散起步，或进入任一三维案例更改模拟限值。</p></div><button type="button" class="button afd-entry" id="trial-new">'+A.icon('activity')+'AFD 曲线设置</button></div><div id="case-examples" class="card"></div><div class="afd-archive" id="trial-records"></div>'+
   '<div class="work-actions"><span class="seg" id="case-filters">'+kinds.map(s=>'<button data-filter="'+A.escape(s)+'" aria-pressed="'+(s===filter)+'">'+s+'</button>').join('')+'</span>'+
   A.pill('9 个验收案例 / 24 个讲解步骤')+'</div><div class="case-library">'+cards.map(x=>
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
   '<div class="stage-guide"><span id="case-mode">封存仿真</span></div><div class="compare-labels" id="case-compare-labels" hidden><span id="case-label1"></span><span id="case-label2"></span></div><div class="scene-hud" id="case-hud"></div></div>';
  const playCtrl='<div class="case-scene-controls" id="case-controls"><div class="work-actions"><button class="button primary" id="case-play">'+A.icon('play')+'播放</button>'+
   '<select class="select" id="case-branch" aria-label="选择回放策略">'+(d.branches||[]).map(o=>'<option value="'+o.code+'">'+A.escape(o.label)+'</option>').join('')+'</select>'+
   '<button class="button" id="case-split" aria-pressed="false">同步对照</button><select class="select" id="case-speed" aria-label="回放速度"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1">1×</option><option value="2" selected>2×</option><option value="8">8×</option></select>'+
   '<select class="select" id="case-camera" aria-label="案例机位"><option value="hero">全景</option><option value="aerial">航拍</option><option value="low">低空</option><option value="tower">塔顶</option><option value="overhead">俯视</option><option value="mirror">单镜跟踪</option><option value="free">自由视角</option></select>'+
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
   left=new HamiScene.Viewer(A.el('case-canvas'),{picked:hit=>picked(A,hit,left.frame),dragged:c=>{A.el('case-camera').value='free';right?.share(c)}});
   dni=HamiDni.mount(A,A.el('case-stage'),{
    viewers:()=>[left,right],camera:A.el('case-camera'),
    pick:mirror=>followMirror(A,mirror),
    title:data.title,frames:d.groundStrip,start:d.start,end:d.end,seek:t=>jump(A,t),running:()=>moving,
    play:()=>A.el('case-play').click(),
    curve:p=>traceDni(A,p)
   });
   step=0;split=false;before=false;lastPaint='';speed=2;seconds=d.start;branch='aps';selected=null;heatLayer='fd';heatFrame=null;heatCell=null;timelines=new Map();trendMetric=d.case==='EARLY'?'temp':'margin';trendAgainst=d.branches.some(x=>x.code==='fixed')?'fixed':'hold';trendHover=null;
   A.el('case-trend-metric').value=trendMetric;
   dniHistory=HamiDni.history(A,A.el('dni-history'),d,{open:dni.open,seek:t=>jump(A,t),
    selected:()=>trendMetric==='dni'?dniSector:null,curve:p=>traceDni(A,p),
    preview:t=>{trendHover=t;void paintTrend(A)}});
   attach(A);summary(A);actionLedger(A);eventTrack(A);bindHeat(A);bindTrend(A);void paintTrend(A)
  }
  initialStep(A)
 }
 function initialStep(A){
  if(!detail.run){selectStep(A,0);return}
  mapRequest=null;dni?.close();
  const t=requestedSecond();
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
    `<button type="button" data-case-layer="${v}" aria-pressed="${v==='fd'}">${l}</button>`).join('');
  const metrics={margin:'全场最小复核余量',spot:'固定格 FD 与复核线',afd:'固定格允许 AFD',panelFD:'单屏峰值 FD',panelMargin:'单屏最小复核余量',power:'吸收功率',temp:'两路出口盐温',flow:'两路盐流量',dni:'镜场平均 DNI',online:'在投镜数'};
  const pair=weatherPair(d);
  return `<div class="case-bar">
    ${back}<h1>${e(data.title)}</h1>
    <small id="case-source-label">${e(d.source)}</small>
    <div id="case-live-slot"></div>
    ${pair?`<a id="case-dni-quick" class="button ghost" href="#cases/${e(data.id)}/${pair[1]}/dni/${pair[0]}" title="动态 APS · 地面 DNI ${pair[0]} → ${pair[1]} s">${A.icon('layers')}云散前后</a>`:''}
    <button id="case-afd" class="button afd-entry" type="button">${A.icon('activity')}AFD 曲线设置 <b>${e(d.scenario)}</b></button>
    <a class="button ghost" href="#render/${e(data.id)}">${A.icon('film')}渲染</a>
    <a class="button ghost" href="#monitor">返回监视</a>
  </div>
  <div class="case-desk">
   <section class="card case-field">${poster}${controls}
    <div class="case-review-status" id="case-event-status"></div>
   </section>
   <section class="card case-thermal">
    <div class="case-thermal-head"><h2>${A.icon('layers')}管屏热流记录</h2>
     <button id="case-heat-settings" type="button" class="text-button accent">AFD 设置 ${A.icon('settings')}</button></div>
    <div class="case-kpis" id="case-kpis"></div>
    <div class="case-heat-toolbar"><div class="seg" id="case-heat-layers" aria-label="吸热器热流图层">${layerButtons}</div>
     <button type="button" class="text-button accent" id="case-profile">单屏剖面 ${A.icon('arrow-right')}</button></div>
    <div class="case-heat-wrap"><canvas id="case-heatmap" width="768" height="192" aria-label="吸热器 16 屏展开热流图，屏底在下，屏顶在上"></canvas></div>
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
  const risk=raw.minMargin<0||Math.max(...raw.archived.c.temp.map(t=>t.at(-1)))>565;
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
   if(moving){if(seconds>=detail.end)seconds=detail.start;runClock=performance.now();moment=seconds;animate(A)}
   else cancelAnimationFrame(animation);
   play.innerHTML=A.icon(moving?'pause':'play')+(moving?'暂停':'播放')
  });
  g('case-slider').oninput=ev=>jump(A,+ev.target.value);
  g('case-branch').onchange=ev=>{branch=ev.target.value;compareOptions(A);void paint(A)};
  g('case-speed').onchange=ev=>{speed=+ev.target.value;runClock=performance.now();moment=seconds};
  g('case-side').onchange=ev=>{before=ev.target.value==='before';void paint(A)};
  g('case-trend-metric').onchange=ev=>{
   trendMetric=ev.target.value;
   if(needsPoint()&&heatFrame&&heatCell==null){heatCell=coarsePointCell(heatFrame)??heatFrame.hot;paintHeat(A)}
   void paintTrend(A)
  };
  g('case-trend-against').onchange=ev=>{
   trendAgainst=ev.target.value;
   if(split&&trendAgainst==='none')g('case-split').click();
   void paintTrend(A);if(split)void paint(A)
  };
  g('case-split').onclick=ev=>{
   split=!split;ev.currentTarget.setAttribute('aria-pressed',String(split));ev.currentTarget.textContent=split?'关闭对照':'同步对照';
   if(split&&trendAgainst==='none'){compareOptions(A);void paintTrend(A)}
   g('case-canvas2').hidden=!split;g('case-compare-labels').hidden=!split;
   if(split&&!right)right=new HamiScene.Viewer(g('case-canvas2'),{dragged:c=>left?.share(c),picked:hit=>picked(A,hit,right.frame)});
   if(!split)right?.clear();syncTrendControls(A);void paint(A)
  };
  g('case-camera').onchange=ev=>{
   if(ev.target.value==='mirror'){
    if(heatFrame){
     const i=selected?.mirror??heatFrame.raw.point?.contributors?.[0]?.i??heatFrame.c.on.indexOf(1);
     if(i>=0)followMirror(A,i)
    }
   }else{left?.setCamera(ev.target.value);right?.setCamera(ev.target.value)}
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
  g('case-heatmap').onclick=ev=>{
   if(!heatFrame)return;
   const k=HamiPlots.heatIndex(ev.currentTarget,heatFrame,ev);
   chooseCell(A,k,'spot')
  };
  g('case-track-cell').onclick=()=>{if(heatFrame)chooseCell(A,heatCell??heatFrame.hot,'spot')};
  g('case-heat-layers').querySelectorAll('[data-case-layer]').forEach(b=>b.onclick=()=>{
   heatLayer=b.dataset.caseLayer;
   g('case-heat-layers').querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
   left?.setOptions({layer:heatLayer});right?.setOptions({layer:heatLayer});paintHeat(A)
  });
  g('case-profile').onclick=()=>{if(heatFrame)profile(A)};
  g('case-afd').onclick=g('case-heat-settings').onclick=()=>{
   pause(A);void HamiAfd.fromCase(A,detail,heatFrame,heatCell)
  };
  compareOptions(A)
 }
 function bindHeat(A){
  const area=A.el('case-heat-panels');
  area.innerHTML=layout.panels.map((p,i)=>`<button type="button" data-panel="${i}" title="查看 ${p} 单屏峰值 FD 记录">${p}</button>`).join('');
  area.querySelectorAll('button').forEach(b=>b.onclick=()=>{
   if(heatFrame)chooseCell(A,peakOn(heatFrame,+b.dataset.panel),'panelFD')
  })
 }
 function peakOn(f,p){
  const [nz,na]=f.s.grid,span=na/16;
  let k=p*span;
  for(let j=0;j<nz;j++)for(let i=p*span;i<(p+1)*span;i++){
   const cell=j*na+i;
   if(f.fd[cell]>f.fd[k])k=cell
  }
  return k
 }
 function chooseCell(A,k,metric){
  heatCell=k;
  if(metric){trendMetric=metric;A.el('case-trend-metric').value=metric}
  picked(A,{spot:k},heatFrame);paintHeat(A);void paintTrend(A)
 }
 function paintHeat(A){
  const f=heatFrame;if(!f)return;
  const canvas=A.el('case-heatmap'),k=heatCell??f.hot,s=f.raw.archived.c,n=A.number;
  HamiPlots.heatmap(canvas,f,heatLayer,k);
  const values={fd:['FD',f.fd[k]],afd:['AFD',f.afd[k]],ratio:['利用率',100*f.ratio[k]],margin:['复核余量',f.margin[k]]};
  const [label,v]=values[heatLayer],pt=HamiScene.core.spotOf(f.s,k),unit=heatLayer==='ratio'?'%':' kW/m²';
  A.el('case-heat-value').textContent=pt.panel+' · '+(heatCell==null?'峰值格':'选中格')+' '+label+' '+n(v,2)+unit;
  const color=HamiScene.core.ramps[heatLayer].map(([t,r,g,b])=>`rgb(${r},${g},${b}) ${t*100}%`);
  const [lo,hi]=HamiScene.core.scales[heatLayer];
  A.el('case-scale').innerHTML=`${lo}<i style="background:linear-gradient(to right,${color.join(',')})"></i>${heatLayer==='ratio'?100:hi}${unit}`;
  A.el('case-heat-panels').querySelectorAll('button').forEach((el,i)=>el.setAttribute('aria-pressed',String(f.s.panels[i]===pt.panel)));
  const metrics=[['吸收功率',n(s.mw,2),'MW'],['在投定日镜',n(f.raw.online),'面'],['最小复核余量',A.signed(f.raw.minMargin,2),'kW/m²'],['最大利用率',n(s.ratio==null?null:100*s.ratio,2),'%']];
  A.el('case-kpis').innerHTML=metrics.map(([key,val,u],i)=>`<div><span>${key} <small>${u}</small></span><strong class="${i===2?(f.raw.minMargin<0?'alert':'healthy'):''}">${val}</strong></div>`).join('');
  A.el('case-trains').innerHTML=['A','B'].map((route,i)=>`<div><b>${route} 路</b><span>${n(s.flow[i],1)} kg/s</span>
   <span>${layout.paths[route].at(-1)} 出口</span><strong class="${s.temp[i].at(-1)>565?'alert':''}">${n(s.temp[i].at(-1),2)} ℃</strong></div>`).join('')
 }
 function profile(A){
  pause(A);
  const f=heatFrame,[nz,na]=f.s.grid,s=f.raw.archived.c,k=heatCell??f.hot,pt=HamiScene.core.spotOf(f.s,k);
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
   <dl class="details-list"><dt>本屏入口 / 出口</dt><dd>${A.number(pos?s.temp[i][pos-1]:290,2)} / ${A.number(s.temp[i][pos],2)} ℃</dd>
    <dt>分路流量</dt><dd>${A.number(s.flow[i],2)} kg/s</dd><dt>固定格 FD / AFD</dt><dd>${A.number(f.fd[k],2)} / ${A.number(f.afd[k],2)} kW/m²</dd></dl>
   <div class="work-actions"><button class="button afd-entry" type="button" id="profile-afd">AFD 曲线设置</button><button class="button" id="profile-track">查看此格全过程</button></div>
   <h3>分层热流记录 · kW/m²</h3><div class="table-scroll"><table><thead><tr><th>高度 m</th><th>该列 FD</th><th>同高峰值</th><th>复核线</th></tr></thead>
   <tbody>${rows.reverse().map(r=>`<tr><td><button type="button" class="text-button accent" data-profile-cell="${r.index}">${A.number(rx.bottom+rx.height*r.u,2)}</button></td><td>${A.number(r.fd,2)}</td><td>${A.number(r.peak,2)}</td><td>${A.number(r.check,2)}</td></tr>`).join('')}</tbody></table></div>`);
  A.el('profile-afd').onclick=()=>{A.el('drawer').close();void HamiAfd.fromCase(A,detail,f,k)};
  A.el('profile-track').onclick=()=>{A.el('drawer').close();chooseCell(A,k,'spot')};
  A.el('drawer-content').querySelectorAll('[data-profile-cell]').forEach(b=>b.onclick=()=>{A.el('drawer').close();chooseCell(A,+b.dataset.profileCell,'spot')})
 }
 function coarsePointCell(f){
  const p=f?.raw?.point?.position;if(!p)return null;
  const [nz,na]=f.s.grid,rx=f.s.receiver;
  const col=Math.floor((((p.az_deg%360)+360)%360)/360*na),row=Math.max(0,Math.min(nz-1,Math.floor((p.z_m-rx.bottom)/rx.height*nz)));
  return row*na+col
 }
 const needsPoint=()=>['spot','afd','panelFD','panelMargin'].includes(trendMetric);
 function traceDni(A,p){
  dniSector=p??null;trendMetric='dni';A.el('case-trend-metric').value=trendMetric;
  void paintTrend(A);A.el('case-trend').scrollIntoView({block:'nearest'})
 }
 function bindTrend(A){
  const canvas=A.el('case-trend');
  resizeObserver=new ResizeObserver(()=>{if(canvas.isConnected)void paintTrend(A)});
  resizeObserver.observe(canvas)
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
  const primary=bundle.branch===branch,code=bundle.branch;
  const name=detail.branches.find(b=>b.code===code).label;
  const normal=primary?'#62dfc5':'#90b8f5',accent=primary?'#ffc379':'#bf9bf7';
  const line=(field,postfix,color,dash=false)=>({name:name+postfix,field,rows:bundle.rows,color,dash,code});
  if(trendMetric==='dni'){
   const avg={...line('dni','','#ffcc7b',dniSector!=null),code:'weather',name:'镜位平均 DNI · 各策略共用'};
   return dniSector!=null&&dniHistory?[dniHistory.series(dniSector),avg]:[avg]
  }
  if(trendMetric==='temp'||trendMetric==='flow')return [line(trendMetric+'A',' · A 路',normal,!primary),line(trendMetric+'B',' · B 路',accent,!primary)];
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
  const csv=['run,scenario_id,branch,series,unit,cell_or_panel,second,side,value'];
  for(const line of lines)line.rows.forEach((r,i)=>{
   const side=line.rows[i+1]?.t===r.t?'before':'after';
   csv.push([detail.run,detail.scenarioId,line.code,line.field,unit,line.sector??point??'',r.t,side,r[line.field]??''].join(','))
  });
  const link=document.createElement('a'),url=URL.createObjectURL(new Blob(['\ufeff',csv.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  link.href=url;link.download=detail.run+'-'+metric+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1500)
 }
 function syncTrendControls(A){
  const shared=trendMetric==='dni'&&!split;
  const select=A.el('case-trend-against');
  select.disabled=shared;select.closest('label').hidden=shared;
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
  const codes=trendMetric==='dni'||trendAgainst==='none'||trendAgainst===branch?[branch]:[branch,trendAgainst];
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
  const unit=({temp:'℃',online:'面',power:'MW',flow:'kg/s',dni:'W/m²'})[trendMetric]||'kW/m²';
  const digits=trendMetric==='online'?0:2;
  renderedTrend={lines,unit,metric:trendMetric,point};file.disabled=false;
  const box=canvas.getBoundingClientRect(),dpr=Math.min(2,devicePixelRatio||1),w=box.width,h=box.height;
  if(w<85||h<60)return;
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)}
  const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
  const threshold=['panelMargin','margin'].includes(trendMetric)?0:trendMetric==='temp'?565:null;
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
    (threshold==null?'':`<span><i class="threshold"></i>${threshold===0?'复核线 0':'筛查线 565 ℃'}</span>`);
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
  seconds=Math.min(detail.end,Math.round(target*4)/4);
  if(seconds>=detail.end){moving=false;A.el('case-play').innerHTML=A.icon('play')+'播放'}
  const recent=Number(A.el('case-slider').value);
  if(Math.abs(seconds-recent)>.49||!moving){A.el('case-slider').value=seconds;void paint(A)}
  if(moving)animation=requestAnimationFrame(()=>animate(A));
 }
 function jump(A,t){
  moving=false;cancelAnimationFrame(animation);
  seconds=Math.min(detail.end,Math.max(detail.start,t));A.el('case-slider').value=seconds;
  A.el('case-play').innerHTML=A.icon('play')+'播放';void paint(A)
 }
 async function paint(A){
  if(pending){rerun=true;return}
  if(A.page!=='cases'||!which?.run||!left)return;
  const token=nonce,id=which.id,m=seconds,state=(before?'before':'after'),by=branch,
        against=trendAgainst;
  const stamp=[id,m,by,state,split,split?against:''].join();
  if(stamp===lastPaint){void displayRequestedPair(A);return}
  pending=true;
  try{
   const url='/cases/'+id+'/frame?time='+m+'&side='+state+'&branch=';
   const [one,two]=await Promise.all([A.api(url+by),split?A.api(url+against):null]);
   if(token!==nonce||A.page!=='cases')return;
   if([which.id,seconds,branch,before?'before':'after',split,split?trendAgainst:''].join()!==stamp&&(!moving||by!==branch||state!==(before?'before':'after')||against!==trendAgainst)){rerun=true;return}
   lastPaint=stamp;
   const f=HamiScene.response(one,layout);
   heatFrame=f;dni.update(f);void displayRequestedPair(A);
   const ev=actionStatus(A,one);
   if(needsPoint()&&heatCell==null)heatCell=coarsePointCell(f)??f.hot;
   paintHeat(A);
   left.setOptions({layer:heatLayer,dniMap:dni.overlay,changed:new Set(ev?.mirrors||[])});
   const firstFrame=!left.frame;
   left.set(f);if(two&&right){
    right.setOptions({layer:heatLayer,dniMap:dni.overlay,changed:new Set(activeEvent(two)?.mirrors||[])});
    right.set(HamiScene.response(two,layout));if(left.saved())right.share(left.saved())
   }
   const camera=A.el('case-camera');
   if(firstFrame&&camera.value!=='hero')camera.dispatchEvent(new Event('change'));
   if(selected)picked(A,selected,f);
   else if(A.el('clear-case-point')){A.el('case-pick').replaceChildren();A.el('case-pick').hidden=true;left.setOptions({top:null});right?.setOptions({top:null})}
   const label=x=>detail.branches.find(a=>a.code===x)?.label||x;
   const subtitle=(d,k)=>label(k)+(d?' · '+(d.limiting?.panel||'—')+' '+A.signed(d.minMargin,2):'');
   A.el('case-label1').textContent=subtitle(one,by);A.el('case-label2').textContent=subtitle(two,against);
   audit(A,one,two,label);
   A.el('case-time').textContent=A.number(one.at,id==='M'?3:2)+' / '+detail.end+' s';
   A.el('case-time').title='请求查看 '+A.number(m,3)+' s · 归档帧 '+A.number(one.at,5)+' s · '+(state==='before'?'生效前':'生效后');
   A.el('case-mode').textContent=(dTime=>dTime.toISOString().slice(11,19))(new Date(Date.parse(detail.time)+28800000+one.at*1000))+' 北京时间 · '+A.number(one.at,2)+' s';
   A.el('case-event-track').querySelectorAll('button').forEach(b=>b.classList.toggle('reached',which.steps[b.dataset.trackStep].play.time<=one.at));
   A.el('case-hud').innerHTML='<span>'+A.escape(label(by))+'</span><span>在投 '+A.number(one.online)+' 面</span><span>全场最小余量 '+A.signed(one.minMargin,2)+' kW/m²</span>';
   if(ev?.mirrors?.length)A.el('case-hud').innerHTML+='<span class="action-highlight">橙色 · 最近请求 '+ev.mirrors.length+' 面</span>';
   void paintTrend(A)
  }catch(err){if(token===nonce&&A.el('case-time'))A.el('case-time').textContent=err.message}
  finally{if(token===nonce){pending=false;if(rerun){rerun=false;void paint(A)}}}
 }
 function audit(A,one,two,label){
  const slot=A.el('case-audit'),q=one.point;
  if(!q){slot.textContent='当前帧缺少有效同格复核数据。';return}
  const p=q.position,title=q.reference==='B-hold'?'慢泵原热点':q.reference==='aps'?'连续轨迹最紧格':'保持分支最紧格';
  const same=two&&two.at===one.at&&two.point?.position?.grid===p.grid&&two.point?.position?.cell===p.cell;
  const rows=same?[one,two]:[one];
  slot.innerHTML='<div class="audit-head"><strong>'+A.escape(title)+' · '+p.panel+' #'+p.cell+'</strong><small>'+p.grid+' · 高 '+A.number(p.z_m,3)+' m · kW/m²</small></div>'+
    '<div class="table-scroll"><table><thead><tr><th>分支</th><th>该格 FD</th><th>该格复核线</th><th>该格余量</th><th>全场最小余量</th></tr></thead><tbody>'+
    rows.map(x=>'<tr><td>'+A.escape(label(x.branch))+'</td><td>'+A.number(x.point.fd,3)+'</td><td>'+A.number(x.point.check,3)+'</td><td class="'+(x.point.margin<0?'below':'above')+'">'+A.signed(x.point.margin,3)+'</td><td class="'+(x.minMargin<0?'below':'')+'">'+A.escape(x.limiting?.panel||'—')+' '+A.signed(x.minMargin,3)+'</td></tr>').join('')+
    '</tbody></table></div><div class="audit-foot"><small>'+(two&&!same?'两分支缺少同一时刻的归档帧，暂停比较。':'同格按逐镜光斑重算，全场取封存多网格复核值。')+'</small>'+
    '<button class="text-button accent" id="case-point">定位贡献镜 '+A.icon('crosshair')+'</button></div>';
  A.el('case-point').onclick=()=>{
   const list=q.contributors,first=list[0];if(!first)return;
   selected=null;dni?.linkMirror(null);
   left.setOptions({mirror:null,top:new Set(list.map(x=>x.i))});
   if(same)right.setOptions({mirror:null,top:new Set(two.point.contributors.map(x=>x.i))});
   left.setCamera('aerial');if(same)right.setCamera('aerial');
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
  const featured=rows.filter(r=>['aps','hold','conservative'].includes(r.code));
  A.el('case-outcomes-side').innerHTML='<div class="case-outcomes">'+featured.map(r=>{
   const peak=Math.max(r.peak_a??0,r.peak_b??0),name=r.code==='aps'?'动态 APS':r.code==='hold'?'保持原镜单':'模拟保守撤镜';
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
 function followMirror(A,i){
  if(!heatFrame)return;
  picked(A,{mirror:i},heatFrame);
  A.el('case-camera').value='mirror';
  left.setCamera('mirror',i);right?.setCamera('mirror',i)
 }
 function picked(A,hit,f){
  if(!f)return;
  selected=hit;const d=A.el('case-pick');d.hidden=false;
  const i=hit.mirror,k=hit.spot;
  dni?.linkMirror(i??null);
  if(i!=null){
   const cell=f.c.on[i]?HamiScene.aimCell(f,i):null;
   if(heatCell!==cell){heatCell=cell;paintHeat(A);if(needsPoint()&&cell==null){trendMetric='margin';A.el('case-trend-metric').value=trendMetric}void paintTrend(A)}
   d.innerHTML='<b>'+A.escape(f.s.kks[i])+'</b><span>'+A.escape(f.s.panels[f.s.sectors[i]])+' · '+(f.c.on[i]?(f.light[i]<.95?'云下在投':'在投'):'未投入')+' · DNI '+A.number(f.light[i]*f.raw.ground?.clear,1)+' W/m²</span><span class="grow">'+
    (cell==null?'无吸热面瞄准':A.number(f.c.pose[i*2],2)+'° / '+A.number(f.c.pose[i*2+1],2)+' m')+'</span>';
   left.setOptions({mirror:i,top:null})
  }else if(k!=null){
   if(heatCell!==k){heatCell=k;paintHeat(A);void paintTrend(A)}
   const point=HamiScene.core.spotOf(f.s,k);
   const ranked=HamiScene.core.contributions(f,point).slice(0,12);
   left.setOptions({mirror:null,top:new Set(ranked.map(x=>x.i))});
   d.innerHTML='<b>'+A.escape(point.panel)+'</b><span>FD '+A.number(f.fd[k],2)+' · AFD '+A.number(f.afd[k],2)+' kW/m²</span><span class="grow">已定位 '+A.number(ranked.length)+' 面贡献镜</span>';
  }
  const btn=document.createElement('button');btn.className='icon-button';btn.setAttribute('aria-label','关闭案例选择');btn.innerHTML=A.icon('x');
  btn.addEventListener('click',()=>{selected=null;heatCell=null;d.hidden=true;dni?.linkMirror(null);left.setOptions({mirror:null,top:null});right?.setOptions({mirror:null,top:null});
    if(needsPoint()){trendMetric='margin';A.el('case-trend-metric').value='margin'}paintHeat(A);void paintTrend(A)});d.append(btn);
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
   branch=d.play.branch;A.el('case-branch').value=branch;before=false;A.el('case-side').value='after';compareOptions(A);jump(A,d.play.time);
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
