'use strict';
const HamiWorkspaces=(()=>{
 let taskId=null,selectedMirror=null,actViewer=null,actGeometry=null,actionTimer=null,activeKey='',all=false,actionGroups=[];
 const taskKey=t=>t?t.session+'/'+t.id:null;
 const effectOrder=['suggested','request','ack','moving','position','effect_verified','reported_effect','salt_recovered','missing','rejected','effect_failed','unobserved','observation_stopped','cancelled'];
 let dayData=null,daySelection=null,dayTimer=null,dayStamp=0;
 const pumpNames={constant:'恒定流量',fast:'快速响应',normal:'正常响应',slow:'慢速响应',custom:'自定义爬坡'};
 const weatherNames={clear:'晴空',short:'短时云遮',wide:'大范围云遮',local:'局部云遮',break:'突发云散',broken:'连续碎云',custom:'自定义云影'};
 function enter(name,A){
  if(name==='actions')return actions(A);
  if(name==='day')return day(A);
  if(name==='config')return config(A);
 }
 function actions(A){
  const pane=A.el('actions-page');
  pane.innerHTML=A.heading('EXECUTION TRACE','动作追踪','按观测分别记录请求、回执、姿态、光热和双路出口。')+
   '<div class="work-grid"><div class="work-stack">'+
   A.card('动作任务','当前来源 · 可查看历史会话','activity','<div class="table-scroll"><table><thead><tr><th>任务 / 记录时间</th><th>性质</th><th>计划</th><th>确认</th><th>到位</th><th>结论</th></tr></thead><tbody id="action-body"></tbody></table></div>',
    '<div class="seg"><button id="scope-current" aria-pressed="true">当前会话</button><button id="scope-all" aria-pressed="false">历史</button></div>')+
   A.card('镜场定位','从任务选取镜组或目标镜','field','<div class="case-stage" style="height:clamp(235px,33vw,454px)"><canvas id="action-canvas" aria-label="动作镜组当前状态"></canvas><div class="scene-empty" id="action-empty"><b>选择一批动作</b><span>将高亮该批关联镜组的当前反馈</span></div><div class="stage-guide"><span>当前镜场，动作发生时间见右栏</span></div></div>')+
   '</div><div class="work-stack">'+A.card('证据链','是否完整取决于各阶段的独立记录','shield','<div class="work-body" id="action-detail"></div>')+
   A.card('单镜详情','KKS · 扇区 · 瞄准与当前反馈','field','<div class="work-body" id="action-mirror"></div>')+
   '</div></div>';
  if(actViewer)actViewer.close();
  actViewer=null;
  if(actionTimer){clearInterval(actionTimer);actionTimer=null}
  actGeometry=null;all=false;actionGroups=[...A.actions];
  A.el('scope-current').addEventListener('click',()=>loadActions(A,false));
  A.el('scope-all').addEventListener('click',()=>loadActions(A,true));
  void loadActions(A,false);
  actionTimer=setInterval(()=>{
   if(A.page!=='actions'){clearInterval(actionTimer);actionTimer=null;actViewer?.close();actViewer=null;return}
   if(taskId)void actionScene(A)
  },2200)
 }
 async function loadActions(A,history){
  all=history;activeKey='';taskId=null;selectedMirror=null;
  A.el('scope-current').setAttribute('aria-pressed',String(!history));
  A.el('scope-all').setAttribute('aria-pressed',String(history));
  try{const v=await A.api('/actions?source='+A.source+'&scope='+(history?'all':'current'));actionGroups=v.batches;updateActions(A,true)}
  catch(err){A.toast(err.message)}
 }
 function updateActions(A,force=false){
  if(A.page!=='actions'||!A.el('action-body'))return;
  if(!all)actionGroups=[...A.actions];
  const g=actionGroups;
  if(!g.find(x=>taskKey(x)===taskId)){taskId=taskKey(g.find(x=>x.state!=='suggested')||g[0]);selectedMirror=null}
  const key=JSON.stringify(g.map(x=>[x.session,x.id,x.events.at(-1)?.at,taskId]));
  if(key===activeKey&&!force)return;
  activeKey=key;
  const body=A.el('action-body');
  body.innerHTML=g.map((r,j)=>{
   const counts=r.counts,last=r.events.at(-1),time=last?.simAt?A.clock(last.simAt):A.wall(last?.at);
   return '<tr class="'+(taskKey(r)===taskId?'selected':'')+'"><td><button class="table-link" data-task="'+j+'">'+A.escape(r.id.replace(/^VT-[a-z0-9]+-/,'虚拟 '))+'</button><br><small class="muted">'+
    A.escape(time+(all?' · '+r.session.slice(-6):''))+'</small></td><td>'+A.escape(({day:'日计划换单',off:r.source==='file'?'上游撤镜':'模拟撤镜',aim:'改瞄',on:'投镜',joint:'改瞄与撤镜',advisory:'仅 APS 建议'})[r.kind]||r.kind||'反馈')+'</td><td>'+A.number(counts.request??counts.suggested)+'</td><td>'+A.number(counts.ack)+'</td><td>'+A.number(counts.position)+'</td><td>'+
    A.pill(A.stateName(r),r.state==='exception'?'warn':r.complete?'good':'neutral')+'</td></tr>'
  }).join('')||'<tr><td colspan="6" class="muted">这个会话还没有动作。打开工程配置可以做本机虚拟反馈试验。</td></tr>';
  body.querySelectorAll('button').forEach(btn=>btn.addEventListener('click',()=>{
   taskId=taskKey(g[+btn.dataset.task]);selectedMirror=null;updateActions(A,true)
  }));
  details(A,g.find(x=>taskKey(x)===taskId));
  if(taskId)void actionScene(A)
 }
 function details(A,task){
  const area=A.el('action-detail'),single=A.el('action-mirror');
  if(!task){area.innerHTML='<div class="inspector-empty">等待第一条记录。</div>';single.innerHTML='<div class="inspector-empty">选择已知的逐镜证据后可查看。</div>';return}
  const {id,counts,events,state,complete}=task,external=task.source==='file';
  const request=counts.request||0, confirmed=counts.ack||0, reached=counts.position||0;
  const progress=request&& !external?'<div class="trace-progress"><progress value="'+(counts.salt_recovered||0)+'" max="'+request+'"></progress>'+
   '<small>全程复核 '+A.number(counts.salt_recovered||0)+' / '+A.number(request)+' 面 · 运动中 '+
   A.number(Math.max(0,(counts.moving||0)-reached-(counts.unobserved||0)))+' 面 · 待核实 '+
   A.number(Math.max(counts.unobserved||0,counts.missing||0,request-confirmed))+' 面</small></div>':'';
  area.innerHTML='<h3>'+A.escape(id)+'</h3><p>'+A.escape(external?'来自只读汇总文件，未获得逐镜证据。':task.origin==='aps-recommendation'?'模型建议尚未发出虚拟请求。':task.forecast?'已关联原始预测和虚拟执行证据。':'本机虚拟反馈与独立仿真复核。')+'</p>'+
   '<div class="work-actions">'+A.pill(A.stateName(task),complete?'good':state==='exception'?'warn':'neutral')+'</div>'+
   progress+'<ol class="evidence-line">'+events.map(ev=>{
    const k=ev.stage,tone=['missing','rejected','effect_failed','unobserved','observation_stopped','cancelled'].includes(k)?'bad':'ok';
    return '<li class="'+tone+'"><i></i><div><strong>'+A.escape(k==='request'&&external?'观测到上游请求':k==='unobserved'?'未观测 · '+A.stages[ev.detail?.expected]:A.stages[k])+'</strong><small>'+
     A.escape((ev?.simAt?A.clock(ev.simAt)+' 样本日':A.wall(ev?.sampleAt||ev?.at)+' 北京时间')+(ev?.detail?.reason?' · '+ev.detail.reason:''))+'</small></div><b>'+A.number(ev.count)+' 面</b></li>'
   }).join('')+'</ol>'+
   (external?'<p>“上游报告效果”保留为回报，独立光热验证和完整执行仍待核实。</p>':'');
  const members=task.mirrors.request||task.mirrors.suggested||[];
  if(!members.length){single.innerHTML='<div class="inspector-empty">该记录没有可核实的单镜编号。</div>';return}
  single.innerHTML='<div class="form-grid"><label>选择镜号<select class="select" id="mirror-selector" aria-label="选择关联镜">'+members.map(idx=>
   '<option '+(idx===selectedMirror?'selected':'')+' value="'+idx+'">'+A.escape(actGeometry?.kks[idx]||'镜位 '+idx)+'</option>'
   ).join('')+'</select></label><div><span class="muted">关联镜面</span><br><b>'+A.number(members.length)+' 面</b></div></div>'+
   '<div id="mirror-evidence" style="margin-top:10px" class="inspector-empty">选择镜面可核对各阶段与当前反馈。</div>';
  A.el('mirror-selector').addEventListener('change',async ev=>{
   selectedMirror=+ev.target.value;await actionScene(A,true);mirrorDetails(A,task,selectedMirror)
  });
  if(selectedMirror==null)selectedMirror=members[0];
  mirrorDetails(A,task,selectedMirror)
 }
 function mirrorDetails(A,task,idx){
  const area=A.el('mirror-evidence');
  if(!area||idx==null)return;
  const geo=task.session===A.frame?.session?actGeometry:null,f=geo&&A.frame?.quality==='good'?actViewer?.frame:null,stage=task.mirrors;
  const moment=k=>{const q=task.events.find(v=>v.stage===k&&v.mirrors?.includes(idx));return q?A.clock(q.simAt):'—'};
  const hot=f?HamiScene.core.spotOf(geo,f.hot):null;
  const contribution=hot?HamiScene.core.contributions(f,hot).find(r=>r.i===idx)?.q||0:null;
  const display=task.events.filter(v=>v.mirrors?.includes(idx)).map(v=>A.stages[v.stage]).join(' → ');
  const c=f?.c,angle=f?.c.on[idx]?[c.pose[idx*2],c.pose[idx*2+1]]:null;
  const changes=task.events.find(x=>x.stage==='request')?.detail?.changes?.find(x=>x[0]===idx);
  const pose=(exists,az,z)=>exists?A.number(az,2)+'° / '+A.number(z,2)+' m':'未投入';
  const mirror=f&&geo&&HamiScene.core.mirror(f,idx),geoSpot=angle&&geo&&HamiScene.core.spotOf(geo,HamiScene.aimCell(f,idx));
  const feedback=mirror?A.number((Math.atan2(mirror.normal[0],mirror.normal[1])*180/Math.PI+360)%360,2)+'° 方位 / '+
   A.number(Math.asin(mirror.normal[2])*180/Math.PI,2)+'° 法向仰角':'没有当前逐镜帧';
  area.innerHTML='<dl class="details-list"><dt>镜面 KKS</dt><dd>'+A.escape(geo?.kks[idx]||'镜位索引 '+idx)+'</dd><dt>扇区</dt><dd>'+
   A.escape(geo?geo.panels[geo.sectors[idx]]:'待镜位')+'</dd><dt>原瞄准</dt><dd>'+A.escape(changes?pose(...changes.slice(1,4)):'未提供')+'</dd><dt>目标瞄准</dt><dd>'+A.escape(changes?pose(...changes.slice(4,7)):'未提供')+'</dd>'+
   '<dt>请求 / 回执</dt><dd>'+moment('request')+' / '+moment('ack')+'</dd><dt>到位 / 热复核</dt><dd>'+moment('position')+' / '+moment('effect_verified')+'</dd>'+
   '<dt>对当前峰值格贡献</dt><dd>'+A.escape(hot?hot.panel+' · '+A.number(contribution,4)+' kW/m²':'—')+'</dd>'+
   '<dt>已见阶段</dt><dd>'+A.escape(display||'尚无观测')+'</dd><dt>当前反馈</dt><dd>'+
   A.escape(feedback)+'</dd><dt>当前光斑中心</dt><dd>'+
   A.escape(geoSpot?geoSpot.panel+' · '+pose(true,...angle):'—')+'</dd></dl>'
 }
 let working=false;
 async function actionScene(A,follow=false){
  if(working||A.page!=='actions'||!taskId)return;
  const task=actionGroups.find(x=>taskKey(x)===taskId),frame=A.frame,canvas=A.el('action-canvas'),empty=A.el('action-empty');
  if(!task||!canvas)return;
  if(A.source!=='virtual'||frame?.quality!=='good'||!frame?.scene||task.session!==frame.session){
   empty.hidden=false;empty.querySelector('b').textContent=A.source==='file'?'暂无可核实逐镜姿态':'历史任务';
   empty.querySelector('span').textContent='任务证据保留在右栏';actViewer?.clear();mirrorDetails(A,task,selectedMirror);return
  }
  working=true;
  try{
   const newGeo=actGeometry?.id!==frame.scene.layout;
   if(newGeo)actGeometry=HamiScene.layout(await A.api('/layout'));
   const data=await A.api('/scene?id='+encodeURIComponent(frame.scene.id));
   if(A.page!=='actions'||taskKey(task)!==taskId||!canvas.isConnected)return;
   if(!actViewer)actViewer=new HamiScene.Viewer(canvas,{picked:hit=>{
    const active=actionGroups.find(x=>taskKey(x)===taskId),members=active?.mirrors.request||active?.mirrors.suggested||[];
    if(hit.mirror==null||!members.includes(hit.mirror)){A.toast('请选择本批次高亮的镜面');return}
    selectedMirror=hit.mirror;A.el('mirror-selector').value=String(hit.mirror);actViewer.setOptions({mirror:hit.mirror});mirrorDetails(A,active,hit.mirror)
   }});
   const f=HamiScene.response(data,actGeometry);
   const markers=task.mirrors.request||task.mirrors.suggested||[];
   actViewer.set(f);actViewer.setOptions({changed:new Set(markers),mirror:selectedMirror,layer:'material'});
   empty.hidden=false;
   if(markers.length){empty.hidden=true;if(follow)actViewer.setCamera('mirror',selectedMirror);}
   if(newGeo)details(A,task);
   mirrorDetails(A,task,selectedMirror)
  }catch(error){if(empty?.isConnected){empty.hidden=false;empty.querySelector('b').textContent='暂无对应逐镜帧';empty.querySelector('span').textContent=error.message}}
  finally{working=false}
 }
 async function day(A){
  const stamp=++dayStamp;
  if(dayTimer){clearTimeout(dayTimer);dayTimer=null}
  const p=A.el('day-page');
  p.innerHTML=A.heading('DAILY AIM PLAN','日运行计划','静态 APS · 单日晴空基准镜单与换单复核。',
   '<button class="button primary" id="new-day" type="button" disabled>'+A.icon('calendar')+'计算单日新计划</button>')+
   '<div class="card day-toolbar" id="day-choice"><span class="muted">正在读取归档</span></div><div id="day-jobs" class="day-jobs"></div>'+
   '<section class="card work-body" id="day-data" style="padding:14px">正在校验计划。</section>';
  try{
   const catalog=await A.api('/days');
   if(A.page!=='day'||stamp!==dayStamp)return;
   const identifier=location.hash.split('/')[1]||catalog.active;
   const data=await A.api('/day?id='+encodeURIComponent(identifier));
   if(A.page!=='day'||stamp!==dayStamp)return;
   if(data.day_id!==dayData?.day_id)daySelection=null;
   dayData=data;
   const select='<label class="inline-label">计划归档 <select id="day-choice-id" class="select" aria-label="计划归档">'+catalog.items.map(v=>
     '<option value="'+A.escape(v.id)+'"'+(v.id===identifier?' selected':'')+'>'+A.escape(v.date+' · '+v.scenario+' · '+v.count+' 时刻'+
     (v.id===catalog.active?' · 在用':v.accepted?' · 已通过':' · 待复核'))+'</option>').join('')+'</select></label>';
   const suffix='?id='+encodeURIComponent(identifier);
   A.el('day-choice').innerHTML=select+'<div class="work-actions"><button type="button" class="button afd-entry" id="plan-afd">'+A.icon('activity')+'AFD 曲线设置</button><a class="button ghost" href="/api/v5/day.csv'+suffix+'">'+A.icon('download')+'明细 CSV</a>'+
     (data.sealed&&data.accepted?'<a class="button ghost" href="/api/v5/schedule.zip'+suffix+'">'+A.icon('download')+'镜单归档</a>':'')+
     (A.source==='virtual'&&data.sealed&&data.accepted&&!data.active?'<button class="button ghost" id="activate-day">在虚拟值班台使用</button>':'')+'</div>';
   A.el('day-choice-id').addEventListener('change',ev=>{location.hash='#day/'+ev.target.value});
   A.el('plan-afd').onclick=()=>HamiAfd.open(A,{cfg:HamiAfd.settings(data),title:'计划归档 · '+data.date,
    onApply:cfg=>planWith(A,cfg,{date:data.date,dni:data.referenceDni,mode:data.mode,flow:data.flow,buffer:data.margin.target,unavailable:data.unavailable})});
   A.el('new-day').disabled=!catalog.defaults;
   A.el('new-day').addEventListener('click',()=>newDay(A,catalog.defaults));
   A.el('activate-day')?.addEventListener('click',()=>{
    A.drawer('切换虚拟日计划','<p>启用 '+A.escape(data.date+' · '+data.scenario)+' 会开启独立的虚拟值班会话。旧会话的动作与样本继续保留，现场只读源不受影响。</p>'+ 
       '<div class="drawer-actions"><button type="button" class="button primary" id="confirm-day">启用已复核镜单</button></div>');
    A.el('confirm-day').addEventListener('click',async ev=>{
      const b=ev.currentTarget;b.disabled=true;
      try{const result=await A.local('/simulation',{action:'activate-virtual-day',id:identifier});A.el('drawer').close();A.toast(result.reason);await track()}
      catch(err){A.toast(err.message)}finally{b.disabled=false}
    });
   });
   jobs(A,catalog.jobs);
   async function track(){
    if(A.page!=='day'||stamp!==dayStamp)return;
    clearTimeout(dayTimer);
    try{
      const value=await A.api('/days');
      if(A.page==='day'&&stamp===dayStamp){
        if(value.active===identifier&&!data.active){void day(A);return}
        jobs(A,value.jobs);
      }
    }catch(_err){}
    if(A.page==='day'&&stamp===dayStamp)dayTimer=setTimeout(track,2400)
   }
   dayTimer=setTimeout(track,2400);
   const applied=data.active&&A.frame?.plan?.slot,allRows=data.rows||[];
   if(daySelection==null)daySelection=Number.isInteger(applied)?applied:0;
   const page=A.el('day-data');page.className='work-stack';page.style.padding='0';page.style.border='0';page.style.background='transparent';
   page.innerHTML='<div class="metrics">'+[
    ['计划日期',data.date,data.active?'在线样本日':'离线归档'],['计算时刻',A.number(allRows.length),'张计划镜单'],['换单前预留目标',A.number(data.margin?.target,1),'kW/m²'],['最紧离散复核',A.signed(data.margin?.tight?.min_left,4),'kW/m²']
   ].map(d=>'<div class="metric"><span class="m-label">'+d[0]+'</span><strong class="m-value" style="font-size:22px">'+A.escape(d[1])+' <span>'+d[2]+'</span></strong><small class="m-note">'+(data.accepted?'通过模拟约束':'存在未通过的点间复核')+'</small></div>').join('')+'</div>'+
    '<div class="work-grid">'+A.card('时刻与实际镜单','计划既检查新单，也保留换单前的旧单检查','calendar','<div class="table-scroll" id="day-scroll"><table><thead><tr><th>北京时间</th><th>镜单</th><th>在投</th><th>吸收 MW</th><th>余量 kW/m²</th><th>A / B 出口 ℃</th></tr></thead><tbody>'+
     allRows.map((r,j)=>'<tr data-slot="'+j+'" class="'+(j===daySelection?'selected':'')+'"><td><button class="table-link" data-day="'+j+'">'+A.clock(r.time)+'</button> '+(j===applied?A.pill('在用','good'):'')+'</td><td>'+
      A.escape(r.plan_id.slice(0,8))+(r.applied?' · 提前':'')+'</td><td>'+A.number(r.online)+'</td><td>'+A.number(r.power_mw,2)+'</td><td>'+A.signed(r.min_left,2)+'</td><td>'+A.number(r.peak_a,1)+' / '+A.number(r.peak_b,1)+'</td></tr>').join('')+'</tbody></table></div>')+
      '<div class="work-stack">'+A.card('换单核对','计划时刻、实际采用版本及点间预留','shield','<div class="work-body" id="day-detail"></div>')+
      A.card('适用时段','启动和停机依赖另外的运行规程','clock','<div class="work-body"><p>覆盖样本日 '+A.clock(allRows[0]?.time)+' – '+A.clock(allRows.at(-1)?.time)+'。计划以外继续监视，启停过程没有热工结论。</p>'+
      (data.active?'':'<p>查看或计算归档期间，在线值班台继续使用原计划。</p>')+
      '<a class="button ghost" href="#cases/DAY">查看晴空换单案例 '+A.icon('arrow-right')+'</a></div>')+'</div></div>';
   page.querySelectorAll('[data-day]').forEach(btn=>btn.addEventListener('click',()=>{
    daySelection=+btn.dataset.day;page.querySelectorAll('[data-slot]').forEach(r=>r.classList.toggle('selected',+r.dataset.slot===daySelection));showDay(A)
   }));
   A.el('day-scroll').querySelector('.selected')?.scrollIntoView({block:'nearest'});showDay(A)
  }catch(err){if(A.el('day-data'))A.el('day-data').textContent=err.message}
 }
 function jobs(A,items){
  const box=A.el('day-jobs');if(!box)return;
  const open=(items||[]).slice(0,4);
  const names={queued:'排队',running:'计算中',complete:'已归档',infeasible:'未通过',failed:'失败'};
  box.innerHTML=open.map(v=>'<div class="card day-job"><span>'+A.pill(names[v.state]||v.state,v.state==='complete'?'good':v.state==='running'?'neutral':'warn')+
   ' <b>'+A.escape(v.date+' · '+v.scenario)+'</b> <small>'+A.escape(v.message)+'</small></span>'+
   (v.state==='complete'||v.state==='infeasible'?'<a class="text-button accent" href="#day/'+A.escape(v.id)+'">查看结果 '+A.icon('arrow-right')+'</a>':'')+'</div>').join('');
 }
 async function planWith(A,cfg,overrides={}){
  try{
   const d=(await A.api('/days')).defaults;
   if(!d)throw Error('后台正在校验镜单，请稍后再试');
   newDay(A,{...d,...overrides,...cfg})
  }catch(err){A.toast(err.message)}
 }
 function newDay(A,d){
  let limits=HamiAfd.settings(d);
  const options=(items,current)=>items.map(([v,name])=>'<option value="'+A.escape(v)+'"'+(v===current?' selected':'')+'>'+A.escape(name)+'</option>').join('');
  const input=(key,label,value,attr)=>'<label>'+label+'<input name="'+key+'" class="input" value="'+A.escape(value)+'" required '+attr+'></label>';
  A.drawer('计算单日新计划','<p>根据当天太阳位置生成 15 分钟参考镜单，并加密临界时段。运算在独立进程中运行。新的 AFD 与镜单会一起归档。</p>'+
   '<form id="day-form"><div class="form-grid">'+input('date','计划日期（北京时间）',d.date,'type="date"')+
   input('dni','13:42 的参考 DNI（W/m²）',d.dni,'type="number" min="1" max="1500" step="0.1"')+
   '</div><div class="afd-profile-card"><div><b id="day-afd-label"></b><p id="day-afd-detail"></p></div><button class="button afd-entry" id="day-afd" type="button">'+A.icon('activity')+'AFD 曲线设置</button></div><div class="form-grid" style="margin-top:12px">'+
   '<label>瞄准方式<select name="mode" class="select">'+options([['dual','E1 双点'],['single','单点对照']],d.mode)+'</select></label>'+
   input('a','A 路流量（kg/s）',d.flow[0],'type="number" min="0.1" max="426.8" step="0.1"')+
   input('b','B 路流量（kg/s）',d.flow[1],'type="number" min="0.1" max="426.8" step="0.1"')+
   input('buffer','点间预留（kW/m²）',d.buffer,'type="number" min="0" max="50" step="0.1"')+
   '</div><label class="day-text-label">检修镜 KKS（空格、逗号或换行分隔）<textarea class="input" name="unavailable" rows="2">'+A.escape(d.unavailable.join('\n'))+'</textarea></label>'+
   '<div class="drawer-actions"><button type="submit" class="button primary">提交静态 APS</button></div></form>');
  const sync=()=>{
   A.el('day-afd-label').textContent=HamiAfd.label(limits);
   A.el('day-afd-detail').textContent='β '+limits.beta+' · a '+limits.a+' · b '+limits.b+(limits.scope==='all_panels'?'':' · 背景 '+limits.background)
  };
  sync();void HamiAfd.options(A).then(()=>{if(A.el('day-afd-label'))sync()}).catch(err=>A.toast(err.message));
  A.el('day-afd').onclick=()=>HamiAfd.open(A,{cfg:limits,day:true,title:'新日计划 · 尚未提交',onApply:c=>{limits=c;sync()}});
  A.el('day-form').addEventListener('submit',async ev=>{
   ev.preventDefault();const form=ev.currentTarget,btn=form.querySelector('button[type=submit]');btn.disabled=true;
   const x=Object.fromEntries(new FormData(form));
   try{
    const result=await A.local('/day/jobs',{date:x.date,dni:+x.dni,...limits,
      mode:x.mode,flow:[+x.a,+x.b],buffer:+x.buffer,unavailable:x.unavailable.split(/[\s,，]+/u).filter(Boolean)});
    A.el('drawer').close();A.toast(result.message);if(A.page!=='day')location.hash='#day';else jobs(A,(await A.api('/days')).jobs)
   }catch(err){A.toast(err.message)}finally{btn.disabled=false}
  });
 }
 function showDay(A){
  const r=dayData?.rows?.[daySelection],v=A.el('day-detail');
  if(!r||!v)return;
  const k=dayData.margin.intervals?.find(i=>i.reference===r.time);
  v.innerHTML='<dl class="details-list"><dt>计划编号</dt><dd>'+A.escape(dayData.day_id)+'</dd><dt>计划时刻</dt><dd>'+A.clock(r.time)+' 北京时间</dd><dt>镜单摘要</dt><dd>'+A.escape(r.plan_id)+'</dd><dt>模拟限值</dt><dd>'+A.escape(r.scenario)+'</dd><dt>点间最紧</dt><dd>'+A.escape(k?.panel||r.panel)+' · '+A.signed(k?.min_left??r.min_left,3)+' kW/m²</dd><dt>核对位置</dt><dd>'+A.escape(k?.side||'计划点')+' · '+A.clock(k?.time||r.time)+'</dd></dl>'+
   '<p>V4 封存记录包含 '+A.number(dayData.reference_count)+' 个初始参考点。加密后的实际换单见左表和归档。</p>';
 }
 async function config(A){
  const pane=A.el('config-page');
  pane.innerHTML=A.heading('ENGINEERING SETTINGS','工程配置','模型和数据只读设置，以及本机虚拟故障试验。')+
  '<div class="afd-profile-card" style="margin-bottom:14px"><div><b id="config-afd-label">虚拟日计划 · AFD 模拟限值</b><p id="config-afd-note">五档限值、五种高度分布与分路温流修正</p></div>'+
   '<div class="work-actions"><button class="button afd-entry" id="config-afd">'+A.icon('activity')+'AFD 曲线设置</button><button class="button" id="config-trial">独立案例试算 '+A.icon('arrow-right')+'</button></div></div>'+
  '<div class="work-grid afd-config"><div class="work-stack">'+A.card('虚拟天气与熔盐泵','改变未来样本，保留当前时钟','water','<div class="work-body"><form id="weather-form"><div class="afd-conditions" id="config-conditions"></div><div class="form-grid">'+
    '<label>天气<select id="weather-choice" name="weather" class="select">'+Object.entries(weatherNames).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('')+'</select></label>'+
    '<label>泵响应<select name="pump" id="pump-choice" class="select">'+Object.entries(pumpNames).map(([k,v])=>'<option value="'+k+'" '+(k==='normal'?'selected':'')+'>'+v+'</option>').join('')+'</select></label></div>'+
    '<p class="cloud-hint" hidden></p><div class="form-grid" id="cloud-fields" hidden>'+[['x','云中心东向 m',170,-3000,3000],['y','云中心北向 m',720,-3000,3000],
     ['radius','云影半径 m',410,50,2200],['speed','水平速度 m/s',9,0,65],['heading','移动方位 °',90,0,360],['depth','中心衰减',.9,0,1]]
     .map(([k,name,val,min,max])=>'<label>'+name+'<input class="input" name="'+k+'" value="'+val+'" min="'+min+'" max="'+max+'" type="number" step="'+(k==='depth'?'.01':['x','y','speed','heading'].includes(k)?'.1':'1')+'"></label>').join('')+'</div>'+
    '<div class="cloud-planner" hidden></div>'+
    '<div class="form-grid" id="pump-fields" hidden>'+[['up','增流 kg/s²',1.5,0,50],['down','降流 kg/s²',1.2,0,50],['pump_delay','响应延迟 s',4,0,100]].map(([k,lab,val,min,max])=>'<label>'+lab+'<input type="number" class="input" name="'+k+'" value="'+val+'" min="'+min+'" max="'+max+'" step="'+(k==='pump_delay'?'1':'.1')+'"></label>').join('')+'</div>'+
    '<div class="work-actions"><button type="submit" class="button primary">应用虚拟工况</button><span id="weather-state" role="status" class="muted"></span><a class="text-button" href="#monitor">查看运行监视 '+A.icon('arrow-right')+'</a></div></form></div>')+
    A.card('模拟动作反馈','可测试缺回执和拒动','activity','<div class="work-body"><p>在 E1 取 12 面虚拟镜执行撤出反馈试验。存在未确认时保留原镜位，不能计入已完成。</p>'+
      '<div class="work-actions"><select id="fault-choice" class="select"><option value="mixed">混合 · 缺回执与拒动</option><option value="missing">缺回执</option><option value="rejected">拒动</option><option value="none">正常反馈</option></select>'+
      '<button id="test-feedback" class="button">发起本机虚拟试验</button></div></div>')+
    '</div><div class="work-stack">'+A.card('运行数据接入','文件只读 · 无控制协议','link','<div class="work-body"><dl class="details-list" id="engine-health"></dl>'+
      '<p>本地汇总文件由启动参数指定。采样超过 5 秒、时间冲突或质量异常将停止判定。</p><a class="button ghost" href="#monitor">返回运行监视 '+A.icon('arrow-right')+'</a></div>')+
    A.card('模型口径与证据','继承哈密一期 V4 验收资产','shield','<div class="work-body"><ul><li>各扇区使用自己的目标屏，首版动态候选限 E1，复核覆盖全部 16 屏。</li><li>AFD 用入射热流口径，保留 5% 复核余量和温流修正。双路各 8 屏串联。</li>'+
    '<li>14,500 面候选镜，使用工程图与镜位表核对的坐标。场外地形采用 <a href="https://registry.opendata.aws/copernicus-dem/" target="_blank" rel="noopener">Copernicus DEM GLO-30</a>，塔体外观及停位采用示意模型。</li><li>可视塔影和镜影是绘制结果。光学求解采用有限光斑，遮挡需独立建模与验证。</li><li>管间横向差仅作诊断，未建立管屏热应力模型。没有年度计算和现场下发功能。</li></ul>'+
    '<a class="button ghost" id="legacy-link">V4 工程试算与限值工具 '+A.icon('arrow-right')+'</a></div>')+'</div></div>';
  A.el('config-afd').onclick=()=>HamiAfd.live(A);
  A.el('config-trial').onclick=async()=>{try{await HamiAfd.fromCase(A,await A.api('/cases/B'))}catch(err){A.toast(err.message)}};
  A.el('legacy-link').href='http://'+location.hostname+':8765/';
  A.el('legacy-link').target='_blank';A.el('legacy-link').rel='noopener';
  const readOnly=A.source!=='virtual';
  if(readOnly){
   pane.querySelectorAll('form input,form button,form select,#test-feedback,#fault-choice').forEach(c=>c.disabled=true);
   A.el('weather-state').textContent='当前查看只读汇总，切回虚拟实时后可试验';
  }
  const w=A.el('weather-choice'),p=A.el('pump-choice'),form=A.el('weather-form'),state=A.el('weather-state');
  w.value=A.frame?.weather?.name||'clear';p.value=A.frame?.weather?.pump||'normal';
  const updatePlan=HamiDni.cloudPlanner(A,form,readOnly);
  const draft=A.weatherDraft;A.weatherDraft=null;
  const last=A.lastVirtualWeather;
  if(!readOnly&&last&&last.session===A.frame?.session){
   if(w.value===last.weather&&last.cloud)for(const [k,v] of Object.entries(last.cloud))form.elements.namedItem(k).value=v;
   if(p.value==='custom'&&last.pump==='custom')for(const k of ['up','down','pump_delay'])form.elements.namedItem(k).value=last[k]
  }
  if(!readOnly&&draft&&draft.session===A.frame?.session){
   w.value='custom';
   for(const k of ['x','y'])form.elements.namedItem(k).value=draft[k];
   state.textContent='已从地面 DNI 图选取起点，尚未应用';
   requestAnimationFrame(()=>{if(form.isConnected)form.querySelector('.cloud-planner').scrollIntoView({block:'center'})})
  }
  let revision=0;
  form.addEventListener('input',()=>{revision++;state.textContent='参数有改动，尚未应用'});
  let match=null;
  const toggles=()=>{
   for(const [id,hide] of [['cloud-fields',w.value==='clear'],['pump-fields',p.value!=='custom']]){
    const box=A.el(id);box.hidden=hide;
    box.querySelectorAll('input').forEach(el=>{el.required=!hide;el.disabled=readOnly||hide})
   }
   match?.(w.value,p.value);updatePlan(w.value)
  };
  void Promise.all([HamiAfd.options(A),A.api('/days')]).then(([book,d])=>{
   if(!w.isConnected)return;
   if(d.defaults){
    const cfg=d.defaults;
    A.el('config-afd-label').textContent='虚拟日计划 · '+HamiAfd.label(cfg);
    A.el('config-afd-note').textContent=book.profiles[cfg.scenario.split('-')[1]]+' · 复核预留 5% · 另存并启用新计划后生效'
   }
   const box=A.el('config-conditions');
   match=HamiAfd.conditions(A,box,c=>{
    revision++;w.value=c.weather;p.value=c.pump;
    A.el('cloud-fields').querySelectorAll('input').forEach(x=>x.value=x.defaultValue);
    A.el('weather-state').textContent='已选 '+c.title+'，点击应用后生效';toggles()
   });
   if(readOnly)box.querySelectorAll('button').forEach(b=>b.disabled=true);
   toggles()
  }).catch(err=>A.toast(err.message));
  w.addEventListener('change',toggles);p.addEventListener('change',toggles);toggles();
  A.el('weather-form').addEventListener('submit',async ev=>{
   ev.preventDefault();if(readOnly||A.source!=='virtual')return;
   const btn=form.querySelector('button[type=submit]');if(btn.disabled)return;btn.disabled=true;
   const sent=revision,session=A.frame?.session;
   const vals=Object.fromEntries(new FormData(form)),data={action:'simulate-weather',weather:vals.weather,pump:vals.pump};
   if(vals.weather!=='clear')data.cloud=Object.fromEntries(['x','y','radius','speed','heading','depth'].map(k=>[k,+vals[k]]));
   if(vals.pump==='custom')for(const k of ['up','down','pump_delay'])data[k]=+vals[k];
   state.textContent='正在提交虚拟工况…';
   try{
    const result=await A.local('/simulation',data);
    A.lastVirtualWeather={session,...data};
    if(sent===revision&&state.isConnected)state.textContent='样本日 '+A.clock(result.startsAt)+' 生效';
    A.toast('虚拟工况将于 '+A.clock(result.startsAt)+' 生效')
   }
   catch(err){
    if(sent===revision&&state.isConnected)state.textContent='未应用 · '+err.message;
    A.toast(err.message)
   }finally{btn.disabled=false}
  });
  A.el('test-feedback').addEventListener('click',async ev=>{
   const btn=ev.currentTarget;btn.disabled=true;
   try{const result=await A.local('/simulation',{action:'simulate-feedback',fault:A.el('fault-choice').value});
    taskId=A.frame.session+'/'+result.id;A.toast('已创建虚拟反馈任务');location.hash='#actions'}
   catch(err){A.toast(err.message)}finally{btn.disabled=false}
  });
  health(A)
 }
 function health(A){
  const s=A.status,z=A.el('engine-health');
  if(!z||A.page!=='config')return;
  z.innerHTML='<dt>虚拟后台</dt><dd>'+A.escape(s?.virtual?.state==='good'?'连续运行':s?.virtual?.paused?'试验断流':'等待有效流')+'</dd><dt>有效采样</dt><dd>'+A.number(s?.virtual?.seq)+' 帧</dd>'+
   '<dt>采样耗时 P95</dt><dd>'+A.number(s?.sampleP95,3)+' 秒</dd><dt>预测耗时 P95</dt><dd>'+A.number(s?.forecastP95,2)+' 秒</dd>'+
   '<dt>虚拟漏采</dt><dd>'+A.number(s?.counters?.missedTicks||0)+' 秒'+(s?.virtual?.lastGap?' · 最近 '+A.wall(s.virtual.lastGap.at):'')+'</dd>'+
   '<dt>热流计算</dt><dd>'+A.escape(s?.optics?.cuda?'CUDA · '+s.optics.devices+' 张可见显卡，临界点复核使用 CPU':'CPU · 双精度')+(s?.optics?.maxVerifiedErrorKw!=null?' · 已对照最大误差 '+A.number(s.optics.maxVerifiedErrorKw,4)+' kW/m²':'')+'</dd><dt>汇总文件</dt><dd>'+
   A.escape(s?.file?.path||'未配置')+'</dd><dt>汇总状态</dt><dd>'+A.escape(s?.file?.reason||(s?.file?.state==='good'?'收到新鲜采样':'等待'))+'</dd>';
 }
 return {enter,updateActions,health,planWith}
})();
