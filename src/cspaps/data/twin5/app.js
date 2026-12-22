'use strict';
const HamiApp=(()=>{
 const $=id=>document.getElementById(id);
 const i=name=>'<svg class="icon" aria-hidden="true"><use href="/icons.svg#'+name+'"/></svg>';
 const e=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const formatters=new Map();
 const n=(x,d=0)=>{
  if(!Number.isFinite(x))return '—';
  if(!formatters.has(d))formatters.set(d,new Intl.NumberFormat('zh-CN',{minimumFractionDigits:d,maximumFractionDigits:d}));
  return formatters.get(d).format(x)
 };
 const sign=(x,d=2)=>Number.isFinite(x)?(x>0?'+':'')+n(x,d):'—';
 const isoClock=x=>x?.slice(11,19)||'—';
 const wallDate=x=>x?new Intl.DateTimeFormat('zh-CN',{timeZone:'Asia/Shanghai',hourCycle:'h23',hour:'2-digit',minute:'2-digit',second:'2-digit'}).format(new Date(x)):'—';
 const utc=x=>x?new Date(x).getTime():0;
 const toneNames={standby:['neutral','计划外待机'],plan:['warn','按日计划换单'],hold:['good','建议保持当前镜位'],watch:['warn','保持镜位 · 关注余量'],act:['warn','建议提前干预'],risk:['error','预测出现越线'],'current-risk':['error','当前采样越线 · 复核中'],insufficient:['error','调节能力不足'],expired:['neutral','待更新动作建议'],invalid:['neutral','当前无法评估']};
 const stageNames={
 suggested:'模型建议',request:'已发虚拟请求',ack:'已确认接收',moving:'正在运动',position:'姿态到位',
 effect_verified:'独立光热复核通过',salt_recovered:'出口状态持续复核通过',reported_effect:'上游报告效果',
 unobserved:'阶段未观测',observation_stopped:'出口观察中断',missing:'缺回执',rejected:'拒动',effect_failed:'光热未复核通过',cancelled:'记录取消',
 };
 const workspace=['monitor','actions','day','cases','render','config'];
 const A={
  source:'virtual',page:'monitor',frame:null,status:null,actions:[],samples:[],virtual:null,
  liveGeom:null,liveFrame:null,visual:null,other:null,viewer:null,otherViewer:null,layer:'fd',mode:'current',
  chart:'temp',forecastKey:null,offset:60,compare:false,pick:null,rays:false,saltPaths:false,
  savedCamera:null,token:null,sourceVersion:0,sourcePoll:0,caseHighlights:null,epochs:{},
  el:$,icon:i,escape:e,number:n,signed:sign,clock:isoClock,wall:wallDate,stages:stageNames,
 };
 let toastTimer=0,previewSeq=0,sceneSeq=0,actionTime=0,statusTime=0,sampleTime=0,sceneQueued=null,sceneBusy=false,latestBatch='',connected=false;
 let drawerUpdater=null,historySeq=0,liveTransportError=false,previewRequest=null,pendingCamera=null;
 async function api(path,opts={}){
  const req=await fetch('/api/v5'+path,{cache:'no-store',...opts});
  const data=await req.json();
  if(!req.ok)throw Object.assign(Error(data.error||'无法读取所选数据'),{status:req.status});
  return data
 }
 async function local(path,data){
  if(!A.token)A.token=(await api('/config')).token;
  const submit=()=>api(path,{method:'POST',headers:{'Content-Type':'application/json','X-Hami-Console':A.token},body:JSON.stringify(data)});
  try{return await submit()}catch(err){
   if(err.status!==403||err.message!=='需要本机控制台会话')throw err;
   A.token=(await api('/config')).token;return submit()
  }
 }
 function toast(msg){
  const box=$('toast');box.textContent=msg;box.hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>{box.hidden=true},4500)
 }
 function pill(text,tone='neutral'){return '<span class="pill '+tone+'">'+e(text)+'</span>'}
 function heading(en,title,lead,action=''){
  return '<div class="page-heading"><div><div class="overline"><i></i> '+e(en)+'</div><h1>'+e(title)+'</h1><p>'+e(lead)+'</p></div><div class="work-actions">'+action+'</div></div>'
 }
 function card(title,subtitle,icon,content,extra=''){
  return '<section class="card"><div class="card-head"><div class="title-cluster"><span class="card-symbol">'+i(icon)+'</span><div><h2>'+e(title)+'</h2><p>'+e(subtitle)+'</p></div></div>'+extra+'</div>'+content+'</section>'
 }
 function drawer(title,html,update){
  $('drawer-title').textContent=title;$('drawer-content').innerHTML=html;
  drawerUpdater=update||null;if(!$('drawer').open)$('drawer').showModal();
 }
 function setSource(src){
  const changed=src!==A.source;if(changed){A.source=src;A.sourceVersion++;A.frame=null;A.actions=[];A.samples=[];connected=false;
   A.liveFrame=null;A.visual=null;A.other=null;A.mode='current';A.pick=null;A.forecastKey=null;A.lastScene=null;A.lastMetrics=null;
   latestBatch='';actionTime=0;sampleTime=0;previewSeq++;sceneSeq++;sceneQueued=null;A.viewer?.clear();A.otherViewer?.clear()
  }
  $('drawer').close();if(A.page==='cases'||changed)location.hash='#monitor';renderMonitor();void poll(true);
 }
 function sourceDrawer(refresh=false){
  const s=A.status,virt=s?.virtual,file=s?.file,offline=!connected;
  const display=(name,title,body)=>'<button class="source-option" type="button" data-source="'+name+'" aria-pressed="'+(A.source===name)+'"><b>'+title+'</b><small>'+body+'</small></button>';
  const html=display('virtual','虚拟实时','连续推进太阳、日计划、光热模型和虚拟反馈')+
   display('file','只读汇总','持续读取本机文件'+(file?.path?' · '+e(file.path):' · 尚未配置文件'))+
   '<h3>后台运行</h3><p id="drawer-feed-note">'+e(offline?'后台连接未建立':virt?.paused?'虚拟输入已暂停':'监视服务独立运行')+'</p>'+
   '<div class="drawer-actions"><button class="button '+(virt?.paused?'primary':'warn')+'" id="toggle-feed" type="button">'+i(virt?.paused?'play':'pause')+(virt?.paused?'恢复虚拟流':'模拟断流')+'</button><a class="button" href="#config" data-close>工程配置</a></div>'+
   '<h3>数据口径</h3><p>虚拟实时由模型生成。只读文件的现场来源由上游自报，汇总读数不能支持逐镜热流和 APS 判定。案例是独立运行记录。</p>';
  if(refresh){
   const b=$('toggle-feed'),msg=$('drawer-feed-note');
   if(b&&msg){const next=(virt?.paused?'恢复虚拟流':'模拟断流');if(!b.textContent.includes(next)){b.innerHTML=i(virt?.paused?'play':'pause')+next;b.className='button '+(virt?.paused?'primary':'warn')}msg.textContent=offline?'后台连接未建立':virt?.paused?'虚拟输入已暂停':'监视服务独立运行'}
   return
  }
  drawer('数据来源与连接',html,()=>sourceDrawer(true));
  document.querySelectorAll('.source-option').forEach(b=>b.addEventListener('click',()=>setSource(b.dataset.source)));
  $('toggle-feed').addEventListener('click',async ev=>{
   const button=ev.currentTarget;button.disabled=true;
   try{
    const target=!A.status?.virtual?.paused;
    await local('/simulation',{action:'simulate-stream',paused:target});
    A.status=await api('/status');toast(target?'虚拟输入已暂停':'等待第一帧恢复采样');
    sourceDrawer(true);
    void poll(true);
   }catch(error){toast(error.message)}finally{button.disabled=false}
  });
  $('drawer-content').querySelector('[data-close]').addEventListener('click',()=>$('drawer').close());
 }
 function help(){
  drawer('值班台上手指南','<div class="inspector-empty">默认打开虚拟实时监视。镜场与热图读取同一帧运行结果。</div><h3>先看运行与研判</h3><p>四项指标描述当前采样。右侧研判说明如果继续保持现有镜位，未来 180 秒有什么风险。</p>'+
   '<h3>追踪云影与地面辐照</h3><p>点镜场右下角的地面 DNI 图，查看 16 个扇区及逐镜读数。晴空图颜色均一。进入预测预演，可选择与当前对照。案例中可固定一帧，再拖动时间轴观察云散。</p>'+
   '<h3>定位热流或镜面</h3><p>点展开图或塔顶可查主要贡献镜。点镜面可查看 KKS、模拟姿态与瞄准落点。拖动和滚轮可改变观察位置。</p><h3>查看回放和反馈</h3><p>动作追踪区分接收、到位、光热复核和盐温后续监视。播放案例时，监视服务继续接收和计算。</p><h3>系统边界</h3><p>当前为本机仿真与只读工具，不能连接控制接口或发送设备命令，模拟限值不得作为现场报警定值。</p>');
 }
 function basis(){
  const f=A.frame,p=connected?f?.assessment:null,h=p?.hold;
  if(!p?.forecastId){
   drawer('APS 研判依据','<div class="inspector-empty">'+e(p?.reason||'暂未收到有效预测')+'</div><h3>什么时候能评估</h3><p>需要新鲜的逐镜状态、空间 DNI、当前双路热状态及有效的 AFD 模型。只读汇总模式不具备这些输入。</p>');
   return
  }
  const link=p.branches?.length?'<button type="button" class="button primary" id="open-preview">打开本轮预测预演</button>':'';
  const simulate=p.option?.origin==='aps'&&A.source==='virtual'?'<button type="button" class="button warn" id="apply-advice">在虚拟镜场试执行</button><small class="muted" id="command-window"></small>':'';
  const trend=p.trend;
  const pumped=trend?'<h3>保持镜位时的两路流量 · kg/s</h3><p>模拟指令延迟 '+n(p.pump.delay,1)+' s，最大增流 '+n(p.pump.up,2)+' kg/s²，最大降流 '+n(p.pump.down,2)+' kg/s²。</p>'+
   '<table><thead><tr><th>预测偏移</th><th>A 路</th><th>B 路</th><th>高温出口 ℃</th></tr></thead><tbody>'+
   trend.offsets.map((off,j)=>p.previewOffsets.includes(off)?'<tr><td>'+(off?'+'+off+' s':'起点')+'</td><td>'+n(trend.flow[j][0],2)+'</td><td>'+n(trend.flow[j][1],2)+'</td><td>'+n(Math.max(...trend.outletC[j]),2)+'</td></tr>':'').join('')+'</tbody></table>':'';
  const body='<dl><dt>预测输入采样</dt><dd>'+e(isoClock(p.issueSimAt))+'（样本日）</dd><dt>发布时间</dt><dd>'+e(wallDate(p.publishedAt))+' 北京时间</dd><dt>前视窗口</dt><dd>'+n(p.horizon)+' 秒 · 约每 '+n(p.cycle)+' 秒重算</dd><dt>约束</dt><dd>逐格 0.95 × AFD − FD ≥ 0；W8 与 E8 出口 ≤ 565 ℃</dd><dt>数值网格</dt><dd>'+e(h?.mesh?.map(v=>v.join(' × ')).join(' · ')||'—')+'</dd><dt>最紧位置</dt><dd>'+e(h?.tightPanel||'—')+' · 高度 '+n(h?.tightZ,2)+' m</dd><dt>预计首次触线</dt><dd>'+e(h?.first?h.first.panel+' · 预测起点后 '+h.first.offset+' 秒':h?.feasible?'本窗口未发现':'无法评估')+'</dd><dt>计算耗时</dt><dd>'+n(p.elapsed,2)+' 秒</dd><dt>工况版本</dt><dd>'+e(f?.plan?.scenario||'—')+' · '+e(f?.plan?.scenarioId||'')+'</dd></dl>'+pumped+
  (p.option?'<h3>APS 建议</h3><p>'+e(p.option.reason)+'。涉及 '+n(p.option.indices?.length)+' 面，改瞄 '+n(p.option.aim)+' 面，撤出 '+n(p.option.off)+' 面。预计在预测起点后 '+n(p.option.effectiveOffset)+' 秒生效。试执行仅影响本机虚拟镜场。</p>':'')+
  '<div class="inspector-empty">复核使用模拟 AFD，热工按秒推进，光学在预报计算节点之间插值。现场限值与轨迹仍需核验。</div><div class="drawer-actions">'+link+simulate+'</div>';
  let submitting=false;
  function refresh(){
   const b=$('apply-advice'),message=$('command-window'),active=A.frame?.assessment;
   if(!b||!message)return;
   const usable=active?.forecastId===p.forecastId&&active.virtualExecutable;
   b.disabled=!usable||submitting;
   message.textContent=usable?'剩余约 '+n(active.commandWindow)+' 秒可发起':'窗口已关闭，重新打开依据可查看最新建议。';
  }
  drawer('APS 研判依据',body,refresh);refresh();
  $('open-preview')?.addEventListener('click',()=>{$('drawer').close();setMode('future')});
  $('apply-advice')?.addEventListener('click',async()=>{
   submitting=true;refresh();
   try{
    const result=await local('/simulation',{action:'apply-virtual-advice',id:p.forecastId});
    $('drawer').close();toast('已发出虚拟请求 · '+isoClock(result.startsAt)+' 开始');
    location.hash='#actions';void poll(true);
   }catch(err){toast(err.message)}finally{submitting=false;refresh()}
  });
 }
 function metricDefinitions(f){
  const q=f?.current,peak=f?.salt?.slice().sort((a,b)=>(b.outletC||0)-(a.outletC||0))[0];
  return [
   {id:'powerMW',label:'吸收光功率',unit:'MW',fixed:2,icon:'power',color:'var(--teal)',note:'受热面吸收光功率'},
   {id:'mirrors',label:'在投定日镜',unit:'面',fixed:0,icon:'field',color:'var(--blue)',note:A.source==='virtual'?'14,500 面工程候选镜':'上游在投镜汇总'},
   {id:'margin',label:'当前最小复核余量',unit:'kW/m²',fixed:2,icon:'shield',color:'var(--teal)',note:q?.state==='standby'?'计划外 · 暂停复核':q?.panel?q.panel+' 最紧管屏 · 5% 预留':'逐格 0.95 AFD − FD'},
   {id:'outletC',label:'最高出口盐温',unit:'℃',fixed:2,icon:'temperature',color:'var(--amber)',note:peak?peak.branch+' 路 · '+peak.outletPanel+' 末屏':'两条串联盐路'},
  ]
 }
 function drawMetrics(){
  const f=A.frame,defs=metricDefinitions(f),active=connected&&f?.quality==='good',host=$('metrics');
  if(!host.children.length){
   host.innerHTML=defs.map(m=>'<button class="metric" data-metric="'+m.id+'" type="button" style="--m:'+m.color+'"><span class="m-label">'+m.label+i(m.icon)+'</span><strong class="m-value"></strong><span class="m-note"></span><span class="spark"></span></button>').join('');
   host.querySelectorAll('button').forEach(btn=>btn.addEventListener('click',()=>metricDetail(btn.dataset.metric)))
  }
  for(const [idx,m] of defs.entries()){
   const btn=host.children[idx],number=f?.metrics?.[m.id];
   btn.classList.toggle('negative',m.id==='margin'&&number<0);
   btn.classList.toggle('narrow',m.id==='margin'&&Number.isFinite(number)&&number>=0&&number<=5);
   btn.classList.toggle('dull',!active||!Number.isFinite(number));btn.querySelector('.m-value').innerHTML=(m.id==='margin'?sign(number,m.fixed):n(number,m.fixed))+' <span>'+m.unit+'</span>';
   btn.querySelector('.m-note').textContent=(active?'':number==null?'':'最后采样 · ')+m.note;
   HamiPlots.spark(btn.querySelector('.spark'),sampleWindow(120).map(r=>r?.quality==="good"?r.metrics[m.id]:NaN),
                 ['#68d5c1','#80b8f2','#5ed5ae','#ffbc76'][idx])
  }
 }
 function metricDetail(id){
  const f=A.frame,d=metricDefinitions(f).find(v=>v.id===id),val=f?.metrics?.[id];
  const basis=id==='powerMW'?'光斑入射乘吸收率后积分。视图上的 FD 与 AFD 都是入射口径。':
   id==='margin'?'逐格检查 (1 – 5%) × AFD – FD，取当前运行网格最小值。右侧预测最低余量还覆盖密网和未来时间。':
   id==='mirrors'?'按本帧实际投入掩码计数。仍在投但被云覆盖的镜子单列，主动撤出的镜子不计入。':
   'A 路经过 W8，B 路经过 E8。这里取两路出口温度的较大值。';
  drawer(d.label,'<h3>'+n(val,d.fixed)+' '+e(d.unit)+'</h3><p>'+e(basis)+'</p><dl><dt>采样时刻</dt><dd>'+e(f?.simAt?isoClock(f.simAt)+' 样本日':wallDate(f?.sampledAt)+' 北京时间')+'</dd><dt>来源</dt><dd>'+e(provenance(f))+'</dd><dt>质量</dt><dd>'+e(f?.quality==='good'&&connected?'当前有效':f?.qualityReason||'等待采样')+'</dd></dl>');
 }
 function provenance(f){
  return ({'virtual-model':'虚拟输入与工程模型计算','file-demo':'本机联调模拟文件','self-reported':'外部来源自报 · 未做现场核证','model-prediction':'模型预测','none':'等待输入'})[f?.provenance]||'等待数据'
 }
 function quality(){
  const f=A.frame,ok=connected&&f?.quality==='good',state=A.status?.virtual;
  const label=A.page==='cases'?'案例回放':!connected?'连接后台':A.source==='virtual'?(ok?'虚拟实时':f?.quality==='warming'?'虚拟实时 · 等待采样':'虚拟输入中断'):
   f?.provenance==='self-reported'?'现场只读 · 自报':'只读汇总';
  const source=$('source-button');source.querySelector('b').textContent=label;
  source.className='source-tag '+(A.page==='cases'?(state?.state==='good'?'cold':'warn'):ok?(A.source==='virtual'?'cold':'good'):'warn');
  const banner=$('quality-banner'),risk=f?.current?.state;
  let text='',neu=false,mark='';
  if(!ok){text=f?.qualityReason||'正在接收本机采样';mark='数据质量'}
  else if(A.source==='file'){text='仅显示上游汇总。缺少逐镜、空间 DNI 和完整热工输入，暂停 APS 研判。';mark=provenance(f);neu=true}
  else if(risk==='risk'){text='本帧热流或出口温度触及模拟复核线，请核对当前网格与预测时钟。';mark='当前模型越线'}
  else if(risk==='invalid'){text='当前温度或流量超出模拟 AFD 的有效范围，暂停限值评估。';mark='限值无效'}
  else if(f.lastGap&&f.simSecond-f.lastGap.resumedSecond<30){text='缺少 '+n(f.lastGap.missing)+' 秒采样，已撤销旧研判。热工状态按实际间隔近似推进。';mark='采样间断'}
  else if(risk==='standby'){text='超出日计划稳定通盐时段，继续采集。模型未覆盖预热和停机。';mark='计划外监视';neu=true}
  banner.hidden=!text;banner.className='notice-banner'+(neu?' neutral':'');
  if(text)banner.innerHTML=i(f?.quality==='warming'?'clock':'warning')+'<b>'+e(mark)+'</b><span>'+e(text)+'</span>';
  const live=$('monitor-title'),bad=risk==='risk'||risk==='invalid',idle=risk==='standby';
  live.className=!ok?'alert':bad?'danger':idle||A.source==='file'?'wait':'';
  $('watch-state').textContent=!ok?(connected?'采样待恢复':'连接后台'):A.source==='file'?'只读采样':bad?'当前异常':idle?'计划外待机':'虚拟数据流运行中';
  $('watch-age').textContent=Number.isFinite(f?.age)?'采样 '+n(f.age,1)+' 秒前':'等待采样';
  $('watch-day').hidden=!f?.plan;
  $('watch-day').querySelector('span').textContent=f?.plan?.moving?'日计划换单中':f?.plan?'下次换单 '+isoClock(f.plan.nextAt):'日计划';
  $('sample-label').textContent=f?.simAt?(f?.simDay>1?'样本日第 '+f.simDay+' 轮 · 北京时间':'样本日 · 北京时间'):'采样时刻 · 北京时间';
  $('sim-time').textContent=f?.simAt?f.simAt.slice(0,10)+' '+isoClock(f.simAt):f?.sampledAt?wallDate(f.sampledAt):'等待有效采样';
 }
 function assessment(){
  const f=A.frame,a=connected?f?.assessment:null,summary=a?.hold;
  const [tone,title]=toneNames[a?.state]||toneNames.invalid,q=a?.reason||f?.qualityReason||'等待有效观测和首次滚动预测';
  const remaining=summary?.first&&f?.simSecond!=null?Math.max(0,a.issueSecond+summary.first.offset-f.simSecond):null;
  const caution=summary?.first?'<div class="assessment-extra">'+
   e(summary.first.panel)+' · '+(remaining>0?'约 '+n(remaining)+' 秒后触及'+(summary.first.kind==='afd'?'复核线':'出口温度线'):
    '本轮保持分支的预计触线时刻已过')+
   (a.option?' · 建议 '+e(a.option.label):'')+'</div>':'';
  $('assessment').innerHTML='<div class="assessment-message '+tone+'"><i></i><div><b>'+title+'</b><p>'+e(q)+'</p></div></div>'+
     '<div class="assessment-grid"><div><small>预测最低余量</small><strong>'+sign(summary?.minimum)+'<span>kW/m²</span></strong></div><div><small>预测最高出口</small><strong>'+n(summary?.outletPeak,2)+'<span>℃</span></strong></div></div>'+caution;
  $('horizon').textContent=a?.horizon?'前视 '+a.horizon+' 秒':a?.state==='standby'?'暂停预测':'等待预测';
  $('forecast-range').textContent=a?.endSimAt?'保持镜位 · '+isoClock(a.issueSimAt)+' – '+isoClock(a.endSimAt):'保持当前镜位的预测';
  $('prediction-age').textContent=a?.publishedAt?'发布 '+wallDate(a.publishedAt)+' · '+n(a.age??Math.max(0,(Date.now()-utc(a.publishedAt))/1000))+' 秒前':'暂无有效发布';
  $('mobile-basis').className='glance '+tone;
  $('glance-forecast').textContent=({hold:'建议保持镜位',watch:'保持镜位 · 关注余量'})[a?.state]||title;
 }
 function stateName(task){
  if(task?.state==='exception'){
   const c=task.counts;
   return c.unobserved?'反馈中断 · 待核实':c.effect_failed?'光热未通过':c.observation_stopped?'出口待核实':c.missing&&c.rejected?'缺回执及拒动':c.missing?'缺回执':'有拒动'
  }
  const ans={'complete':'已完成 · 出口通过','effects-verified':'光热通过 · 观察盐温','effect-report':'有上游效果报告',
   'position':'姿态到位','moving':'执行中','ack':'已回执','request':'待回执','suggested':'仅建议','cancelled':'记录取消'};
  return ans[task?.state]||stageNames[task?.state]||'待核实'
 }
 function recent(){
  const task=A.actions.find(x=>x.state!=='suggested')||A.actions[0],zone=$('recent-action');
  $('mobile-recent').className='glance '+(task?.state==='exception'?'warn':task?.complete?'good':'neutral');
  $('glance-action').textContent=task?stateName(task):'暂无动作';
  if(!task){zone.innerHTML='<span class="muted">本会话尚无动作记录。</span><br><span class="muted">晴空运行时仍会持续研判。</span>';return}
  const count=task.counts||{},last=task.events.at(-1),bad=task.state==='exception';
  zone.innerHTML='<div class="recent-top"><strong>'+e(task.kind==='day'?'日计划换单':task.kind==='off'?'模拟撤镜':task.kind==='advisory'?'APS 建议':'镜组反馈')+
   (task.panel?' · '+e(task.panel.length>14?'多扇区':task.panel):'')+'</strong>'+pill(stateName(task),bad?'warn':task.complete?'good':'neutral')+'</div>'+
   '<div class="recent-progress">'+(count.request!=null?'请求 '+n(count.request)+' · 确认 '+n(count.ack||0)+' · 到位 '+n(count.position||0):
    count.suggested!=null?'建议涉及 '+n(count.suggested)+' 面 · 无执行请求':'上游反馈记录')+'</div>'+
    '<small class="muted">'+e(last?.simAt?isoClock(last.simAt)+' 样本日':wallDate(last?.at)+' 北京时间')+'</small>';
 }
 // Plot by elapsed samples. A missing second is an honest gap, even
 // when accepted sequence numbers are consecutive across a pause.
 function sampleWindow(seconds){
  const end=A.samples.at(-1);if(!end)return [];
  const stamp=r=>r.simSecond??(utc(r.sampledAt)/1000),at=stamp(end);
  const out=Array(seconds+1).fill(null);
  let first=seconds;
  for(let j=A.samples.length-1;j>=0;j--){
   const r=A.samples[j],ix=seconds-Math.round(at-stamp(r));if(ix<0)break;
   if(ix<=seconds&&r.session===end.session&&!out[ix]){out[ix]=r;first=ix}
  }
  return out.slice(first);
 }
 function salt(){
  const s=A.frame?.salt||[];
  const healthy=connected&&A.frame?.quality==='good';
  $('salt-branches').innerHTML=['A','B'].map((branch,j)=>{
   const b=s[j],route=b?.outletPanel||(j===0?'W8':'E8');
   return '<button class="salt-line" type="button" data-salt="'+j+'" style="--salt:'+(j===0?'#7fe5d0':'#ffc58a')+'"><b>'+branch+' 路 · '+route+'</b><strong>'+n(b?.outletC,2)+' ℃</strong><small>'+n(b?.flow,2)+' kg/s'+(healthy?'':' · 末次')+'</small></button>'
  }).join('');
  $('salt-branches').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>saltDetail(+b.dataset.salt)));
  const key=A.chart==='temp'?'outletC':'flow',arr=sampleWindow(300),v=A.frame,a=healthy?v?.assessment:null;
  const lines=[0,1].map(j=>({color:j===0?'#67d9c4':'#ffba77',points:arr.map(f=>f?.quality==='good'?f.salt?.[j]?.[key]:NaN)}));
  const predicted=a?.trend,origin=arr.length-1;
  let span=0;
  if(predicted&&arr.length){
   const dt=v.simSecond-a.issueSecond;
   span=Math.max(0,a.horizon-dt);
   for(let j=0;j<2;j++){
    const data=predicted[key],points=Array(origin+1+span).fill(NaN);
    for(let x=0;x<=span;x++){
     const i=(dt+x)/5,k=Math.floor(i);
     if(data[k])points[origin+x]=data[k][j]+(i-k)*((data[k+1]||data[k])[j]-data[k][j]);
    }
    lines.push({color:lines[j].color,points,dash:[4,3]})
   }
  }
  let previous=null,knownGap=false;
  for(const r of arr)if(r){if(previous&&(r.seq-previous.seq>1||r.simSecond-previous.simSecond>1))knownGap=true;previous=r}
  const loadedEnd=arr.at(-1);
  const caughtUp=loadedEnd&&A.frame?.session===loadedEnd.session&&A.frame?.seq===loadedEnd.seq;
  $('past-key').textContent=(origin>=300?'近 5 分钟':origin>=0?'过去 '+n(origin)+' 秒':'等待采样')+
   (knownGap?' · 含后台采样断点':!caughtUp?' · 历史补取中':'');
  $('future-key').hidden=span<=0;
  HamiPlots.timeseries($('salt-chart'),lines,
    {pad:key==='flow'?.25:.35,start:arr[0]?(arr[0].simAt?isoClock(arr[0].simAt):wallDate(arr[0].sampledAt)):'较早采样',
      current:span>0?origin:null,end:span>0?isoClock(a.endSimAt):'最新'});
 }
 function saltDetail(j){
  const b=A.frame?.salt?.[j];
  const p=b?.panels||[];
  const rows=p.map(v=>'<tr><td>'+e(v.panel)+'</td><td>'+n(v.inletC,1)+'</td><td>'+n(v.outletC,1)+'</td><td>'+n(v.absorbedMW,2)+'</td><td>'+sign(v.minMargin,1)+'</td></tr>').join('');
  drawer((j===0?'A':'B')+' 路熔盐', '<p>分路流量 '+n(b?.flow,2)+' kg/s · '+e(provenance(A.frame))+'</p>'+
   (p.length?'<div class="route-track">'+p.map(v=>'<span>'+e(v.panel)+'</span>').join(' → ')+'</div><table><thead><tr><th>管屏</th><th>进盐 ℃</th><th>出盐 ℃</th><th>吸收 MW</th><th>余量 kW/m²</th></tr></thead><tbody>'+rows+'</tbody></table>':'<div class="inspector-empty">当前来源未提供逐屏热工状态。</div>'));
 }
 function initViewer(){
  if(A.viewer)return;
  A.viewer=new HamiScene.Viewer($('field-canvas'),{picked:select,dragged:cam=>{
   A.savedCamera={...cam,to:cam.to.slice()};$('camera').value='free';
   if(A.compare&&A.otherViewer)A.otherViewer.share(cam)
  }});
  // Shared camera orientation in result comparisons. Path capture comes only
  // from the free camera chosen by the user.
  $('scene-renderer').textContent=A.viewer.drawEngine.mode;
  A.dni=HamiDni.mount(A,$('stage'),{
   pick:mirror=>{select({mirror});moveCamera('mirror')},
   viewers:()=>[A.viewer,A.otherViewer],camera:$('camera'),
   refresh:()=>void refreshScene(A.frame?.scene?.id),
   offset:at=>{
    if(at==null)return setMode('current');
    A.offset=at;
    if(A.mode!=='future')return setMode('future');
    previewControls();void loadPreview()
   }
  });
 }
 function showVisual(f,other=null){
  if(!f)return;initViewer();
  A.visual=f;A.other=other;A.viewer.set(f);
  if(A.compare&&other){
   $('alternate-canvas').hidden=false;$('compare-labels').hidden=false;
   if(!A.otherViewer)A.otherViewer=new HamiScene.Viewer($('alternate-canvas'),{dragged:c=>A.viewer.share(c)});
   A.otherViewer.set(other);if(A.viewer.saved())A.otherViewer.share(A.viewer.saved())
  }else{$('alternate-canvas').hidden=true;$('compare-labels').hidden=true;}
  $('scene-empty').hidden=true;
  A.dni.update(f);
  const opts={layer:A.layer,rays:A.rays,saltPaths:A.saltPaths,dniMap:A.dni.overlay};
  A.viewer.setOptions(opts);A.otherViewer?.setOptions(opts);
  if(f.raw.kind==='forecast')HamiDni.decorate(A,$('preview-controls'),f);
  const angle=Math.asin(f.raw.sun[2])*180/Math.PI;
  $('hud-sun').textContent='太阳高度 · '+n(angle,1)+'°';
  $('hud-dni').textContent=f.raw.kind==='current'?'晴空基准 · '+n(f.raw.ground?.clear,1)+' W/m²':
    '预测余量 · '+sign(f.raw.forecast?.margin,1)+' kW/m²';
  $('hud-cloud').textContent='云下在投 · '+n(f.raw.ground?.shadedActive)+' 面';
  $('scene-mode').textContent=f.raw.kind==='forecast'?'预测 +'+f.raw.offset+' s · '+isoClock(f.raw.simAt):
    '虚拟实时 · '+isoClock(f.raw.simAt);
  $('scene-subtitle').textContent=n(f.s.kks.length)+' 个工程镜位 · 16 块管屏';
  $('heat-source').textContent=f.raw.kind==='forecast'?'预测样本 '+isoClock(f.raw.simAt)+' · 入射热流按受热面积计':'运行网格 · 入射热流按受热面积计';
  if(pendingCamera)moveCamera(pendingCamera);
  highlight(true)
 }
 function clearVisual(title,why,keepForecastDialog=false){
  if(!keepForecastDialog)A.dni?.clear();
  A.visual=null;A.forecastKey=null;$('scene-empty').hidden=false;
  $('scene-empty').querySelector('b').textContent=title;
  $('scene-empty').querySelector('span').textContent=why;
  $('scene-mode').textContent=title;
  $('alternate-canvas').hidden=true;$('compare-labels').hidden=true;
  $('hud-cloud').textContent='云下在投 · —';$('hud-dni').textContent='DNI · —';$('hud-sun').textContent='太阳 · —';
  A.viewer?.clear();A.otherViewer?.clear();highlight(false);
 }
 async function refreshScene(id){
  if(!id||A.source!=='virtual'||A.page!=='monitor')return;
  sceneQueued=id;if(sceneBusy)return;
  sceneBusy=true;
  try{
   while(sceneQueued){
    const key=sceneQueued;sceneQueued=null;
    const epoch=sceneSeq;
    if(A.lastScene===key)continue;
    try{
     const raw=await api('/scene?id='+encodeURIComponent(key));
     if(A.source!=='virtual'||epoch!==sceneSeq||raw.id!==key)continue;
     const geom=A.liveGeom?.id===raw.layout?A.liveGeom:HamiScene.layout(await api('/layout'));
     if(A.source!=='virtual'||epoch!==sceneSeq)continue;
     A.liveGeom=geom;
     A.liveFrame=HamiScene.response(raw,A.liveGeom);A.lastScene=key;
     if(A.dni?.compareLive())A.dni.inspect();
     if(A.mode==='current'&&A.page==='monitor'&&connected&&A.frame?.quality==='good'&&key===A.frame.scene?.id)showVisual(A.liveFrame);
    }catch(error){
     if(A.dni?.compareLive())A.dni.inspect();
     if(A.mode==='current'&&A.page==='monitor'&&A.source==='virtual'&&connected&&A.frame?.quality==='good'&&key===A.frame.scene?.id){
      clearVisual('等待匹配的三维帧',error.message)
     }
    }
   }
  }finally{sceneBusy=false}
 }
 function previewControls(){
  const p=connected&&A.source==='virtual'&&A.frame?.quality==='good'?A.frame.assessment:null,available=p?.branches?.includes('hold');
  const el=$('preview-controls');
  $('scene-tabs').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mode===A.mode)));
  el.hidden=A.mode!=='future';if(el.hidden){el.removeAttribute('data-content');return}
  const revision=[p?.forecastId,A.offset,A.compare,available].join('/');
  if(el.dataset.content===revision)return;
  el.dataset.content=revision;
  if(!available){el.innerHTML='<span class="muted">本轮没有可用的未来画面。</span><button class="button tiny" id="return-current">返回当前</button>';
   $('return-current').onclick=()=>setMode('current');return}
  const option=p.branches.includes('advice'),label='预测起点 '+isoClock(p.issueSimAt)+' · 发布 '+wallDate(p.publishedAt);
  const steps=p.previewOffsets.map(o=>'<button data-offset="'+o+'" aria-pressed="'+(o===A.offset)+'">'+(o?'+'+o+' 秒':'预测起点')+'</button>').join('');
  el.innerHTML='<div class="seg">'+steps+'</div><small class="grow">'+e(label)+'</small>'+
    (option?'<button class="button tiny" id="compare-forecasts" aria-pressed="'+A.compare+'">'+(A.compare?'关闭对照':'保持与建议对照')+'</button>':'');
  el.querySelectorAll('[data-offset]').forEach(btn=>btn.addEventListener('click',()=>{A.offset=+btn.dataset.offset;previewControls();void loadPreview()}));
  $('compare-forecasts')?.addEventListener('click',()=>{A.compare=!A.compare;previewControls();void loadPreview()})
  if(A.visual?.raw.forecastId===p.forecastId)HamiDni.decorate(A,el,A.visual)
 }
 function switchingVisual(label){
  A.dni?.pending();
  A.visual=null;A.other=null;
  $('scene-mode').textContent=label;
  $('scene-empty').hidden=false;
  $('scene-empty').querySelector('b').textContent=label;
  $('scene-empty').querySelector('span').textContent='正在同步镜位、地面 DNI 和管屏热流';
  $('alternate-canvas').hidden=true;$('compare-labels').hidden=true;
  $('hud-cloud').textContent='云下在投 · —';$('hud-dni').textContent='DNI · —';$('hud-sun').textContent='太阳 · —';
  $('heat-source').textContent=label;highlight(false)
 }
 async function loadPreview(){
  const p=A.frame?.assessment;
  if(!p?.forecastId||!p.branches?.includes('hold')||!connected||A.source!=='virtual'||A.frame?.quality!=='good'){
   previewSeq++;
   const why=p?.reason||'需要一轮与当前源匹配的滚动预测';
   // A plan change invalidates the previous prediction, not the healthy
   // current sample. Keep the comparison open but remove the old forecast.
   const keep=connected&&A.source==='virtual'&&A.frame?.quality==='good'&&
       A.frame?.scene?.id&&A.dni?.waitForIssue(why);
   clearVisual('当前无法预演',why,!!keep);
   if(keep)void refreshScene(A.frame.scene.id);
   return
  }
  const identity=[p.forecastId,A.offset,A.compare].join('/');
  if(previewRequest?.seq===previewSeq&&previewRequest.identity===identity)return;
  const key=++previewSeq;
  previewRequest={seq:key,identity};
  try{
   const offset=A.offset,prefix='/preview?id='+encodeURIComponent(p.forecastId)+'&offset='+offset+'&branch=';
   const want=A.compare&&p.branches.includes('advice');
   if(A.visual?.raw.forecastId!==p.forecastId||A.visual.raw.offset!==offset||!!A.other!==want)
    switchingVisual('预测 +'+offset+' s');
   const [one,two]=await Promise.all([api(prefix+'hold'),want?api(prefix+'advice'):null]);
   const geom=A.liveGeom?.id===one.layout?A.liveGeom:HamiScene.layout(await api('/layout'));
   if(key!==previewSeq||A.mode!=='future'||A.page!=='monitor'||!connected||A.frame?.quality!=='good'||p.forecastId!==A.frame?.assessment?.forecastId||
      one.forecastId!==p.forecastId||one.offset!==offset||one.branch!=='hold'||
      (two&&(two.forecastId!==one.forecastId||two.offset!==offset||two.branch!=='advice')))return;
   A.liveGeom=geom;
   A.forecastKey=p.forecastId;A.compare=!!two;
   showVisual(HamiScene.response(one,A.liveGeom),two?HamiScene.response(two,A.liveGeom):null);
   previewControls()
  }catch(err){
   if(key!==previewSeq||A.mode!=='future'||A.page!=='monitor')return;
   if(err.status===409&&err.message.includes('预测已换轮')){
    // Invalidate the rejected issue without losing the user's probe or paired view.
    // The regular heartbeat requests the new issue or clears the panes on data loss.
    A.forecastKey=null;switchingVisual('预测正在换轮');
   }else clearVisual('预测画面不可用',err.message)
  }finally{if(previewRequest?.seq===key)previewRequest=null}
 }
 function setMode(mode){
  A.mode=mode;A.pick=null;A.compare=false;previewSeq++;
  previewControls();
  if(mode==='current'){
   if(A.liveFrame&&A.source==='virtual'&&connected&&A.frame?.quality==='good'&&A.liveFrame.raw.id===A.frame?.scene?.id)showVisual(A.liveFrame);
   else if(!A.frame?.scene?.id)clearVisual(A.source==='file'?'仅有只读汇总':'等待当前画面','当前来源未提供可用逐镜状态')
   else if(A.source==='virtual'&&connected&&A.frame?.quality==='good'){
    switchingVisual('正在返回当前监视');void refreshScene(A.frame.scene.id)
   }else clearVisual('等待有效采样',A.frame?.qualityReason||'等待当前画面')
  }else{void loadPreview()}
 }
 function select(hit,frame=A.visual){
  if(!frame)return;
  if(hit.spot!=null){
   A.pick={type:'spot',cell:hit.spot}
  }else if(hit.mirror!=null){A.pick={type:'mirror',i:hit.mirror}}
  highlight(true);
 }
 function lateralProfile(f,cell){
  const p=HamiScene.core.spotOf(f.s,cell),[,na]=f.s.grid,count=na/16,row=Math.floor(cell/na),j=Math.floor((cell%na)/count),lo=row*na+j*count;
  const fd=Array.from(f.fd.slice(lo,lo+count)),allowed=Array.from(f.afd.slice(lo,lo+count),v=>v*f.s.check);
  const change=Math.max(0,...fd.slice(1).map((x,i)=>Math.abs(x-fd[i])));
  const when=f.raw.simAt?isoClock(f.raw.simAt):f.raw.at==null?'当前画面':n(f.raw.at,2)+' 秒';
  drawer(p.panel+' · 横向热流剖面','<p>高度 '+n(p.z,2)+' m · '+e(when)+' · 入射口径 kW/m²</p>'+
   '<canvas class="profile-chart" id="lateral-chart" aria-label="同一管屏同一高度的入射热流与 AFD 复核线"></canvas>'+
   '<div class="work-actions"><span class="pill good">实际 FD</span><span class="pill warn">AFD 复核线</span></div>'+
   '<dl><dt>相邻网格列最大 FD 差</dt><dd>'+n(change,2)+' kW/m²</dd><dt>本屏横向网格列</dt><dd>'+n(count)+'</dd></dl>'+
   '<div class="inspector-empty">同一管屏沿周向的显示网格用于发现不均匀受热。当前网格列未对应到实际吸热管，图中差值没有换算为管间温差或热应力。</div>');
  HamiPlots.timeseries($('lateral-chart'),[{color:'#67d9c4',points:fd},{color:'#ffba77',points:allowed}],
     {pad:10,start:'首列',end:'末列'});
 }
 function highlight(valid){
  const f=valid?A.visual:null;
  const layer=A.layer,heat=$('heat-map'),rows=$('panel-marks'),zone=$('pick-details');
  let cell,mirror=null,top=null,activePanel=null;
  if(f&&A.pick?.type==='spot'){
   cell=A.pick.cell;
   const place=HamiScene.core.spotOf(f.s,cell),ordered=HamiScene.core.contributions(f,place).slice(0,12);
   top=new Set(ordered.map(v=>v.i));activePanel=place.panel;
   zone.hidden=false;
   zone.innerHTML='<b>'+e(place.panel)+' · 高 '+n(place.z,2)+' m</b><span>FD '+n(f.fd[cell],1)+' / AFD '+n(f.afd[cell],1)+' kW/m²</span><small class="grow">已高亮 '+n(top.size)+' 面贡献镜</small>'+
    '<button class="button tiny" id="show-lateral" type="button">横向剖面</button>'+
    (ordered[0]?'<button class="button tiny" id="track-top" type="button">跟踪首位</button>':'')+'<button class="icon-button" id="clear-pick" aria-label="清除选择">'+i('x')+'</button>';
   $('track-top')?.addEventListener('click',()=>{A.pick={type:'mirror',i:ordered[0].i};moveCamera('mirror');highlight(true)});
   $('show-lateral').addEventListener('click',()=>lateralProfile(f,cell));
  }else if(f&&A.pick?.type==='mirror'){
   mirror=A.pick.i;const on=!!f.c.on[mirror],tr=f.light[mirror];
   cell=on?HamiScene.aimCell(f,mirror):null;
   activePanel=f.s.panels[f.s.sectors[mirror]];
   const aim=on?'瞄准 '+n(f.c.pose[2*mirror],2)+'° / '+n(f.c.pose[2*mirror+1],2)+' m · σ '+n(f.c.sigma[mirror],2)+' m':'撤出示意姿态';
   zone.hidden=false;
   zone.innerHTML='<b>'+e(f.s.kks[mirror])+'</b>'+pill(activePanel+' · '+(on?(tr<.95?'云下在投':'在投'):'未投入'),on?'good':'neutral')+
     '<span class="grow">DNI '+n(tr*f.raw.ground?.clear,1)+' W/m² · '+aim+'</span><button class="button tiny" id="track-mirror" type="button">单镜跟踪</button><button class="icon-button" id="clear-pick" aria-label="清除选择">'+i('x')+'</button>';
   $('track-mirror').addEventListener('click',()=>moveCamera('mirror'));
  }else{zone.hidden=true}
  $('clear-pick')?.addEventListener('click',()=>{A.pick=null;highlight(true)});
  $('hotspot-button').disabled=!f;
  $('heat-legend').innerHTML=(layer==='material'?'管屏结构示意':'<i class="ramp" style="background:'+({
   fd:'linear-gradient(90deg,#10195d,#166fa4,#35b7bf,#fad572,#ff774c,#ffe7e2)',afd:'linear-gradient(90deg,#0d2459,#30acd6,#9ce5cf,#fff1c5)',
   ratio:'linear-gradient(90deg,#234272,#60bfaf,#ffca5e,#ff4d55)',margin:'linear-gradient(90deg,#b2183f,#fa7760,#fbd476,#7adbcc,#194e7a)'
  })[layer]+'"></i>'+({fd:'0 – 1,100 kW/m²',afd:'0 – 1,450 kW/m²',ratio:'0 – 100% · 复核线为 95%',margin:'−50 – +200 kW/m²'})[layer]);
  HamiPlots.heatmap(heat,f,layer,cell);
  if(!rows.children.length){
   rows.innerHTML=['E1','E2','E3','E4','E5','E6','E7','E8','W8','W7','W6','W5','W4','W3','W2','W1'].map((k,j)=>'<button data-panel="'+j+'" type="button">'+k+'</button>').join('');
   rows.querySelectorAll('button').forEach(btn=>btn.addEventListener('click',()=>{
    const v=A.visual;if(!v)return;const p=+btn.dataset.panel,[z,a]=v.s.grid;
    let best=p*a/16,max=-Infinity;
    for(let j=0;j<z;j++)for(let i=p*a/16;i<(p+1)*a/16;i++)if(v.fd[j*a+i]>max){max=v.fd[j*a+i];best=j*a+i}
    select({spot:best});
   }))
  }
  for(const b of rows.children)b.classList.toggle('on',b.textContent===activePanel);
  if(f)A.dni?.linkMirror(mirror);
  A.viewer?.setOptions({top,mirror,layer,rays:A.rays,saltPaths:A.saltPaths,changed:A.caseHighlights});
 }
 function moveCamera(name){
  const f=A.visual;
  // A new sample, prediction or page can still be loading when the user
  // switches to plan view. Apply their last choice once the frame is ready.
  pendingCamera=!f&&name!=='free'?name:null;
  if(!f||name==='free')return;
  const idx=A.pick?.type==='mirror'?A.pick.i:0,cell=A.pick?.type==='spot'?A.pick.cell:(f.hot||0);
  const p=Math.floor((cell%f.s.grid[1])*16/f.s.grid[1]);
  $('camera').value=name;
  A.saltPaths=name==='salt';
  if(name==='hotspot'&&A.pick?.type!=='spot')select({spot:cell});
  A.viewer.setCamera(name,idx,p);A.otherViewer?.setCamera(name,idx,p);
  A.viewer.setOptions({saltPaths:A.saltPaths,sectors:name==='overhead'});
  A.otherViewer?.setOptions({saltPaths:A.saltPaths,sectors:name==='overhead'});
 }
 function renderMonitor(){
  quality();if(A.page!=='monitor')return;
  drawMetrics();assessment();recent();salt();previewControls();
  const f=A.frame;
  if(!connected||f?.quality!=='good'||A.source!=='virtual'){
   clearVisual(A.source==='file'?'只读汇总模式':connected?'等待有效采样':'正在连接后台',
      A.source==='file'?'本来源未提供逐镜姿态或逐格热流':f?.qualityReason||'连接后自动刷新');
  }else if(A.mode==='current'){
   if(A.liveFrame&&A.liveFrame.raw.id===f.scene?.id&&A.visual!==A.liveFrame)showVisual(A.liveFrame);
   void refreshScene(f?.scene?.id)
  }else{
   if(A.dni?.compareLive())void refreshScene(f.scene?.id);
   if(!f.assessment?.forecastId||f.assessment.forecastId!==A.forecastKey)void loadPreview()
  }
 }
 function pageFromHash(){const k=location.hash.slice(1).split('/')[0];return workspace.includes(k)?k:'monitor'}
 function navigate(){
  const next=pageFromHash(),old=A.page;
  A.dni?.close();
  if(old==='monitor'&&next!=='monitor'){sceneSeq++;sceneQueued=null;previewSeq++;A.visual=null;A.dni?.clear()}
  if($('afd-dialog').open)$('afd-dialog').close();
  A.page=next;
  for(const name of workspace){
   $(name+'-page').hidden=name!==next;
   const link=document.querySelector('[data-page="'+name+'"]');
   if(name===next)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current')
  }
  if(old!==next){if(old==='cases')HamiCases.leave();if(old==='render')HamiRender.leave();if(next==='monitor'){A.mode='current';A.compare=false;A.pick=null;A.caseHighlights=null}window.scrollTo(0,0)}
  quality();
  if(next==='monitor')renderMonitor();
  else if(next==='cases')HamiCases.enter(A);
  else if(next==='render')HamiRender.enter(A);
  else HamiWorkspaces.enter(next,A);
 }
 function mergeOne(f){
  if(!f?.seq||f.session===A.samples.at(-1)?.session&&f.seq===A.samples.at(-1)?.seq)return;
  if(A.samples.length&&A.samples.at(-1).session!==f.session)A.samples=[];
  if(A.samples.length&&A.samples.at(-1).seq>f.seq)return;
  A.samples.push(f);if(A.samples.length>304)A.samples.shift()
 }
 let inflight=null;
 async function poll(force=false){
  if(inflight&&!force)return inflight;
  const ver=A.sourceVersion,cycle=++A.sourcePoll;
  const run=(async()=>{
   try{
    const frame=await api('/current?source='+A.source);
    if(ver!==A.sourceVersion||cycle!==A.sourcePoll)return;
    connected=true;liveTransportError=false;const t=performance.now();
    const changed=frame.session!==A.frame?.session,skip=frame.seq>A.frame?.seq+1;
    if(changed){A.actions=[];A.samples=[];latestBatch=null;}
    if(changed&&A.frame?.session&&A.source==='virtual'){
      A.dni?.clear();
      A.liveGeom=null;A.liveFrame=null;A.visual=null;A.lastScene=null;A.forecastKey=null;A.other=null;
      A.pick=null;A.compare=false;A.mode='current';sceneSeq++;previewSeq++;sceneQueued=null;
      A.viewer?.clear();A.otherViewer?.clear();
    }
    A.frame=frame;mergeOne(frame);
    if(changed||t-actionTime>=2700){actionTime=t;
     void api('/actions?source='+A.source).then(v=>{
      if(ver!==A.sourceVersion||v.session!==A.frame?.session)return;
      A.actions=v.batches;const last=A.actions[0]?.events.at(-1)?.at;
      if(last!==latestBatch){latestBatch=last;if(A.page==='actions')HamiWorkspaces.updateActions(A)}
      if(A.page==='monitor')recent();
     }).catch(()=>{})
    }
  if(changed||t-sampleTime>=14000||skip&&t-sampleTime>=500){
     sampleTime=t;const number=++historySeq;
     void api('/history?source='+A.source+'&n=301&trend=1').then(v=>{
      if(number!==historySeq||ver!==A.sourceVersion||A.frame?.session!==v.session)return;
      const map=new Map([...A.samples,...v.samples].filter(x=>x.session===v.session).map(x=>[x.seq,x]));
      A.samples=[...map.values()].sort((x,y)=>x.seq-y.seq).slice(-304);
      if(A.page==='monitor'){drawMetrics();salt()}
     }).catch(()=>{})
    }
    if(t-statusTime>=1600||changed||!A.status){
     statusTime=t;void api('/status').then(v=>{
      A.status=v;quality();if(A.page==='cases')HamiCases.health(A);
      if(A.page==='config')HamiWorkspaces.health(A);
      drawerUpdater?.()
     }).catch(()=>{})
    }
    renderMonitor();
   }catch(err){
    if(ver!==A.sourceVersion||cycle!==A.sourcePoll)return;
    connected=false;liveTransportError=true;A.frame={...(A.frame||{}),assessment:null,quality:'missing',qualityReason:'本机监视连接中断，等待重新连接'};
    renderMonitor();if(A.page==='cases')HamiCases.health(A)
   }
  })();
  inflight=run;try{return await run}finally{if(inflight===run)inflight=null}
 }
 async function heartbeat(){await poll();setTimeout(heartbeat,920)}
 function start(){
  Object.assign(A,{api,local,toast,drawer,heading,card,pill,stateName,moveCamera,select,setSource,wall:wallDate,provenance});
  $('drawer').addEventListener('close',()=>{drawerUpdater=null});
  $('drawer-close').addEventListener('click',()=>$('drawer').close());
  $('source-button').addEventListener('click',()=>sourceDrawer());
  $('help-button').addEventListener('click',help);
  $('basis-button').addEventListener('click',basis);
  $('mobile-basis').addEventListener('click',basis);
  $('monitor-afd').addEventListener('click',()=>HamiAfd.live(A));
  $('camera').addEventListener('change',ev=>moveCamera(ev.target.value));
  $('layer').addEventListener('change',ev=>{A.layer=ev.target.value;highlight(true);A.otherViewer?.setOptions({layer:A.layer})});
  $('hotspot-button').addEventListener('click',()=>A.visual&&select({spot:A.visual.hot}));
  $('heat-map').addEventListener('click',ev=>A.visual&&select({spot:HamiPlots.heatIndex(ev.currentTarget,A.visual,ev)}));
  $('heat-map').addEventListener('keydown',ev=>{if(A.visual&&['Enter',' '].includes(ev.key)){ev.preventDefault();select({spot:A.visual.hot})}});
  $('scene-tabs').querySelectorAll('button').forEach(btn=>btn.addEventListener('click',()=>setMode(btn.dataset.mode)));
  $('chart-tabs').querySelectorAll('button').forEach(btn=>btn.addEventListener('click',()=>{
   A.chart=btn.dataset.chart;for(const z of $('chart-tabs').children)z.setAttribute('aria-pressed',String(z===btn));salt()
  }));
  $('scene-expand').addEventListener('click',async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $('stage').requestFullscreen()}catch(err){toast('全屏不可用')}});
  $('clean-button').addEventListener('click',ev=>{
   $('stage').classList.toggle('clean');ev.currentTarget.setAttribute('aria-pressed',String($('stage').classList.contains('clean')))
  });
  $('ray-toggle').addEventListener('click',ev=>{A.rays=!A.rays;ev.currentTarget.setAttribute('aria-pressed',String(A.rays));highlight(true)});
  const ts=()=>{$('wall-time').textContent=wallDate(new Date().toISOString())};
  ts();setInterval(ts,1000);
  addEventListener('hashchange',navigate);navigate();void heartbeat();
 }
 start();
 return A
})();
