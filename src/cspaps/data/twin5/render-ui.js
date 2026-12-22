'use strict';
const HamiRender=(()=>{
 const tierNames={preview:'720p 预览',report:'1080p 工程汇报',exhibit:'4K 展映'};
 const widths={preview:1280,report:1920,exhibit:3840};
 let cases=null,films=null,clips=null,tasks=[],selection=null,jobsTimer=null,saved=[],jobTicket=0,sourceMeta=null;
 let clipViewer=null,clipTicket=0,previewTimer=null,clipDni=null;
 const cameraNames=['高空镜场','低空穿行','绕塔运镜','沿光路进塔','塔顶近景','跟随云影','镜组跟踪','管屏特写'];
 let director=null,capabilities=null,activeKey='',selectedShot='',reviewKey='',pendingRestore=null;
 const tierDescription={
  preview:['快速预览','1280 × 720','8 采样','快速检查取景、光路和时钟'],
  report:['工程汇报','1920 × 1080','24 采样','检查机械细节和阴影'],
  exhibit:['4K 展映','3840 × 2160','48 采样','检查反射与连续细节']
 };
 function imageFields(A){
  return '<fieldset class="render-options"><legend>对象与分析层</legend><div class="form-grid">'+
   '<label>镜号或完整 KKS<input class="input" id="render-focus" name="focusId" placeholder="留空自动选择有光镜" autocomplete="off"></label>'+
   '<label>镜组观察面<select id="render-face" class="select" name="face"><option value="">环绕跟踪</option>'+HamiOptics.faceOptions+'</select></label>'+
   '<label>受热面图层<select class="select" name="layer" id="render-layer">'+
    Object.entries({material:'原始管屏材质',margin:'复核余量',fd:'入射 FD',afd:'允许 AFD',ratio:'AFD 利用率'}).map(([v,n])=>'<option value="'+v+'">'+n+'</option>').join('')+
   '</select></label><label>目标格号（从 0 开始）<input type="number" step="1" min="0" name="receiverCell" id="render-cell" placeholder="分镜起点最紧格" class="input"></label>'+
   '<label class="ray-chip"><input type="checkbox" name="saltPaths" '+(A.saltPaths?'checked':'')+'>屏间盐路</label>'+
   '<label class="ray-chip"><input type="checkbox" name="volume">体积云示意 · 可能遮挡</label></div>'+
   '<p class="muted" id="render-locator"></p><details class="optical-form"><summary>入射、反射与贡献镜</summary>'+
   '<div id="render-rays">'+HamiOptics.controls(A.rays)+'</div></details><p class="muted">热图与盐路为工程叠加，展示片保留原始材质。中心光路和示意云体会保留在两版基础画面。</p></fieldset>'
 }
 let shotOrder=[];
 function arrange(form,values){
  const area=form.querySelector('#camera-order');
  if(!area)return [];
  const checked=[...form.querySelectorAll('[name=camera]:checked')].map(i=>i.value);
  const old=shotOrder.join(',');
  shotOrder=(values||shotOrder).filter(k=>checked.includes(k));
  for(const name of checked)if(!shotOrder.includes(name))shotOrder.push(name);
  if(values||!area.childElementCount||old!==shotOrder.join(',')){
   area.innerHTML=shotOrder.map((k,i)=>'<button type="button" class="button tiny ghost" data-cam="'+i+'" title="点击提前一位" '+(!i?'disabled':'')+'>'+k+' · '+cameraNames[+k-1]+'</button>').join('<span>→</span>');
   for(const b of area.querySelectorAll('button'))b.onclick=()=>{
    const i=+b.dataset.cam;
    [shotOrder[i-1],shotOrder[i]]=[shotOrder[i],shotOrder[i-1]];
    arrange(form,shotOrder);
    form.dispatchEvent(new Event('input',{bubbles:true}))
   }
  }
  area.hidden=form.elements.namedItem('style').value==='path';
  return shotOrder.slice()
 }
 function tierFields(){
  return '<fieldset class="render-options"><legend>选择质量</legend><div class="tier-cards">'+
   Object.entries(tierDescription).map(([q,[title,size,rate,what]])=>'<div class="tier-card" data-card="'+q+'">'+
   '<button type="button" class="tier-btn" data-tier="'+q+'" aria-pressed="false"><strong>'+title+'</strong><span>'+size+' · '+rate+'</span>'+
   '<small>'+what+'</small></button><div class="tier-proof" id="tier-'+q+'"></div></div>').join('')+
   '</div><div class="work-actions" id="tier-compare" hidden><label>同机位样帧<select id="tier-shot" class="select"></select></label>'+
   '<span class="muted">局部按源像素 1∶1 显示。点击可查看完整 PNG。</span></div></fieldset>'
 }
 function monitorPanel(){
  return '<p class="muted">选定来源与时钟后，点击「预演路径与取样」检查构图。预演使用浏览器材质。</p>'+
   '<div id="rehearsal" hidden><div class="case-stage rehearse"><canvas id="studio-canvas" aria-label="真实成片时钟与摄影路径预演"></canvas>'+
   '<div id="stage-path-key" class="overlay-key"></div></div><div class="work-actions"><button type="button" class="button" id="play-path">播放预演</button>'+
   '<span id="film-sample-time"></span></div><input type="range" id="film-ruler" min="0" max="1" step="1" aria-label="预演帧">'+
   '<div class="muted" id="film-target"></div><div id="film-snaps" class="work-actions"></div></div>'
 }
 function readImage(form){
  const meta=sourceMeta?.data,d=new FormData(form),raw=d.get('focusId')?.trim(),i=raw&&meta?HamiOptics.lookup(meta.geometry,raw):-1;
  const focusId=i>=0?String(meta.geometry.ids[i]):raw||null,cell=d.get('receiverCell');
  const receiverCell=cell!==''?+cell:null;
  form.elements.namedItem('focusId').setCustomValidity(raw&&i<0?'镜号或 KKS 不在归档镜表内':'');
  const location=selectionText(meta,i,receiverCell);
  if(document.getElementById('render-locator'))document.getElementById('render-locator').textContent=location;
  return {focusId,face:d.get('face')||null,receiverCell,layer:d.get('layer'),saltPaths:d.has('saltPaths'),
    volume:d.has('volume'),rays:HamiOptics.read(form.querySelector('#render-rays')),
    budgetSeconds:d.get('budgetSeconds')?+d.get('budgetSeconds'):null}
 }
 function selectionText(meta,i,k){
  if(!meta)return '正在核对镜位与管屏';
  const s=meta.geometry,tag=i>=0?'镜 '+s.ids[i]+' · '+s.kks[i]:'按本档分支和投光状态选镜';
  if(k===null||k>=s.grid[0]*s.grid[1])return tag+'  /  '+s.grid[1]+' × '+s.grid[0]+' 格';
  const spot=HamiScene.core.spotOf(s,k);
  return tag+'  /  '+spot.panel+' · '+spot.az.toFixed(3)+'° · '+spot.z.toFixed(3)+' m'
 }
 function currentView(A){
  return director?.current()||clipViewer?.saved()||A.renderFrom?.camera||A.savedCamera||A.viewer?.saved()
 }
 function copyView(c){
  if(!c||c.orthographic)return null;
  return {to:[...c.to],radius:c.radius,yaw:c.yaw,pitch:c.pitch,fov:c.fov}
 }
 function pathList(A){
  const wrap=A.el('path-list'),form=A.el('render-form');
  if(!wrap)return;
  try{localStorage.setItem(activeKey,JSON.stringify(saved))}catch{}
  A.el('camera-count').textContent=saved.length?'已保存 '+saved.length+' 个机位':'没有保存机位';
  wrap.innerHTML=saved.map((v,j)=>'<div class="keypoint"><b>P'+(j+1)+'</b><span>'+v.to.map(x=>A.number(x,1)).join('，')+' m  ·  距 '+A.number(v.radius,1)+' m  ·  '+A.number(v.fov,1)+'°</span>'+
   [['replace','替换'],['up','上移'],['down','下移'],['delete','移除']].map(([key,title])=>'<button class="button tiny ghost" data-point="'+j+'" data-edit="'+key+'" type="button" '+
   ((key==='up'&&!j||key==='down'&&j===saved.length-1)?'disabled':'')+'>'+title+'</button>').join('')+'</div>').join('');
  for(const btn of wrap.querySelectorAll('button'))btn.onclick=()=>{
   const i=+btn.dataset.point,k=btn.dataset.edit;
   if(k==='delete')saved.splice(i,1);
   else if(k==='replace'){
    const c=copyView(currentView(A));if(!c)return A.toast('请选择透视相机');
    saved[i]=c
   }else{
    const j=i+(k==='up'?-1:1);
    [saved[i],saved[j]]=[saved[j],saved[i]]
   }
   pathList(A);estimate(A,readForm(form))
  }
 }
 function restore(A,t){
  const form=A.el('render-form'),k=t.settings;
  if(!k||sourceMeta?.data.sha!==t.sha)return A.toast('请先切到与本任务相同的封存来源');
  for(const n of ['branch','style','duration','fps','speed','start','focusId','face','receiverCell','layer','volume','saltPaths']){
   const el=form.elements.namedItem(n);
   if(el.type==='checkbox')el.checked=!!k[n];else el.value=k[n]??''
  }
  for(const [n,v] of Object.entries(k.rays||HamiOptics.empty)){
   const el=form.elements.namedItem(n);
   if(el.type==='checkbox')el.checked=v;else el.value=v
  }
  for(const c of form.querySelectorAll('[name=camera]'))c.checked=k.cameras.includes(c.value);
  arrange(form,k.cameras);saved=k.path.map(copyView);pathList(A);
  form.elements.namedItem('quality').value=t.lower?({exhibit:'report',report:'preview'}[t.quality]||'preview'):t.quality;
  A.el('preset-cameras').hidden=k.style==='path';
  estimate(A,readForm(form));form.scrollIntoView({block:'start'});
  A.toast(t.lower?'已降一档，请重新实测样帧':'已载入任务参数')
 }

 async function enter(A){
  leave();
  const page=A.el('render-page');
  page.innerHTML=A.heading('BLENDER STUDIO','渲染中心','从虚拟值班记录或已封存案例生成影片，离线渲染与后台监视独立运行。','<a class="button ghost" href="#monitor">返回当前监视</a>')+
    '<div id="studio-body" class="work-stack"><div class="inspector-empty">正在读取封存记录和已有成片。</div></div>';
  const wanted=location.hash.split('/')[1]||'';
  try{
   [cases,films,clips,capabilities]=await Promise.all([A.api('/cases'),A.api('/render/archive'),A.api('/clips').catch(()=>null),A.api('/render/capabilities')]);
   if(A.page!=='render')return;
   selection=choices().find(d=>d.id===wanted);
   if(!selection&&(wanted.startsWith('AFD-')||wanted.startsWith('SIM-'))){
    const d=await A.api('/cases/'+encodeURIComponent(wanted));
    if(d.case!==wanted||!d.lesson)throw Error('所选试算未完成封存');
    cases.trials.push(d.lesson);selection=d.lesson
   }
   selection=selection||cases.cases.find(d=>d.id==='B'&&d.run)||choices()[0];
   if(!selection)throw Error('暂无光热归档。可启用合成示例或加载本地只读工程档。');
   studio(A);await jobs(A);
   jobsTimer=setInterval(()=>{if(A.page!=='render'){leave();return}void jobs(A);void refreshWindow(A)},2500);
  }catch(err){if(A.el('studio-body'))A.el('studio-body').innerHTML='<div class="inspector-empty">'+A.escape(err.message)+'</div>'}
 }
 function leave(){
  if(jobsTimer){clearInterval(jobsTimer);jobsTimer=null}
  stopPreview();jobTicket++;sourceMeta=null;last='';reviewKey='';
 }
 function stopPreview(){
  director?.cancel();director=null;clipDni?.destroy();clipDni=null;
  clipTicket++;clearTimeout(previewTimer);clipViewer?.close();clipViewer=null;
 }
 const isClip=id=>id?.startsWith('V5C-');
 const choices=()=>[...(clips?.items||[]),...new Map([...(cases.examples?.weather||[]),...(cases.examples?.limits||[])].map(x=>[x.id,x])).values(),...(cases.trials||[]).map(t=>({...t,title:t.title+' · '+t.id.slice(-6)})),...cases.cases.filter(v=>v.run)];
 const sourceURL=id=>(isClip(id)?'/clips/':'/cases/')+encodeURIComponent(id);
 async function refreshWindow(A){
  if(!clips||!A.el('capture-form'))return;
  try{
   const snapshot=await A.api('/clips');
   if(A.page!=='render')return;
   clips.window=snapshot.window;windowLabel(A);
  }catch(err){const label=A.el('capture-window');if(label)label.textContent=err.message}
 }
 function windowLabel(A){
  const form=A.el('capture-form'),w=clips?.window;if(!form||!w)return;
  const desc=A.el('capture-window'),btn=form.querySelector('button'),
     len=Math.max(0,w.length-1),duration=form.elements.namedItem('duration'),back=form.elements.namedItem('back');
  duration.max=Math.max(1,Math.min(w.maxSeconds,len));
  back.max=Math.max(0,len-1);
  btn.disabled=len<1||form.dataset.saving==='true';
  desc.textContent=w.last?'连续虚拟采样 '+A.clock(w.first.simAt)+' 至 '+A.clock(w.last.simAt)+'（样本日北京时间）':
    '等待同一会话的连续虚拟采样。';
 }
 function studio(A){
  const pane=A.el('studio-body'),sources=choices();shotOrder=[];
  pane.innerHTML='<div class="work-grid studio-grid"><div class="work-stack">'+
    A.card('新建 Blender 任务','先实测代表性样帧，再确认预计工期','film','<div class="work-body"><form id="render-form"><div class="form-grid">'+
     '<label>封存来源<select class="select" id="render-case" name="case">'+sources.map(d=>'<option value="'+d.id+'" '+(d.id===selection.id?'selected':'')+'>'+A.escape(d.title)+'</option>').join('')+'</select></label>'+
     '<label>策略分支<select class="select" name="branch" id="render-branch"><option value="aps">动态 APS</option><option value="hold">保持原镜单</option><option value="conservative">模拟保守撤镜</option></select></label>'+
     '<label class="sr-only">质量档位<select class="select" name="quality" id="render-quality">'+Object.entries(tierNames).map(([v,n])=>'<option value="'+v+'">'+n+'</option>').join('')+'</select></label>'+
     '<label>片长（秒）<input class="input" type="number" name="duration" min="1" max="90" value="8"></label>'+
     '<label>帧率<select class="select" name="fps"><option>12</option><option selected>24</option><option>30</option></select></label>'+
     '<label>播放速度（倍）<input type="number" class="input" name="speed" min=".1" max="100" step="any" value="8"></label>'+
     '<label>归档内起始秒<input type="number" class="input" name="start" min="0" max="360" step="any" value="70"></label>'+
     '<label>归档内结束秒<input type="number" id="render-end" class="input" min="0" step="any" value="134"></label>'+
     '<label>时间限额（秒）<input type="number" class="input" name="budgetSeconds" min="1" max="604800" step="1" placeholder="留空不限"></label>'+
     '<label>摄像机模式<select name="style" class="select" id="render-style"><option value="custom">使用预设运镜</option><option value="path">使用保存机位</option></select></label></div>'+
     '<p class="muted">编辑结束秒会同步调整速度。达到限额后在成帧边界暂停，重启可续算。构建和编码阶段可能超出限额。</p>'+
     '<div id="preset-cameras" class="form-grid">'+cameraNames.map((v,j)=>'<label style="display:flex;align-items:center;gap:6px"><input type="checkbox" name="camera" value="'+(1+j)+'" '+([0,3,4].includes(j)?'checked':'')+'><span>'+A.escape(v)+'</span></label>').join('')+'</div>'+
     '<div class="camera-order" id="camera-order" aria-label="预设播放顺序，点选机位可提前"></div>'+
     '<div class="work-actions"><button type="button" class="button ghost" id="keep-camera">加入当前观察机位</button><button type="button" class="button ghost" id="reset-cameras">清除已保存机位</button><span class="muted" id="camera-count"></span></div>'+
     '<div id="path-list"></div>'+imageFields(A)+
     '<div class="work-actions"><button type="button" class="button" id="test-camera">预演路径与取样</button><span class="muted" id="film-slate" role="status">可拖动预演画面，保存新的透视机位</span></div>'+
     tierFields()+'<div class="inspector-empty" id="render-budget" aria-live="polite">等待封存来源校验。</div><div class="work-actions">'+
     '<button type="submit" class="button" name="mode" value="sample" disabled>实测样帧</button><button type="submit" class="button primary" name="mode" value="film" disabled>提交离线渲染</button></div></form></div>')+
    A.card('本机任务','样帧、计算预算、完成记录与下载','activity','<div class="work-body" id="render-jobs"><span class="muted">等待渲染服务</span></div>')+
    '</div><div class="work-stack"><div id="capture-preview" hidden></div>'+
    A.card('成片预演','16∶9 · 逐帧复用离线相机和归档样本','film','<div class="work-body" id="director-panel">'+monitorPanel()+'</div>')+
    (clips?A.card('封存虚拟实时片段','从后台最近约 6 分钟内选择连续的 1 至 60 秒','activity',
     '<div class="work-body"><form id="capture-form"><div class="capture-window muted" id="capture-window"></div>'+
     '<div class="form-grid"><label>片段时长（秒）<input class="input" name="duration" type="number" value="30" min="1" max="60"></label>'+
     '<label>结束点距最新采样（秒）<input class="input" name="back" type="number" value="0" min="0" max="359"></label></div>'+
     '<div class="work-actions"><button type="submit" class="button">'+A.icon('film')+'封存并预览</button></div></form></div>'):'')+
    A.card('已封存 Blender 成片','影片绑定原记录及逐帧时钟','film','<div class="work-body videos" id="archive-films"></div>')+
    A.card('资源使用','Blender 与值班监视隔离','settings','<div class="work-body"><p>渲染由独立本机作业执行，优先保护监视采样和研判。可用显卡和主机内存根据运行环境检测。GPU 不可用时使用限额 CPU。</p><p>管屏热流、镜单、动作时标与选中的封存算例共用同一来源。楼体、云高及地貌细节为可视化表达。</p></div>')+
    '</div></div>';
  const form=A.el('render-form'),g=id=>A.el(id),config=()=>readForm(form);
  g('render-end').oninput=ev=>{
   const start=form.elements.namedItem('start'),duration=form.elements.namedItem('duration');
   form.elements.namedItem('speed').value=(+ev.target.value-start.value)/+duration.value
  };
  g('test-camera').onclick=()=>director?.start();
  HamiOptics.bind(g('render-rays'),r=>{A.rays=HamiOptics.persist(r);estimate(A,config())});
  form.querySelectorAll('[data-tier]').forEach(button=>button.onclick=()=>{
   g('render-quality').value=button.dataset.tier;estimate(A,config())
  });
  form.addEventListener('change',ev=>{
   const z=config();selection=choices().find(v=>v.id===z.case);
   if(ev.target.name==='case'){archive(A);void inspect(A,selection,true)}
   if(ev.target.name==='branch')archive(A);
   g('preset-cameras').hidden=z.style==='path';estimate(A,z)
  });
  form.addEventListener('input',()=>estimate(A,config()));
  const capture=g('capture-form');
  if(capture){
   windowLabel(A);
   capture.addEventListener('submit',async ev=>{
    ev.preventDefault();
    const data=new FormData(capture),duration=+data.get('duration'),back=+data.get('back');
    capture.dataset.saving='true';windowLabel(A);
    try{
     const snapshot=await A.api('/clips'),w=snapshot.window;
     if(w.length<=back+duration)throw Error('所选时段超出连续采样，请缩短片段或减小结束点回退。');
     const clip=await A.local('/clips',{session:w.session,duration,endSeq:w.last.seq-back});
     location.hash='#render/'+clip.id;A.toast('虚拟实时片段已封存')
    }catch(err){A.toast(err.message)}
    finally{delete capture.dataset.saving;windowLabel(A)}
   });
  }
  g('keep-camera').addEventListener('click',()=>{
   const cc=currentView(A);
   if(cc?.orthographic){A.toast('Blender 路径使用透视机位，请先选择全场航拍或自由视角');return}
   if(!cc){A.toast('先在运行监视里调整一个自由机位，或在这里打开片段预览');return}
   if(saved.length>=16){A.toast('已保存 16 个机位');return}
   saved.push({to:[...cc.to],radius:cc.radius,yaw:cc.yaw,pitch:cc.pitch,fov:cc.fov});
   pathList(A);A.toast('机位已加入路径');estimate(A,config())
  });
  g('reset-cameras').addEventListener('click',()=>{saved=[];pathList(A);estimate(A,config())});
  g('camera-count').textContent=saved.length?'已保存 '+saved.length+' 个机位':'没有保存机位';
  form.addEventListener('submit',async ev=>{
   ev.preventDefault();const btn=ev.submitter,z=config();
   btn.disabled=true;form.dataset.submitting='1';
   try{
    if(!sourceMeta||sourceMeta.id!==z.case)throw Error('等待选中归档的摘要校验');
    z.sha=sourceMeta.data.sha;
    if(z.start+z.duration*z.speed>sourceMeta.data.end+.001)throw Error('片长与播放速度会超出归档窗口。请减小起始秒、片长或播放速度。');
    const result=await A.local('/render/jobs',{...z,mode:btn.value});
    A.toast(result.message||'作业已提交');await jobs(A)
   }catch(err){A.toast(err.message)}finally{delete form.dataset.submitting;btn.disabled=false;estimate(A,readForm(form))}
  });
  archive(A);void inspect(A,selection,true);
 }
 async function inspect(A,course,resetStart=false){
  const ticket=++jobTicket;
  stopPreview();sourceMeta=null;
  const form=A.el('render-form');if(!form||!course)return;
  const submit=[...form.querySelectorAll('[type=submit]')];
  submit.forEach(b=>b.disabled=true);
  A.el('capture-preview').hidden=true;
  try{
   const d=await A.api(sourceURL(course.id));
   if(ticket!==jobTicket||A.page!=='render')return;
   sourceMeta={id:course.id,data:d};
   const select=A.el('render-branch'),prev=select.value;
   select.innerHTML=d.branches.map(v=>'<option value="'+v.code+'">'+A.escape(v.label)+'</option>').join('');
   select.value=d.branches.some(x=>x.code===prev)?prev:d.branches[0].code;
   archive(A);
   const input=form.elements.namedItem('start');input.min=d.start;input.max=d.end;
   if(resetStart){
    input.value=isClip(course.id)?d.start:Math.max(d.start,Math.min(d.end,70));
    if(isClip(course.id)){
     const duration=form.elements.namedItem('duration'),speed=form.elements.namedItem('speed');
     duration.value=Math.min(8,d.end-d.start);speed.value=Math.min(8,Math.floor(10*(d.end-d.start)/duration.value)/10);
    }
   }
   const el=n=>form.elements.namedItem(n);
   activeKey='hami.camera.path/2/'+(d.geometry.locationSha||d.geometry.id);
   try{saved=JSON.parse(localStorage.getItem(activeKey)||'[]').slice(0,16).map(copyView).filter(Boolean)}catch{saved=[]}
   pathList(A);reviewKey='';
   for(const name of ['focusId','receiverCell','face'])el(name).value='';
   el('receiverCell').max=d.geometry.grid[0]*d.geometry.grid[1]-1;
   const from=A.renderFrom;
   if(from?.id===course.id&&from.sha===d.sha){
    for(const n of ['branch','focusId','face','receiverCell','layer'])el(n).value=from[n]??'';
    const end=d.end-el('duration').value*el('speed').value;
    if(Number.isFinite(from.at))el('start').value=Math.max(d.start,Math.min(end,from.at));
    if(from.focusId)form.querySelector('[name=camera][value="7"]').checked=true;
    if(from.receiverCell!=null)form.querySelector('[name=camera][value="8"]').checked=true;
    archive(A)
   }
   director=HamiDirector(A,()=>readForm(form),()=>sourceMeta,c=>{A.savedCamera=copyView(c)});
   A.el('rehearsal').hidden=true;
   submit.forEach(b=>b.disabled=false);estimate(A,readForm(form));
   if(isClip(course.id))preview(A,d);
   if(pendingRestore&&pendingRestore.case===course.id){const t=pendingRestore;pendingRestore=null;restore(A,t)}
  }catch(err){A.toast(err.message)}
 }
 function readForm(form){
  const d=new FormData(form);
  return {case:d.get('case'),quality:d.get('quality'),branch:d.get('branch'),duration:+d.get('duration'),
   fps:+d.get('fps'),speed:+d.get('speed'),start:+d.get('start'),style:d.get('style'),
   cameras:arrange(form),path:d.get('style')==='path'?saved.slice():[],...readImage(form)}
 }
 function preview(A,d){
  const area=A.el('capture-preview');
  area.hidden=false;
  const stages=d.events.map(v=>'<li>'+A.escape(A.clock(v.simAt))+' · '+A.escape(A.stages[v.stage]||v.stage)+' · '+A.number(v.count)+' 面</li>').join('');
  area.innerHTML=A.card('虚拟实时片段','封存画面独立于当前运行时钟','monitor',
   '<div class="case-stage clip-stage"><canvas id="clip-canvas" aria-label="封存虚拟片段预览"></canvas><div class="stage-guide"><span>虚拟采样归档</span></div>'+
   '<div class="scene-hud" id="clip-hud"></div></div><div class="case-scene-controls"><label class="inline-label">查看片段秒<input id="clip-time" type="range" min="0" max="'+d.end+'" step="1" value="0"></label>'+
   '<div class="muted" id="clip-clock">正在读取首帧</div><div class="muted">会话 '+A.escape(d.session)+' · 已封存 '+A.number(d.frames)+' 帧</div></div>'+
   (stages?'<details class="work-body clip-evidence"><summary>片段内动作反馈（'+d.events.length+'）</summary><ul>'+stages+'</ul></details>':''));
  const geom=HamiScene.layout(d.geometry);
  clipViewer=new HamiScene.Viewer(A.el('clip-canvas'),{dragged:camera=>{A.savedCamera={...camera,to:camera.to.slice()}}});
  clipDni=HamiDni.mount(A,A.el('clip-canvas').parentElement,{viewers:()=>[clipViewer],
   pick:i=>{clipDni.linkMirror(i);clipViewer.setOptions({mirror:i});clipViewer.setCamera('mirror',i)}});
  async function display(t){
   const mark=++clipTicket;
   try{
    const raw=await A.api(sourceURL(d.id)+'/frame?time='+t);
    if(mark!==clipTicket||A.page!=='render'||!clipViewer)return;
    const f=HamiScene.response(raw,geom);clipViewer.set(f);clipDni.update(f);
    A.el('clip-clock').textContent=A.clock(raw.simAt)+' · 样本日北京时间 · 采样 #'+raw.seq+' · '+raw.at+' 秒';
    A.el('clip-hud').innerHTML='<span>在投 '+A.number(raw.archived.online)+' 面</span><span>入射峰值 '+A.number(raw.archived.fd,1)+' kW/m²</span>';
   }catch(err){if(mark===clipTicket&&A.el('clip-clock'))A.el('clip-clock').textContent=err.message}
  }
  A.el('clip-time').addEventListener('input',ev=>{const t=ev.target.value;clearTimeout(previewTimer);previewTimer=setTimeout(()=>void display(t),85)});
  const start=Math.min(d.end,Math.max(0,Number(location.hash.split('/')[2])||0));
  A.el('clip-time').value=start;void display(start)
 }
 function matchingTask(z){
  const archive=sourceMeta?.id===z.case?sourceMeta.data:null;
  if(!archive||!capabilities)return null;
  const samePath=(a,b)=>a.length===b.length&&a.every((p,i)=>['pitch','yaw','fov','radius'].every(k=>p[k]===b[i][k])&&p.to.every((v,j)=>v===b[i].to[j]));
  return tasks.find(t=>{
   const k=t.settings;
   return t.mode==='sample'&&t.state==='complete'&&t.case===z.case&&t.quality===z.quality&&t.branch===z.branch&&t.style===z.style&&
    k?.sha===archive.sha&&k.visual_terrain_sha===(archive.geometry.farTerrain?.sha||null)&&
    k.pipeline?.signature===capabilities.signature&&k.rays&&Object.keys(HamiOptics.empty).every(v=>k.rays[v]===z.rays[v])&&
    ['fps','speed','start','duration','focusId','face','volume','layer','saltPaths','receiverCell'].every(v=>k[v]===z[v])&&
    (z.style==='custom'?k.cameras.join(',')===z.cameras.join(','):samePath(k.path,z.path))
  })
 }
 function tierReview(A,z){
  const tiers=Object.keys(tierDescription),matches=tiers.map(quality=>matchingTask({...z,quality}));
  const key=matches.map(t=>t?.id||'-').join(' ');
  for(const button of A.el('render-form').querySelectorAll('[data-tier]')){
   button.setAttribute('aria-pressed',String(z.quality===button.dataset.tier));
   button.parentElement.classList.toggle('chosen',z.quality===button.dataset.tier)
  }
  if(key===reviewKey)return;
  reviewKey=key;
  const first=matches.find(t=>t?.budget?.samplesDetail?.length),select=A.el('tier-shot');
  A.el('tier-compare').hidden=!first;
  const options=first?.budget.samplesDetail||[];
  select.innerHTML=options.map(r=>'<option value="'+r.sourceFrame+'">CAM '+r.camera+' · F'+r.sourceFrame+' · '+r.sim+' s</option>').join('');
  if(!options.find(r=>r.sourceFrame===+selectedShot))selectedShot=options[0]?.sourceFrame||'';
  select.value=String(selectedShot);
  function paint(){
   selectedShot=+select.value;
   tiers.forEach((q,i)=>{
    const task=matches[i],p=task?.budget?.samplesDetail.find(r=>r.sourceFrame===selectedShot);
    const spot=A.el('tier-'+q);
    if(!p){
     spot.innerHTML='<span class="muted">同配置未实测</span>';return
    }
    const url='/api/v5/render/jobs/'+task.id+'/'+p.name;
    spot.innerHTML='<a href="'+url+'" target="_blank" rel="noopener" title="打开原尺寸 PNG"><img alt="机位 '+p.camera+' 代表帧" loading="lazy" src="'+url+'">'+
     '<span class="true-crop" style="background-image:url('+url+')"><small>100%</small></span></a>'+
     '<span>F'+p.sourceFrame+' · '+A.number(p.seconds,2)+' s · '+A.number(task.budget.n)+' 张</span>'
   })
  }
  select.onchange=paint;paint()
 }
 function estimate(A,z){
  const area=A.el('render-budget'),form=A.el('render-form');if(!area||!form)return;
  director?.invalidate();
  const out=A.el('render-end'),last=z.start+z.speed*z.duration;
  out.value=Number(last.toFixed(5));out.max=sourceMeta?.data?.end??360;
  out.setCustomValidity(sourceMeta&&last>sourceMeta.data.end+1e-7?'结束时刻超出归档窗口':'');
  if(!sourceMeta)return;
  const w=matchingTask(z)?.budget;
  const film=form.querySelector('button[value="film"]'),sample=form.querySelector('button[value="sample"]');
  const short=w&&z.budgetSeconds&&w.upperSeconds>z.budgetSeconds;
  const incomplete=z.style==='path'?z.path.length<2||z.path.length>16:!z.cameras.length;
  const invalid=last>sourceMeta.data.end+1e-7||incomplete;
  const missing=!capabilities?.blender;
  film.disabled=!!(missing||invalid||!w?.p50||w.encodingMeasuredSeconds==null||w.unmeasured?.length||short||form.dataset.submitting);
  sample.disabled=!!(missing||invalid||form.dataset.submitting);
  tierReview(A,z);
  if(invalid||missing){
   area.textContent=missing?'当前环境缺少 Blender Python。仍可检查相机轨迹。':incomplete?'请选择预设机位，或保存 2 至 16 个透视关键点。':'结束时刻超过本次归档，请调整起始时刻、时长或播放速度。';return
  }
  if(!w?.p50){
   area.textContent=widths[z.quality]+' px 宽  ·  '+z.fps*z.duration+' 帧  ·  '+z.start+'–'+A.number(last,2)+' s。本配置尚无匹配样帧。更换机位、图层、设备或资产后须重新实测。';return
  }
  const n=(v,d=1)=>Number.isFinite(v)?A.number(v,d):'未测';
  const peaks=Object.values(w.peakGpuMiB||{}).map(v=>n(v,0)).join(' / ')||'未测';
  const shots=Object.entries(w.byCamera).map(([k,b])=>'<tr><td>CAM '+k+'</td><td>'+b.n+'</td><td>'+n(b.p50,2)+'</td><td>'+n(b.p95,2)+'</td></tr>').join('');
  const message=short?'预算不足，缩短片长或调整限额。':w.unmeasured?.length?'未实测镜段 '+w.unmeasured.join('、'):'同配置样帧已核对';
  const open=area.querySelector('details')?.open;
  area.innerHTML='<strong class="'+(short?'beware':'accent')+'">'+message+' · 预计 '+n(w.estimatedSeconds/60,2)+'–'+n(w.upperSeconds/60,2)+' 分钟</strong>'+
    '<p>'+w.fullFrames+' 帧 · '+w.n+' 张样帧 · p50 / p95 为 '+n(w.p50,2)+' / '+n(w.p95,2)+' 秒 · '+w.workers+' 并发 · '+(w.fallback?'限额 CPU 回退':'GPU '+w.devices.join('、'))+'</p>'+
    '<p>预热 '+w.warmup.map(v=>n(v,2)).join(' / ')+' 秒 · 构建和核验 '+n(w.buildSeconds)+' 秒 · 编码估计 '+n(w.encodingEstimateSeconds)+' 秒</p>'+
    '<p>采样峰值 · 进程内存 '+n(w.peakRssMiB,0)+' MiB · 显存 '+peaks+' MiB · 预计磁盘 '+n(w.diskGiB,2)+' GiB</p>'+
    '<details '+(open?'open':'')+'><summary>分镜耗时与估计依据</summary><table><thead><tr><th>机位</th><th>样帧数</th><th>p50 秒</th><th>p95 秒</th></tr></thead><tbody>'+shots+'</tbody></table>'+
    '<p>'+A.escape(w.backend.join('，'))+'</p><p>'+A.escape(w.method)+'</p></details>'
 }
 function gallery(A,task){
  const rows=task.budget?.samplesDetail;
  if(!rows?.length)return '';
  const url='/api/v5/render/jobs/'+task.id+'/';
  return '<details class="proof-gallery"><summary>'+rows.length+' 张代表帧 · 逐张核对</summary>'+
   '<a href="'+url+'storyboard.jpg" target="_blank" rel="noopener"><img src="'+url+'storyboard.jpg" alt="全部镜头联系表" loading="lazy"></a>'+
   '<div class="proof-list">'+rows.map(r=>'<div><a target="_blank" rel="noopener" href="'+url+r.name+'">CAM '+r.camera+' · F'+r.sourceFrame+' · '+r.sim+' s · '+A.escape(r.branch)+'</a>'+
     '<span>'+A.escape(r.reason)+' · '+A.number(r.seconds,2)+' s</span><button type="button" class="button tiny ghost" data-at="'+r.sim+'" data-case="'+task.case+'" data-branch="'+r.branch+'">回跳</button></div>').join('')+'</div></details>'
 }

 // Read only the scalar prefix. The vector columns further right contain
 // quoted commas. A movie clock can repeat a sample or pause at an event,
 // so speed × player time cannot identify an archived physical frame.
 async function bindFilmClock(A,panel,job,source,url){
  const video=panel.querySelector('video'),line=panel.querySelector('.film-clock');
  const detail=line.querySelector('span'),link=line.querySelector('a');
  try{
   const reply=await fetch(url+'frames.csv',{cache:'no-store'});
   if(!reply.ok)throw Error();
   const lines=(await reply.text()).trim().split(/\r?\n/);
   if(!lines.shift().startsWith('frame,video_frame,video_s,run_id,sha,branch,sim_s,'))throw Error();
   const fps=job.settings.fps,n=job.settings.duration*fps;
   if(lines.length<n)throw Error();
   const clock=lines.slice(0,n).map((text,j)=>{
    const [frame,index,sec,id,sha,code,t]=text.split(',',7);
    if(+frame!==j+1||+index!==j+1||Math.abs(+sec-j/fps)>1e-6||id!==source.run||sha!==source.sha||
      code!==job.branch||!/^\d+(?:\.\d+)?$/.test(t)||+t<source.start||+t>source.end)throw Error();
    return +t
   });
   if(!video.isConnected)return;
   function sync(){
    const i=Math.max(0,Math.min(n-1,Math.floor(video.currentTime*fps+1e-5)));
    detail.textContent='案例 '+A.number(clock[i],3)+' s · 第 '+(i+1)+' 帧';
    link.href=isClip(job.case)?'#render/'+job.case+'/'+clock[i]:'#cases/'+encodeURIComponent(job.case)+'/'+clock[i]+'/branch/'+encodeURIComponent(job.branch);
   }
   link.onclick=()=>{video.pause();sync()};
   for(const event of ['timeupdate','seeked','pause','ended'])video.addEventListener(event,sync);
   sync();link.hidden=false
  }catch{detail.textContent='未核对影片帧时钟，暂停跳转'}
 }
 function archive(A){
  const el=A.el('archive-films');
  const chosen=sourceMeta?.id===selection.id?sourceMeta.data:null;
  if(!chosen){el.innerHTML='<div class="inspector-empty">正在核对封存来源与成片。</div>';return}
  const policy=A.el('render-branch').value;
  const local=tasks.filter(x=>x.case===selection.id&&x.sha===chosen.sha&&x.branch===policy&&
   x.terrainSha===(chosen.geometry.farTerrain?.sha||null)&&x.state==='complete'&&x.assets?.includes('engineering.mp4'))
   .sort((a,b)=>Number(!!b.groundDni)-Number(!!a.groundDni)||
    ({preview:0,report:1,exhibit:2}[b.quality]||0)-({preview:0,report:1,exhibit:2}[a.quality]||0)||
    String(b.updated||'').localeCompare(String(a.updated||'')))[0];
  const list=(films?.items||[]).filter(x=>x.case===selection.id&&x.run===chosen.run&&x.cfg?.branch===policy&&x.cfg?.sha===chosen.sha);
  const f=list[0];
  if(local){
   const url='/api/v5/render/jobs/'+local.id+'/';
   if(el.querySelector('video')?.getAttribute('src')===url+'engineering.mp4')return;
   const match=local.groundDni&&local.assets.includes('frames.csv');
   const label=chosen.branches.find(b=>b.code===policy)?.label||policy;
   el.innerHTML='<p>'+A.escape(local.caption)+' · '+A.escape(label)+' · '+A.escape(tierNames[local.quality])+(local.groundDni?' · 含地面 DNI 分布':'')+'</p><video controls playsinline preload="metadata" poster="'+url+'storyboard.jpg" src="'+url+'engineering.mp4"></video>'+
    (match?'<div class="film-clock"><span>核对影片帧时钟</span><a class="text-button accent" hidden>回放此刻的镜场与 DNI '+A.icon('arrow-right')+'</a></div>':'')+
    '<div class="work-actions"><a class="button ghost" href="'+url+'engineering.mp4" download>工程版 MP4</a><a class="button ghost" href="'+url+'show.mp4">'+A.icon('film')+'纯展示版</a><a class="button ghost" href="'+url+'editable.blend">'+A.icon('download')+'可编辑场景</a><a class="button ghost" href="'+url+'frames.csv">帧时钟 CSV</a></div>';
   if(match)void bindFilmClock(A,el,local,chosen,url);
   return
  }
  if(!f){el.innerHTML='<div class="inspector-empty">当前策略尚无匹配的影片，可先运行代表性样帧。</div>';return}
  const url='/api/v5/render/archive/'+f.run+'/'+f.id+'/';
  el.innerHTML='<p>历史版本 · '+A.escape(f.title)+' · '+A.escape(f.cfg.branch)+' · '+A.number(f.cfg.width)+' px</p><video controls playsinline preload="metadata" poster="'+url+'storyboard.jpg" src="'+url+'engineering.mp4"></video>'+
   '<div class="work-actions" style="margin-top:8px"><a class="button ghost" href="'+url+'show.mp4">'+A.icon('film')+'纯展示版</a><a class="button ghost" href="'+url+'editable.blend">'+A.icon('download')+'可编辑场景</a><a class="button ghost" href="'+url+'frames.csv">帧时钟 CSV</a></div>';
 }
 let last='';
 async function jobs(A){
  try{
   const r=await A.api('/render/jobs');tasks=r.items||[];
   if(A.page!=='render')return;
   const el=A.el('render-jobs'),key=JSON.stringify(tasks.map(t=>[t.id,t.state,t.message,t.progress,t.updated]));
   if(!el||key===last&&el.querySelector('[data-job]'))return;
   const becameReady=last!==key&&tasks.some(t=>t.case===selection.id&&t.state==='complete'&&t.assets?.includes('engineering.mp4'));
   last=key;
   const form=A.el('render-form');
   if(form)estimate(A,readForm(form));
   const current=A.el('archive-films').querySelector('video')?.getAttribute('src');
   const newest=tasks.find(t=>t.case===selection.id&&t.sha===sourceMeta?.data?.sha&&t.state==='complete'&&t.assets?.includes('engineering.mp4'));
   if(becameReady&&newest&&!current?.includes(newest.id))archive(A);
   el.innerHTML=tasks.length?'<div class="work-stack">'+tasks.map(t=>{
    const st=({queued:'排队',running:'渲染中',complete:'完成',failed:'失败',paused:'暂停',pausing:'暂停中',stopped:'已停止'})[t.state]||t.state;
    const downloads=(t.assets||[]).filter(n=>!/^sample-\d+\.png$/.test(n)).map(name=>'<a class="button tiny ghost" href="/api/v5/render/jobs/'+t.id+'/'+name+'">'+A.escape(({ 'engineering.mp4':'工程影片','show.mp4':'纯展示影片','preview.png':'首张样帧','editable.blend':'可编辑场景','frames.csv':'全片时钟','sample-clock.csv':'样帧时钟','blender_check.json':'重开核验','resources.json':'资源报告','composition.json':'构图核验','blender-layout.csv':'重开镜位','storyboard.jpg':'联系表','probe.json':'视频核验'})[name]||name)+'</a>').join('');
    const control=['paused','stopped'].includes(t.state)?'resume':t.state==='failed'?'retry':t.state==='queued'||t.state==='running'&&t.phase!=='encoding'?'pause':null;
    const button=control?'<button class="button tiny" data-control="'+control+'" data-id="'+A.escape(t.id)+'">'+(control==='resume'?'继续渲染':control==='retry'?'断点重试':'暂停')+'</button>':'';
    const extra=(control==='pause'||t.state==='paused'?'<button class="button tiny" data-control="stop" data-id="'+A.escape(t.id)+'">停止并保留</button>':'')+
     (t.settings?'<button class="button tiny" data-reuse="'+A.escape(t.id)+'">载入配置</button>':'')+
     (t.settings&&t.quality!=='preview'?'<button class="button tiny" data-lower="1" data-reuse="'+A.escape(t.id)+'">降一档重测</button>':'');
    const info=t.settings?' · '+A.escape(tierNames[t.quality])+' · '+A.escape(t.settings.style==='path'?'自设路径':'CAM '+t.settings.cameras.join('/')):'';
    return '<div class="inspector-empty" data-job="'+A.escape(t.id)+'"><div class="recent-top"><b>'+A.escape(t.caption||t.id)+'</b>'+A.pill(st,t.state==='complete'?'good':t.state==='failed'?'warn':'neutral')+
     '</div><p>'+A.escape(t.message||'')+info+'</p><small class="mono muted">'+A.escape(t.id)+'</small><div class="work-actions">'+button+extra+downloads+'</div>'+gallery(A,t)+'</div>'
   }).join('')+'</div>':'<div class="inspector-empty">尚未提交本机渲染作业。</div>';
   for(const btn of el.querySelectorAll('[data-reuse]'))btn.onclick=()=>{
    const t={...tasks.find(q=>q.id===btn.dataset.reuse),lower:!!btn.dataset.lower};
    if(t.case!==sourceMeta?.id){pendingRestore=t;location.hash='#render/'+encodeURIComponent(t.case)}
    else restore(A,t)
   };
   for(const btn of el.querySelectorAll('[data-at]'))btn.onclick=()=>{
    const {at,case:id,branch}=btn.dataset;
    location.hash=isClip(id)?'#render/'+id+'/'+at:'#cases/'+encodeURIComponent(id)+'/'+at+'/branch/'+branch
   };
   el.querySelectorAll('[data-control]').forEach(button=>button.onclick=async()=>{
    button.disabled=true;
    try{
     const r=await A.local('/render/control',{id:button.dataset.id,action:button.dataset.control});
     A.toast(r.message);last='';await jobs(A)
    }catch(error){A.toast(error.message);button.disabled=false}
   })
  }catch(error){
   const el=A.el('render-jobs');if(el)el.innerHTML='<div class="inspector-empty">'+A.escape(error.message)+'</div>'
  }
 }
  return {enter,leave}
})();
// Camera rehearsal always comes from the same authoritative offline frame clock.
// Use one in-flight request per physical frame. Never blend across an action.
function HamiDirector(A,getOptions,source,saveView){
 const g=A.el;
 let clock=null,screen=null,frameIndex=0,sourceId='',viewer=null,layout=null,
     flight=null,ticket=0,playback=0,playing=false,cache=null,drawn=null;
 const human=()=>g('film-slate');
 const say=msg=>{if(human())human().textContent=msg};
 function pause(){
  clearTimeout(playback);playing=false;
  if(g('play-path'))g('play-path').textContent='播放预演'
 }
 function cancel(){
  pause();ticket++;flight?.abort();flight=null;cache=null;clock=null;
  viewer?.close();viewer=null;screen=null;layout=null;drawn=null
 }
 function valid(){return clock&&viewer&&A.page==='render'&&g('studio-canvas')===screen}
 function settings(){
  const cfg=getOptions(),{budgetSeconds,...image}=cfg;
  return JSON.stringify(image)
 }
 function invalidate(){
  if(!clock||settings()===sourceId)return;
  pause();ticket++;flight?.abort();clock=null;
  if(g('rehearsal'))g('rehearsal').hidden=true;
  say('成帧参数已变，请重新预演')
 }
 function timeLine(){
  const row=clock.frames[frameIndex],cfg=getOptions();
  const whole=clock.frames.length,f=row.focus_id,light=row.focus_lit;
  g('film-ruler').value=frameIndex;
  g('film-sample-time').textContent='CAM '+row.camera+'  ·  F'+(frameIndex+1)+' / '+whole+'  ·  '+row.sim_s+' s  ·  镜 '+f+(light?' · 有光':' · 无有效反射');
  g('stage-path-key').innerHTML=HamiOptics.legend(viewer.frame,cfg.rays,cfg.saltPaths);
  if(g('film-target'))g('film-target').textContent=(row.anchor?'定位 '+row.anchor.panel+'  ·  '+A.number(row.anchor.z_m,3)+' m':'无受热点')+
   '  ·  '+cfg.branch+'  ·  垂直视场 '+A.number(row.fov,1)+'°'
 }
 async function show(index){
  if(!valid())return;
  const row=clock.frames[index],cfg=getOptions(),seq=++ticket;
  if(!row)return;
  const id=cfg.case,clip=id.startsWith('V5C-'),
        key=[id,cfg.branch,row.sim_s,row.action].join('/');
  flight?.abort();flight=new AbortController();
  try{
   if(key!==cache?.key){
    const path=(clip?'/clips/':'/cases/')+encodeURIComponent(id)+'/frame?time='+row.sim_s+
      (clip?'':'&side=after&branch='+encodeURIComponent(cfg.branch));
    const data=await A.api(path,{signal:flight.signal});
    if(seq!==ticket||!valid())return;
    if(data.at!==row.sim_s||data.layout!==layout.id||(!clip&&(data.branch!==cfg.branch||data.run!==row.run_id))||
       (clip&&row.sample_seq!==data.seq))throw Error('样本时钟或来源不一致');
    cache={key,f:HamiScene.response(data,layout)}
   }
   if(seq!==ticket||!valid())return;
   const C=HamiScene.core,f=cache.f;
   frameIndex=index;
   viewer.set(f);
   const target=row.anchor&&{az:row.anchor.az_deg,z:row.anchor.z_m};
   const top=cfg.rays.contributors&&target?new Set(C.contributions(f,target).slice(0,12).map(x=>x.i)):null;
   viewer.setOptions({layer:cfg.layer,mirror:row.focus,spot:cfg.receiverCell,rays:cfg.rays,saltPaths:cfg.saltPaths,top});
   viewer.share(C.view(row.eye,row.target,row.fov));drawn=row;
   timeLine()
  }catch(err){
   if(seq!==ticket||err.name==='AbortError')return;
   pause();viewer?.clear();say('无法取得归档帧 · '+err.message)
  }
 }
 async function next(){
  if(!playing||!valid())return;
  const t=performance.now();
  await show(frameIndex+1);
  if(!playing||!valid())return;
  if(frameIndex>=clock.frames.length-1)return pause();
  playback=setTimeout(next,Math.max(4,1000/getOptions().fps-performance.now()+t))
 }
 async function start(){
  const meta=source(),cfg=getOptions(),form=g('render-form');
  if(!meta||meta.id!==cfg.case)return say('请等待归档摘要');
  if(!form.reportValidity())return;
  const id=settings(),button=g('test-camera');
  pause();flight?.abort();
  const seq=++ticket;
  button.disabled=true;say('正在按真实帧时钟逐帧检查相机…');
  try{
   const result=await A.local('/render/preview',{...cfg,mode:'sample',sha:meta.data.sha});
   if(seq!==ticket||A.page!=='render'||form!==g('render-form')||source()!==meta)return;
   if(id!==settings())return say('请求期间参数已变，已丢弃旧预演');
   clock=result;sourceId=id;
   const shots=Object.values(result.composition),bad=shots.flatMap(q=>q.collisions);
   say(result.frames.length+' 帧 · '+result.samples.length+' 张代表帧 · '+(bad.length?'相机碰撞 F'+bad.slice(0,5).join('、')+'，请调整路径':
     '未发现相机穿地或碰撞')+' · 预演逐帧读档，速度受加载影响');
   g('rehearsal').hidden=false;
   screen=g('studio-canvas');
   if(!viewer){
    layout=HamiScene.layout(meta.data.geometry);
    viewer=new HamiScene.Viewer(screen,{dragged:c=>{pause();saveView(c);g('film-target').textContent='手动调整中 · 可加入路径或替换关键点'}});
   }
   const range=g('film-ruler');
   range.max=clock.frames.length-1;range.value=0;
   range.oninput=()=>{pause();void show(+range.value)};
   g('play-path').onclick=async()=>{
    if(!clock)return;
    if(playing)return pause();
    if(frameIndex>=clock.frames.length-1)await show(0);
    playing=true;g('play-path').textContent='暂停';void next()
   };
   g('film-snaps').innerHTML=result.samples.map(q=>'<button type="button" class="button tiny ghost" data-frame="'+q.frame+
     '" title="'+A.escape(q.reason)+'">F'+q.frame+' · '+A.escape(result.frames[q.frame-1].camera)+'</button>').join('');
   for(const b of g('film-snaps').children)b.onclick=()=>{pause();void show(+b.dataset.frame-1)};
   await show(0)
  }catch(err){if(seq===ticket){g('rehearsal').hidden=true;say(err.message)}}
  finally{button.disabled=false}
 }
 return {start,cancel,invalidate,current:()=>viewer?.saved(),camera:()=>drawn}
}
