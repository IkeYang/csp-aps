'use strict';
const HamiRender=(()=>{
 const tierNames={preview:'720p 预览',report:'1080p 工程汇报',exhibit:'4K 展映'};
 const widths={preview:1280,report:1920,exhibit:3840};
 let cases=null,films=null,clips=null,tasks=[],selection=null,jobsTimer=null,saved=[],jobTicket=0,sourceMeta=null;
 let clipViewer=null,clipTicket=0,previewTimer=null,clipDni=null;
 const cameraNames=['高空镜场','低空穿行','绕塔运镜','沿光路进塔','塔顶近景','跟随云影','镜组跟踪','管屏特写'];
 async function enter(A){
  leave();
  const page=A.el('render-page');
  page.innerHTML=A.heading('BLENDER STUDIO','渲染中心','从虚拟值班记录或已封存案例生成影片，离线渲染与后台监视独立运行。','<a class="button ghost" href="#monitor">返回当前监视</a>')+
    '<div id="studio-body" class="work-stack"><div class="inspector-empty">正在读取封存记录和已有成片。</div></div>';
  const wanted=location.hash.split('/')[1]||'';
  try{
   [cases,films,clips]=await Promise.all([A.api('/cases'),A.api('/render/archive'),A.api('/clips').catch(()=>null)]);
   if(A.page!=='render')return;
   selection=choices().find(d=>d.id===wanted);
   if(!selection&&(wanted.startsWith('AFD-')||wanted.startsWith('SIM-'))){
    const d=await A.api('/cases/'+encodeURIComponent(wanted));
    if(d.case!==wanted||!d.lesson)throw Error('所选试算未完成封存');
    cases.trials.push(d.lesson);selection=d.lesson
   }
   selection=selection||cases.cases.find(d=>d.id==='B');
   studio(A);await jobs(A);
   jobsTimer=setInterval(()=>{if(A.page!=='render'){leave();return}void jobs(A);void refreshWindow(A)},2500);
  }catch(err){if(A.el('studio-body'))A.el('studio-body').innerHTML='<div class="inspector-empty">'+A.escape(err.message)+'</div>'}
 }
 function leave(){
  if(jobsTimer){clearInterval(jobsTimer);jobsTimer=null}
  stopPreview();jobTicket++;sourceMeta=null;last='';
 }
 function stopPreview(){
  clipDni?.destroy();clipDni=null;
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
  const pane=A.el('studio-body'),sources=choices();
  pane.innerHTML='<div class="work-grid"><div class="work-stack">'+
    (clips?A.card('封存虚拟实时片段','从后台最近约 6 分钟内选择连续的 1 至 60 秒','activity',
     '<div class="work-body"><form id="capture-form"><div class="capture-window muted" id="capture-window"></div>'+
     '<div class="form-grid"><label>片段时长（秒）<input class="input" name="duration" type="number" value="30" min="1" max="60"></label>'+
     '<label>结束点距最新采样（秒）<input class="input" name="back" type="number" value="0" min="0" max="359"></label></div>'+
     '<div class="work-actions"><button type="submit" class="button">'+A.icon('film')+'封存并预览</button></div></form></div>'):'')+
    A.card('新建 Blender 任务','先实测代表性样帧，再确认预计工期','film','<div class="work-body"><form id="render-form"><div class="form-grid">'+
     '<label>封存来源<select class="select" id="render-case" name="case">'+sources.map(d=>'<option value="'+d.id+'" '+(d.id===selection.id?'selected':'')+'>'+A.escape(d.title)+'</option>').join('')+'</select></label>'+
     '<label>策略分支<select class="select" name="branch" id="render-branch"><option value="aps">动态 APS</option><option value="hold">保持原镜单</option><option value="conservative">模拟保守撤镜</option></select></label>'+
     '<label>质量档位<select class="select" name="quality" id="render-quality">'+Object.entries(tierNames).map(([v,n])=>'<option value="'+v+'">'+n+'</option>').join('')+'</select></label>'+
     '<label>片长（秒）<input class="input" type="number" name="duration" min="1" max="90" value="8"></label>'+
     '<label>帧率<select class="select" name="fps"><option>12</option><option selected>24</option><option>30</option></select></label>'+
     '<label>播放速度（倍）<input type="number" class="input" name="speed" min=".1" max="100" step=".1" value="8"></label>'+
     '<label>归档内起始秒<input type="number" class="input" name="start" min="0" max="360" step=".25" value="70"></label>'+
     '<label>摄像机模式<select name="style" class="select" id="render-style"><option value="custom">使用预设运镜</option><option value="path">使用保存机位</option></select></label></div>'+
     '<div id="preset-cameras" class="form-grid">'+cameraNames.map((v,j)=>'<label style="display:flex;align-items:center;gap:6px"><input type="checkbox" name="camera" value="'+(1+j)+'" '+([0,3,4].includes(j)?'checked':'')+'><span>'+A.escape(v)+'</span></label>').join('')+'</div>'+
     '<div class="work-actions"><button type="button" class="button ghost" id="keep-camera">加入当前观察机位</button><button type="button" class="button ghost" id="reset-cameras">清除已保存机位</button><span class="muted" id="camera-count"></span></div>'+
     '<div class="inspector-empty" id="render-budget" aria-live="polite">等待封存来源校验。</div><div class="work-actions">'+
     '<button type="submit" class="button" name="mode" value="sample" disabled>实测样帧</button><button type="submit" class="button primary" name="mode" value="film" disabled>提交离线渲染</button></div></form></div>')+
    A.card('本机任务','样帧、计算预算、完成记录与下载','activity','<div class="work-body" id="render-jobs"><span class="muted">等待渲染服务</span></div>')+
    '</div><div class="work-stack"><div id="capture-preview" hidden></div>'+A.card('已封存 Blender 成片','影片绑定原记录及逐帧时钟','film','<div class="work-body videos" id="archive-films"></div>')+
    A.card('资源使用','Blender 与值班监视隔离','settings','<div class="work-body"><p>渲染由独立本机作业执行，优先保护监视采样和研判。可用显卡和主机内存根据运行环境检测。GPU 不可用时使用限额 CPU。</p><p>管屏热流、镜单、动作时标与选中的封存算例共用同一来源。楼体、云高及地貌细节为可视化表达。</p></div>')+
    '</div></div>';
  const form=A.el('render-form'),g=id=>A.el(id),config=()=>{
   const f=new FormData(form),quality=f.get('quality');
   return {case:f.get('case'),quality,branch:f.get('branch'),duration:+f.get('duration'),fps:+f.get('fps'),
    speed:+f.get('speed'),start:+f.get('start'),style:f.get('style'),cameras:f.getAll('camera'),path:saved.slice()}
  };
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
   const cc=clipViewer?.saved()||A.savedCamera||A.viewer?.saved();
   if(cc?.orthographic){A.toast('Blender 路径使用透视机位，请先选择全场航拍或自由视角');return}
   if(!cc){A.toast('先在运行监视里调整一个自由机位，或在这里打开片段预览');return}
   if(saved.length>=16){A.toast('已保存 16 个机位');return}
   saved.push({to:[...cc.to],radius:cc.radius,yaw:cc.yaw,pitch:cc.pitch,fov:cc.fov});
   g('camera-count').textContent='已保存 '+saved.length+' 个机位';A.toast('机位已加入路径');estimate(A,config())
  });
  g('reset-cameras').addEventListener('click',()=>{saved=[];g('camera-count').textContent='没有保存机位';estimate(A,config())});
  g('camera-count').textContent=saved.length?'已保存 '+saved.length+' 个机位':'没有保存机位';
  form.addEventListener('submit',async ev=>{
   ev.preventDefault();const btn=ev.submitter,z=config();
   btn.disabled=true;
   try{
    if(!sourceMeta||sourceMeta.id!==z.case)throw Error('等待选中归档的摘要校验');
    z.sha=sourceMeta.data.sha;
    if(z.start+z.duration*z.speed>sourceMeta.data.end+.001)throw Error('片长与播放速度会超出归档窗口。请减小起始秒、片长或播放速度。');
    const result=await A.local('/render/jobs',{...z,mode:btn.value});
    A.toast(result.message||'作业已提交');await jobs(A)
   }catch(err){A.toast(err.message)}finally{btn.disabled=false;estimate(A,readForm(form))}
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
   submit.forEach(b=>b.disabled=false);estimate(A,readForm(form));
   if(isClip(course.id))preview(A,d);
  }catch(err){A.toast(err.message)}
 }
 function readForm(form){
  const d=new FormData(form);
  return {case:d.get('case'),quality:d.get('quality'),branch:d.get('branch'),duration:+d.get('duration'),
   fps:+d.get('fps'),speed:+d.get('speed'),start:+d.get('start'),style:d.get('style'),
   cameras:d.getAll('camera'),path:saved.slice()}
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
  void display(0)
 }
 function matchingBudget(z){
  const archive=sourceMeta?.id===z.case?sourceMeta.data:null;
  if(!archive)return null;
  const samePath=(a,b)=>a.length===b.length&&a.every((p,i)=>['pitch','yaw','fov','radius'].every(k=>p[k]===b[i][k])&&p.to.every((v,j)=>v===b[i].to[j]));
  return tasks.find(t=>{
   const k=t.settings;
   return t.mode==='sample'&&t.state==='complete'&&t.case===z.case&&t.quality===z.quality&&t.branch===z.branch&&t.style===z.style&&
    k?.sha===archive.sha&&k.visual_terrain_sha===(archive.geometry.farTerrain?.sha||null)&&
    ['fps','speed','start','duration'].every(v=>k[v]===z[v])&&
    (z.style==='custom'?k.cameras.join(',')===z.cameras.join(','):samePath(k.path,z.path))
  })?.budget;
 }
 function estimate(A,z){
  const area=A.el('render-budget');if(!area)return;
  const work=matchingBudget(z);
  const film=A.el('render-form')?.querySelector('[value="film"]');
  if(film)film.disabled=!work?.p50;
  if(work?.p50){
   const frames=z.fps*z.duration,seconds=frames*work.p50/(work.workers||1);
   area.textContent=widths[z.quality]+' px 宽 · 样帧中位 '+A.number(work.p50,2)+' 秒 · 预计纯渲染 '+A.number(seconds/60,1)+' 分钟。另计构建、排队与编码。';
  }else area.textContent=widths[z.quality]+' px 宽 · '+z.fps*z.duration+' 帧。先实测本组机位和时间设置，完成后开放成片渲染。';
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
    link.href='#cases/'+encodeURIComponent(job.case)+'/'+clock[i];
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
   const match=local.groundDni&&policy==='aps'&&!isClip(local.case)&&local.assets.includes('frames.csv');
   const label=chosen.branches.find(b=>b.code===policy)?.label||policy;
   el.innerHTML='<p>'+A.escape(local.caption)+' · '+A.escape(label)+' · '+A.escape(tierNames[local.quality])+(local.groundDni?' · 含地面 DNI 分布':'')+'</p><video controls playsinline preload="metadata" poster="'+url+'storyboard.jpg" src="'+url+'engineering.mp4"></video>'+
    (match?'<div class="film-clock"><span>核对影片帧时钟</span><a class="text-button accent" hidden>回放此刻的镜场与 DNI '+A.icon('arrow-right')+'</a></div>':'')+
    '<div class="work-actions"><a class="button ghost" href="'+url+'engineering.mp4" download>工程版 MP4</a><a class="button ghost" href="'+url+'show.mp4">'+A.icon('film')+'纯展示版</a><a class="button ghost" href="'+url+'editable.blend">'+A.icon('download')+'可编辑场景</a><a class="button ghost" href="'+url+'frames.csv">帧时钟 CSV</a></div>';
   if(match)void bindFilmClock(A,el,local,chosen,url);
   return
  }
  if(!f){el.innerHTML='<div class="inspector-empty">当前策略尚无匹配的影片，可先运行代表性样帧。</div>';return}
  const url='/api/v5/render/archive/'+f.run+'/'+f.id+'/';
  el.innerHTML='<p>'+A.escape(f.title)+' · '+A.escape(f.cfg.branch)+' · '+A.number(f.cfg.width)+' px</p><video controls playsinline preload="metadata" poster="'+url+'storyboard.jpg" src="'+url+'engineering.mp4"></video>'+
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
   el.innerHTML=tasks.length?'<div class="work-stack">'+tasks.slice(0,8).map(t=>{
    const st=({queued:'排队',running:'渲染中',complete:'完成',failed:'失败',paused:'暂停',pausing:'暂停中'})[t.state]||t.state;
    const downloads=(t.assets||[]).map(name=>'<a class="button tiny ghost" href="/api/v5/render/jobs/'+t.id+'/'+name+'">'+A.escape(({ 'engineering.mp4':'工程影片','show.mp4':'纯展示影片','preview.png':'首张样帧','editable.blend':'可编辑场景','frames.csv':'帧时钟'})[name]||name)+'</a>').join('');
    const control=t.state==='paused'?'resume':t.state==='queued'||t.state==='running'&&t.phase!=='encoding'?'pause':null;
    const button=control?'<button class="button tiny" data-control="'+control+'" data-id="'+A.escape(t.id)+'">'+(control==='resume'?'继续渲染':'暂停')+'</button>':'';
    const info=t.settings?' · '+A.escape(tierNames[t.quality])+' · '+A.escape(t.settings.style==='path'?'自设路径':'CAM '+t.settings.cameras.join('/')):'';
    return '<div class="inspector-empty" data-job="'+A.escape(t.id)+'"><div class="recent-top"><b>'+A.escape(t.caption||t.id)+'</b>'+A.pill(st,t.state==='complete'?'good':t.state==='failed'?'warn':'neutral')+
     '</div><p>'+A.escape(t.message||'')+info+'</p><small class="mono muted">'+A.escape(t.id)+'</small><div class="work-actions">'+button+downloads+'</div></div>'
   }).join('')+'</div>':'<div class="inspector-empty">尚未提交本机渲染作业。</div>';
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
