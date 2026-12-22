'use strict';
// A preview is a frozen sample. Only a new, sealed solver run can replace a playback.
const HamiAfd=(()=>{
 let book=null,epoch=0,poller=0;
 const options=async A=>(book??=await A.api('/afd/options'));
 const keys=['scenario','scope','background','beta','modifier','a','b'];
 const settings=d=>Object.fromEntries(keys.map(k=>[k,d[k]]));
 const scopeName=s=>s==='all_panels'?'全部 16 屏':Array.isArray(s)?s.join(' / '):s;
 const firstPanel=s=>s==='all_panels'?'E1':Array.isArray(s)?s[0]:s;
 const tone=['#79d9fa','#a99bf7','#65dcca','#ffc47c','#ff8e85'];
 const selected=(a,b)=>a===b?' selected':'';
 const num=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—';
 const byId=k=>document.getElementById('afd-'+k);
 function label(cfg){
  return [cfg.scenario,scopeName(cfg.scope),book?.modifiers[cfg.modifier]].filter(Boolean).join(' · ')
 }
 function position(f,k){
  if(!f||!Number.isInteger(k))return {};
  const [height,width]=f.s.grid;
  return {panel:f.s.panels[Math.floor((k%width)*16/width)],u:(Math.floor(k/width)+.5)/height}
 }
 function snapshot(frame){
  if(frame?.source!=='virtual'||frame.quality!=='good'||!frame.current?.afdValid)return {};
  return Object.fromEntries(frame.salt.flatMap(b=>b.panels.map(p=>[p.panel,{
   temperature:(p.inletC+p.outletC)/2,flow:b.flow
  }])));
 }
 async function live(A){
  const frame=A.frame,visual=A.visual,raw=visual?.raw;
  const hit=A.pick?.type==='spot'?position(visual,A.pick.cell):{};
  try{
   const d=await A.api('/days');
   if(!d.defaults)throw Error('正在校验镜单，请稍后再打开');
   const matched=raw?.kind==='forecast'?raw.forecastId===frame?.assessment?.forecastId:
     raw?.kind==='current'&&raw.id===frame?.scene?.id;
   const valid=d.active===frame?.plan?.day&&frame?.quality==='good'&&frame?.source==='virtual';
   const states=!valid?{}:matched?raw.panelState||{}:A.mode==='current'?snapshot(frame):{};
   const name=matched&&raw.kind==='forecast'?'保持镜位预测 +'+raw.offset+' s':'虚拟监视快照';
   const title=Object.keys(states).length?name+' · '+A.clock(matched?raw.simAt:frame.simAt):'在用虚拟计划 · 暂无有效温流快照';
   await open(A,{cfg:settings(d.defaults),title,states,...hit,onApply:cfg=>HamiWorkspaces.planWith(A,cfg)})
  }catch(err){A.toast(err.message)}
 }
 async function fromCase(A,d,f,k){
  if(!d?.run)return;
  const states=f?.raw?.panelState||{},br=d.branches.find(b=>b.code===f?.raw?.branch);
  const title=br?br.label+' · '+num(f.raw.at,2)+' s 归档快照':'独立试算 · 以慢泵云散案例为起点';
  await open(A,{cfg:d.afd,trial:d,title,states,...position(f,k)})
 }
 function conditions(A,target,onSelect){
  target.innerHTML=book.conditions.map((v,i)=>`<button type="button" data-condition="${i}" aria-pressed="false">
   <b>${A.escape(v.title)}</b><span>${A.escape(v.note)}</span></button>`).join('');
  const active=(w,p)=>target.querySelectorAll('button').forEach(b=>{
   const c=book.conditions[+b.dataset.condition];
   b.setAttribute('aria-pressed',String(w===c.weather&&p===c.pump))
  });
  target.querySelectorAll('button').forEach(b=>b.onclick=()=>{
   const c=book.conditions[+b.dataset.condition];onSelect(c);active(c.weather,c.pump)
  });
  return active
 }
 function choice(id,caption,items,value){
  return `<label>${caption}<select class="select" id="afd-${id}">${Object.entries(items).map(([v,l])=>
   `<option value="${v}"${selected(v,value)}>${l}</option>`).join('')}</select></label>`
 }
 function input(id,caption,value,min,max,step='any'){
  return `<label>${caption}<input class="input" type="number" required id="afd-${id}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`
 }
 function template(A,ctx){
  const c=ctx.cfg,op=ctx.trial?.operation,[level,profile]=c.scenario.split('-'),e=A.escape;
  const levels=Object.fromEntries(Object.entries(book.levels).map(([k,v])=>[k,k+' '+book.labels[k]+' · '+v]));
  const shapes=Object.fromEntries(Object.entries(book.profiles).map(([k,v])=>[k,k+' · '+v]));
  const backgrounds=Object.fromEntries(Object.keys(levels).flatMap(s=>Object.keys(shapes).map(p=>[s+'-'+p,s+'-'+p+' · '+book.levels[s]+' / '+book.profiles[p]])));
  const panels=Object.fromEntries(book.panels.map(p=>[p,p])),hasState=Object.keys(ctx.states||{}).length>0;
  const state=hasState?{frame:'当前帧温流',base:'仅基础曲线',manual:'手动试算'}:{base:'仅基础曲线',manual:'手动试算'};
  const scope=c.scope==='all_panels'?'all_panels':Array.isArray(c.scope)?'custom':c.scope;
  return `<div class="afd-head">
   <div class="afd-title"><span class="card-symbol">${A.icon('activity')}</span><div><h2 id="afd-title">AFD 曲线设置</h2>
   <p>${e(ctx.title)} · 来源 ${e(c.scenario)}</p></div></div>
   <div class="work-actions">${op?'<button class="button afd-entry" id="afd-jump" type="button">天气与泵响应 ↓</button>':''}<span class="afd-research">模拟限值 · 未经厂方核准</span>
    <button type="button" class="icon-button" aria-label="关闭 AFD 设置" id="afd-close">${A.icon('x')}</button></div>
  </div>
  <form id="afd-form">
   <div class="afd-body">
    <div class="afd-section-title"><b>常用限值工况</b><span id="afd-example-note">仅改变曲线与修正方式，天气和泵响应独立选择</span></div>
    <div class="afd-examples">${book.examples.map((v,i)=>`<button type="button" data-example="${i}" title="${e(v.note)}" aria-pressed="false">
     <b>${e(v.title)}</b><span>${e(v.scenario)} · ${e(book.modifiers[v.modifier])}</span></button>`).join('')}</div>
    <div class="afd-grid">
     <section class="afd-setup">
      <div class="afd-section-title"><b>限值参数</b><button id="afd-reset" class="text-button accent" type="button">恢复来源设置</button></div>
      <div class="afd-inputs">
       ${choice('level','平均 AFD · kW/m²',levels,level)}${choice('profile','高度分布',shapes,profile)}
       ${choice('scope','作用管屏',{E1:'仅 E1',all_panels:'全部 16 屏',custom:'自选多屏',...Object.fromEntries(book.panels.slice(1).map(p=>[p,'仅 '+p]))},scope)}
       ${choice('modifier','状态修正',book.modifiers,c.modifier)}
      </div>
      <div class="afd-scope" id="afd-selection" hidden>${book.panels.map(p=>`<label><input type="checkbox" value="${p}" ${(c.scope==='all_panels'||[c.scope].flat().includes(p))?'checked':''}>${p}</label>`).join('')}</div>
      <label class="afd-range" id="afd-beta-row"><span>曲线幅度 β <b id="afd-beta-label"></b></span>
       <input id="afd-beta" type="range" min="0" max=".2" step=".005" value="${c.beta}"></label>
      <details id="afd-params"><summary>背景曲线与温流系数</summary>
       ${choice('background','其余管屏的固定背景',backgrounds,c.background)}
       <div class="afd-inputs">${input('a','温度系数 a',c.a,0,.9999)}${input('b','流量系数 b',c.b,0,.9999)}</div>
       <small>背景曲线沿用预设幅度。温度和流量系数只在对应修正启用时生效。</small>
      </details>
      <div class="afd-section-title afd-divider"><b>预览取样</b><span id="afd-path"></span></div>
      <div class="afd-inputs">${choice('panel','查看管屏',panels,ctx.panel||firstPanel(c.scope))}${choice('state','温流来源',state,hasState?'frame':'base')}</div>
      <div class="afd-inputs" id="afd-manual" hidden>${input('temp','屏内均温 · ℃',450,290,565)}${input('flow','分路流量 · kg/s',350,106.7,426.8)}</div>
      <p class="afd-detail" id="afd-state-note"></p>
     </section>
     <section class="afd-preview">
      <div class="afd-plot-head"><strong id="afd-plot-title">入射允许热流</strong>
       <div class="seg" id="afd-views">${[['limits','限值线'],['profiles','对比形状'],['levels','对比档位']].map(([k,v])=>`<button type="button" data-view="${k}" aria-pressed="${k==='limits'}">${v}</button>`).join('')}</div>
      </div>
      <div class="afd-chart" id="afd-chart" aria-label="允许入射热流密度随管屏相对高度的变化" role="img"></div>
      <div class="afd-key" id="afd-key"></div>
      <label class="afd-range afd-height"><span>相对高度 <b id="afd-height-label"></b></span><input id="afd-height" type="range" min="0" max="1" step="any" value="${ctx.u??.5}"></label>
      <div id="afd-readings" class="afd-readings" aria-live="polite"></div>
      <p class="afd-detail" id="afd-factor"></p>
     </section>
    </div>
    ${op?`<section class="afd-operation">
     <div class="afd-section-title"><b>试算工作情况</b><span>按晴空初态重算 · 标准 E1 双点 / 16 屏复核</span></div>
     <div id="afd-conditions" class="afd-conditions"></div>
     <div class="afd-inputs">${choice('weather','天气',book.weather,op.weather)}${choice('pump','泵响应',book.pumps,op.pump)}
      ${input('dni','晴空 DNI · W/m²',op.dni,1,1500)}
      ${input('flow-a','A 路初始 · kg/s',op.flow[0],.1,426.8)}${input('flow-b','B 路初始 · kg/s',op.flow[1],.1,426.8)}</div>
     <p class="afd-detail">继承 ${e(ctx.trial.time.slice(0,16).replace('T',' '))} 北京时间 · 每屏盐量 ${e(op.inventory)} kg · 动作延迟 ${e(op.delay)} s · 步长 ${e(op.dt)} s${op.early?' · 提前云散 '+op.early+' s':''}${op.guard_inventory?' · 多档库存校核':''}。仅模拟端点切换，不复现分批或连续运动。</p>
    </section>`:''}
   </div>
   <div class="afd-footer">
    <div class="afd-status" role="status" id="afd-status"></div>
    <div class="work-actions"><button type="button" class="button ghost" id="afd-export" disabled>${A.icon('download')}曲线 CSV</button>
     <button class="button primary" id="afd-apply" disabled>${A.icon(op?'play':'calendar')}${op?'重算独立案例':ctx.day?'应用到新计划':'带入新日计划'}</button>
     <a class="button primary" id="afd-result" hidden>查看新回放 ${A.icon('arrow-right')}</a></div>
   </div>
  </form>`
 }
 function draw(A,data,view){
  const c=data.curve,p=data.sample;
  const series=view==='limits'?[
   ['AFD',c.L,'#65e0c6',''],['复核线',c.check,'#ffc47e','6 4'],['求解线',c.work,'#8caff8','3 4']
  ]:Object.entries(view==='profiles'?book.profiles:book.levels).map(([k,v],i)=>[
    k+(view==='profiles'?' '+v:' · '+v),data.curves[k],tone[i],''
  ]);
  if(view==='limits'&&Math.abs(data.factor-1)>1e-7)series.push(['基础 AFD',data.base.L,'#91a5b6','2 4']);
  const values=series.flatMap(s=>s[1]),lo=Math.min(...values),hi=Math.max(...values);
  const step=Math.max(5,Math.ceil((hi-lo)/4/5)*5),min=Math.max(0,Math.floor((lo-step*.45)/5)*5),max=min+step*5;
  const left=53,right=576,top=27,bottom=226,x=u=>left+(right-left)*u,y=v=>bottom-(bottom-top)*(v-min)/(max-min);
  let svg=`<svg viewBox="0 0 592 258" aria-hidden="true"><text x="8" y="13">kW/m²</text>`;
  for(let i=0;i<=5;i++){
   const v=min+step*i,z=y(v),a=x(i/5);
   svg+=`<path d="M${left} ${z}H${right} M${a} ${top}V${bottom}" class="grid"/>
    <text x="${left-8}" y="${z+4}" text-anchor="end">${v}</text>
    <text x="${a}" y="249" text-anchor="${i===0?'start':i===5?'end':'middle'}">${i===0?'屏底 0%':i===5?'100% 屏顶':i*20+'%'}</text>`
  }
  const poly=arr=>arr.map((v,i)=>num(x(c.u[i]),1)+','+num(y(v),2)).join(' ');
  if(view==='limits')svg+=`<polygon points="${poly(c.L)} ${poly(c.check).split(' ').reverse().join(' ')}" fill="#64dfca11"/>`;
  for(const [name,array,color,dash] of series){
   const emphasis=view==='limits'?name==='AFD':data.scenario.code.split('-').includes(name.split(' ')[0]);
   svg+=`<polyline points="${poly(array)}" fill="none" stroke="${color}" stroke-width="${emphasis?2.8:1.6}" stroke-dasharray="${dash}" opacity="${emphasis||view==='limits'?1:.78}"/>`
  }
  svg+=`<path d="M${x(p.u)} ${top}V${bottom}" stroke="#cfe2f299" stroke-dasharray="4 3"/>
    <circle cx="${x(p.u)}" cy="${y(p.limit)}" r="4.8" fill="#68e4cb" stroke="#193d44" stroke-width="2"/></svg>`;
  byId('chart').innerHTML=svg;
  byId('key').innerHTML=series.map(([name,a,color,dash])=>`<span><i style="--key:${color};border-top-style:${dash?'dashed':'solid'}"></i>${A.escape(name)}</span>`).join('');
  byId('readings').innerHTML=[['允许 AFD',p.limit],['复核线 '+num(data.check*100,0)+'%',p.check],['求解线 '+num(data.work*100,1)+'%',p.work]].map(([name,v])=>
   `<div><span>${name}</span><b>${A.number(v,2)}</b><small> kW/m²</small></div>`).join('');
 }
 function download(data){
  const p=data.scenario.config,header='scenario,scenario_id,panel,u,base_kw_m2,afd_kw_m2,check_kw_m2,work_kw_m2,modifier,mean_c,flow_kg_s,factor,source';
  const csv=[header,...data.curve.u.map((u,i)=>[data.scenario.code,data.scenario.id,data.panel,u,data.base.L[i],
   data.curve.L[i],data.curve.check[i],data.curve.work[i],p.state_modifier,data.state?.temperature,data.state?.flow,data.factor,
   data.local?'synthetic':'background/'+p.background].join(','))].join('\r\n');
  const url=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
  const link=document.createElement('a');link.href=url;link.download=`AFD-${data.scenario.code}-${data.panel}-${data.scenario.id}.csv`;
  link.click();setTimeout(()=>URL.revokeObjectURL(url),2000)
 }
 async function open(A,ctx){
  const dialog=byId('dialog'),session=++epoch,active=()=>epoch===session&&dialog.open;
  clearTimeout(poller);
  dialog.innerHTML='<div class="inspector-empty">正在读取模拟限值库…</div>';
  if(!dialog.open)dialog.showModal();
  try{await options(A)}catch(err){dialog.close();A.toast(err.message);return}
  if(!active())return;
  dialog.innerHTML=template(A,ctx);
  const form=byId('form'),status=byId('status'),apply=byId('apply'),file=byId('export'),result=byId('result');
  let generation=0,timer=0,view='limits',latest=null,submitted=false,custom=false;
  const value=id=>byId(id).value;
  const show=(msg,bad=false)=>{status.textContent=msg;status.classList.toggle('bad',bad)};
  const cfg=()=>({
   scenario:value('level')+'-'+value('profile'),
   scope:value('scope')==='custom'?Array.from(byId('selection').querySelectorAll('input:checked'),v=>v.value):value('scope'),
   background:value('background'),modifier:value('modifier'),beta:+value('beta'),a:+value('a'),b:+value('b')
  });
  const currentView=()=>{
   dialog.querySelectorAll('[data-view]').forEach(b=>{
    b.disabled=!!latest&&!latest.local&&b.dataset.view!=='limits';
    b.setAttribute('aria-pressed',String(view===b.dataset.view))
   });
   if(latest)draw(A,latest,view)
  };
  function updateUI(c){
   const panel=value('panel'),scope=[c.scope].flat(),state=value('state'),local=c.scope==='all_panels'||scope.includes(panel);
   const context=ctx.states?.[panel],path=Object.entries(book.paths).find(([,arr])=>arr.includes(panel));
   byId('path').textContent=path?path[0]+' 路 · 第 '+(path[1].indexOf(panel)+1)+' 屏':'';
   byId('selection').hidden=value('scope')!=='custom';
   byId('background').disabled=c.scope==='all_panels';
   byId('beta').disabled=value('profile')==='P0';
   byId('beta-label').textContent=byId('beta').disabled?'恒定曲线不使用':num(c.beta,3);
   byId('height-label').textContent=num(+value('height')*100,2)+'%';
   byId('manual').hidden=state!=='manual';
   for(const k of ['temp','flow'])byId(k).disabled=state!=='manual';
   const d=book.domain;
   byId('state-note').textContent=state==='manual'?'有效域 '+d.t_min+'–'+d.t_max+' ℃，'+num(d.flow_ref*d.r_min,1)+'–'+d.flow_ref+' kg/s。手动值仅用于预览。':
    state==='frame'&&context?'屏均温 '+num(context.temperature)+' ℃ · '+path[0]+' 路 '+num(context.flow)+' kg/s。采用本屏入口与出口的均值。':
    '基础曲线未叠加温流修正。可切换手动试算。';
   byId('plot-title').textContent=panel+' · '+(local?c.scenario:'背景 '+c.background);
   let explain='';
   dialog.querySelectorAll('[data-example]').forEach(b=>{
    const p=book.examples[+b.dataset.example],on=p.scenario===c.scenario&&p.modifier===c.modifier&&c.beta===.1&&c.a===.1&&c.b===.1;
    b.setAttribute('aria-pressed',String(on));if(on)explain=p.note
   });
   byId('example-note').textContent=explain||'自定义组合 · 天气和泵响应独立选择';
  }
  function fail(msg){
   latest=null;file.disabled=apply.disabled=true;
   byId('chart').innerHTML='<div class="afd-unavailable">'+A.escape(msg)+'</div>';
   byId('key').replaceChildren();byId('readings').replaceChildren();byId('factor').textContent='';
   show(msg,true)
  }
  function refresh(immediate=false){
   const tick=++generation;
   clearTimeout(timer);latest=null;apply.disabled=file.disabled=true;
   const c=cfg(),panel=value('panel'),mode=value('state');
   updateUI(c);
   if(![c.scope].flat().length)return fail('请至少选择一块作用管屏');
   if(!form.checkValidity())return fail('输入不在有效范围内，请检查温流、系数和工况参数');
   const req={cfg:c,panel,u:+value('height')};
   if(mode==='frame'){
    req.state=ctx.states?.[panel];if(!req.state)return fail('该帧没有有效温流，请切换到基础曲线')
   }else if(mode==='manual')req.state={temperature:+value('temp'),flow:+value('flow')};
   show('正在使用光热模型计算限值…');
   timer=setTimeout(async()=>{
    try{
     const data=await A.local('/afd/preview',req);
     if(!active()||tick!==generation)return;
     latest=data;if(!data.local)view='limits';currentView();
     const detail=data.local?(data.curve.base_only?'基础曲线 · 未修正':c.modifier==='off_fixed'?'固定限值 · 不随温流变化':book.modifiers[c.modifier]+' × '+num(data.factor,4)):
      '该屏不在作用范围内，使用固定背景 '+c.background;
     byId('factor').textContent=detail+' · 全高范围 '+num(data.curve.minimum,1)+'–'+num(data.curve.maximum,1)+' kW/m²';
     file.disabled=false;apply.disabled=submitted;
     if(!submitted)show(ctx.trial?'仅预览。重算会生成新案例，原回放和运行监视保持不变。':
      ctx.day?'仅修改待提交的日计划。手动试算温流不写入计划。':'带入后需另行计算、复核并启用新日计划。')
    }catch(err){if(active()&&tick===generation)fail(err.message)}
   },immediate?0:65)
  }
  byId('close').onclick=()=>dialog.close();
  byId('reset').onclick=()=>open(A,ctx);
  dialog.onclose=()=>{clearTimeout(timer);clearTimeout(poller);epoch++};
  result.onclick=()=>dialog.close();
  dialog.querySelectorAll('[data-example]').forEach(b=>b.onclick=()=>{
   const p=book.examples[+b.dataset.example];
   [byId('level').value,byId('profile').value]=p.scenario.split('-');
   byId('modifier').value=p.modifier;byId('beta').value=byId('a').value=byId('b').value=.1;
   const s=cfg().scope;
   if(s!=='all_panels'&&[s].flat().length&&![s].flat().includes(value('panel')))byId('panel').value=firstPanel(s);
   refresh(true)
  });
  dialog.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{view=b.dataset.view;currentView()});
  const chart=byId('chart');
  function track(ev){
   if(submitted)return;
   const svg=chart.querySelector('svg');if(!svg)return;
   const pos=svg.createSVGPoint();pos.x=ev.clientX;pos.y=ev.clientY;
   byId('height').value=Math.min(1,Math.max(0,(pos.matrixTransform(svg.getScreenCTM().inverse()).x-53)/523));
   refresh()
  }
  chart.onpointerdown=ev=>{chart.setPointerCapture(ev.pointerId);track(ev)};
  chart.onpointermove=ev=>{if(chart.hasPointerCapture(ev.pointerId))track(ev)};
  file.onclick=()=>{if(latest)download(latest)};
  let match=null;
  if(ctx.trial){
   byId('jump').onclick=()=>byId('conditions').closest('section').scrollIntoView({block:'end'});
   match=conditions(A,byId('conditions'),v=>{
    byId('weather').value=v.weather;byId('pump').value=v.pump;refresh(true)
   });
   match(value('weather'),value('pump'))
  }
  form.oninput=ev=>{
   if(submitted)return;
   if(ev.target===byId('scope')){
    const s=value('scope');
    if(s!=='custom'&&s!=='all_panels')byId('panel').value=s;
   }else if(ev.target.closest('#afd-selection')&&ev.target.checked)byId('panel').value=ev.target.value;
   if(ev.target===byId('state')&&value('state')==='manual'&&!custom){
    const v=ctx.states?.[value('panel')];
    if(v){byId('temp').value=num(v.temperature);byId('flow').value=num(v.flow)}
   }
   if(ev.target.closest('#afd-manual'))custom=true;
   if(ctx.trial)match(value('weather'),value('pump'));
   refresh()
  };
  const freeze=yes=>{
   submitted=yes;apply.disabled=yes;
   form.querySelectorAll('.afd-body button,.afd-body input,.afd-body select').forEach(node=>node.disabled=yes);
   if(!yes){updateUI(cfg());currentView()}
  };
  async function monitor(id){
   if(!active())return;
   try{
    const row=(await A.api('/afd/jobs')).items.find(x=>x.id===id);
    if(!active())return;
    if(!row){show('请到案例中心核对试算记录。',true);return}
    if(row.state==='complete'){
     result.href='#cases/'+id;result.hidden=false;apply.hidden=true;
     show('已归档 · 动态 APS '+(row.passed?'通过模型复核':'未通过模型复核')+' · 耗时 '+num(row.elapsed,1)+' s',!row.passed);
     return
    }
    if(row.state==='failed'){freeze(false);show(row.message,true);return}
    show(row.message+' · 可关闭面板，稍后在案例中心查看')
   }catch(err){if(active())show('正在重新连接试算任务…',true)}
   if(active())poller=setTimeout(()=>monitor(id),1200)
  }
  form.onsubmit=async ev=>{
   ev.preventDefault();
   if(!latest||submitted)return;
   const current=cfg();
   if(!ctx.trial){dialog.close();ctx.onApply(current);return}
   const body={case:ctx.trial.case,sha:ctx.trial.sha,cfg:current,weather:value('weather'),pump:value('pump'),
     dni:+value('dni'),flow:[+value('flow-a'),+value('flow-b')]};
   freeze(true);show('正在提交独立试算…');
   try{
    const job=await A.local('/afd/jobs',body);A.el('trial-records')?.dispatchEvent(new Event('change'));if(!active())return;
    show(job.message);void monitor(job.id)
   }catch(err){if(active()){freeze(false);show(err.message,true)}}
  };
  refresh(true)
 }
 return {options,settings,scopeName,label,live,open,fromCase,conditions}
})();
