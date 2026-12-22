'use strict';
const HamiEvidence=(()=>{
 function welcome(A,help){
  let seen=false;
  try{seen=localStorage.getItem('aps-tour-1')==='done'}catch{}
  if(seen)return;
  const bar=document.createElement('section');
  bar.className='card first-steps';
  bar.innerHTML=`<div><h2>从一个风险格开始</h2><p>先看复核余量，再定位受热位置与贡献镜，最后对照云散时的两路温升。</p></div>
   <div class="work-actions"><button class="button" id="take-tour">读数与操作</button><a class="button primary" href="#cases/B/112">打开云散讲解</a><button class="text-button" id="skip-tour">跳过引导</button></div>`;
  A.el('monitor-page').append(bar);
  A.el('take-tour').onclick=help;
  A.el('skip-tour').onclick=()=>{bar.remove();try{localStorage.setItem('aps-tour-1','done')}catch{}};
  A.el('help-button').title='上手指南 · 复核余量、FD、AFD 和 DNI';
  A.el('help-button').classList.add('unread');
  A.el('help-button').addEventListener('click',()=>A.el('help-button').classList.remove('unread'),{once:true});
 }
 let ticket=0,timer=0;
 const nameOf={research:'研究假设',candidate:'候选',conflict:'冲突',missing:'缺失',expired:'过期',sample:'合成示例',calibrated:'已校准',approved:'已核准',design:'设计值'};
 const display=x=>x==null?'—':Array.isArray(x)?x.map(display).join(' / '):typeof x==='object'?Object.entries(x).map(([k,v])=>k+' '+display(v)).join('，'):String(x);
 const table=(headers,rows)=>`<div class="table-scroll"><table><thead><tr>${headers.map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>
  ${rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
 const state=(A,v)=>A.pill(nameOf[v]||v||'待确认',['conflict','missing','expired'].includes(v)?'warn':v==='approved'?'good':'neutral');
 function route(name,A){
  const revision=++ticket;
  clearTimeout(timer);
  const study=name==='day'&&location.hash==='#day/study';
  if(!study&&!(name==='config'&&location.hash==='#config/evidence'))return false;
  const target=A.el(name+'-page'),mark=location.hash;
  const active=()=>mark===location.hash&&ticket===revision&&A.page===name;
  target.innerHTML=A.heading('APS',study?'同工况复算':'工程依据与缺口',study?
   '镜位、气象与盐路条件冻结，逐组检查两路出口和全场局部余量。':'对照输入版本、单位、适用范围和缺失资料。现场核准状态与本机试验结果分开记录。',
   `<a class="button" href="#${name}">返回${study?'日运行计划':'工程配置'}</a><a class="button" href="#monitor">运行监视</a>`)+
   '<div id="evidence-body" class="work-stack" aria-busy="true"><div class="inspector-empty">正在读取本机证据。</div></div>';
  const box=A.el('evidence-body');
  (async()=>{
   try{
    const data=await A.api('/evidence');if(!active())return;
    if(study)await studies(A,data,box,active);else manifest(A,data,box)
   }catch(err){
    if(!active())return;
    box.innerHTML=`<div class="inspector-empty">${A.escape(err.message)}。请检查在用日计划和运行目录。<button class="button" id="evidence-retry">重新读取</button></div>`;
    A.el('evidence-retry').onclick=()=>route(name,A)
   }finally{if(active())box.setAttribute('aria-busy','false')}
  })();
  window.scrollTo(0,0);return true
 }
 function manifest(A,d,box){
  const e=A.escape,g=A.el,n=A.number,l=d.layout,r=d.runtime||{source:'缺少在用日计划'},a=r.afd||{},groups=[...new Set(d.rows.map(row=>row.module))];
  const sample=l.status==='sample'||A.status?.dataset==='synthetic';
  box.innerHTML=`<section class="card source-overview">
   <div><h2>${e(r.source)}</h2><p>${sample?'随机布置和模拟限值，只验证软件流程。':l.matched!=null?
    '源表 '+n(l.raw)+' 面，与运行布局核对 '+n(l.matched)+' 面。设计数差 '+A.signed(l.delta,0)+' 面，未取得竣工核准。':
    '未挂载可核验的原表与图纸审计文件。身份、北向和高程仍待核对。'}</p>
   <p>计划光学 ${e(r.loadOptics)} · 在线复核 ${e(r.monitorOptics)} · ${e(a.approval)}</p></div>
   <div class="work-actions"><a class="button" href="/api/v5/evidence" download="APS-local-evidence.json">保存清单</a>
    <a class="button" href="#day/study">同工况复算</a></div></section>
   <section class="card"><div class="card-head"><div class="title-cluster"><h2>版本与应用范围</h2></div>
    <select class="select small" id="evidence-filter" aria-label="按应用模块过滤"><option value="">全部模块</option>
    ${groups.map(x=>`<option>${e(x)}</option>`).join('')}</select></div>
    <div id="evidence-table"></div>
    <details class="work-body"><summary>来源摘要与转换基准</summary>
     <dl class="details-list">${[['清单 SHA-256',d.sha256],['布局版本',r.layoutId],['有序坐标摘要',r.layoutSha256],
      ['在用计划',r.day],['镜单摘要',r.plan],['限值版本',a.id],['限值有效域',a.domain?.state],
      ['坐标及高程基准',l.datum],['KKS 核对与转心',l.base],['原件摘要',l.sourceSha256]].map(([k,v])=>`<dt>${k}</dt><dd class="breakable">${e(display(v))}</dd>`).join('')}</dl>
    </details>
   </section>
   <div class="work-grid">
    ${A.card('设计负荷与盐路','设计值不代表现场实测','water',table(['负荷 %','热功率 MW','流量 kg/s','入口 ℃','出口 ℃','身份'],d.loads.map(v=>[n(v.percent),n(v.powerMW,1),n(v.flowKgS,1),n(v.inletC),n(v.outletC),state(A,v.status)]))+
      '<div class="work-body">'+Object.entries(d.paths).map(([b,row])=>'<p>'+b+' 路　'+e(row.join(' → '))+'</p>').join('')+'</div>')}
    ${A.card('缺少哪些正式输入','补充前不作工程合规结论','shield',`<div class="work-body"><dl class="details-list">${d.missing.map(v=>`<dt>${e(v.name)}</dt><dd>${e(v.need)}</dd>`).join('')}</dl></div>`)}
   </div>
   ${A.card('外部 AFD 表预检','只检查本机选取的表格，不能代替厂家签发或修改在用限值','activity',
    `<form id="afd-preflight" class="work-body">
      <div class="form-grid"><label>版本清单 JSON<input required type="file" accept=".json" class="input" name="manifest"></label>
      <label>逐屏曲线 CSV<input required type="file" accept=".csv" class="input" name="csv"></label>
      <label>屏均温 ℃<input required type="number" step="any" name="temperatureC" class="input"></label>
      <label>分路流量 kg/s<input required type="number" step="any" name="flowKgS" class="input"></label></div>
      <p>清单与文件按 UTF-8 读取。16 屏绝对限值按相对高度线性插值。方向、管号、管间和历史维度暂不支持，缺少相应维度时拒绝套用。</p>
      <div class="work-actions"><button type="submit" class="button">预检文件</button><span id="preflight-note" role="status">尚未选取文件</span></div>
      <div id="preflight-values"></div>
    </form>`)}
   <p class="muted">${e(d.notice)}</p>`;
  const paint=()=>{
   const filter=g('evidence-filter').value,list=d.rows.filter(v=>!filter||v.module===filter);
   g('evidence-table').innerHTML=table(['字段与模块','当前依据','单位','身份','适用口径与转换','版本及有效期'],list.map(v=>[
    e(v.label)+'<br><small>'+e(v.module)+'</small>',e(display(v.value)),e(v.unit||'—'),state(A,v.status),
    e(v.basis)+'<br><small>'+e(v.conversion)+'</small>',
    `<details><summary>${e(String(v.version||'').slice(0,16)||'缺少版本')}</summary><p class="breakable">${e(v.source)}<br>${e(v.version)}</p><p>${e(v.validFrom||'起始未提供')} 至 ${e(v.validUntil||'截止未提供')}</p></details>`]));
  };
  g('evidence-filter').onchange=paint;paint();
  const form=g('afd-preflight'),note=g('preflight-note'),values=g('preflight-values');
  let revision=0;
  form.oninput=()=>{revision++;note.textContent='输入已改变，尚未预检';values.replaceChildren()};
  form.onsubmit=async ev=>{
   ev.preventDefault();const record=++revision,data=new FormData(form);
   note.textContent='正在校核有效域与摘要';values.replaceChildren();
   try{
    const read=async f=>{if(f.size>512*1024)throw Error('单次预检上限 512 KiB');
     return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(await f.arrayBuffer())};
    const result=await A.local('/afd/preflight',{manifest:JSON.parse((await read(data.get('manifest'))).replace(/^\uFEFF/,'')),
      csv:await read(data.get('csv')),temperatureC:+data.get('temperatureC'),flowKgS:+data.get('flowKgS')});
    if(record!==revision||!form.isConnected)return;
    note.textContent=result.reason;values.innerHTML=table(['受热屏','最低 kW/m²','最高 kW/m²','禁照节点'],result.values.map(v=>[v.panel,n(v.minimum,3),n(v.maximum,3),n(v.forbidden)]))
   }catch(error){if(record===revision)note.textContent='不可用 · '+error.message}
  }
 }

 async function studies(A,data,box,active){
  const n=A.number,e=A.escape,g=A.el,r=data.runtime;
  if(!r)throw Error('运行布局尚未加载，无法匹配试验条件');
  box.innerHTML=`<section class="card source-overview">
   <div><h2>${e(r.source)} · ${n(r.count)} 面</h2><p>独立进程运行，保留失败组和未证最优的可行解。只提交研究任务，保持当前监视配置。</p></div>
   <div class="work-actions"><a class="button" href="#config/evidence">查看工程依据</a></div>
   </section>
   ${A.card('冻结一组研究条件','0 不约束局部 AFD，A 固定初始温度，B 重算温流，C 复放动态过程','activity',
    `<form id="study-form" class="work-body">
      <div class="form-grid"><label>晴空 DNI · W/m²<input class="input" type="number" step="any" min="1" value="800" name="dni" required></label>
       ${['A','B'].map(b=>`<label>${b} 路 · kg/s<input class="input" type="number" step="any" min="1" value="${e(r.afd?.domain?.state?.flow_ref)}" name="${b}" required></label>`).join('')}
       <label>限值形状与档位<select class="select" name="scenario">${[1,2,3,4,5].flatMap(v=>[0,1,2,3,4].map(p=>`<option ${v===3&&p===0?'selected':''}>S${v}-P${p}</option>`)).join('')}</select></label>
      </div>
      <div class="work-actions"><button type="submit" class="button primary">开始离线复算</button>
       <span class="muted" id="study-state">另存版本，保留在用检修镜状态。结果可在本机下载。</span></div></form>`)}
   <div class="card work-body" id="study-list"></div><div class="work-stack" id="study-report"></div>`;
  const form=g('study-form'),out=g('study-report'),list=g('study-list'),message=g('study-state');
  let chosen=null,seq=0;
  async function load(id){
   const key=++seq;chosen=id;out.innerHTML='<div class="inspector-empty">重新核验文件摘要与来源。</div>';
   try{
    const d=await A.api('/studies/'+id);
    if(!active()||seq!==key)return;
    const origin=d.inputs;
    if(origin.mirrors!==r.count||origin.layoutSha256&&origin.layoutSha256!==r.layoutSha256)throw Error('试验与当前镜表不一致，已停止加载。');
    const status=pass=>A.pill(pass?'通过':'未通过',pass?'good':'warn');
    const header=['组别','结果','吸收 MW','入射 MW','在投','最紧屏','最小余量 kW/m²','A / B ℃','求解 / 复核 s','线性上界 MW'];
    const line=v=>[`<button class="table-link" data-study="${e(v.id)}">${e(v.label||v.id)}</button>`,status(v.passed),
       n(v.absorbedMW,4),n(v.incidentMW,4),n(v.online),e(v.limiting?.panel),A.signed(v.margin,4),
       (v.outletsC||[]).map(x=>n(x,3)).join(' / '),n(v.solveSeconds,3)+' / '+n(v.reviewSeconds,3),n(v.linearUpperMW,4)];
    const conditions=origin.daylight+' · '+n(origin.dni,1)+' W/m² · '+origin.cfg.flow.map(x=>n(x,1)).join(' / ')+' kg/s · '+origin.cfg.scenario;
    const screens=origin.optics?.panelOrder||d.panels||r.panels||[...'12345678'].map(x=>'E'+x).concat([...'87654321'].map(x=>'W'+x));
    const meta=Object.entries(d.meta||{});
    const groups=meta.map(([panel,item])=>{
      const limit=item.scanThresholds||{};
      const powers=[1,2,7].map(k=>{
       const row=d.static.find(x=>x.mode==='B'&&x.background==='field'&&x.panel===panel&&x.count===k);
       return row?.passed?n(row.absorbedMW,4):'未通过'
      });
      return [e(panel),n(item.angles?.b00,5)+'°',n(item.angles?.screen,2)+'°',
        ...powers,n(limit.firstMove,1),n(limit.firstCut,1),n(limit.firstBackground,1)]
    });
    const scans=meta.map(([panel,item])=>`<details class="work-body"><summary>${e(panel)} · 七高度与假设限值扫描</summary>
       <p>离散标高 ${(item.heights||[]).map(x=>n(x,6)).join(' / ')} m。每个档位的可见候选数为 ${(item.valid||[]).map(x=>n(x)).join(' / ')}。</p>
       ${table(['平均限值 kW/m²','相对独立选优改瞄','相对 B00 改瞄','撤出','吸收 MW','最小余量','复核或背景原因'],
         (item.scan||[]).map(v=>[n(v.meanKw,1),n(v.switchedFromUpper),n(v.moved),n(v.removed),n(v.powerMW,4),A.signed(v.margin,4),
          v.backgroundExceeded?'固定背景 '+e(v.panelExceeded)+' 超求解线 '+A.signed(v.workMargin,3):v.reason?e(v.reason):status(v.passed)]))}
       </details>`).join('');
    const events=d.dynamic.flatMap(v=>v.branches?.length?v.branches.map(b=>[e(v.id),e(b.title),status(b.feasible),
       n(b.energy,5),n(b.first,3),A.signed(b.min_left,4),n(b.optical_s,3),n(b.temperature_s,3),
       n(b.peak_a,3)+' @ '+n(b.peak_a_s,2),n(b.peak_b,3)+' @ '+n(b.peak_b_s,2),n(b.maxDecisionSeconds,3)]):
       [[e(v.panel||v.id),e(v.reason||'未核验'),...Array(9).fill('—')]]);
    const benefits=d.dynamic.flatMap(v=>(v.feasibleEnergyDifferencesMWh||[]).map(b=>[
       e(v.id),e(v.branches.find(x=>x.branch===b.a)?.title),e(v.branches.find(x=>x.branch===b.b)?.title),A.signed(b.difference,6)]));
    out.innerHTML=`<section class="card source-overview"><div>
     <h2>${e(conditions)}</h2><p>${n(d.static.filter(v=>v.passed).length)} / ${d.static.length} 组按各自判据通过，耗时 ${n(d.duration,1)} s · ${e(origin.optics.version)} · 研究结果</p>
     <p class="breakable">版本 ${e(d.experiment)}</p></div><a class="button" download href="/api/v5/studies/${e(id)}/comparison.zip">完整证据 ZIP</a></section>
     ${A.card('E1 与 W1 的同条件比较','全场固定背景，B 组含双路热工。前三列功率只列经本模型复核的方案。','layers',
       table(['屏','B00 方位','屏中心','单点 MW','双点 MW','七点 MW','首次改瞄','首次撤出方案','背景超线'],
        groups)+`<div class="work-body"><p>后三列为假设限值从高向低扫描时的首个观测档，单位 kW/m²。改瞄相对逐镜独立选优，空值表示未观测或未归档。未证明必须撤镜。</p></div>`+scans)}
     ${A.card('全场分配','仅在有效且通过的状态下比较收益。线性上界只对冻结光学系数成立。','field',table(header,d.allocation.map(line)))}
     ${A.card('每屏瞄点与背景','打开组别查看求解、最紧点和镜单版本。0 组同时报告超限情况。','layers',
       `<div class="work-actions study-filters">${[['panel','扇区'],['background','背景'],['count','高度数'],['mode','模式']].map(([key,title])=>
        `<label>${title}<select class="select small" data-filter="${key}"><option value="">全部</option>${[...new Set(d.static.map(v=>v[key]))].map(x=>
          `<option value="${e(x)}">${e(({off:'仅本区',neighbors:'相邻屏',field:'全场'})[x]||x)}</option>`).join('')}</select></label>`).join('')}</div>
        <div id="study-static"></div>`)}
     ${A.card('动态回放 C','时间单位 s，吸收热量 MWh(th)。保留固定动作失败和滚动失败。','activity',
      table(['工况','策略','可行','吸热 MWh','首次触线 s','最小余量','局部越线 s','出口越线 s','A 峰温 ℃ @ s','B 峰温 ℃ @ s','最长决策 s'],events)+
      `<details class="work-body"><summary>只比较通过复核的策略</summary>${benefits.length?table(['同工况','策略一','策略二','一减二 MWh(th)'],benefits):'没有同时可行的策略对。'}</details>`)}
     ${A.card('适用边界','完整 ZIP 含逐镜数据、跨屏贡献、版本及受限范围','shield',
      `<div class="work-body">${d.boundaries.map(x=>'<p>'+e(x)+'</p>').join('')}<p>未取得现场设备安全边界，不能使用这些结果控制镜场。</p></div>`)}
    `;
    function filter(){
     const filters=Array.from(out.querySelectorAll('select[data-filter]'));
     const items=d.static.filter(row=>filters.every(q=>q.value===''||String(row[q.dataset.filter])===q.value));
     g('study-static').innerHTML=table(header,items.map(line))
    }
    filter();out.querySelectorAll('select[data-filter]').forEach(s=>s.onchange=filter);
    out.onclick=ev=>{
     const tag=ev.target.closest('[data-study]');if(!tag)return;
     const v=[...d.allocation,...d.static].find(v=>v.id===tag.dataset.study);
     if(!v)return;
     const t=v.limiting;
     A.drawer(v.id+' · 复算明细',`<p>${e(conditions)}</p><dl class="details-list">
      ${[['镜单',v.plan],['背景版本',v.backgroundId],['求解器',v.solver||v.status],['达到预算',v.timedOut===true?'是':v.timedOut===false?'否':'—'],
        ['候选高度 m',v.heights],['候选数',v.candidates],['独立参考上界 MW',v.frozenUpperMW],['原系数复投 MW',v.frozenMW],['本轮线性差 MW',v.linearGapMW],['联合重算差 MW',v.jointDeltaMW],['最紧位置',[t?.panel,t?.az,t?.z]],['FD / AFD',[t?.fd,t?.afd]],
        ['超过求解线',v.overWorkLine===true?'是，另看复核线':v.overWorkLine===false?'否':'—'],['最大利用率',Number.isFinite(v.maxUtil)?n(v.maxUtil*100,3)+'%':null],['溢出 MW',n(v.spillMW,5)],['未通过原因',v.reason],['响应更新',v.feedback],['逐镜文件',v.file],['文件 SHA-256',v.sha256]].map(([k,x])=>`<dt>${k}</dt><dd class="breakable">${e(display(x))}</dd>`).join('')}</dl>
      <h3>三档与独立点复核</h3>${table(['DNI 倍率','求解余量','复核余量','各网格余量','两路剩余容量 MW','约束'],
       (v.checks||[]).map(q=>[n(q.factor,4),A.signed(q.workMargin,4),A.signed(q.margin,4),e((q.meshMargins||[]).map(x=>n(x,4)).join(' / ')),
        e((q.branchMarginMW||[]).map(x=>n(x,4)).join(' / ')),e(q.reason||q.constraints?.join('、')||'—')]))}
      ${v.iterations?.length?'<h3>每轮反馈与残差</h3>'+table(['轮次','温度 ℃','限值 kW/m²','背景 kW/m²','可见率变化','重算 MW'],
        v.iterations.map((q,i)=>[i+1,n(q.temperatureC,6),n(q.limitKw,6),n(q.backgroundDeltaKw,6),n(q.visibilityDelta,6),n(q.correctedMW,5)])):''}
      ${t?.contributors?.length?'<h3>最紧点贡献镜</h3>'+table(['镜号','扇区','FD kW/m²'],
       [...t.contributors.map(x=>[e(x.id),e(x.sector),n(x.fd,6)]),['其余贡献','全场',n(t.other,6)]]):''}
      ${v.matrixMW?'<details><summary>跨屏吸收功率 MW · 行为镜区，列为受热屏</summary>'+table(['扇区',...screens],v.matrixMW.map((row,i)=>[e(screens[i]),...row.map(x=>n(x,4))]))+'</details>':''}`)
    }
   }catch(error){if(active()&&key===seq)out.innerHTML='<div class="inspector-empty">'+e(error.message)+'</div>'}
  }
  async function refresh(){
   clearTimeout(timer);
   if(!active())return;
   try{
    const {items}=await A.api('/studies');if(!active())return;
    const running=items.some(v=>['running','queued'].includes(v.state));
    form.querySelector('button').disabled=running;
    list.innerHTML=items.map(v=>`<div class="work-actions">${A.pill(({queued:'排队',running:'计算中',complete:'已封存',failed:'失败',interrupted:'中断',cancelled:'已取消'})[v.state]||v.state,v.state==='failed'?'warn':'neutral')}
     <b>${e(v.id)}</b> <span>${e(v.message)}</span>${v.state==='complete'?`<button class="text-button accent" data-load="${e(v.id)}">读取结果</button>`:['running','queued'].includes(v.state)?`<button class="text-button" data-cancel="${e(v.id)}">停止此任务</button>`:''}</div>`).join('')||
      '<p class="muted">尚无同工况复算。可提交独立试验，或用 --study 加载本机已封存目录。</p>';
    list.querySelectorAll('[data-load]').forEach(b=>b.onclick=()=>load(b.dataset.load));
    list.querySelectorAll('[data-cancel]').forEach(b=>b.onclick=async()=>{
      b.disabled=true;
      try{await A.local('/studies/cancel',{id:b.dataset.cancel});await refresh()}
      catch(error){message.textContent=error.message;b.disabled=false}
    });
    const ready=items.find(v=>v.state==='complete');
    if(ready&&!chosen)void load(ready.id);
    if(running)timer=setTimeout(refresh,3200)
   }catch(error){list.textContent=error.message}
  }
  form.onsubmit=async ev=>{
   ev.preventDefault();const d=new FormData(form);form.querySelector('button').disabled=true;
   try{
    const job=await A.local('/studies',{layoutId:r.layoutId,dni:+d.get('dni'),flow:[+d.get('A'),+d.get('B')],scenario:d.get('scenario')});
    message.textContent=job.id+' · 计算期间可离开此页。下方封存结果保留原版本。';await refresh()
   }catch(error){message.textContent=error.message;form.querySelector('button').disabled=false}
  };
  await refresh()
 }
 return {route,welcome}
})();

