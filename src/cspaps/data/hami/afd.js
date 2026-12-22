"use strict";
const $=id=>document.getElementById(id), book=BOOT.book, panels=BOOT.panels, offline=!!BOOT.data;
const fmt=(v,n=2)=>v==null||!Number.isFinite(+v)?'—':Number(v).toFixed(n);
const pct=v=>v==null?'—':fmt(v*100,3)+'%';
const set=(id,text)=>$(id).textContent=text;
const esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const option=(id,value,label=value)=>$(id).add(new Option(label,value));
const tbl=(ids,rows)=>'<table><thead><tr>'+ids.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const readout=(id,pairs)=>$(id).innerHTML=pairs.map(([k,v])=>'<div><small>'+esc(k)+'</small><b>'+esc(v)+'</b></div>').join('');
let mode="static",chosen="S3-P0",pview=null,model=null,layer=0,cell=-1,frame=0,timer,playing=false,uploaded="",requestToken=0,busy=false,poll=null,dirty=false,customName="";
const sourceName=v=>({synthetic:'模拟预设',custom:'自定义',csv:'导入表'}[v]||v);
const modName=v=>({off_fixed:'固定曲线',combined:'温流联合',temperature:'盐温修正',flow:'流量修正'}[v]||v);
const why=v=>String(v||'').split('|').map(s=>({local_AFD:'复核线越限',over_raw:'原始 AFD 越限',outlet_temperature:'出口超温',controller_failed:'候选求解失败',execution_incomplete:'执行未完成',timeout:'求解超时',truncated:'窗口截断',invalid_domain:'超出有效域',initial_violation:'静态起点越限',pass:'通过'}[s]||s)).join('、');
const levels=Object.keys(book.severity),shapes=Object.keys(book.profiles);
const colours=['#50ecd1','#79b4ff','#ffbd6b'], PAL=['#e48871','#ffc663','#4dd5b5','#6fbefc','#ba9af4'];
async function api(path,data){
  const r=await fetch('/afd/'+path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{cache:'no-store'});
  const d=await r.json();if(!r.ok)throw Error(d.message||'本地请求失败');return d;
}
function checks(id,values,selected,labels=values){
  $(id).innerHTML=values.map((v,i)=>'<label><input type="checkbox" value="'+v+'" '+(selected.includes(v)?'checked':'')+'>'+esc(labels[i])+'</label>').join('');
}
function checked(id){return [...$(id).querySelectorAll('input:checked')].map(x=>x.value)}
function selectPreset(code){
  chosen=code;const [s,p]=code.split('-');
  $('level').value=s;$('profile').value=p;$('mean').value=book.severity[s];$('beta').value='0.10';
  $('withState').checked=false;$('source').value='synthetic';$('scope').value='all_panels';$('background').value='S3-P0';
  $('a').value=book.thermal.a;$('b').value=book.thermal.b;$('modifier').value='off_fixed';
  $('initial').value='recompute_static';$('custom').value='';customName='';uploaded='';
  $('batch').open=false;
  checks('shapes',shapes,[p]);update();
}
function setMode(v){
  mode=v;$('dynamic').hidden=mode!=='dynamic';
  document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('on',b.dataset.mode===mode));update();
}
function config(){
  const c={...book.defaults,severity:$('level').value,profile:$('profile').value,beta:+$('beta').value,
    background:$('background').value,scope:$('scope').value==='set'?checked('scopeSet'):$('scope').value,
    source:$('source').value,state_modifier:$('modifier').value,initial_state:$('initial').value,
    thermal:{a:+$('a').value,b:+$('b').value}};
  if(c.source==='custom'||c.source==='csv')c.mean_kw=+$('mean').value;
  if(c.source==='csv')c.csv=uploaded;
  if(customName)c.name=customName;
  return c
}
function specs(){
  const c=config();
  if(!$('batch').open)return [c];
  return checked('levels').flatMap(s=>checked('shapes').flatMap(p=>checked('scopes').map(scope=>({
    ...c,severity:s,profile:p,scope:scope==='set'?checked('scopeSet'):scope
  }))));
}
function updateCircuits(conf){
  const root=$('circuit'),p=$('panel').value;
  if(!root.childElementCount){
    for(const [route,order] of Object.entries(BOOT.paths)){
      const line=document.createElement('div'),id=document.createElement('b');
      id.textContent=route;line.append(id);
      order.forEach((name,i)=>{
        if(i===4){const m=document.createElement('em');m.textContent='↗';line.append(m)}
        const b=document.createElement('button');b.textContent=name;
        b.title='预览 '+name+' · '+route+' 路第 '+(i+1)+' 屏';
        b.onclick=()=>{$('panel').value=name;update()};line.append(b)
      });
      root.append(line);
    }
  }
  const active=name=>conf.scope==='all_panels'||(Array.isArray(conf.scope)?conf.scope.includes(name):conf.scope===name);
  for(const b of root.querySelectorAll('button')){
    b.classList.toggle('applied',active(b.textContent));
    b.classList.toggle('here',p===b.textContent);b.setAttribute('aria-pressed',p===b.textContent)
  }
  const [line,order]=Object.entries(BOOT.paths).find(([k,v])=>v.includes(p));
  const at=order.indexOf(p);
  set('panelHint',line+' 路 第 '+(at+1)+' 屏　'+(order[at-1]||'入口')+' → '+p+' → '+(order[at+1]||'出口')+'　'+(active(p)?'所选限值':'背景 '+conf.background))
}
function update(){
  if(offline)return;
  const c=config(),batch=$('batch').open;
  updateCircuits(c);
  for(const [id,show] of Object.entries({refBox:c.initial_state==='fixed_old',coef:c.state_modifier!=='off_fixed',
    previewState:c.state_modifier!=='off_fixed',stateValues:$('withState').checked,scopeSet:$('scope').value==='set'||(batch&&checked('scopes').includes('set')),csvBox:c.source==='csv',meanBox:c.source==='custom'||c.source==='csv'}))$(id).hidden=!show;
  $('reserveBox').hidden=$('strategy').value!=='D4';
  $('over').disabled=c.source!=='synthetic'||(c.scope!=='all_panels'&&!(Array.isArray(c.scope)?c.scope.includes($('panel').value):c.scope===$('panel').value));
  if($('over').disabled)$('over').checked=false;
  document.querySelectorAll('[data-code]').forEach(b=>{const on=b.dataset.code===c.severity+'-'+c.profile&&c.source==='synthetic'&&c.scope==='all_panels'&&c.beta===.1&&c.state_modifier==='off_fixed';
    b.classList.toggle('on',on);b.setAttribute('aria-pressed',on)});
  const n=specs().length;
  set('count',batch?n+' 项':'');set('go',batch?'开始计算 · '+n+' 项':'开始计算');
  $('go').disabled=true;
  dirty=!!model&&fingerprint()!==loadedConfig;$('change').hidden=!dirty;
  clearTimeout(timer);const tag=++requestToken;
  timer=setTimeout(async()=>{
    try{
      const state=$('withState').checked&&c.state_modifier!=='off_fixed'?{temperature:+$('previewT').value,flow:+$('previewM').value}:null;
      const data=await api('preview',{spec:c,panel:$('panel').value,u:+$('u').value,state});
      if(tag!==requestToken)return;
      pview=data;let title=data.info.code+' · '+book.profiles[c.profile];
      if(c.source==='csv')title='CSV · '+data.info.table_type;
      const scope=c.scope==='all_panels'?'全场 16 屏':Array.isArray(c.scope)?c.scope.join('、'):c.scope;
      set('previewtag',(data.info.panels.includes(data.panel)?sourceName(c.source):'背景 '+c.background)+' · '+data.info.version+'　'+(data.base_only?'热初态尚未求解，仅显示空间曲线　':'')+'平均 '+fmt(data.mean,1)+'，范围 '+fmt(data.minimum,1)+'–'+fmt(data.maximum,1)+
        (data.temperature==null?'':'　预览按 '+fmt(data.temperature,1)+' ℃ / '+fmt(data.flow,1)+' kg/s'));
      set('desc',batch?'批量对比 · '+n+' 个场景':title+' · '+scope);
      set('desc2',(batch?checked('levels').join(' / ')+' × '+checked('shapes').join(' / ')+' · '+checked('scopes').join(' / ')+'　':'')+
        (data.info.L0===null?'绝对限值':'平均 '+data.info.L0+' · β '+fmt(c.beta))+' · 裕度 '+fmt(c.margin*100,0)+'% + '+fmt(c.solver_reserve*100,1)+'% · '+$('modifier').selectedOptions[0].text);
      drawCurve();readSample(data.sample);
      if(!busy){
        const reject=batch&&c.source!=='synthetic';
        $('go').disabled=!n||reject;
        set('feedback',reject?'批量按预设档位计算，请选择研究预设来源。':batch&&!n?'请至少勾选一种组合。':'');
      }
    }catch(e){if(tag===requestToken){pview=null;drawCurve();set('feedback',e.message);set('desc','输入需调整');set('desc2','');set('values','');$('go').disabled=true}}
  },80);
}
function readSample(sample){
  readout('values',[['相对高度',fmt(+ $('u').value*100,1)+'%'],['原始 AFD',fmt(sample.limit,3)],['工作线',fmt(sample.work,3)],['复核线',fmt(sample.check,3)]]);
}
function painter(id){
  const el=$(id),w=el.clientWidth,h=el.clientHeight,d=Math.min(2,window.devicePixelRatio||1);
  el.width=Math.round(w*d);el.height=Math.round(h*d);const c=el.getContext('2d');c.scale(d,d);c.font='11px system-ui';return {c,w,h};
}
function drawCurve(){
  if(offline)return;
  const {c,w,h}=painter('curve');if(!pview||!w)return;
  const ls=[pview.L,pview.work,pview.check],sets=$('over').checked?pview.scales:[],ys=[...ls,...sets].flat();
  const hi=Math.max(...ys),lo=Math.min(...ys),delta=Math.max(hi-lo,20);
  const tick=[1,2,5,10,20,25,50,100,150,200,250,500,1000,2000].find(v=>v>=delta/5)||Math.ceil(delta/5);
  const bot=Math.max(0,Math.floor((lo-delta*.08)/tick)*tick),top=Math.ceil((hi+delta*.08)/tick)*tick;
  const X=u=>52+u*(w-69),Y=y=>h-24-(h-38)*(y-bot)/(top-bot);
  c.strokeStyle='#253c4f';c.fillStyle='#9cb2c6';c.textAlign='right';
  for(let y=bot;y<=top;y+=tick){c.beginPath();c.moveTo(52,Y(y));c.lineTo(w-17,Y(y));c.stroke();c.fillText(fmt(y,0),44,Y(y)+4)}
  c.textAlign='center';for(let i=0;i<=4;i++)c.fillText(i*25+'%',X(i/4),h-4);
  function line(v,col,dash,width){
    c.beginPath();c.lineWidth=width;c.setLineDash(dash);c.strokeStyle=col;
    v.forEach((y,j)=>c.lineTo(X(pview.u[j]),Y(y)));c.stroke();c.setLineDash([])
  }
  sets.forEach((l,i)=>{line(l,PAL[i],[],1);c.fillStyle=PAL[i];c.fillText('S'+(i+1),w-11,Y(l.at(-1))-4)});
  ls.forEach((l,i)=>line(l,colours[i],[[],[5,4],[2,4]][i],i===0?2.5:1.8));
  const u=+$('u').value;c.strokeStyle='#7291a4';c.lineWidth=1;c.beginPath();c.moveTo(X(u),10);c.lineTo(X(u),h-20);c.stroke();
  const j=Math.max(1,pview.u.findIndex(x=>x>=u)),f=(u-pview.u[j-1])/(pview.u[j]-pview.u[j-1]);
  ls.forEach((l,i)=>{c.beginPath();c.arc(X(u),Y(l[j-1]*(1-f)+l[j]*f),3,0,Math.PI*2);c.fillStyle=colours[i];c.fill()});
}
function showConfig(c){
  for(const [id,k] of Object.entries({level:'severity',profile:'profile',background:'background',modifier:'state_modifier',initial:'initial_state',source:'source'}))$(id).value=c[k];
  $('beta').value=c.beta===0?'0':fmt(c.beta);
  $('a').value=c.thermal.a;$('b').value=c.thermal.b;uploaded=c.csv||'';
  $('mean').value=c.mean_kw||book.severity[c.severity];
  $('scope').value=Array.isArray(c.scope)?'set':c.scope;
  if(Array.isArray(c.scope))checks('scopeSet',panels,c.scope);
  customName=c.name||'';update()
}
function localOptions(){
  try{return JSON.parse(localStorage.getItem('hami.afd.1')||'[]')}catch{return []}
}
function listCustom(){
  $('custom').length=1;localOptions().forEach((v,i)=>option('custom',i,v.name))
}
function setup(){
  panels.forEach(p=>{option('panel',p);option('target',p)});
  $('target').value='E2';
  for(const s of levels){
    option('level',s,s+' · '+book.labels[s]);
    shapes.forEach(p=>option('background',s+'-'+p))
  }
  shapes.forEach(p=>option('profile',p,p+' · '+book.profiles[p]));
  book.presets.forEach((code,i)=>{
    const [s,p]=code.split('-'),b=document.createElement('button');b.dataset.code=code;
    b.innerHTML='<span>'+code+'</span>'+(i?book.labels[s]:'原型复现')+'<br><b>'+book.severity[s].toLocaleString('en-US')+'</b><small>kW/m²</small>';
    b.onclick=()=>selectPreset(code);$('presets').append(b)
  });
  checks('scopeSet',panels,['E1']);checks('levels',levels,levels);checks('scopes',['all_panels','E1','set'],['all_panels'],['全场','仅 E1','指定屏']);
  listCustom();
  $('save').onclick=()=>{
    if(!pview)return;
    const saved=localOptions(),c=config();
    const name=prompt('自定义场景名称',c.severity+'-'+c.profile+' · '+(saved.length+1));if(!name)return;
    c.name=name;if(c.source==='synthetic'){c.source='custom';c.mean_kw=book.severity[c.severity]}
    try{saved.push(c);localStorage.setItem('hami.afd.1',JSON.stringify(saved));listCustom();$('custom').value=saved.length-1;showConfig(c)}
    catch{set('feedback','本机存储空间不足，场景尚未保存。')}
  };
  $('custom').onchange=()=>{if($('custom').value!=='')showConfig(localOptions()[+$('custom').value])};
  $('upload').onchange=async()=>{uploaded=await $('upload').files[0]?.text()||'';update()};
  $('editor').oninput=e=>{if(e.target.id==='level'&&$('source').value==='synthetic')$('mean').value=book.severity[e.target.value];if(!['upload','custom'].includes(e.target.id))update()};
  $('batch').ontoggle=update;
  $('reset').onclick=()=>selectPreset('S3-P0');$('restore').onclick=()=>selectPreset(chosen);
  $('all25').onclick=()=>{checks('levels',levels,levels);checks('shapes',shapes,shapes);checks('scopes',['all_panels','E1','set'],['all_panels'],['全场','仅 E1','指定屏']);update()};
  $('curve').onpointermove=e=>{if(e.pointerType==='mouse'&&!(e.buttons&1))return;pickCurve(e)};
  $('curve').onpointerdown=pickCurve;
  function pickCurve(e){$('u').value=Math.max(0,Math.min(1,(e.offsetX-52)/($('curve').clientWidth-69)));drawCurve();update()}
  document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));
  $('history').onclick=()=>$('runs').scrollIntoView({behavior:'smooth'});
  $('reload').onclick=loadHistory;
  $('go').onclick=submit;
  selectPreset('S3-P0');
}

const names=['实际热流','原始 AFD','复核线','复核线利用率','剩余容量'];
let mapBounds;
function colour(t){
  const stops=layer===4?[[201,65,66],[241,184,89],[68,181,167],[31,102,139]]:
    [[13,37,60],[13,98,132],[21,189,177],[248,198,97],[240,84,61]];
  let p=Math.max(0,Math.min(.99999,t))*(stops.length-1),a=Math.floor(p);
  return 'rgb('+stops[a].map((v,i)=>Math.round(v+(p-a)*(stops[a+1][i]-v))).join(',')+')'
}
let loadedConfig='',submitted='';
function fingerprint(){
  return JSON.stringify([mode,specs(),$('stamp').value,$('dni').value,$('initial').value==='fixed_old'?$('reference').value:null,mode==='dynamic'?['delay','target','strategy','permission','phase','reserve','ramp'].map(k=>$(k).value):null])
}
function eventJumps(){
  const area=$('jumps');area.replaceChildren();
  if(!model.event)return;
  const frames=model.frames,e=model.event;
  const jump=(label,idx)=>{
    if(idx<0)return;
    const btn=document.createElement('button'),b=document.createElement('b');
    btn.textContent=label;btn.dataset.idx=idx;
    b.textContent=idx===0?'':fmt(frames[idx].time,3)+' s';
    if(idx!==0)btn.append(b);
    btn.onclick=()=>{stop();frame=idx;cell=-1;paint()};area.append(btn);
  };
  const at=(time,after=false)=>{
    const ids=frames.map((v,i)=>i).filter(k=>k>0&&Math.abs(frames[k].time-time)<1e-8);
    return ids.length?ids[after?ids.length-1:0]:-1;
  };
  jump('静态起点',0);jump('遮云初态',1);
  const pre=at(0),post=at(0,true);
  if(pre!==post)jump('云散前',pre);
  jump('云散起始',post);
  if(e.first_effective_s!=null)jump('首批生效',at(e.first_effective_s,true));
  jump('最高利用率',frames.reduce((i,v,k)=>k&&((v.ratio??-1)>(frames[i].ratio??-1))?k:i,1));
  jump('A 路峰温',at(e.peak_a_s));jump('B 路峰温',at(e.peak_b_s));jump('窗口结束',frames.length-1)
}
function eventChart(f){
  if(!model.event)return;
  const s=model.event, fs=model.trace||model.frames.slice(1);
  for(const b of $('jumps').children)b.classList.toggle('on',+b.dataset.idx===frame);
  const moment=f.time===0?(f.side==='before'?'云散前 0⁻':'云散起始 0⁺'):'云散'+(f.time<0?'前 ':'后 ')+fmt(Math.abs(f.time),3)+' s';
  set('cue',frame?moment+'　·　目标区 DNI '+fmt(f.target_dni,1)+' W/m²　·　镜单 '+f.mask_id+'　·　'+(f.valid?'五档最高出口 '+fmt(Math.max(f.peak_a,f.peak_b),3)+' ℃':'热状态已出域，限值不可用'):'静态求解结果　·　点击播放查看遮云初态、云散和调度动作');
  const {c,w,h}=painter('trace'),x=t=>45+(w-96)*(t-s.start_s)/(s.end_s-s.start_s);
  if(w<120)return;
  const hi=Math.max(105,...fs.map(v=>(v.ratio??0)*100))*1.02,lo=Math.min(90,...fs.filter(v=>v.ratio!=null).map(v=>v.ratio*100))-2;
  const top=Math.max(570,...fs.map(v=>Math.max(v.peak_a,v.peak_b)))+1,bot=Math.min(550,...fs.map(v=>Math.max(v.peak_a,v.peak_b)))-2;
  const y=(val,a,b)=>h-22-(val-a)*(h-37)/(b-a);
  for(let i=0;i<=3;i++){const v=lo+i*(hi-lo)/3,p=y(v,lo,hi);c.fillStyle='#77d6d0';c.textAlign='right';c.fillText(fmt(v,0)+'%',40,p+3);
    c.textAlign='left';c.fillStyle='#f6b76a';c.fillText(fmt(bot+i*(top-bot)/3,0)+'℃',w-46,p+3);c.strokeStyle='#243944';c.beginPath();c.moveTo(45,p);c.lineTo(w-51,p);c.stroke()}
  const ticks=w<540?[-60,s.end_s/2,s.end_s]:(s.end_s>240?[-60,0,120,240,360,480,600,720]:[-60,0,60,120,180,240]);
  for(const t of ticks){c.textAlign='center';c.fillStyle='#a5b8c6';c.fillText(t+'s',x(t),h-4)}
  for(const [a,b,col,get] of [[lo,hi,'#51e3ce',p=>p.ratio==null?null:100*p.ratio],[bot,top,'#ffb45e',p=>Math.max(p.peak_a,p.peak_b)]]){
    c.lineWidth=1.7;c.strokeStyle=col;c.beginPath();let move=true;
    for(const p of fs){let v=get(p);if(v==null){move=true;continue}if(move)c.moveTo(x(p.time),y(v,a,b));else c.lineTo(x(p.time),y(v,a,b));move=false}c.stroke()
  }
  c.lineWidth=1;c.setLineDash([3,4]);c.strokeStyle='#ffd4b0';c.beginPath();c.moveTo(x(0),8);c.lineTo(x(0),h-21);c.stroke();c.setLineDash([]);
  if(frame){c.strokeStyle='white';c.beginPath();c.moveTo(x(f.time),6);c.lineTo(x(f.time),h-21);c.stroke()}
}
function paint(){
  if(!model)return;
  const f=model.frames[frame], [nz,na]=model.shape, conf=model.config.afd.config;
  const {c,w,h}=painter('map'),pad=37,W=w-pad-4,H=h-29;
  if(W<=0||H<=0)return;
  eventChart(f);
  const L=f.L,Q=f.q,check=1-conf.margin,work=check-conf.solver_reserve;
  const data=Q.map((q,k)=>L[k]==null&&layer>0?NaN:[q,L[k],check*L[k],L[k]>0?100*q/(L[k]*check):NaN,check*L[k]-q][layer]);
  const valid=data.filter(Number.isFinite),low=layer===4?Math.min(0,...valid):0;
  const high=layer===3?Math.max(100,...valid):Math.max(.01,...valid);
  const dx=W/na,dy=H/nz;
  mapBounds={pad,W,H,dx,dy};
  data.forEach((v,i)=>{c.fillStyle=Number.isFinite(v)?colour((v-low)/(high-low)):'#9d74b6';
    c.fillRect(pad+i%na*dx,(nz-1-Math.floor(i/na))*dy,dx+.45,dy+.45)});
  c.textAlign='center';c.fillStyle='#aec6d5';c.font=w<520?'9px system-ui':'11px system-ui';
  panels.forEach((p,i)=>{let x=pad+W*i/16;c.fillStyle='#a9c1d2';c.fillText(p,x+W/32,H+17);c.fillStyle='#ccefff66';c.fillRect(x,0,.6,H)});
  c.textAlign='right';c.fillStyle='#9eb2c4';
  for(let j=0;j<=4;j++)c.fillText(25*j+'%',pad-5,8+(H-12)*(1-j/4));
  const worst=Q.reduce((a,v,k)=>L[k]!=null&&(L[a]==null||check*L[k]-v<check*L[a]-Q[a])?k:a,0);
  const qIndex=Q.reduce((a,v,k)=>v>Q[a]?k:a,0);
  const ratioIndex=Q.reduce((a,v,k)=>L[k]>0&&(a<0||v/L[k]>Q[a]/L[a])?k:a,-1);
  const area=$('focus');area.replaceChildren();
  for(const [label,idx] of [['最大入射',qIndex],['最高复核利用率',ratioIndex],['最小余量',worst]]){
    if(idx<0||L[idx]==null&&idx!==qIndex)continue;
    const btn=document.createElement('button'),b=document.createElement('b');
    const screen=panels[Math.floor((idx%na)*16/na)],height=model.geometry.bottom+(Math.floor(idx/na)+.5)*model.geometry.height/nz;
    btn.textContent=label;b.textContent=screen+' / '+fmt(height,2)+' m';
    btn.append(b);btn.classList.toggle('on',(cell<0?worst:cell)===idx);
    btn.onclick=()=>{cell=idx;paint()};area.append(btn)
  }
  const i=cell>=0?cell:worst,az=(i%na+.5)*360/na,z=model.geometry.bottom+(Math.floor(i/na)+.5)*model.geometry.height/nz;
  const cx=pad+(i%na+.5)*dx,cy=H-(Math.floor(i/na)+.5)*dy;
  c.strokeStyle='#041225';c.lineWidth=4;c.beginPath();c.arc(cx,cy,6,0,Math.PI*2);c.stroke();c.lineWidth=1.6;c.strokeStyle='white';c.stroke();
  const id=panels[Math.floor(az/22.5)],src=f.source[i];
  const label=model.config.afd.panels.includes(id)?sourceName(model.config.afd.source)+' / '+model.summary.scenario:'背景 '+conf.background;
  const contribution=f.source_kw[i]>0?panels[src]+' '+fmt(f.source_kw[i],3):'无入射';
  const formatted=L[i]==null?'无有效限值':L[i]>0?pct(Q[i]/L[i]/check):Q[i]>0?'禁照越线':'禁照';
  set('selected',id+' · '+fmt(az,3)+'° / '+fmt(z,3)+' m　入射 '+fmt(Q[i],3)+'　AFD '+fmt(L[i],3)+'　工作线 '+fmt(work*L[i],3)+'　复核线 '+fmt(check*L[i],3)+'　利用率 '+formatted+'　余量 '+fmt(check*L[i]-Q[i],3)+' kW/m²　主要来源 '+contribution+'　限值 '+label);
  if(L[i]==null)set('selected',id+' · '+fmt(az,3)+'° / '+fmt(z,3)+' m　入射 '+fmt(Q[i],3)+' kW/m²　热状态超出有效域　·　无有效限值　主要来源 '+contribution);
  $('bar').innerHTML=fmt(low,1)+'<i style="background:linear-gradient(90deg,'+[0,.25,.5,.75,1].map(colour).join(',')+')"></i>'+fmt(high,1)+(layer===3?' %':' kW/m²');
  const maxratio=Math.max(...Q.map((q,i)=>L[i]>0?q/L[i]/check:-1));
  readout('numbers',[['吸收功率 · MW',fmt(f.power,3)],['投入镜 · 面',f.online.toLocaleString('en-US')],['最大复核利用率',maxratio<0?'—':pct(maxratio)],['最低余量 · kW/m²',L[worst]==null?'—':fmt(check*L[worst]-Q[worst],3)]]);
  const pth=Object.values(BOOT.paths);
  $('train').innerHTML=tbl(['盐路','管屏','目标方位 °','目标标高 m','入口 ℃','出口 ℃','流量 kg/s'],
    pth.flatMap((r,j)=>r.map((p,k)=>{const u=panels.indexOf(p);return [j?'B':'A',p,...f.pose[u].map(x=>fmt(x,3)),fmt(k?f.outlet[j][k-1]:290,3),fmt(f.outlet[j][k],3),fmt(f.flows[j],2)]})));
  set('time',(frame?fmt(f.time,3)+' s'+(f.side==='before'?' 变化前':f.side==='after'?' 变化后':''):'静态起点')+(f.passing?' · 通过':' · 未通过'));
  $('seek').value=frame;
}
function stop(){clearInterval(playing);playing=false;set('play','播放')}
function useResult(bundle,reference=''){
  stop();model=bundle;frame=0;cell=-1;dirty=false;
  loadedConfig=reference||(!offline?fingerprint():'');dirty=!offline&&fingerprint()!==loadedConfig;
  $('change').hidden=!dirty;$('results').hidden=false;
  const r=model.summary,sc=model.config.afd,base='/afd/result/'+r.experiment+'/';
  set('runID',r.experiment+'　/　'+r.scenario_id);
  set('resultHead',r.scenario+' · '+(r.source==='csv'?'CSV':book.profiles[r.profile])+' · '+(r.initial==='fixed_old'?'固定旧镜单':'独立求解')+'　'+(r.mode==='dynamic'?'动态':'静态'));
  $('outcome').classList.toggle('fail',!r.feasible);
  set('outcome',(r.feasible?'研究筛查通过':'未通过 · '+why(r.reason))+'　'+r.time.slice(0,16).replace('T',' ')+'　DNI '+fmt(r.dni,1)+' W/m²　'+(sc.panels.length===16?'全场':sc.panels.join('、'))+' · '+modName(r.modifier)+(model.event?'　静态镜单 ':'　镜单 ')+r.mask_id+'　散焦 '+r.off+' 面'+(model.event?'　事件 '+fmt(model.event.energy_mwh,4)+' MWh，越复核线 '+fmt(model.event.over_s,2)+' s':''));
  const links=[['mirrors.csv',model.event?'静态镜单':'逐镜 CSV'],['curve.csv',model.event?'静态曲线':'曲线'],['summary.json','摘要'],['grid.csv.gz',model.event?'静态网格':'全周网格'],['replay.html','离线回放'],['afd_comparison.csv','批次对比'],['dual_check.csv','双点 CSV']];
  $('eventPanel').hidden=!model.event;eventJumps();
  const c=sc.config;
  set('boundInfo',sourceName(sc.source)+' · '+sc.version+'　'+(c.name||sc.code)+'　'+(sc.L0==null?'绝对值表':'平均 '+sc.L0+' kW/m²，β '+fmt(c.beta))+'　背景 '+c.background+'　工作线 '+pct(1-c.margin-c.solver_reserve)+'　复核线 '+pct(1-c.margin)+'　初态 '+(r.reference||'独立计算'));
  if(model.event){
    const e=model.event;
    const actions=[e.strategy, ...(!['D0','D1'].includes(e.strategy)?[e.panel+' 调点']:['点位固定']),
      ...(!['D0','D2'].includes(e.strategy)?[(e.permission.split('|').length===16?'全场':e.permission)+' 投撤']:['镜单固定']),
      ...(e.strategy==='D4'?['预留 '+fmt(e.reserve*100,1)+'%']:[])];
    $('outcome').textContent+='　'+actions.join(' · ')+'　云散后首批生效 '+fmt(e.first_effective_s,3)+' s　峰温 A / B '+fmt(e.peak_a_c,3)+' / '+fmt(e.peak_b_c,3)+' ℃　'+model.notice;
    $('eventDetails').innerHTML=tbl(['事件网格','峰值 kW/m²','管屏','峰时 s','最大 q/AFD'],(model.event_grids||[]).map(v=>[v.grid,fmt(v.q,3),v.q_panel,fmt(v.q_sec,3),pct(v.ratio)]))+
      tbl(['每屏库存 kg','A 峰温 ℃','B 峰温 ℃','超温时长 s','状态域'],(model.masses||[]).map(v=>[v.mass_kg,fmt(v.peak_a_c,3),fmt(v.peak_b_c,3),fmt(v.over_temp_s,3),v.valid_domain?'有效':'失效']))+
      tbl(['周期','批次','发出 s','生效 s','回执 s','投入','撤出','调点'],(model.batches||[]).map(v=>[v.cycle,v.batch,fmt(v.sent_s,3),fmt(v.leave_s,3),fmt(v.ack_s,3),v.added,v.removed,v.moved]));
    $('eventDetails').innerHTML+=tbl(['周期','采样 s','数据到达 s','求解结束 s','复核结束 s','投递 s','动作数','调度结果'],(model.decisions||[]).map(d=>[d.cycle,fmt(d.sample_s,4),fmt(d.arrived_s,4),fmt(d.solve_end_s,4),fmt(d.verify_end_s,4),fmt(d.delivered_s,4),d.actions||0,({selected:'已发令',unchanged_optimum:'保持最优点',hold:'保持',timeout:'超时',busy_hold:'上一批执行中',no_catalogue_solution:'候选无通过项'}[d.status]||d.status)]));
    links.push(['timeline.csv','时间轴'],['mirror_actions.csv.gz','动作明细'],['inventory.csv','五档库存'],['event_grids.csv','事件网格'],['decisions.csv','决策时钟']);
  }
  $('exports').replaceChildren();
  if(!offline)links.forEach(([file,label])=>{let a=document.createElement('a');a.href=base+file;a.download=file;a.textContent=label;$('exports').append(a)});
  if(offline||model.event)[['mirrors','本帧镜单'],['grid','本帧网格'],['summary','配置摘要'],['dual','双点验算']].forEach(([k,label])=>{let b=document.createElement('button');b.textContent=label;b.onclick=()=>download(k);$('exports').append(b)});
  $('timecontrols').hidden=model.frames.length<2;$('seek').max=model.frames.length-1;
  $('extremes').innerHTML=tbl(['静态网格','入射峰 kW/m²','峰值位置','最大 q/AFD','复核利用率','最紧位置','余量 kW/m²','最低余量屏','工作线','复核线','原始 AFD'],
    model.grids.map(x=>[x.grid,fmt(x.q,3),x.q_panel+' / '+fmt(x.q_z_m,2)+' m',pct(x.afd_ratio),pct(x.check_ratio),x.check_ratio_panel+' / '+fmt(x.check_ratio_z_m,2)+' m',fmt(x.left,3),x.left_panel,...[x.work_pass,x.check_pass,x.afd_pass].map(b=>b?'通过':'越线')]));
  $('twopoint').innerHTML=tbl(['位置','入射','AFD','工作线','复核线','剩余 kW/m²','复核判定'],model.dual.map(d=>[d.u?'屏顶':'屏底',d.q,d.L,fmt(d.work,2),d.check,d.left,d.check_over?'超限':'通过']));
  paint();
}
function download(name){
  const f=model.frames[frame],r=model.summary,s=model.config.afd.config;
  let text,extension='.csv';
  if(name==='summary'){text=JSON.stringify({summary:r,config:model.config,grids:model.grids},null,2);extension='.json'}
  else{
    const rows=name==='mirrors'?[['id','KKS','sector','online','az_deg','z_m'],...model.ids.map((id,i)=>[id,model.kks[i],panels[model.sector[i]],f.mask[i],...(f.mask[i]?(f.actual_poses?.[i]||f.pose[model.sector[i]]):['',''])])]:
      name==='dual'?[Object.keys(model.dual[0]),...model.dual.map(o=>Object.values(o))]:
      [['cell','q','L','work','check','remaining','source'],...f.q.map((q,i)=>f.L[i]==null?[i,q,'','','','','无有效限值']:[i,q,f.L[i],f.L[i]*(1-s.margin-s.solver_reserve),f.L[i]*(1-s.margin),f.L[i]*(1-s.margin)-q,panels[f.source[i]]])];
    text='\ufeff'+rows.map((row,i)=>[...row,...(i?[r.scenario_id,r.experiment,f.time,book.notice]:['scenario_id','experiment','sec','notice'])].join(',')).join('\r\n')
  }
  const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([text],{type:'text/plain;charset=utf-8'}));link.download=r.experiment+'-'+name+extension;link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000)
}
async function loadResult(id,restore=true){
  try{
    const bundle=await api('result/'+id+'/result.json');
    if(restore){
      $('batch').open=false;showConfig(bundle.config.afd.config);$('stamp').value=bundle.summary.time.slice(0,16);$('dni').value=bundle.summary.dni;
      $('reference').value=bundle.summary.reference==='B00'?'':bundle.summary.reference||'';
      if(bundle.event){
        const r=bundle.event;
        for(const key of ['delay','phase','ramp','strategy'])$(key).value=String(r[key]);
        $('reserve').value=r.strategy==='D4'?r.reserve:.4;
        $('permission').value=bundle.config.dynamic_permission?.dispatch||'all'
      }
      $('target').value=bundle.summary.panel||'E2';setMode(bundle.summary.mode||'static');
    }
    useResult(bundle,restore?'':submitted);$('results').scrollIntoView({behavior:'smooth'})
  }catch(e){set('feedback',e.message)}
}
async function loadHistory(){
  const history=await api('history');
  const ref=$('reference').value;$('reference').length=1;
  for(const r of history)if(!r.error)option('reference',r.experiment,r.scenario+' · '+r.experiment);
  $('reference').value=ref;
  if(!history.length){set('runlist','选择 AFD 场景后开始计算，结果会保存在本机。');return []}
  const html=tbl(['试验编号','场景','修正','初态','状态','吸收 MW','投入','复核利用率','最低余量','事件 MWh','结果'],
    history.map(r=>[r.experiment,r.scenario,modName(r.modifier),r.initial==='fixed_old'?'固定':'重算',r.feasible?'通过':why(r.reason),fmt(r.power_mw,3),r.online,pct(r.event_status?.max_check??r.max_check),fmt(r.event_status?.min_left??r.min_left,3),fmt(r.event_mwh,4),'']));
  $('runlist').innerHTML=html;
  [...$('runlist').querySelectorAll('tbody tr')].forEach((tr,i)=>{
    const r=history[i];tr.children[4].className=r.feasible?'status':'bad';
    if(!r.error){
      const b=document.createElement('button');b.className='link';b.textContent='回放';b.onclick=()=>loadResult(r.experiment);tr.lastChild.append(b)
    }else{const a=document.createElement('a');a.href='/afd/result/'+r.experiment+'/failure.json';a.textContent='失败记录';tr.lastChild.append(a)}
  })
  return history
}
async function submit(){
  submitted=fingerprint();
  clearTimeout(poll);
  const request={time:$('stamp').value,dni:+$('dni').value,panel:$('target').value,mode,scenarios:specs(),
    reference:$('initial').value==='fixed_old'?$('reference').value:'',
    options:{delay:+$('delay').value,phase:+$('phase').value,reserve:+$('reserve').value,permission:$('permission').value,ramp:+$('ramp').value,strategy:$('strategy').value}};
  busy=true;$('go').disabled=true;dirty=false;set('feedback','正在提交计算…');
  try{await api('run',request);await statusJob(true)}
  catch(e){set('feedback',e.message);busy=false;$('go').disabled=false}
}
async function statusJob(watch=false){
  clearTimeout(poll);
  try{
    const job=await api('status');busy=job.running;
    if(busy||watch)set('feedback',job.label);
    if(busy){$('go').disabled=true;poll=setTimeout(()=>statusJob(true),1200)}
    else if(watch){
      $('go').disabled=false;const history=await loadHistory();
      const id=job.ids.find(id=>history.some(r=>r.experiment===id&&!r.error));if(id)await loadResult(id,false);
      else if(job.ids.length)$('runs').scrollIntoView({behavior:'smooth'})
    }
  }catch(e){set('feedback',e.message);busy=false}
}
names.forEach((name,k)=>{
  const b=document.createElement('button');b.textContent=name;if(!k)b.className='on';
  b.onclick=()=>{layer=k;[...$('layers').children].forEach((v,j)=>v.classList.toggle('on',k===j));paint()};
  $('layers').append(b)
});
$('map').onclick=e=>{
  if(!model||!mapBounds)return;
  const {pad,dx,dy}=mapBounds,[nz,na]=model.shape,x=Math.floor((e.offsetX-pad)/dx),y=nz-1-Math.floor(e.offsetY/dy);
  if(x>=0&&x<na&&y>=0&&y<nz){cell=y*na+x;paint()}
};
$('play').onclick=()=>{if(playing){stop();return}if(frame>=model.frames.length-1)frame=0;set('play','暂停');
 playing=setInterval(()=>{if(frame>=model.frames.length-1){stop();return}frame++;paint()},420)};
$('trace').onclick=e=>{
  if(!model?.event)return;
  const t=model.event.start_s+(model.event.end_s-model.event.start_s)*(e.offsetX-45)/($('trace').clientWidth-96);stop();
  frame=model.frames.reduce((best,f,k)=>k&&Math.abs(f.time-t)<=Math.abs(model.frames[best].time-t)?k:best,1);paint()
};
$('seek').oninput=()=>{stop();frame=+$('seek').value;paint()};
if(offline){
  ['editor','modes','classic','history','runs'].forEach(x=>$(x).hidden=true);set('title','AFD 离线回放');useResult(BOOT.data);
}else{$('study').hidden=!BOOT.has_report;setup();loadHistory();statusJob()}
window.addEventListener('resize',()=>{drawCurve();paint()});
