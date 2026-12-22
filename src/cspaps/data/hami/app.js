const icons={
 target:'M12 2v4m0 12v4M2 12h4m12 0h4 M12 4a8 8 0 1 0 .01 0M12 10a2 2 0 1 0 .01 0',
 wave:'M2 12h4l3-8 5 16 3-8h5',
 settings:'M3 6h5m4 0h9M3 12h11m4 0h3M3 18h3m4 0h11M8 4v4m8 2v4m-8 2v4',
 download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
 clock:'M12 3a9 9 0 1 0 .01 0M12 7v5l4 2',
 down:'M6 9l6 6 6-6',box:'M12 2l9 5v10l-9 5-9-5V7l9-5M3 7l9 5 9-5M12 12v10',
 expand:'M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4',collapse:'M4 8h4V4m12 4h-4V4M4 16h4v4m12-4h-4v4',
 plus:'M5 12h14M12 5v14',minus:'M5 12h14',
 home:'M4 10l8-7 8 7v10h-6v-7h-4v7H4z',
 rays:'M3 4l18 8-18 8m1-8h17',route:'M6 4h10a4 4 0 0 1 0 8H8a4 4 0 0 0 0 8h10m-3-3 3 3-3 3',
 arrow:'M3 12h17m-6-6 6 6-6 6',
 prev:'M6 5v14M18 5 8 12l10 7z',next:'M18 5v14M6 5l10 7-10 7z',
 play:'M7 4l13 8-13 8z',pause:'M6 5h4v14H6zM14 5h4v14h-4z',
 restart:'M4 4v6h6M4 10a8 8 0 1 1 1 7',close:'M5 5l14 14m0-14L5 19'
};
function icon(name,size=17){
  return '<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="'+(['play','pause'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round"><path d="'+icons[name]+'"/></svg>';
}
document.querySelectorAll('[data-icon]').forEach(el=>el.outerHTML=icon(el.dataset.icon));
const controlled=DATA.moving[0].panel;
const ui={mode:'dynamic',scenario:'moving',strategy:'dynamic',p:controlled,step:Math.round(.52*(DATA.moving.length-1)),running:false,lens:'receiver'};
let displayed, timerID=0, messageID=0;
const setText=(key,s)=>{$(key).textContent=s};
const isStatic=()=>ui.mode==='static';
const series=()=>DATA[ui.scenario];
const last=()=>series().length-1;
function toast(message){
  clearTimeout(messageID);setText('toast',message);$('toast').hidden=false;
  messageID=setTimeout(()=>$('toast').hidden=true,3600);
}
function selectGroup(key,value){
  document.querySelectorAll('[data-'+key+']').forEach(btn=>{
    const match=btn.dataset[key]===value;
    btn.classList.toggle('chosen',match);btn.setAttribute('aria-pressed',String(match));
  });
}
function currentFrame(){
  const still=isStatic(), p=ui.p, optimized=ui.strategy===(still?'aps':'dynamic');
  const row=still?DATA.static[optimized?0:1]:series()[ui.step];
  const state=row[ui.strategy];
  const alt=still?DATA.static[1].center:row.static;
  const points=DATA.aims.map(a=>still&&!optimized?a.slice(2,4):a.slice(0,2));
  if(!still&&optimized)points[controlled]=[row.azimuth_deg,row.z_m];
  const ref=still?DATA.aims[p].slice(2,4):DATA.aims[p].slice(0,2);
  const trail=!still&&optimized&&p===controlled?series().slice(0,ui.step+1).map(r=>[r.azimuth_deg,r.z_m]):[ref,points[p]];
  return {row,p,points,ref,trail,state,delta:state.power-alt.power,optimized};
}
// Event shortcuts follow the active simulation and strategy, including runs on other sectors.
let eventKey='';
function updateEvents(f){
  const key=ui.scenario+'/'+ui.strategy;
  if(eventKey!==key){
    const rows=series(), state=r=>r[ui.strategy];
    const worst=score=>rows.reduce((best,r,i)=>score(r)>score(rows[best])?i:best,0);
    const events=ui.scenario==='sudden'?
      [['遮云',rows.findIndex(r=>r.cloud)],['云散',rows.findIndex((r,i)=>i&&rows[i-1].cloud&&!r.cloud)]]:
      [['遮挡最强',worst(r=>-r.transmittance)],['功率差最大',worst(r=>r.dynamic.power-r.static.power)]];
    events.push(['峰温',worst(r=>state(r).worst_peak)]);
    $('events').replaceChildren();
    for(const [title,index] of events){
      if(index<0)continue;
      const btn=document.createElement('button');
      btn.dataset.frame=index;
      btn.textContent=title;
      const time=document.createElement('span');
      time.textContent=clock(rows[index].sec);btn.append(time);
      btn.onclick=()=>seek(index);
      $('events').append(btn);
    }
    eventKey=key;
  }
  for(const btn of $('events').children){
    btn.setAttribute('aria-pressed',String(+btn.dataset.frame===ui.step));
  }
  const s=f.state, net=s.restored-s.removed;
  $('actionsNow').innerHTML='<span>撤镜 <b>'+count(s.removed)+'</b></span><span>投镜 <b>'+count(s.restored)+'</b></span><span>散焦 <b>'+count(s.off)+'</b></span>';
  $('actionsNow').title='全场与上一帧相比，改变投入状态 '+count(s.removed+s.restored)+' 面。当前散焦共 '+count(s.off)+' 面。';
  setText('net',net?(net>0?'+':'−')+count(Math.abs(net)):'');
  $('net').classList.toggle('negative',net<0);
}
function drawTimeline(){
  const [c,w,h]=surface($('timeline'),2);
  if(!w||isStatic())return;
  const data=series(), length=data.at(-1).sec;
  const x=t=>9+(w-18)*t/length,y=r=>9+(h-31)*(1-r.transmittance);
  const base=h-19, g=c.createLinearGradient(0,6,0,base);
  g.addColorStop(0,'#5de7cc3a');g.addColorStop(1,'#5de7cc02');
  path(c,[[9,base],[w-9,base]],'#2b4056');
  const points=[];
  const abrupt=ui.scenario==='sudden';
  data.forEach((r,i)=>{
    if(abrupt&&i)points.push([x(r.sec),y(data[i-1])]);
    points.push([x(r.sec),y(r)]);
  });
  path(c,points.concat([[w-9,base],[9,base]]),null,0,g,true);
  const ticks=w<360?3:w<600?4:6;
  for(let j=0;j<=ticks;j++){
    const t=j===ticks?length:Math.min(length,Math.round(j*length/ticks/30)*30);
    path(c,[[x(t),5],[x(t),base]],'#4b6a864d',.8);
    label(c,clock(t),x(t),h-6,'#90a7bc',10,!j?'left':j===ticks?'right':'center');
  }
  path(c,points,'#51867f',1.6);
  const r=data[ui.step],cx=x(r.sec),cy=y(r);
  c.save();c.beginPath();c.rect(0,0,cx,h);c.clip();path(c,points,TAU_COLOR,2);c.restore();
  path(c,[[cx,2],[cx,base+1]],'#deffff',1);
  glow(c,cx,cy,13,'#79ffef6e');disc(c,cx,cy,4,TAU_COLOR,'#e7fffe',1.4);
}
function initRoutes(){
  for(const [name,route] of Object.entries(M.paths)){
    const body=$('route'+name);
    body.innerHTML='<div class="saltTop"><b>'+name+' 路</b><span></span><strong></strong></div><div class="route"></div>';
    const list=body.lastElementChild;
    route.forEach((panel,i)=>{
      if(i===4)list.insertAdjacentHTML('beforeend','<span title="交叉换侧">'+icon('arrow',14)+'</span>');
      const button=document.createElement('button');
      button.textContent=panel;button.dataset.panel=panels.indexOf(panel);
      button.onclick=()=>selectPanel(panels.indexOf(panel));list.append(button);
    });
  }
  $('allPanels').classList.add('panelRow');
  for(let p=0;p<panels.length;p++){
    const button=document.createElement('button');
    button.dataset.panel=p;button.append(panels[p],document.createElement('small'));
    button.onclick=()=>selectPanel(p);
    $('allPanels').append(button);
    $('panel').add(new Option(panels[p],p));
    $('controlled').add(new Option(panels[p]+' · '+count(DATA.aims[p][4])+' 面定日镜',panels[p]));
  }
  $('panel').value=ui.p;
}
function updateRoutes(f){
  for(const [name,route] of Object.entries(M.paths)){
    const body=$('route'+name), last=f.state.circuit[panels.indexOf(route.at(-1))];
    const header=body.firstElementChild;
    header.children[1].textContent=fmt(last[3],1)+' kg/s';
    header.children[2].textContent=fmt(last[2],1)+' °C';
    header.children[2].title='支路出口盐温';
    if(!isStatic())header.title='泵目标流量 '+fmt(f.row['requested_'+name.toLowerCase()+'_kg_s'],1)+' kg/s';
    else header.title='设计等分流量';
    header.children[2].style.color=last[2]>565?'#ff8368':last[2]>563?GOLD:'';
  }
  document.querySelectorAll('[data-panel]').forEach(btn=>{
    const p=Number(btn.dataset.panel),r=f.state.circuit[p],az=f.points[p][0],z=f.points[p][1];
    btn.title=panels[p]+'  '+fmt(az)+'° / '+fmt(z)+' m\n'+fmt(r[0])+' MWₜₕ  '+fmt(r[1],1)+' → '+fmt(r[2],1)+' °C';
    btn.classList.toggle('selected',p===f.p);btn.setAttribute('aria-pressed',String(p===f.p));
    if(btn.firstElementChild)btn.firstElementChild.textContent=fmt(z,1)+' m';
  });
  const [q,tin,tout]=f.state.circuit[f.p];
  $('selectedHeat').innerHTML='<b>'+panels[f.p]+'</b><span>'+fmt(q,2)+' MWₜₕ</span><span>'+fmt(tin,1)+' → '+fmt(tout,1)+' °C</span>';
  $('selectedHeat').title='本屏吸收功率与进出口盐温';
  $('thermalPeak').hidden=isStatic();
  if(!isStatic()){
    const s=f.state;
    $('thermalPeak').innerHTML='<span>五档峰温 · '+s.worst_branch+' 路 · '+fmt(s.worst_mass/1000,2)+' t</span><b>'+fmt(s.worst_peak,2)+' °C</b>';
    $('thermalPeak').title='五档盐量中最热的支路在本周期第 '+fmt(s.worst_offset,2)+' 秒达到峰值。基准盐量下峰温为 '+fmt(s.interval_peak,2)+' °C，以上盐温为周期末预测值。';
    $('thermalPeak').classList.toggle('near',s.worst_peak>=563);
  }
}
function updateMetrics(f){
  const r=f.row,s=f.state,p=f.p,still=isStatic();
  setText('timeText',M.time.slice(0,10)+'  '+r.label);
  setText('mw',fmt(s.power));
  setText('delta',f.optimized&&Math.abs(f.delta)>=.005?signed(f.delta):'');
  $('delta').classList.toggle('negative',f.delta<0);
  $('mw').parentElement.title=still?'相对居中瞄准的吸收功率变化，单位 MWₜₕ':'相对固定起始点的吸收功率变化，单位 MWₜₕ';
  setText('afd',fmt(100*s.ratio));$('afd').classList.toggle('hot',s.ratio>1-M.margin);
  setText('warning',s.feasible?'':'复核未过');$('warning').className='negative';
  $('afd').parentElement.title='细网格最大入射热流 / AFD，校核上限 '+fmt(100*(1-M.margin),1)+'%';
  setText('on',count(M.mirrors-s.off));setText('total','/ '+count(M.mirrors));
  $('on').parentElement.title='散焦 '+count(s.off)+' 面';
  setText('transLabel',still?'直射辐照度':panels[controlled]+' 透过率');
  setText('trans',still?fmt(M.dni,1):fmt(r.transmittance*100,1));
  setText('transUnit',still?'W/m²':'%');
  const [a,z]=f.points[p];
  setText('az',fmt(a));setText('height',fmt(z));
  setText('da',signed(northDelta(a,f.ref[0]))+'°');setText('dz',signed(z-f.ref[1])+' m');
  setText('refLabel',still?'屏中心':'起始点');
  $('scale').textContent=fmt(M.incident_afd_kw_m2,0)+' kW/m²';
  setText('context',(still?'单工况 · '+panels.length+' 个扇区':panels[controlled]+' 调度 · 合成云影 · '+M.dt_s+' s / 帧')+
    '　太阳高度 '+fmt(r.sun_el_deg,1)+'°　DNI '+fmt(r.sky_dni_w_m2,0)+' W/m²');
}
function legend(f){
  const blend=cam.view==='blender';
  $('render').hidden=$('lens').hidden=!blend;
  $('field').hidden=document.querySelector('.tools').hidden=blend;
  if(blend){
    $('render').src=DATA.renders[ui.scenario][ui.lens][ui.step];
    setText('lens',ui.lens==='receiver'?'切换全场':'切换特写');
    setText('legend','Blender  /  '+panels[controlled]+' 调度 · '+(ui.lens==='receiver'?'吸热面':'全场'));
    return;
  }
  const entries=cam.view==='tower'?[['#fff','当前点'],[GOLD,isStatic()?'屏中心':'起始点'],[TAU_COLOR,'A 路'],[GOLD,'B 路']]:
    [[TAU_COLOR,panels[f.p]+' 扇区'],['#add4ee','投入镜'],['#51657b','散焦镜']];
  if(cam.view!=='tower'&&f.row.cloud)entries.push(['#a699fc','云影']);
  $('legend').innerHTML=entries.map(([col,s])=>'<span><i style="background:'+col+'"></i>'+s+'</span>').join('');
  $('beam').hidden=cam.view==='tower';
}
function refresh(){
  const available=!!DATA.renders&&ui.mode==='dynamic'&&ui.strategy==='dynamic';
  document.querySelector('[data-view="blender"]').hidden=!available;
  if(cam.view==='blender'&&!available){
    resetCamera('field',ui.p);selectGroup('view','field');
  }
  displayed=currentFrame();
  const row=displayed.row;
  $('tip').hidden=true;
  if(!isStatic()){
    $('seek').max=last();$('seek').value=ui.step;
    $('seek').setAttribute('aria-valuetext',clock(row.sec));
    setText('elapsed',clock(row.sec));setText('duration',' / '+clock(series().at(-1).sec));
    $('prev').disabled=ui.step===0;$('next').disabled=ui.step===last();
    updateEvents(displayed);drawTimeline();
  }else setText('net','');
  updateMetrics(displayed);updateRoutes(displayed);legend(displayed);detailView(displayed);scene(displayed);
}
function selectPanel(p){
  ui.p=p;$('panel').value=p;
  if(cam.view==='blender'&&p!==controlled){
    resetCamera('tower',p);selectGroup('view','tower');
  }
  if(cam.view==='tower')cam.yaw=DATA.aims[p][2];
  refresh();
}
function setMode(mode){
  pause();
  ui.mode=mode;
  const still=isStatic();
  document.body.classList.toggle('still',still);
  selectGroup('mode',mode);
  $('weather').hidden=still;$('playback').hidden=still;$('staticRow').hidden=!still;
  setText('heading',still?'扇区起始点优化':'镜场瞄准调度');
  $('strategy').replaceChildren(...(still?[new Option('静态 APS','aps'),new Option('居中瞄准','center')]:
     [new Option('动态 APS','dynamic'),new Option('固定起始点','static')]));
  ui.strategy=$('strategy').value;
  if(!still)selectPanel(controlled);else refresh();
}
function pause(){
  clearTimeout(timerID);ui.running=false;
  $('play').innerHTML=icon('play',19);$('play').setAttribute('aria-label','播放');$('play').title='播放';
}
function schedule(){
  clearTimeout(timerID);
  if(!ui.running||isStatic())return;
  const next=ui.step+1;
  if(next>last()){pause();return}
  timerID=setTimeout(()=>{
    ui.step=next;refresh();schedule();
  },(series()[next].sec-series()[ui.step].sec)*1000/parseInt($('speed').value,10));
}
function play(){
  if(isStatic())return;
  if(ui.step===last()){ui.step=0;refresh()}
  ui.running=true;
  $('play').innerHTML=icon('pause',19);$('play').setAttribute('aria-label','暂停');$('play').title='暂停';schedule();
}
function seek(i){pause();ui.step=clamp(i,0,last());refresh()}
function togglePlay(){if(ui.running)pause();else play()}
function toggleWide(){
  const wide=document.body.classList.toggle('wide');
  $('expand').innerHTML=icon(wide?'collapse':'expand');
  $('expand').setAttribute('aria-pressed',wide);
}
$('play').onclick=togglePlay;
$('prev').onclick=()=>seek(ui.step-1);$('next').onclick=()=>seek(ui.step+1);
$('seek').oninput=e=>seek(+e.target.value);$('speed').onchange=schedule;
$('restart').onclick=()=>{seek(0);play()};
$('expand').onclick=toggleWide;
$('panel').onchange=e=>selectPanel(+e.target.value);
$('strategy').onchange=e=>{ui.strategy=e.target.value;refresh()};
document.querySelectorAll('[data-mode]').forEach(el=>el.onclick=()=>setMode(el.dataset.mode));
document.querySelectorAll('[data-cloud]').forEach(el=>el.onclick=()=>{
  ui.scenario=el.dataset.cloud;selectGroup('cloud',ui.scenario);
  pause();ui.step=clamp(ui.step,0,last());
  if(ui.scenario==='sudden')ui.step=Math.max(0,series().findIndex((r,i)=>i&&series()[i-1].cloud&&!r.cloud)-1);
  selectPanel(controlled);
});
document.addEventListener('keydown',e=>{
  if($('config').open)return;
  if(e.key==='Escape'&&document.body.classList.contains('wide'))toggleWide();
  if(isStatic()||['INPUT','BUTTON','SELECT','A'].includes(e.target.tagName))return;
  if(e.code==='Space'){e.preventDefault();togglePlay()}
  if(e.code==='ArrowRight')seek(ui.step+1);
  if(e.code==='ArrowLeft')seek(ui.step-1);
});
function setView(view){
  if(view==='blender'&&ui.p!==controlled)selectPanel(controlled);
  resetCamera(view,ui.p);selectGroup('view',view);legend(displayed);scene(displayed);
}
$('lens').onclick=()=>{
  ui.lens=ui.lens==='receiver'?'field':'receiver';legend(displayed);
};
document.querySelectorAll('[data-view]').forEach(btn=>btn.onclick=()=>setView(btn.dataset.view));
let drawRequest=0;
function redraw(){
  if(drawRequest)return;
  drawRequest=requestAnimationFrame(()=>{drawRequest=0;scene(displayed)});
}
function zoom(factor){cam.zoom=clamp(cam.zoom*factor,.5,cam.view==='tower'?3:8);redraw()}
$('zoomIn').onclick=()=>zoom(1.25);$('zoomOut').onclick=()=>zoom(.8);
$('reset').onclick=()=>setView(cam.view);
$('beam').onclick=()=>{cam.rays=!cam.rays;$('beam').setAttribute('aria-pressed',String(cam.rays));redraw()};
const fieldCanvas=$('field');
let drag;
fieldCanvas.addEventListener('wheel',e=>{
  e.preventDefault();zoom(Math.exp(clamp(-e.deltaY*.0013,-.4,.4)));
},{passive:false});
function nearest(x,y,points,range){
  let best=null,d=range*range;
  for(const pt of points){
    const dist=(pt[0]-x)**2+(pt[1]-y)**2;
    if(dist<d){d=dist;best=pt}
  }
  return best;
}
function inspect(x,y){
  const hit=nearest(x,y,cam.hit,6),tip=$('tip');
  if(!hit){tip.hidden=true;return}
  const i=hit[2],m=DATA.field[i],on=displayed.state.active[i];
  const panel=panels[m[4]],a=displayed.points[m[4]];
  setText('tip',panel+'  ·  #'+m[0]+'   '+(on?'投入':'散焦')+'\nDNI  '+fmt(displayed.row.sky_dni_w_m2*hit[3],1)+' W/m²'+(on?'\n'+fmt(a[0])+'°  /  '+fmt(a[1])+' m':''));
  tip.hidden=false;
  tip.style.left=clamp(x+15,5,fieldCanvas.clientWidth-tip.offsetWidth-6)+'px';
  tip.style.top=clamp(y+13,5,fieldCanvas.clientHeight-tip.offsetHeight-6)+'px';
}
fieldCanvas.onpointerdown=e=>{
  if(e.button!==0)return;
  fieldCanvas.setPointerCapture(e.pointerId);
  $('tip').hidden=true;
  drag={x:e.clientX,y:e.clientY,yaw:cam.yaw,pitch:cam.pitch,id:e.pointerId,moved:false};
};
fieldCanvas.onpointermove=e=>{
  if(!drag){if(!ui.running&&e.pointerType!=='touch')inspect(e.offsetX,e.offsetY);return}
  if(drag.id!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(!drag.moved&&Math.hypot(dx,dy)<4)return;
  drag.moved=true;cam.yaw=(drag.yaw+dx*.36%360+360)%360;
  if(cam.view!=='top')cam.pitch=clamp(drag.pitch+dy*.22,cam.view==='tower'?1:12,cam.view==='tower'?30:86);
  redraw();
};
fieldCanvas.onpointerup=e=>{
  if(!drag||drag.id!==e.pointerId)return;
  const moved=drag.moved;drag=null;
  if(!moved){
    const select=nearest(e.offsetX,e.offsetY,cam.labels,16);
    const hit=nearest(e.offsetX,e.offsetY,cam.hit,10);
    if(select)selectPanel(select[2]);
    else if(hit)selectPanel(DATA.field[hit[2]][4]);
  }
};
fieldCanvas.onpointercancel=()=>{drag=null};
fieldCanvas.onpointerleave=()=>$('tip').hidden=true;
$('download').onclick=()=>{
  const f=displayed;
  const csv=['simulation_time_utc8,scenario,strategy,id,panel,x_m,y_m,z_m,online,dni_w_m2,aim_azimuth_deg,aim_z_m,target_x_m,target_y_m'];
  DATA.field.forEach(([id,x,y,z,p],i)=>{
    const [az,h]=f.points[p], [tx,ty]=polar(az,M.diameter/2,h);
    const on=f.state.active[i],dni=f.row.sky_dni_w_m2*cloudTau(f.row,x,y);
    csv.push([M.time.slice(0,10)+' '+f.row.label,isStatic()?'clear':ui.scenario,ui.strategy,id,panels[p],
      x,y,z,on,fmt(dni,4),...(on?[fmt(az,6),fmt(h,6),fmt(tx,6),fmt(ty,6)]:['','','',''])].join(','));
  });
  const blob=new Blob(['\ufeff'+csv.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});
  const link=document.createElement('a');
  link.href=URL.createObjectURL(blob);link.download='Hami-APS-'+(isStatic()?'clear':ui.scenario)+'-'+ui.strategy+'-'+f.row.sec+'s.csv';
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
};
$('settings').onclick=()=>{pause();$('config').showModal()};
$('render').onerror=()=>{
  setView('tower');
  toast('当前渲染帧不可用，已切换到仿真热流视图');
};
$('closeConfig').onclick=()=>$('config').close();
$('start').value=M.time.slice(0,16);$('dni').value=M.dni;
$('modelInfo').textContent='入射 AFD 暂取 '+M.incident_afd_kw_m2+' kW/m²，裕度 '+fmt(M.margin*100,0)+'%，另留 '+fmt(M.extra_reserve*100,1)+'% 网格余量。两路并联，每路 8 屏串联，第 4 屏后交叉换侧。\n每屏等效盐量暂取 '+M.inventory_kg+' kg，每路流量变化上限 '+M.pump_ramp_kg_s2+' kg/s²。动态页显示未来 '+M.dt_s+' 秒的期末盐温和周期内最高出口温度，按 565°C 试算。';
$('modelInfo').textContent+='选镜时同时校核每屏 '+M.inventory_cases_kg.join('、')+' kg 五档盐量。';
let polling;
function busy(flag){
  $('run').disabled=flag;
  for(const key of ['start','dni','controlled'])$(key).disabled=flag||!DATA.server;
  $('settings').classList.toggle('busy',flag);
  document.querySelector('.status').lastChild.textContent=flag?'后台求解中':DATA.server?'仿真回放':'离线回放';
}
async function checkJob(revision=null){
  clearTimeout(polling);
  try{
    const response=await fetch('/status',{cache:'no-store'});
    if(!response.ok)throw new Error();
    const job=await response.json();
    if(!job.running&&revision!==null&&job.revision>revision){location.reload();return}
    busy(job.running);
    setText('calculation',job.message);
    if(job.running)polling=setTimeout(()=>checkJob(job.revision),1400);
    else if(revision!==null&&!$('config').open)toast(job.message);
  }catch{
    busy(false);setText('calculation','无法连接本机计算服务，当前回放仍可用。');
  }
}
$('runForm').onsubmit=async e=>{
  e.preventDefault();
  if(!DATA.server)return;
  const data={time:$('start').value,dni:Number($('dni').value),panel:$('controlled').value};
  busy(true);setText('calculation','正在提交工况…');
  try{
    const resp=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result=await resp.json();
    if(!resp.ok){busy(false);setText('calculation',result.message);return}
    await checkJob(result.revision);
  }catch{busy(false);setText('calculation','提交失败，请检查本机服务。')}
};
initRoutes();
$('controlled').value=panels[controlled];
if(DATA.server){
  $('afdLab').hidden=$('afdConfig').hidden=false;
  $('afdLab').style.cssText="color:#51ebd1;font-size:12px;text-decoration:none;white-space:nowrap";
  $('afdConfig').style.color='#51ebd1';
  checkJob();
}
else{
  $('run').hidden=$('offline').hidden=true;
  busy(false);setText('calculation','离线回放包含当前工况的静态与动态结果。');
}
selectGroup('cloud',ui.scenario);selectGroup('view',cam.view);
setMode('dynamic');
const resizeObserver=new ResizeObserver(()=>{redraw();detailView(displayed);drawTimeline()});
for(const el of [fieldCanvas,$('detail'),$('timeline')])resizeObserver.observe(el);
