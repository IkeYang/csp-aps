'use strict';
/* All maps use the weather attached to the displayed optical sample. Never use
   the latest poll as the weather source of a forecast or archived frame. */
const HamiDni=(()=>{
 const C=HamiScene.core,hi=C.scales.dni[1];
 const gradient=colors=>'linear-gradient(90deg,'+colors.map(([t,r,g,b])=>'rgb('+[r,g,b]+') '+100*t+'%').join(',')+')';
 const ramp=gradient(C.ramps.dni),changeRamp=gradient(C.ramps.dniChange);
 const lut=Array.from({length:hi+1},(_,i)=>C.color('dni',i));
 const changeLut=Array.from({length:2*hi+1},(_,i)=>C.color('dniChange',i-hi));
 const css=v=>'rgb('+lut[C.clamp(Math.round(v),0,hi)]+')';
 const imagery=new WeakMap(),layouts=new WeakMap(),mirrorIndex=new WeakMap(),anchors=new WeakMap();
 // Place labels using the actual membership of each sector. The south side
 // of the field is much shorter than the north side.
 function sectorAnchors(s){
  if(anchors.has(s))return anchors.get(s);
  const rows=s.panels.map(()=>({x:0,y:0,outer:0}));
  for(let i=0;i<s.kks.length;i++){
   const row=rows[s.sectors[i]],x=s.xyz[3*i],y=s.xyz[3*i+1];
   row.x+=x;row.y+=y;row.outer=Math.max(row.outer,Math.hypot(x,y))
  }
  const points=rows.map(({x,y,outer})=>{
   const k=.86*outer/(Math.hypot(x,y)||1);
   return {x:x*k,y:y*k}
  });
  anchors.set(s,points);return points
 }
 function featuredSector(g,base){
  let index=null,best=-Infinity,low=Infinity,high=-Infinity;
  for(let i=0;i<g.sectorMean.length;i++){
   const v=g.sectorMean[i],u=base?.sectorMean[i];
   if(!Number.isFinite(v)||base&&!Number.isFinite(u))continue;
   const d=base?v-u:v;
   low=Math.min(low,d);high=Math.max(high,d);
   const score=base?Math.abs(d):-d;
   if(score>best){best=score;index=i}
  }
  // Avoid promoting floating point noise or a field-wide change to a hot spot.
  return high-low>=.05&&(!base||best>=.05)?index:null
 }
 const covered=new WeakMap();
 function sectorShade(frame,sector){
  if(!covered.has(frame)){
   const g=frame.raw.ground,rows=frame.s.panels.map(()=>({count:0,active:0}));
   let count=0,active=0;
   // Transmission is float32 here. Only publish the detailed counts when
   // they reconcile with the full precision totals from the optical frame.
   if(g.clear>0)for(let i=0;i<frame.light.length;i++){
    if(frame.light[i]>=Math.fround(g.shadeBelow))continue;
    const r=rows[frame.s.sectors[i]];
    count++;r.count++;
    if(frame.c.on[i]){r.active++;active++}
   }
   covered.set(frame,count===g.shaded&&active===g.shadedActive?rows:null)
  }
  return covered.get(frame)?.[sector]
 }
 function position(s,i){return i==null?null:{x:s.xyz[3*i],y:s.xyz[3*i+1],mirror:i}}
 function search(s,key){
  let ids=mirrorIndex.get(s);
  if(!ids){ids=new Map(s.kks.map((k,i)=>[String(k).trim().toUpperCase(),i]));mirrorIndex.set(s,ids)}
  return ids.get(key.trim().toUpperCase())
 }
 function canvas(size){
  const cv=document.createElement('canvas');cv.width=cv.height=size;return cv
 }
 function mapOf(g){
  if(imagery.has(g))return imagery.get(g);
  const n=g.size,cv=canvas(n),c=cv.getContext('2d');
  const [w,s,e,north]=g.bounds;
  const a=g.raster?C.arr(g.raster,Uint16Array):null;
  if(!g.northUp||n<2||(n-1)*g.step!==e-w||e-w!==north-s||(a?a.length!==n*n:!Number.isFinite(g.constant)))
   throw Error('地面 DNI 网格与镜位不匹配');
  if(!a){c.fillStyle=css(g.constant);c.fillRect(0,0,n,n)}
  else{
   const pixels=c.createImageData(n,n),data=pixels.data;
   for(let k=0;k<a.length;k++){
    const rgb=lut[Math.min(hi,Math.round(a[k]*g.scale))],i=4*k;
    data[i]=rgb[0];data[i+1]=rgb[1];data[i+2]=rgb[2];data[i+3]=255
   }
   c.putImageData(pixels,0,0)
  }
  const at=(x,y)=>{
   if(!a)return g.constant;
   const u=C.clamp((x-w)/g.step,0,n-1),v=C.clamp((north-y)/g.step,0,n-1);
   const i=Math.min(n-2,Math.floor(u)),j=Math.min(n-2,Math.floor(v)),k=j*n+i;
   const row=l=>a[l]+(a[l+1]-a[l])*(u-i);
   return (row(k)+(row(k+n)-row(k))*(v-j))*g.scale
  };
  const obj={cv,at,node:k=>a?a[k]*g.scale:g.constant};
  imagery.set(g,obj);return obj
 }
 function changeImage(base,g){
  // Subtract physical samples before applying the palette. Retain just the
  // last reference for this frame when the live station keeps advancing.
  if(base.size!==g.size||base.bounds.join()!==g.bounds.join())throw Error('地面 DNI 对照网格不匹配');
  const a=mapOf(base),b=mapOf(g);
  if(b.lastBase===base)return b.change;
  const n=g.size,cv=b.change||canvas(n),c=cv.getContext('2d');
  const img=c.createImageData(n,n),data=img.data;
  for(let k=0;k<n*n;k++){
   const rgb=changeLut[hi+C.clamp(Math.round(b.node(k)-a.node(k)),-hi,hi)],i=k*4;
   data[i]=rgb[0];data[i+1]=rgb[1];data[i+2]=rgb[2];data[i+3]=255
  }
  c.putImageData(img,0,0);b.change=cv;b.lastBase=base;return cv
 }
 function layoutOf(s,g,size){
  let cache=layouts.get(s);if(!cache){cache=new Map();layouts.set(s,cache)}
  const key=[size,...g.bounds].join('/');
  if(cache.has(key))return cache.get(key);
  const cv=canvas(size),c=cv.getContext('2d'),[w,b,e,n]=g.bounds;
  const scale=size/(e-w),px=x=>(x-w)*scale,py=y=>(n-y)*scale;
  const tiny=size<=164,large=size>440,r=Math.max(.9,scale*5.9);
  c.fillStyle=tiny?'#09193464':'#07193683';
  const xy=new Float32Array(2*s.kks.length);
  for(let i=0;i<s.kks.length;i++){
   const x=xy[i*2]=px(s.xyz[3*i]),y=xy[i*2+1]=py(s.xyz[3*i+1]);
   c.fillRect(x-r/2,y-r/2,r,r)
  }
  if(!tiny){
   c.lineWidth=Math.max(.9,size/660);c.strokeStyle='#0a22364d';c.setLineDash([size/120,size/155]);
   c.beginPath();
   for(let i=-1000;i<=1500;i+=500){
    c.moveTo(px(i),0);c.lineTo(px(i),size);c.moveTo(0,py(i));c.lineTo(size,py(i))
   }
   c.stroke();c.setLineDash([]);
   const font=size*(large?.025:.061);
   c.font='bold '+font+'px system-ui';c.textAlign='center';c.fillStyle='#f6fbff';c.strokeStyle='#061730';
   c.lineWidth=font*.19;c.lineJoin='round';
   const stroke=(text,x,y)=>{c.strokeText(text,x,y);c.fillText(text,x,y)};
   const x=size-font*1.05;
   c.beginPath();c.moveTo(x,font*.4);c.lineTo(x+font*.4,font*1.55);c.lineTo(x,font*1.33);c.lineTo(x-font*.4,font*1.55);c.closePath();c.stroke();c.fill();
   stroke('N',x,font*2.65);
   const left=font*.75,baseline=size-font*.77,length=500*scale;
   c.beginPath();c.moveTo(left,baseline-font*.32);c.lineTo(left,baseline);c.lineTo(left+length,baseline);c.lineTo(left+length,baseline-font*.32);
   c.lineWidth=font*.36;c.stroke();c.lineWidth=font*.14;c.strokeStyle='#fff';c.stroke();
   c.lineWidth=font*.2;c.strokeStyle='#061730';stroke('500 m',left+length/2,baseline-font*.57);
  }
  const x=px(0),y=py(0),outer=Math.max(tiny?3:6,size*(large?.012:.024));
  c.fillStyle='#0a1a2e';c.strokeStyle='#fff';c.lineWidth=outer*.22;c.beginPath();c.arc(x,y,outer,0,2*Math.PI);c.fill();c.stroke();
  c.fillStyle='#fff';c.beginPath();c.arc(x,y,outer*.3,0,2*Math.PI);c.fill();
  const value={cv,px,py,xy,scale};cache.set(key,value);return value
 }
 function draw(cv,s,g,{sector=null,probe=null,base=null}={}){
  const size=cv.width,c=cv.getContext('2d'),image=base?changeImage(base,g):mapOf(g).cv,l=layoutOf(s,g,size);
  // Source pixels represent nodes. Clip half a pixel on each outer edge.
  c.drawImage(image,.5,.5,g.size-1,g.size-1,0,0,size,size);
  c.drawImage(l.cv,0,0);
  if(sector!=null){
   c.fillStyle='#f4feff';
   for(let i=0;i<s.kks.length;i++)if(s.sectors[i]===sector)c.fillRect(l.xy[2*i]-1.7,l.xy[2*i+1]-1.7,3.4,3.4)
  }
  if(probe){
   const x=l.px(probe.x),y=l.py(probe.y),r=size*.018;
   c.beginPath();c.arc(x,y,r,0,Math.PI*2);
   for(let k of [-1,1]){c.moveTo(x+k*r*1.2,y);c.lineTo(x+k*r*1.9,y);c.moveTo(x,y+k*r*1.2);c.lineTo(x,y+k*r*1.9)}
   c.strokeStyle='#102337';c.lineWidth=size*.007;c.stroke();c.strokeStyle='#fff';c.lineWidth=size*.003;c.stroke()
  }
 }
 function near(f,cv,ev){
  const box=cv.getBoundingClientRect(),[w,b,e,n]=f.raw.ground.bounds;
  const x=w+C.clamp((ev.clientX-box.left)/box.width)*(e-w),y=n-C.clamp((ev.clientY-box.top)/box.height)*(n-b);
  let best=14*14,mirror=null;
  const {xyz}=f.s;
  for(let i=0;i<f.s.kks.length;i++){
   const d=(x-xyz[3*i])**2+(y-xyz[3*i+1])**2;
   if(d<best){best=d;mirror=i}
  }
  return mirror==null?{x,y,mirror}:position(f.s,mirror)
 }
 function download(f,ref){
  const g=f.raw.ground,{s,c}=f;
  const rows=['scene,source,sim_at,second,offset_s,kks,sector,east_m,north_m,dni_W_m2,clear_W_m2,transmission,active'+
    (ref?',reference_scene,reference_sim_at,reference_second,reference_dni_W_m2,reference_active,difference_W_m2':'')];
  const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';
  const prefix=[f.raw.id,f.raw.kind,f.raw.simAt,f.raw.at,f.raw.offset].map(quote).join(',');
  const anchor=ref&&[ref.raw.id,ref.raw.simAt,ref.raw.at].map(quote).join(',');
  for(let i=0;i<s.kks.length;i++){
   const value=g.clear*f.light[i],row=[prefix,quote(s.kks[i]),s.panels[s.sectors[i]],s.xyz[i*3],s.xyz[i*3+1],value.toFixed(3),g.clear,f.light[i],c.on[i]];
   if(ref){
    const from=ref.raw.ground.clear*ref.light[i];
    row.push(anchor,from.toFixed(3),ref.c.on[i],(value-from).toFixed(3))
   }
   rows.push(row.join(','))
  }
  const link=document.createElement('a'),url=URL.createObjectURL(new Blob(['\ufeff',rows.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  link.href=url;link.download='DNI-'+f.raw.id.replace(/[^a-zA-Z0-9_.-]/g,'-')+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),3000)
 }
 function stamp(A,f){
  const z=f.raw;
  if(z.kind==='forecast')return (z.offset?'预测 +'+z.offset+' s':'预测起点')+' · '+A.clock(z.simAt);
  if(z.kind==='case')return '案例回放 · '+A.number(z.at,2)+' s';
  return (z.kind==='recording'?'封存片段':'虚拟实时')+' · '+A.clock(z.simAt)
 }
 function origin(z){
  if(z.kind==='forecast')return '预测值 · '+(z.branch==='advice'?'APS 建议':'保持镜位');
  if(z.kind==='case')return '封存模拟值 · '+({hold:'保持原单',aps:'动态 APS',fixed:'固定动作',conservative:'模拟保守'}[z.branch]||'仿真');
  return z.kind==='recording'?'封存虚拟采样':'虚拟实时 · 模拟值'
 }
 function inspectValue(frame,selection,sector){
  const ground=frame.raw.ground;
  if(!selection)return sector==null?ground.mean:ground.sectorMean[sector];
  return selection.mirror==null?mapOf(ground).at(selection.x,selection.y):frame.light[selection.mirror]*ground.clear
 }
 function inspectName(s,selection,sector){
  if(!selection)return sector==null?'全场镜位均值':s.panels[sector]+' 扇区';
  return selection.mirror==null?'地面插值':s.panels[s.sectors[selection.mirror]]+' · '+s.kks[selection.mirror]
 }
 // Render the visible sample before starting asynchronous PNG encoding.
 // Neither the ticker nor a later forecast can replace part of the picture.
 function report(A,f,ref,{probe,sector,change,zones,title}){
  const output=canvas(1920);output.height=1080;
  const c=output.getContext('2d'),n=A.number,g=f.raw.ground,base=ref?.raw.ground;
  const white='#eff7fb',pale='#abc2d2',line='#264051',teal='#7be6d6',up='#ffbf76',down='#7dceff';
  const diff=v=>Math.abs(v)<.05?'0.0':A.signed(v,1);
  const ink=v=>Math.abs(v)<.05?pale:v>0?up:down;
  const tx=(v,x,y,px,color=white,weight=500,align='left',max=1920)=>{
   c.font=weight+' '+px+'px system-ui, "Noto Sans CJK SC", sans-serif';
   c.fillStyle=color;c.textAlign=align;c.textBaseline='middle';c.fillText(String(v),x,y,max)
  };
  const box=(x,y,w,h,fill,r=0)=>{
   c.fillStyle=fill;
   if(!r)c.fillRect(x,y,w,h);
   else{c.beginPath();c.roundRect(x,y,w,h,r);c.fill()}
  };
  const grad=c.createLinearGradient(0,0,1800,1080);grad.addColorStop(0,'#11293a');grad.addColorStop(1,'#081622');
  box(0,0,1920,1080,grad);box(48,33,7,44,teal,3);
  tx('地面 DNI '+(ref?change?'增减对照':'分布对照':'分布'),76,55,37,white,650);
  tx('哈密一期  /  镜场与吸热器数字孪生',424,57,23,pale);
  if(title)tx(title,932,56,24,white,590,'left',499);
  else if(ref&&f.raw.kind==='forecast'){
   const gap=Math.round((Date.parse(f.raw.simAt)-Date.parse(ref.raw.simAt))/1000);
   tx(gap===0?'两图同一时刻':gap>0?'距左图采样 '+gap+' 秒':'早于左图采样 '+Math.abs(gap)+' 秒',932,56,24,white,590);
  }
  tx(origin(f.raw),1848,54,23,teal,620,'right');
  box(48,103,1824,2,line);
  const focus=featuredSector(g,base);
  function panel(frame,x,delta){
   const z=frame.raw,weather=z.ground,size=670,y=185;
   const label=frame===ref&&z.kind==='case'?'固定帧 · '+n(z.at,2)+' s':stamp(A,frame);
   tx(label,x,145,26,white,600,'left',390);
   const average=delta?'均值变化 '+diff(weather.mean-base.mean):'镜位均值 '+n(weather.mean,1);
   tx(average+' W/m²',x+size,145,23,pale,550,'right',266);
   const tile=canvas(900);
   draw(tile,frame.s,weather,{sector,probe,base:delta?base:null});
   c.save();c.beginPath();c.roundRect(x,y,size,size,15);c.clip();c.drawImage(tile,x,y,size,size);c.restore();
   if(zones){
    const [west,south,east,north]=weather.bounds;
    sectorAnchors(frame.s).forEach((a,i)=>{
     if(!weather.sectorCount[i]||(probe&&Math.abs(probe.x-a.x)<.066*(east-west)&&Math.abs(probe.y-a.y)<.047*(north-south)))return;
     const xx=x+size*(a.x-west)/(east-west),yy=y+size*(north-a.y)/(north-south);
     box(xx-21,yy-15,42,30,i===sector?'#006158':i===focus?'#77400c':'#08192cca',7);
     tx(frame.s.panels[i],xx,yy,18,white,660,'center')
    })
   }
   const bar=c.createLinearGradient(x,0,x+size,0);
   for(const [t,r,g,b] of C.ramps[delta?'dniChange':'dni'])bar.addColorStop(t,'rgb('+[r,g,b]+')');
   box(x,873,size,10,bar,5);
   const ticks=delta?['−1,200','−600','0','+600','+1,200']:['0','300','600','900','1,200+'];
   ticks.forEach((v,i)=>tx(v,x+size*i/4,906,18,pale,500,!i?'left':i===4?'right':'center'));
   const local=sector==null?null:sectorShade(frame,sector);
   tx((local?frame.s.panels[sector]:'全场')+' 受遮 '+n(local?.count??weather.shaded)+' 面',x,948,22,white,550);
   tx('其中在投 '+n(local?.active??weather.shadedActive)+' 面',x+size,948,22,pale,500,'right')
  }
  if(ref)panel(ref,48,false);
  panel(f,ref?744:48,!!ref&&change);
  if(!ref){
   box(744,130,670,839,'#142d3e',18);
   tx('镜场辐照度',780,178,26,white,620);
   tx('W/m²',1376,177,20,pale,500,'right');
   const readings=[['晴空基准',n(g.clear,1)],['镜位平均',n(g.mean,1)],['最低值',n(g.minimum,1)],['最高值',n(g.maximum,1)]];
   readings.forEach(([label,value],i)=>{
    const x=780+312*(i%2),y=247+142*Math.floor(i/2);
    tx(label,x,y,22,pale);tx(value,x,y+54,48,i===1?teal:white,620)
   });
   box(780,517,596,2,line);tx('云影覆盖',780,571,26,white,620);
   tx(n(g.shaded*100/g.count,1)+'%',1376,571,30,teal,620,'right');
   box(780,612,596,14,'#2d4d60',7);
   if(g.shaded)box(780,612,596*g.shaded/g.count,14,down,7);
   [['全部镜位',g.count],['受遮镜位',g.shaded],['云下在投',g.shadedActive],['云下未投',g.shaded-g.shadedActive]].forEach(([name,v],i)=>{
    tx(name,780,683+63*i,23,pale);tx(n(v)+' 面',1376,683+63*i,25,white,590,'right')
   })
  }
  box(1440,130,432,839,'#102637',18);
  const selected=inspectValue(f,probe,sector),v=ref?selected-inspectValue(ref,probe,sector):selected;
  tx(inspectName(f.s,probe,sector)+(ref?'变化':''),1468,172,22,pale,550,'left',381);
  tx(ref?diff(v):n(v,1),1468,228,48,ref?ink(v):teal,660,'left',274);
  tx('W/m²',1844,232,22,pale,530,'right');
  box(1468,279,376,2,line);
  tx(ref?'扇区均值变化':'扇区均值',1468,315,23,white,610);
  tx(ref?'相对左图 · W/m²':'W/m²',1844,315,18,pale,500,'right');
  const values=g.sectorMean.map((num,i)=>ref?num-base.sectorMean[i]:num);
  const max=Math.max(.1,...values.map(Math.abs)),scale=113/max;
  values.forEach((value,i)=>{
   const y=367+37.1*i,highlight=sector===i||sector==null&&i===focus;
   if(highlight)box(1454,y-17,404,34,'#254253',7);
   tx(f.s.panels[i],1468,y,19,highlight?white:pale,highlight?680:550);
   box(1519,y-3,226,6,'#2b4455',3);
   if(ref){
    box(1631,y-9,2,18,'#8ba0ae');
    if(Math.abs(value)>=.05)box(1632+scale*Math.min(0,value),y-5,scale*Math.abs(value),10,ink(value),5)
   }else if(value>0)box(1519,y-5,226*Math.min(1,value/hi),10,css(value),5);
   tx(ref?diff(value):n(value,1),1844,y,20,ref?ink(value):white,580,'right',92)
  });
  box(48,988,1824,2,line);
  tx('气象模拟  ·  '+n(g.count)+' 个镜位含未投入  ·  '+g.step+' m 网格  ·  透过率小于 '+n(g.shadeBelow*100)+'% 计受遮  ·  未计塔影和镜间遮挡',48,1018,19,pale,500,'left',1340);
  tx('内部研发   /   仅供模拟分析',1872,1018,19,teal,550,'right');
  const source=[ref,f].filter(Boolean).map(d=>d.raw.id).join('     →     ');
  tx(source,48,1051,17,pale,510,'left',1390);
  if(f.raw.simAt)tx('样本日北京时间  '+f.raw.simAt.slice(0,10),1872,1051,17,pale,500,'right');
  else tx('哈密一期   /   APS V5.0',1872,1051,17,pale,500,'right');
  const identifier=[ref,f].filter(Boolean).map(d=>d.raw.kind==='case'?d.raw.at+'s':d.raw.id).join('-');
  const prefix=f.raw.kind==='case'?f.raw.case+'-'+f.raw.branch+'-':'';
  const file='Hami-DNI-'+(prefix+identifier).replace(/[^a-zA-Z0-9_.-]/g,'-')+(sector!=null?'-'+f.s.panels[sector]:'')+(change?'-delta':'')+'.png';
  output.toBlob(blob=>{
   if(!blob){A.toast('图像编码失败，请重新导出');return}
   const link=document.createElement('a'),url=URL.createObjectURL(blob);
   link.href=url;link.download=file;link.click();setTimeout(()=>URL.revokeObjectURL(url),5000)
  },'image/png')
 }
 function strip(host,frames,s,active,fn,A){
  if(!host)return;
  if(!frames?.length){host.hidden=true;return}
  const k=frames[0].at==null?'offset':'at';
  const signature=frames.map(x=>[x.simAt??x.at,x.mean,x.clear].join(':')).join('|');
  if(host._frames!==frames&&(host._sig!==signature||host._s!==s)){
   host._sig=signature;host._s=s;host._frames=frames;
   host.replaceChildren();
   for(const d of frames){
    const btn=document.createElement('button'),cv=canvas(132),text=document.createElement('span');
    btn.type='button';btn.className='dni-step';btn.dataset.dniTime=d[k];
    const title=k==='at'?Number(d.at.toFixed(2))+' s':d.offset?'+'+d.offset+' 秒':'预测起点';
    btn.title=title+' · 镜位均值 '+A.number(d.mean,1)+' W/m²';
    text.innerHTML='<b>'+title+'</b><small>'+A.number(d.mean,1)+'</small>';
    draw(cv,s,d);btn.append(cv,text);btn.onclick=()=>fn(d[k]);host.append(btn)
   }
  }
  for(const btn of host.children)btn.setAttribute('aria-pressed',String(+btn.dataset.dniTime===active));
  host.hidden=false
 }
 function forecastStrip(host,frame,active,fn,A){
  if(!frame?.raw.groundStrip?.length){if(host)host.hidden=true;return}
  strip(host,frame.raw.groundStrip,frame.s,active,fn,A)
 }

 function mount(A,stage,ops){
  const n=A.number,e=A.escape,icon=A.icon;
  let f=null,layer=false,probe=null,hover=null,sector=null,dialog=null,signal=null;
  let paired=false,pinned=null,linked=null,change=false,zones=true,waiting=false;
  const mini=document.createElement('div');mini.className='dni-inset';mini.hidden=true;
  mini.style.setProperty('--solar-ramp',ramp);
  mini.innerHTML=`<button type="button" class="dni-open" aria-label="展开地面 DNI 分布" aria-haspopup="dialog">
   <span class="dni-head"><b>地面 DNI</b>${icon('expand')}</span>
   <span class="dni-plan"><canvas width="360" height="360" aria-label="北朝上的地面直接法向辐照度分布"></canvas></span>
   <span class="dni-key"><span>0</span><i></i><span>1,200+</span></span>
   <span class="dni-avg"><b></b><small> W/m²</small></span>
   </button><button type="button" class="dni-toggle" aria-pressed="false" aria-label="叠加地面 DNI 到三维镜场">${icon('layers')}<span>叠加到镜场</span></button>`;
  stage.append(mini);
  const get=sel=>mini.querySelector(sel),q=sel=>dialog?.querySelector(sel);
  const openButton=get('.dni-open'),toggle=get('.dni-toggle'),dots=get('canvas'),mean=get('.dni-avg b');
  let previous=null;
  function setLayer(show){
   if(layer===show)return;
   layer=show;toggle.setAttribute('aria-pressed',String(layer));
   get('.dni-toggle span').textContent=layer?'关闭叠加':'叠加到镜场';
   const views=ops.viewers().filter(Boolean),main=views[0];
   if(main&&show){
    previous={pose:main.saved(),name:main.mode,choice:ops.camera?.value};
    main.setCamera('dni');
    if(ops.camera)ops.camera.value='overhead'
   }else if(main&&previous?.pose&&main.mode==='dni'){
    main.share(previous.pose);main.mode=previous.name;
    if(ops.camera)ops.camera.value=previous.choice
   }
   if(!show)previous=null;
   for(const view of views){
    view.setOptions({dniMap:show});
    if(view!==main&&main.saved())view.share(main.saved())
   }
  }
  toggle.onclick=()=>setLayer(!layer);
  function pending(){
   mini.hidden=true;
   if(dialog?.open&&!waiting)dialog.setAttribute('aria-busy','true')
  };
  function close(){if(dialog?.open)dialog.close();dialog?.remove();dialog=null;signal?.abort();signal=null;paired=change=waiting=false;pinned=null}
  function waitForIssue(reason){
   if(!dialog?.open||!ops.offset||!f)return false;
   if(!waiting){
    waiting=true;hover=null;mini.hidden=true;
    dialog.removeAttribute('aria-busy');
    q('.dni-window').hidden=true;
    const box=document.createElement('section');box.className='dni-sync';
    box.innerHTML=`<div><canvas width="540" height="540" aria-label="等待预测期间的当前地面 DNI 分布"></canvas>
      <p class="dni-sync-time"></p></div><div><h2>等待有效预测</h2><p role="status"></p>
      <p>新一轮发布后自动恢复所选预测时刻。</p>
      <button class="button primary" type="button">返回当前分布</button></div>
      <button type="button" class="icon-button" aria-label="关闭地面 DNI 分布">${icon('x')}</button>`;
    box.querySelector('.primary').onclick=()=>ops.offset(null);
    box.querySelector('.icon-button').onclick=close;
    dialog.append(box);box.querySelector('.primary').focus({preventScroll:true})
   }
   q('.dni-sync [role=status]').textContent=reason;
   showLatest();return true
  }
  function showLatest(){
   const raw=A.liveFrame,cv=q('.dni-sync canvas'),label=q('.dni-sync-time');
   if(!raw?.raw.ground||raw.s!==f.s||raw.raw.id!==A.frame?.scene?.id||A.frame?.quality!=='good'){
    cv.getContext('2d').clearRect(0,0,cv.width,cv.height);label.textContent='同步当前采样中';return
   }
   draw(cv,raw.s,raw.raw.ground,{probe,sector});
   label.textContent=stamp(A,raw)+' · 均值 '+n(raw.raw.ground.mean,1)+' W/m²'
  }
  function openPair(base){
   if(!f||!ops.seek||base?.s!==f.s||base.raw.run!==f.raw.run||base.raw.branch!==f.raw.branch||
     base.raw.kind!=='case'||!base.raw.ground)throw Error('对照画面不属于当前案例与策略');
   probe=hover=sector=null;paired=true;change=false;pinned=base;
   if(dialog?.open)details();else open()
  }
  function clear(){
   f=null;mini.hidden=true;close();setLayer(false);probe=hover=sector=linked=null;
  }
  function linkMirror(i){
   if(!f||linked===i)return;
   linked=i;sector=hover=null;probe=position(f.s,i);
   draw(dots,f.s,f.raw.ground,{probe});
   if(dialog?.open)details()
  }
  function update(next){
   if(!next?.raw.ground||next.raw.ground.count!==next.s.kks.length){clear();return}
   if(waiting&&dialog?.open){
    waiting=false;q('.dni-sync')?.remove();q('.dni-window').hidden=false
   }
   if(f?.s!==next.s){probe=hover=sector=pinned=linked=null;paired=false}
   if(next.raw.kind==='current'){paired=false;pinned=null}
   f=next;
   const g=f.raw.ground;
   mini.hidden=false;draw(dots,f.s,g,{probe:position(f.s,linked)});
   mean.textContent=n(g.mean,1);
   openButton.title=stamp(A,f)+' · 镜位均值 '+n(g.mean,1)+' W/m² · 点击查看 16 扇区';
   mini.dataset.frame=f.raw.id;
   if(dialog?.open){dialog.removeAttribute('aria-busy');details()}
  }
  function compareLive(){return !!(dialog?.open&&(waiting||paired&&f?.raw.kind==='forecast'))}
  function reference(){
   if(!paired)return null;
   if(pinned)return pinned;
   const live=A.liveFrame;
   return live?.s===f.s&&live?.raw.id===A.frame?.scene?.id&&A.frame?.quality==='good'?live:null
  }
  function chooseSector(i){
   sector=sector===i?null:i;hover=probe=null;details()
  }
  function annotate(host,frame,focus,base){
   host.hidden=!zones||!frame;
   if(host.hidden)return;
   const {s,raw:{ground:g}}=frame;
   if(host._frame===frame&&host._base===base&&host._sector===sector&&host._focus===focus&&host._probe===probe)return;
   const [w,b,east,north]=g.bounds;
   if(host._layout!==s){
    host.replaceChildren();host._layout=s;
    sectorAnchors(s).forEach(({x,y},i)=>{
     const btn=document.createElement('button');
     btn.type='button';btn.className='dni-tag';btn.textContent=s.panels[i];
     btn.style.left=100*(x-w)/(east-w)+'%';btn.style.top=100*(north-y)/(north-b)+'%';
     btn.onclick=()=>chooseSector(i);host.append(btn)
    })
   }
   const points=sectorAnchors(s);
   for(let i=0;i<host.children.length;i++){
    const btn=host.children[i],m=g.sectorMean[i],p=points[i];
    btn.hidden=!g.sectorCount[i]||!!(probe&&Math.abs(probe.x-p.x)<.066*(east-w)&&Math.abs(probe.y-p.y)<.047*(north-b));
    btn.classList.toggle('featured',i===focus);
    btn.setAttribute('aria-pressed',String(sector===i));
    const value=base?A.signed(m-base.sectorMean[i],1):n(m,1);
    const title=s.panels[i]+' 扇区 · '+(base?'均值变化 ':'均值 ')+value+' W/m² · '+n(g.sectorCount[i])+' 个镜位';
    btn.title=title;btn.setAttribute('aria-label',title)
   }
   host._frame=frame;host._base=base;host._sector=sector;host._focus=focus;host._probe=probe
  }
  function pairInfo(ref,selection){
   const anchor=q('.dni-reference'),cv=q('.dni-other');
   const setTitle=(v,frame,caption)=>{
    v.querySelector('b').textContent=caption;
    const m=frame?.raw.ground;
    const detail=m&&sector!=null?sectorShade(frame,sector):null;
    v.querySelector('small').textContent=!m?'正在同步最新采样':detail?f.s.panels[sector]+' 受遮 '+n(detail.count)+' 面 · 其中在投 '+n(detail.active)+' 面':'均值 '+n(m.mean,1)+' W/m² · 受遮 '+n(m.shaded)+' 面'
   };
   setTitle(q('.dni-left .dni-pair-head'),f,change?'DNI 增减量 · W/m²':stamp(A,f));
   if(change){
    const v=q('.dni-left .dni-pair-head small');
    if(ref){
     const d=inspectValue(f,null,sector)-inspectValue(ref,null,sector);
     v.textContent=(sector==null?'全场':f.s.panels[sector])+' 均值变化 '+(d===0?'0.0':Math.abs(d)<.05?'< 0.05':A.signed(d,1))+' W/m²'
    }else v.textContent='等待基准帧'
   }
   setTitle(anchor,ref,pinned?'固定帧 · '+n(pinned.raw.at,2)+' s':ref?'虚拟实时 · '+A.clock(ref.raw.simAt):'虚拟实时');
   const delta=q('.dni-difference'),note=q('.dni-compare-note');
   q('.dni-export').disabled=q('.dni-save').disabled=!ref;
   if(ref){
    draw(cv,ref.s,ref.raw.ground,{sector,probe:selection});
    const name=inspectName(f.s,selection,sector);
    const a=inspectValue(ref,selection,sector),b=inspectValue(f,selection,sector),d=b-a,small=Math.abs(d)<.05;
    const diff=small?(d===0?'无变化':'变化 < 0.05 W/m²'):A.signed(d,1)+' W/m²';
    delta.innerHTML=`<span>${e(name)}</span><b>${n(a,1)} → ${n(b,1)} W/m²</b><strong class="${small?'stable':d<0?'down':''}">${e(diff)}</strong>`;
    if(!pinned){
     const seconds=Math.round((Date.parse(f.raw.simAt)-Date.parse(ref.raw.simAt))/1000);
     note.textContent=(seconds===0?'两图同一时刻':seconds>0?'距当前采样 '+seconds+' 秒':'早于当前采样 '+Math.abs(seconds)+' 秒')+(change?' · 蓝减橙增':'')
    }
   }else{
    cv.getContext('2d').clearRect(0,0,cv.width,cv.height);
    note.textContent='';
    delta.textContent='等待与当前监视匹配的地面数据'
   }
  }
  function inspect(){
   if(!f||!dialog?.open)return;
   if(waiting){showLatest();return}
   const g=f.raw.ground,selection=hover||probe,ref=reference(),cv=q('.dni-large');
   const base=ref?.raw.ground,focus=paired&&!base?null:featuredSector(g,base);
   annotate(q('.dni-left .dni-tags'),f,focus,change?base:null);
   if(paired){
    annotate(q('.dni-reference .dni-tags'),ref,focus,null);
    const target=q('.dni-focus');
    target.hidden=focus==null;
    if(focus!=null){
     const d=g.sectorMean[focus]-base.sectorMean[focus];
     const label=sector===focus?'返回全场均值':'变化最大 '+f.s.panels[focus]+' '+A.signed(d,1)+' W/m²';
     if(target.textContent!==label)target.textContent=label;
     target.setAttribute('aria-pressed',String(sector===focus));
     target.onclick=()=>chooseSector(focus)
    }
   }
   if(paired&&change&&!ref)cv.getContext('2d').clearRect(0,0,cv.width,cv.height);
   else draw(cv,f.s,g,{sector,probe:selection,base:paired&&change?ref.raw.ground:null});
   if(paired)pairInfo(ref,selection);
   const p=q('.dni-probe'),track=q('.dni-track');
   q('.dni-reset').hidden=!probe&&sector==null;
   track.hidden=probe?.mirror==null||!ops.pick;
   const placer=q('.dni-place');
   if(placer){
    placer.hidden=A.source!=='virtual'||f.raw.kind!=='current';
    placer.textContent=probe?'在此设云':'设置云影';
    placer.title=probe?'用选中位置作为起点，在工程配置中预览':'点选镜位或地面位置作为起点，也可进入配置后再选择'
   }
   if(selection){
    const {x,y,mirror:i}=selection,v=i==null?mapOf(g).at(x,y):f.light[i]*g.clear;
    const label=i==null?'地面网格插值':e(f.s.kks[i])+' · '+e(f.s.panels[f.s.sectors[i]])+' · '+(f.c.on[i]?(f.light[i]<g.shadeBelow?'云下在投':'在投'):'未投入');
    p.innerHTML=`<b>${label}</b><span>东 ${n(x,1)} m　北 ${n(y,1)} m</span><strong>${n(v,1)} W/m²</strong>`;
   }else if(sector!=null){
    const r=sectorShade(f,sector),note=r?'受遮 '+n(r.count)+' · 其中在投 '+n(r.active):'白色高亮';
    p.innerHTML=`<b>${e(f.s.panels[sector])} 扇区</b><span>${n(g.sectorCount[sector])} 面 · ${note}</span><strong>${n(g.sectorMean[sector],1)} W/m²</strong>`;
   }else{
    const guide=zones?'点扇区名高亮，点镜位查 KKS':'点选镜位查看编号、DNI 和在投状态';
    p.innerHTML=(focus==null?'<b>吸热塔为原点，北向朝上</b>':'<b>最低扇区均值　'+e(f.s.panels[focus])+' · '+n(g.sectorMean[focus],1)+' W/m²</b>')+'<span>'+guide+'</span>'
   }
  }
  function details(){
   const z=f.raw,g=z.ground,blocked=g.clear>0?100*g.shaded/g.count:0;
   const pairButton=q('.dni-compare');
   pairButton.hidden=!ops.seek&&z.kind!=='forecast';
   pairButton.setAttribute('aria-pressed',String(paired));
   pairButton.textContent=paired?'退出对照':ops.seek?'固定此刻对照':'与当前对照';
   dialog.classList.toggle('dni-paired',paired);
   if(!paired){change=false;q('.dni-export').disabled=q('.dni-save').disabled=false}
   q('.dni-change').setAttribute('aria-pressed',String(change));
   q('.dni-zones').setAttribute('aria-pressed',String(zones));
   q('.dni-change').textContent=change?'显示绝对值':'显示增减图';
   q('.dni-left .dni-legend i').style.background=change?changeRamp:ramp;
   const stops=change?['−1,200','−600','0','+600','+1,200']:['0','300','600','900','1,200+'];
   q('.dni-left .dni-legend').querySelectorAll('span').forEach((z,i)=>z.textContent=stops[i]);
   q('.dni-large').setAttribute('aria-label',change?'地面 DNI 增减图，蓝色降低，橙色升高':'地面 DNI 俯视分布，点选镜位查看详情');
   q('.dni-compare-note').textContent=paired&&pinned?(change?'相对固定帧 · 蓝色减弱，橙色增强':'左图已固定，可拖动时间轴'):'';
   q('.dni-clock').textContent=stamp(A,f);
   q('.dni-meta').textContent=origin(z)+' · '+n(g.count)+' 个镜位 · '+g.step+' m 网格';
   q('.dni-metrics').innerHTML=[
    ['镜位平均',n(g.mean,1)],['最低',n(g.minimum,1)],['最高',n(g.maximum,1)],['晴空基准',n(g.clear,1)]
   ].map(([label,val])=>'<div><small>'+label+'</small><b>'+val+'</b></div>').join('');
   q('.dni-shade').innerHTML=`<div><span>受遮镜位 <b>${n(g.shaded)}</b> 面</span><span>占比 ${n(blocked,1)}%</span></div>
    <div class="dni-coverage"><i style="width:${blocked}%"></i></div>
    <div><span>云下在投 <b>${n(g.shadedActive)}</b> 面</span><span>云下未投 ${n(g.shaded-g.shadedActive)} 面</span></div>`;
   const host=q('.dni-sectors');
   if(!host.children.length){
    // North at the top. Pair west/east rows by their actual panel names.
    for(let j=1;j<=8;j++)for(const side of ['W','E']){
     const i=f.s.panels.indexOf(side+j);
     const btn=document.createElement('button');btn.type='button';btn.dataset.dniSector=i;
     btn.innerHTML='<span>'+e(f.s.panels[i])+'</span><i><em></em></i><b></b>';
     btn.onclick=()=>chooseSector(i);host.append(btn)
    }
   }
   for(const btn of host.children){
    const i=+btn.dataset.dniSector,v=g.sectorMean[i];
    btn.setAttribute('aria-pressed',String(i===sector));
    btn.querySelector('b').textContent=n(v,1);
    btn.title=n(g.sectorCount[i])+' 面 · '+n(v,1)+' W/m²';
    const bar=btn.querySelector('em');
    bar.style.width=C.clamp(v/hi)*100+'%';bar.style.backgroundColor=css(v)
   }
   const frames=ops.frames||z.groundStrip;
   const options=q('.dni-options');
   if(ops.offset){
    const available=A.frame?.assessment?.branches?.includes('hold');
    const future=z.kind==='forecast';
    q('.dni-live').hidden=!future;
    const next=q('.dni-next'),reason=q('.dni-wait'),idle=A.frame?.current?.state==='standby';
    next.hidden=future;next.disabled=!available;
    next.textContent=available?'查看未来分布':idle?'计划外待机':'等待本轮预测';
    reason.hidden=future||!!available;
    reason.textContent=reason.hidden?'':A.frame?.assessment?.reason||'本轮预测发布后可查看未来地面分布。';
    options.hidden=!future&&!(z.kind==='current'&&A.source==='virtual');
   }
   strip(q('.dni-strip'),frames,f.s,z.offset??z.at,ops.offset||ops.seek,A);
   q('.dni-footnote').textContent=g.clear===0?'晴空基准为零，当前地面 DNI 为零。':
    (g.constant===g.clear?'晴空，场内 DNI 均一。':'透过率低于 '+n(g.shadeBelow*100)+'% 计受遮。')+'统计含未投入镜位，未计塔影和镜间遮挡。';
   if(ops.seek){
    const t=q('.dni-seek');t.value=z.at;
    const run=ops.running();
    q('.dni-play').textContent=run?'暂停':'播放';
    q('.dni-progress').textContent=n(z.at,2)+' / '+ops.end+' s'
   }
   inspect()
  }
  function open(){
   if(!f||dialog?.open)return;
   dialog=document.createElement('dialog');dialog.className='dni-dialog';dialog.setAttribute('aria-label','地面 DNI 分布');
   dialog.style.setProperty('--solar-ramp',ramp);
   dialog.innerHTML=`<div class="dni-window">
    <header><div><div class="dni-title"><h2>地面 DNI 分布</h2><span class="dni-clock"></span>
     <button type="button" class="dni-zones" aria-label="显示镜场扇区标注" title="点图中扇区名可高亮对应镜位，关闭标注可查看下方镜位">${icon('field')}扇区</button></div>
    <p class="dni-meta"></p></div><div>
    <form class="dni-find" role="search">
     <input type="search" aria-label="按 KKS 查镜位" maxlength="48" autocomplete="off" placeholder="输入 KKS 定位" spellcheck="false" required>
     <button type="submit" aria-label="查找镜位" title="查找镜位">${icon('crosshair')}</button>
     <button type="button" class="dni-reset" aria-label="清除地面图选择" title="清除地面图选择" hidden>${icon('x')}</button>
     <span role="status" hidden>未找到该镜号，请输入完整 KKS</span>
    </form>
    <button type="button" class="button dni-compare" hidden></button>
    <button type="button" class="icon-button dni-save" title="保存 1080p 分布图，包含时间、图例和扇区读数" aria-label="保存地面 DNI 分布图 PNG">${icon('picture')}</button>
    <button type="button" class="button dni-export" title="导出所选帧逐镜 DNI" aria-label="导出逐镜 DNI">${icon('download')}<span>逐镜 CSV</span></button>
    <button type="button" class="icon-button dni-close" aria-label="关闭地面 DNI 分布">${icon('x')}</button></div></header>
    <div class="dni-body">
    <div class="dni-reference"><div class="dni-pair-head"><b></b><small></small></div>
     <div class="dni-surface"><canvas class="dni-other" width="900" height="900" aria-label="地面 DNI 基准分布，可联动查看相同位置"></canvas>
      <div class="dni-tags" role="group" aria-label="基准地面扇区"></div></div>
     <div class="dni-legend"><i></i><div><span>0</span><span>300</span><span>600</span><span>900</span><span>1,200+</span></div></div>
    </div>
    <div class="dni-left">
     <div class="dni-pair-head"><b></b><small></small></div>
     <div class="dni-surface"><canvas class="dni-large" width="900" height="900" aria-label="地面 DNI 俯视分布，点选镜位查看详情"></canvas>
      <div class="dni-tags" role="group" aria-label="所选时刻地面扇区"></div></div>
     <div class="dni-legend"><i></i><div><span>0</span><span>300</span><span>600</span><span>900</span><span>1,200+</span></div></div>
     <div class="dni-inspection"><div class="dni-probe"></div>
      <button type="button" class="text-button dni-track accent" hidden>定位此镜 ${icon('crosshair')}</button></div>
    </div>
    <section class="dni-analysis">
     <h3>镜场辐照度 <span>W/m²</span></h3><div class="dni-metrics"></div><div class="dni-shade"></div>
     <h3>扇区均值 <span>点选高亮 · W/m²</span></h3>
     <div class="dni-sectors"></div>
     <p class="dni-footnote"></p>
     <div class="dni-options" hidden>${ops.offset?'<button type="button" class="button dni-place" hidden>设置云影</button><button type="button" class="button dni-live">返回当前</button><button type="button" class="button primary dni-next">查看未来分布</button><small class="dni-wait" hidden></small>':''}</div>
    </section></div>
    <div class="dni-pair-foot"><div class="dni-difference"></div>
     <button type="button" class="text-button dni-focus" title="两时刻扇区均值的绝对变化最大，点击查看该扇区" hidden></button><span class="dni-compare-note"></span>
     <button type="button" class="text-button dni-change" aria-pressed="false">显示增减图</button></div>
    <div class="dni-transport" ${ops.seek?'':'hidden'}><button type="button" class="button dni-play"></button>
     <input class="dni-seek" type="range" aria-label="地面 DNI 案例时间" min="${ops.start||0}" max="${ops.end||1}" step="0.25">
     <small class="dni-progress"></small><button type="button" class="button dni-curve">DNI 曲线</button></div>
    <div class="dni-strip" hidden></div>
   </div>`;
   (document.fullscreenElement||document.body).append(dialog);dialog.showModal();
   signal=new AbortController();
   const opts={signal:signal.signal};
   dialog.addEventListener('close',ev=>{if(ev.target===dialog)close()},opts);
   q('.dni-close').onclick=close;
   q('.dni-zones').onclick=()=>{zones=!zones;details()};
   q('.dni-export').onclick=()=>{const ref=reference();if(!paired||ref)download(f,ref)};
   q('.dni-save').onclick=()=>{
    const ref=reference();
    if((!paired||ref)&&!dialog.hasAttribute('aria-busy'))report(A,f,ref,{probe,sector,change,zones,title:ops.title})
   };
   q('.dni-change').onclick=()=>{change=!change;details()};
   const find=q('.dni-find'),input=find.querySelector('input'),error=find.querySelector('[role=status]');
   input.oninput=()=>{error.hidden=true;input.removeAttribute('aria-invalid')};
   input.onblur=()=>{error.hidden=true};
   find.onsubmit=ev=>{
    ev.preventDefault();
    const i=search(f.s,input.value);
    if(i==null){input.focus();input.select();input.setAttribute('aria-invalid','true');error.hidden=false;return}
    input.value='';input.oninput();input.blur();
    probe=position(f.s,i);hover=sector=null;details()
   };
   q('.dni-reset').onclick=()=>{
    input.value='';input.oninput();probe=hover=sector=null;details()
   };
   q('.dni-compare').onclick=()=>{
    paired=!paired;pinned=paired&&ops.seek?f:null;
    hover=null;details();
    if(compareLive())ops.refresh?.()
   };
   q('.dni-track').onclick=()=>{const idx=probe?.mirror;if(idx!=null){close();setLayer(false);ops.pick(idx)}};
   if(ops.offset){
    q('.dni-live').onclick=()=>ops.offset(null);
    q('.dni-next').onclick=()=>ops.offset(30);
    q('.dni-place').onclick=()=>{
     if(A.source!=='virtual'||f?.raw.kind!=='current'||A.frame?.quality!=='good')return;
     A.weatherDraft={session:A.frame.session,x:+(probe?.x??170).toFixed(1),y:+(probe?.y??720).toFixed(1)};
     close();location.hash='#config'
    }
   }
   if(ops.seek){
    q('.dni-seek').oninput=ev=>ops.seek(+ev.target.value);
    q('.dni-play').onclick=()=>{ops.play();details()};
    q('.dni-curve').onclick=()=>{const p=probe?.mirror!=null?f.s.sectors[probe.mirror]:sector;close();ops.curve(p)}
   }
   for(const cv of dialog.querySelectorAll('.dni-large,.dni-other')){
    cv.onpointermove=ev=>{if(!probe&&sector==null&&ev.pointerType!=='touch'){hover=near(f,cv,ev);inspect()}};
    cv.onpointerleave=()=>{hover=null;inspect()};
    cv.onclick=ev=>{
     const chosen=near(f,cv,ev);
     probe=probe&&chosen.mirror!=null&&probe.mirror===chosen.mirror?null:chosen;
     sector=null;hover=null;details()
    }
   }
   hover=null;details();
  }
  openButton.onclick=open;
  return {clear,update,open,openPair,close,pending,waitForIssue,compareLive,inspect,linkMirror,get overlay(){return layer},destroy(){clear();mini.remove()}}
 }
 function history(A,root,info,ops){
  const z=info.groundHistory;
  if(!z){root.hidden=true;return}
  const times=z.time,N=times.length,values=C.arr(z.sectorMean,Float32Array),names=z.names;
  if(values.length!==16*N||N<2){root.hidden=true;return}
  root.style.setProperty('--solar-ramp',ramp);
  root.innerHTML=`<div class="dni-history-head"><h2>${A.icon('field')}扇区 DNI 时序</h2>
   <span class="dni-hint">拖动定位镜场 · 点扇区名看曲线</span>
   <button class="text-button accent" type="button" data-map>查看地面图 ${A.icon('expand')}</button>
   <button class="text-button accent" type="button" data-trace>扇区曲线</button>
   <button class="text-button accent" type="button" data-save>扇区 CSV ${A.icon('download')}</button>
   <span class="dni-range">0<i></i>1,200+ W/m²</span></div>
   <canvas aria-label="16 个扇区的地面 DNI 记录，左右键步进，上下键切换扇区，回车查看所选扇区曲线" tabindex="0"></canvas>
   <div class="dni-history-foot"><span class="dni-reading"></span><span>包含未投入镜位 · 各策略共用同一片云影</span></div>`;
  const cv=root.querySelector('canvas'),reading=root.querySelector('.dni-reading'),base=canvas(1);
  root.querySelector('[data-map]').onclick=ops.open;
  root.querySelector('[data-save]').onclick=()=>{
   const rows=['run,seconds,'+names.map(name=>name+'_W_m2').join(',')];
   times.forEach((t,i)=>rows.push([info.run,t,...names.map((name,j)=>values[j*N+i].toFixed(3))].join(',')));
   const link=document.createElement('a'),url=URL.createObjectURL(new Blob(['\ufeff',rows.join('\r\n')],{type:'text/csv;charset=utf-8'}));
   link.href=url;link.download=info.run+'-sector-DNI.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),3000)
  };
  let selected=0,hover=null,focus=false,shown=times[0],lastWidth=null,inspected=null;
  const trace=root.querySelector('[data-trace]');
  trace.onclick=()=>ops.curve(ops.selected()===inspected?null:inspected);
  const left=55,top=4;
  const tToX=(t,w)=>left+((t-info.start)/info.duration)*(w-left-13);
  const xToT=(x,w)=>info.start+C.clamp((x-left)/(w-left-13))*info.duration;
  const at=(row,t)=>values[row*N+C.index(times,t)];
  function render(actual,inspection){
   if(!cv.isConnected||!cv.clientWidth)return;
   shown=actual??shown;
   const {width:w,height:h}=cv.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1),rh=(h-top-24)/16;
   if(w<104||rh<2)return;
   const t=hover?.t??inspection??shown;
   const sig=[w,h,d].join();
   if(lastWidth!==sig){
    lastWidth=sig;
    cv.width=base.width=Math.round(w*d);cv.height=base.height=Math.round(h*d);
    const c=base.getContext('2d');c.scale(d,d);c.font='11px system-ui';c.textBaseline='middle';
    for(let j=0;j<16;j++){
     c.textAlign='right';c.fillStyle='#b4cbd9';c.fillText(names[j],left-8,top+rh*(j+.5));
     for(let k=0;k<N-1;k++){
      const x=tToX(times[k],w),r=tToX(times[k+1],w);
      c.fillStyle=css(values[j*N+k]);c.fillRect(x,top+j*rh,r-x+.65,rh-.9)
     }
    }
    const count=w>930?12:w>540?6:3;
    for(let j=0;j<=count;j++){
     const tt=info.start+info.duration*j/count,x=tToX(tt,w);
     c.textAlign=j===count?'right':j?'center':'left';c.fillStyle='#9cb6c7';c.fillText(A.number(tt)+' s',x,h-11);
     c.fillStyle='#18243538';c.fillRect(x,top,.8,rh*16)
    }
   }
   const c=cv.getContext('2d');c.setTransform(1,0,0,1,0,0);c.clearRect(0,0,cv.width,cv.height);c.drawImage(base,0,0);c.scale(d,d);
   let low=0;
   for(let k=1;k<16;k++)if(at(k,t)<at(low,t))low=k;
   const active=hover?.row??(focus?selected:ops.selected()??low),x=tToX(t,w);
   inspected=active;
   trace.textContent=ops.selected()===active?'仅看全场':names[active]+' 曲线';
   const line=(xx,stroke,width)=>{c.fillStyle=stroke;c.fillRect(xx-width/2,top,width,rh*16)};
   line(tToX(shown,w),'#152935d9',3.5);line(tToX(shown,w),'#fff',1.5);
   if(t!==shown)line(x,'#102438',1.5);
   const chosen=hover||focus||ops.selected()!=null;
   if(chosen){
    const y=top+rh*(active+.5);
    c.beginPath();c.arc(x,y,4,0,Math.PI*2);c.strokeStyle='#071d36';c.lineWidth=2;c.fillStyle='#fff';c.fill();c.stroke();
    c.fillStyle='#80ead6';c.font='bold 11px system-ui';c.textAlign='right';c.textBaseline='middle';c.fillText(names[active],left-8,y)
   }
   const i=C.index(times,t);
   const uniform=!chosen&&names.every((_,j)=>Math.abs(at(j,t)-at(active,t))<.05);
   reading.innerHTML='<b>'+A.number(times[i],2)+' s</b>　'+(uniform?'各扇区相同':(chosen?'选中 ':'最低 ')+A.escape(names[active]))+'　<b>'+A.number(at(active,t),1)+' W/m²</b>'
  }
  function read(ev){
   const r=cv.getBoundingClientRect(),t=xToT(ev.clientX-r.left,r.width);
   selected=C.clamp(Math.floor((ev.clientY-r.top-top)*16/(r.height-top-24)),0,15);
   hover={row:selected,t};ops.preview(t);
   if(cv.hasPointerCapture(ev.pointerId))ops.seek(t);
   render()
  }
  cv.onpointerdown=ev=>{
   const box=cv.getBoundingClientRect();
   if(ev.clientX-box.left<left){
    selected=C.clamp(Math.floor((ev.clientY-box.top-top)*16/(box.height-top-24)),0,15);
    hover=null;ops.preview(null);ops.curve(ops.selected()===selected?null:selected);return
   }
   cv.setPointerCapture(ev.pointerId);read(ev)
  };
  cv.onpointermove=read;
  cv.onpointerleave=cv.onpointercancel=()=>{hover=null;ops.preview(null);render()};
  cv.onfocus=()=>{focus=true;render()};cv.onblur=()=>{focus=false;render()};
  cv.onkeydown=ev=>{
   if(ev.key==='Enter'){ev.preventDefault();ops.curve(ops.selected()===selected?null:selected);return}
   if(!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(ev.key))return;
   ev.preventDefault();hover=null;ops.preview(null);
   if(['ArrowUp','ArrowDown'].includes(ev.key)){selected=(selected+(ev.key==='ArrowUp'?15:1))%16;render()}
   else ops.seek(shown+(ev.key==='ArrowLeft'?-1:1)*(ev.shiftKey?15:1))
  };
  const traces=new Map();
  function series(index){
   if(!traces.has(index)){
    traces.set(index,{field:'sectorDni',name:names[index]+' 扇区 · DNI',code:'weather',sector:names[index],
     rows:times.map((t,i)=>({t,sectorDni:values[index*N+i]})),color:'#68e2d0'})
   }
   return traces.get(index)
  }
  render();return {render,series}
 }
 function decorate(A,host,f){
  if(!f?.raw.groundStrip)return;
  for(const g of f.raw.groundStrip){
   const btn=host.querySelector('[data-offset="'+g.offset+'"]');
   if(!btn||btn.dataset.forecast===f.raw.forecastId)continue;
   const cv=canvas(110);draw(cv,f.s,g);
   cv.setAttribute('aria-hidden','true');btn.querySelector('canvas')?.remove();btn.prepend(cv);
   btn.dataset.forecast=f.raw.forecastId;btn.dataset.dni=A.number(g.mean,1);
   btn.title=A.clock(g.simAt)+' · 镜位平均 DNI '+A.number(g.mean,1)+' W/m²'
  }
 }
 // This is a geometry editor only. The meteorology and irradiance always
 // come from the optical model after the explicit simulation request.
 function cloudPlanner(A,form,readOnly){
  const field=key=>form.elements.namedItem(key);
  const host=form.querySelector('.cloud-planner'),hint=form.querySelector('.cloud-hint');
  const steps=[0,30,60,120,180],notes={
   short:'短云以所填坐标为第 30 秒中心，按输入速度的两倍移动。',
   wide:'大范围云遮固定在第 62 秒经过东 35 m、北 375 m。半径至少 1,390 m，速度按输入的 60% 计算。',
   local:'局部云遮以所填坐标为第 62 秒中心，随后逐渐消散。',
   break:'突发云散以所填坐标为第 62 秒中心，默认在第 104–112 秒快速恢复。',
   broken:'三片碎云相对所填坐标南北错开，速度为输入的 1.5 倍，半径和强度分片变化。',
   custom:'自定义云影从所选起点逐渐形成。方位从正北顺时针计量，90° 向东。'
  };
  let geom=A.liveGeom,t=0,loading=false;
  const map=A.liveFrame?.raw.ground||{bounds:[-1000,-620,1000,1380]};
  const [west,south,east,north]=map.bounds;
  host.innerHTML=`<div class="cloud-editor-head"><b>云影路径预览</b><span>几何示意 · 北向朝上</span></div>
   <div class="cloud-viewport">
    <canvas width="800" height="800" aria-label="虚拟云影起点，可点击或拖动，方向键微调" tabindex="0"></canvas>
    <div class="cloud-parameters">
     <div class="cloud-ticks" aria-label="查看路径时刻">${steps.map(n=>'<button type="button" data-second="'+n+'">'+(n?'+'+n+' s':'起点')+'</button>').join('')}</div>
     <div class="cloud-center" aria-live="polite"></div>
     <label>云影半径 <output></output><input type="range" min="50" max="2200" step="1" aria-label="调整预览半径"></label>
     <p>点选或拖动地图改变起点。虚线表示移动方向，圆圈表示所选时刻的范围。</p>
    </div></div><div class="cloud-note">仅预览路径，应用后到运行监视查看模型计算的地面 DNI。</div>`;
  const cv=host.querySelector('canvas'),size=cv.width,c=cv.getContext('2d'),
        data=host.querySelector('.cloud-center'),slider=host.querySelector('input'),output=host.querySelector('output');
  const buttons=[...host.querySelectorAll('button')];
  if(readOnly){cv.tabIndex=-1;slider.disabled=true;buttons.forEach(b=>b.disabled=true)}
  function render(){
   if(host.hidden||!host.isConnected)return;
   if(!geom){
    if(loading)return;
    data.textContent='正在读取工程镜位';loading=true;
    void A.api('/layout').then(raw=>{geom=HamiScene.layout(raw);render()})
     .catch(()=>{data.textContent='工程镜位不可用，请重新打开工程配置'}).finally(()=>{loading=false});
    return
   }
   const geo=layoutOf(geom,map,size),{px,py,scale}=geo;
   const grad=c.createLinearGradient(0,0,size,size);
   grad.addColorStop(0,'#57818c');grad.addColorStop(.62,'#386476');grad.addColorStop(1,'#2b475d');
   c.fillStyle=grad;c.fillRect(0,0,size,size);c.drawImage(geo.cv,0,0);
   const inputs=['x','y','radius','speed','heading'].map(field);
   if(inputs.some(v=>!Number.isFinite(v.valueAsNumber)||!v.validity.valid)){
    data.textContent='请先填写有效的坐标、半径和速度';output.value='—';return
   }
   const [x,y,radius,speed,heading]=inputs.map(z=>z.valueAsNumber);
   const bearing=heading*Math.PI/180,dx=speed*Math.sin(bearing),dy=speed*Math.cos(bearing);
   const center=i=>[x+i*dx,y+i*dy],pixel=i=>{const [e,n]=center(i);return [px(e),py(n)]};
   const [a,b]=center(t),[u,v]=pixel(t),[x0,y0]=pixel(0);
   const onMap=a>=west&&a<=east&&b>=south&&b<=north;
   data.innerHTML='<span>'+(t?'+'+t+' s':'起点')+' · '+(onMap?'云影中心':'中心已在图外')+'</span><b>东 '+A.number(a,1)+' m　北 '+A.number(b,1)+' m</b>';
   slider.value=radius;output.value=A.number(radius,0)+' m';
   const circle=(cx,cy,r,ink,border,line)=>{
    c.beginPath();c.arc(cx,cy,r,0,Math.PI*2);c.fillStyle=ink;c.fill();
    c.strokeStyle=border;c.lineWidth=line;c.stroke()
   };
   circle(u,v,radius*scale,'#09214a7a','#68ffe3',5);
   c.beginPath();c.moveTo(x0,y0);c.lineTo(...pixel(180));
   c.lineWidth=5;c.setLineDash([17,10]);c.strokeStyle='#b6fbec';c.stroke();c.setLineDash([]);
   for(const n of steps){
    const [mx,my]=pixel(n);
    if(n!==t&&(Math.hypot(mx-u,my-v)<26||(n&&speed<1)))continue;
    circle(mx,my,n===t?14:10,n===t?'#ffce73':'#9cf9f2','#0c233a',5)
   }
   if(speed>0){
    const m=Math.min(52,speed*scale*14),ax=x0+m*Math.sin(bearing),ay=y0-m*Math.cos(bearing);
    c.save();c.translate(ax,ay);c.rotate(bearing);c.beginPath();c.moveTo(0,-19);c.lineTo(14,14);c.lineTo(0,7);
    c.lineTo(-14,14);c.closePath();c.lineWidth=3;c.fillStyle='#ecfafd';c.strokeStyle='#0a2639';c.fill();c.stroke();c.restore()
   }
   buttons.forEach(btn=>btn.setAttribute('aria-pressed',String(+btn.dataset.second===t)))
  }
  const place=(x,y)=>{
   if(readOnly)return;
   t=0;field('x').value=Math.round(C.clamp(x,west,east));field('y').value=Math.round(C.clamp(y,south,north));
   field('x').dispatchEvent(new Event('input',{bubbles:true}))
  };
  function point(ev){
   const rect=cv.getBoundingClientRect();
   place(west+(ev.clientX-rect.left)*(east-west)/rect.width,north-(ev.clientY-rect.top)*(north-south)/rect.height)
  }
  cv.onpointerdown=ev=>{
   if(readOnly||!ev.isPrimary||ev.button!==0)return;
   cv.setPointerCapture(ev.pointerId);point(ev)
  };
  cv.onpointermove=ev=>{if(cv.hasPointerCapture(ev.pointerId))point(ev)};
  cv.onkeydown=ev=>{
   const dir={ArrowUp:[0,1],ArrowDown:[0,-1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[ev.key];
   if(dir&&!readOnly){
    ev.preventDefault();const step=ev.shiftKey?50:1;
    place(+field('x').value+step*dir[0],+field('y').value+step*dir[1])
   }
  };
  buttons.forEach(btn=>btn.onclick=()=>{t=+btn.dataset.second;render()});
  slider.oninput=()=>{field('radius').value=slider.value};
  form.addEventListener('input',render);
  return function update(kind){
   hint.hidden=!notes[kind];hint.textContent=notes[kind]||'';
   for(const key of ['x','y']){
    const el=field(key);el.readOnly=kind==='wide';el.closest('label').hidden=kind==='wide'
   }
   host.hidden=kind!=='custom';if(host.hidden)t=0;render()
  }
 }
 return {mount,decorate,forecastStrip,history,cloudPlanner}
})();
