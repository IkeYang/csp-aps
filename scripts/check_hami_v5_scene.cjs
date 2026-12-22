'use strict';
// Browser-side inspection of the actual rendered buffers. The layout CSV is local only.
const {chromium}=require('playwright');
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {execFileSync}=require('node:child_process');
const url=(process.env.HAMI_V5_URL||'http://127.0.0.1:8766/').replace(/\/$/,'')+'/';
const mode=process.env.HAMI_SCENE_BACKEND||(process.env.HAMI_BROWSER_NATIVE?'native':'swiftshader');
if(!['127.0.0.1','localhost','[::1]'].includes(new URL(url).hostname))throw Error('Use an isolated local monitor');
const args={
 native:['--ignore-gpu-blocklist','--enable-gpu','--enable-webgl','--use-gl=angle','--use-angle=vulkan',
  '--enable-features=Vulkan','--use-vulkan=native','--disable-vulkan-surface'],
 canvas:['--disable-webgl'],swiftshader:['--use-angle=swiftshader','--enable-webgl','--enable-unsafe-swiftshader']
}[mode];
assert(args);
const dir=process.env.HAMI_V5_BROWSER_DIR||'results/hami_v5/acceptance/scene-'+mode;
fs.mkdirSync(dir,{recursive:true});
const file=name=>path.join(dir,name);
const result={requested:mode,configuration:[],picks:[],timings:[],errors:[],warnings:[]},checks=[];
function save(){
 fs.writeFileSync(file('scene.json'),JSON.stringify({...result,checks},null,2)+'\n')
}
function check(id,value,detail){
 checks.push({id,pass:!!value,detail});save();console.log(value?'PASS':'FAIL',id,detail??'')
}
function csv(v){
 const s=String(v);
 return /[",\r\n]/.test(s)?'"'+s.replaceAll('"','""')+'"':s
}
async function run(){
 const browser=await chromium.launch({args,headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE_PATH});
 const p=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1,reducedMotion:'reduce'});
 p.on('pageerror',e=>result.errors.push(e.stack||String(e)));
 p.on('console',m=>{if(['warning','error'].includes(m.type()))result[m.type()==='error'?'errors':'warnings'].push(m.text().slice(0,320))});
 p.setDefaultTimeout(45000);
 const l=x=>p.locator(x),capture=async name=>l('#field-canvas').screenshot({path:file(name+'.png'),animations:'disabled'});
 const ready=async()=>p.waitForFunction(()=>HamiApp.viewer?.drawn&&HamiApp.viewer.basis&&!HamiApp.viewer.motion&&
   !HamiApp.viewer.canvas.dataset.degraded&&HamiApp.viewer.drawn===HamiApp.visual);
 async function record(name,initial=false){
  await ready();
  const data=await p.evaluate(({initial})=>{
   const v=HamiApp.viewer, f=v.drawn, rows=v.exportRows(),canvas=v.canvas;
   const C=HamiScene.core;
   let error=0;
   for(const a of rows.rows){
    const j=a[4];
    if(String(f.s.ids[j])!==String(a[0])||a[5]!==f.s.kks[j]||a[6]!==f.s.panels[f.s.sectors[j]])throw Error('ID or sector mismatch');
    const m=C.mirror(f,j);
    error=Math.max(error,...m.normal.map((x,k)=>Math.abs(a[k+12]-x)))
   }
   const positions=rows.rows.map(a=>a.slice(0,4).join(',')).join('\n');
   const xy=rows.rows.length;
   return {source:rows.source,mode:v.drawEngine.mode,renderer:v.drawEngine.renderer,asset:rows.asset,
    frame:rows.frame,layout:rows.layout,location:rows.locationSha,precision:rows.precision,n:xy,
    normalError:error,online:rows.rows.filter(a=>a[8]).length,available:rows.rows.filter(a=>a[7]).length,
    visible:rows.rows.filter(a=>a[9]).length,subsets:rows.subsets,viewport:[canvas.clientWidth,canvas.clientHeight],
    dpr:devicePixelRatio,buffer:[canvas.width,canvas.height],camera:v.saved(),picked:v.options.mirror,
    selectedLevel:rows.rows[v.options.mirror]?.[10],layer:v.options.layer,grade:rows.rows.reduce((a,r)=>{
      const h=r[3]-r[11];a[0]=Math.min(a[0],h);a[1]=Math.max(a[1],h);return a
    },[Infinity,-Infinity]),positions,rows:initial?rows.rows:null,columns:rows.columns}
  },{initial});
  if(initial)fs.writeFileSync(file('instances.csv'),[data.columns,...data.rows].map(row=>row.map(csv).join(',')).join('\n')+'\n');
  data.positionSha=createHash('sha256').update(data.positions).digest('hex');
  delete data.positions;delete data.rows;
  if(initial){
   const ok=mode==='canvas'?data.source.includes('Canvas'):mode==='native'?data.renderer&&!/swiftshader|llvmpipe|software/i.test(data.renderer):/swiftshader/i.test(data.renderer);
   check('actual-'+mode,ok,data.renderer||data.source)
  }
  result.configuration.push({name,...data});
  check('positions-'+name,data.positionSha===result.configuration[0].positionSha&&data.n>0&&data.normalError<1e-4,data.n);
  if(data.picked!=null)check('selected-lod-'+name,data.selectedLevel===2,data.selectedLevel);
  return data
 }
 const system=await browser.newBrowserCDPSession();
 async function memory(label){
  const processes=(await system.send('SystemInfo.getProcessInfo')).processInfo;
  const counts={},ids=new Set(processes.map(p=>p.id));
  let rss=0,gpu=null;
  for(const {id,type} of processes){
   try{
    const size=Number(fs.readFileSync(`/proc/${id}/status`,'utf8').match(/^VmRSS:\s+(\d+)/m)?.[1]||0)/1024;
    counts[type]=(counts[type]||0)+size;rss+=size
   }catch{}
  }
  if(mode==='native')try{
   const lines=execFileSync('nvidia-smi',['pmon','-c','1','-s','m'],{timeout:2500,encoding:'utf8',stdio:['ignore','pipe','ignore']}).split('\n');
   for(const line of lines){
    const [device,pid,,fb]=line.trim().split(/\s+/);
    if(ids.has(Number(pid))&&Number.isFinite(Number(fb))){gpu=gpu||{};gpu[device]=(gpu[device]||0)+Number(fb)}
   }
  }catch{}
  (result.resources??=[]).push({label,rssMiB:rss||null,byProcessMiB:counts,framebufferMiB:gpu});
 }
 async function profile(label,count){
  const summary=await p.evaluate(async count=>{
   const v=HamiApp.viewer,c=v.canvas,bounds=c.getBoundingClientRect();
   const coords=[bounds.left+bounds.width*.6,bounds.top+bounds.height*.5];
   const draw=[],times=[],indices=[],quality=[];
   const start=performance.now();
   // Drive the public camera interface. Frame intervals include browser scheduling,
   // GPU compositing and ongoing live frame ingestion, never only GPU command setup.
   const cam=v.saved();
   let prev=start;
   for(let j=0;j<count+8;j++){
    const t=performance.now();
    const here={...cam,yaw:cam.yaw+.11*Math.sin(j/29)};
    v.fastUntil=t+150;v.share(here);
    await new Promise(resolve=>requestAnimationFrame(resolve));
    const end=performance.now();
    if(j>=8){
     draw.push(end-t);times.push(end-prev);indices.push(v.drawn.raw.id);quality.push(c.width+'x'+c.height)
    }
    prev=end
   }
   v.share(cam);
   return {draw,times,coords,physicalFrames:new Set(indices).size,buffer:[...new Set(quality)],heap:performance.memory?.usedJSHeapSize}
  },count);
  const stats=a=>{const s=a.slice().sort((x,y)=>x-y);return [0.50,0.95].map(k=>s[Math.max(0,Math.ceil(s.length*k)-1)])};
  const ms=stats(summary.draw);
  result.timings.push({label,...summary,p50:ms[0],p95:ms[1],fps50:1000/ms[0],
   over33ms:summary.draw.filter(t=>t>1000/30+.6).length});save()
 }
 try{
  const start=Date.now();
  await p.goto(url);await ready();result.ttiMs=Date.now()-start;
  await l('#scene-expand').click();await p.waitForTimeout(600);
  const init=await record('hero',true);
  await capture('hero');
  await memory('initial');
  await profile('1080p-hero',+(process.env.HAMI_PROFILE_FRAMES||(mode==='native'?100:20)));
  await memory('hero-after-orbit');
  const controls=await p.evaluate(()=>{
   const v=HamiApp.viewer,f=v.drawn,C=HamiScene.core;
   const focus=f.s.ids.findIndex(x=>String(x)==='3833');
   return {focus:focus>=0?focus:0,id:String(f.s.ids[focus>=0?focus:0]),kks:f.s.kks[focus>=0?focus:0],
    sun:f.raw.sun,location:f.s.locationSha,grid:f.s.grid}
  });
  result.actual=controls;
  async function camera(name,i,layer,shot=true){
   await l('#layer').selectOption(layer,{force:true});
   await p.evaluate(({name,i})=>{
    HamiApp.select(i==null?{}:{mirror:i});HamiApp.moveCamera(name)
   },{name,i});
   await p.waitForTimeout(mode==='native'?200:650);await ready();
   check('active-'+name+'-'+layer,await p.evaluate(([name,layer])=>
     HamiApp.viewer.mode===name&&HamiApp.viewer.options.layer===layer&&HamiApp.layer===layer,[name,layer]));
   if(shot)await capture(name);
  }
  async function sampleReceiver(layer){
   await l('#layer').selectOption(layer,{force:true});
   await ready();
   const values=await p.evaluate(layer=>{
    const A=HamiApp,v=A.viewer,canvas=v.canvas,C=HamiScene.core;
    // The same drawn frame must supply both the actual atlas and the visible plot.
    v.draw(performance.now());
    const f=v.drawn,B=v.basis,s=f.s,[nz,na]=s.grid,w=canvas.width,h=canvas.height;
    if(f!==A.visual||v.options.layer!==layer||A.layer!==layer)throw Error('frame changed during pixel test');
    const heat=document.querySelector('#heat-map'),two=heat.getContext('2d').getImageData(0,0,heat.width,heat.height).data;
    const gl=v.drawEngine.mode==='WebGL 2'?canvas.getContext('webgl2'):null;
    const buf=gl?new Uint8Array(w*h*4):canvas.getContext('2d').getImageData(0,0,w,h).data;
    if(gl)gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,buf);
    const samples=[],rgb=(buf,k)=>Array.from(buf.slice(k*4,k*4+3));
    const panel=Math.floor((A.pick.cell%na)*16/na);
    for(const ix of [2,4,7,9])for(const iz of [7,16,25,34,39]){
     const x=ix+na/16*panel,cell=x+iz*na,pos=C.spotOf(s,cell);
     // Avoid text, outlines, seams and selected markers, fixed before readback.
     const hx=(x+.5)*heat.width/na,hy=(iz+.5)*heat.height/nz;
     const plotted=A.pick.cell;
     // See plots.heatmap: 8 px radius plus dark outline. The rotated
     // independent square extends 8*sqrt(2) px before its outline.
     if(Math.hypot(hx-(plotted%na+.5)*heat.width/na,hy-(Math.floor(plotted/na)+.5)*heat.height/nz)<=12)continue;
     const probe=f.raw.witness;
     if(layer==='margin'&&probe&&Math.hypot(hx-probe.az_deg*heat.width/360,
       hy-(probe.z_m-s.receiver.bottom)*heat.height/s.receiver.height)<=16)continue;
     const pt=C.polar(pos.az*Math.PI/180,s.receiver.radius,pos.z);
     const [u,t]=B.project(pt),px=Math.floor(u*w/canvas.clientWidth),py=Math.floor(t*h/canvas.clientHeight);
     if(px<2||py<2||px>w-3||py>h-3)continue;
     if(B.markers.some(m=>Math.hypot(u-m.x,t-m.y)<=m.radius+4))continue;
     const a=Math.floor((x+.5)*heat.width/na),b=Math.floor((nz-iz-.5)*heat.height/nz);
     const wanted=C.color(layer,f[layer][cell]);
     const scene=rgb(buf,px+(gl?h-1-py:py)*w),plot=rgb(two,a+heat.width*b);
     const error=v=>Math.max(...wanted.map((c,j)=>Math.abs(c-v[j])));
     samples.push({cell,value:f[layer][cell],wanted,scene,plot,px,py,error:Math.max(error(scene),error(plot))})
    }
    return {layer,samples,markers:B.markers,frame:f.raw.id,check:f.s.check,grid:s.grid,api:gl?'readPixels':'getImageData'}
   },layer);
   (result.pixels??=[]).push(values);
   check('physical-selection-'+layer,values.markers.some(x=>!x.witness),values.markers);
   check('2d-and-scene-'+layer,values.samples.length>=10&&values.samples.every(v=>v.error<=1),
     {n:values.samples.length,max:Math.max(...values.samples.map(v=>v.error))})
  }
  await camera('aerial',null,'fd');await record('aerial');
  await camera('low',null,'material');await camera('tower',null,'material');
  const i=controls.focus;
  for(const name of ['front','side','back','bottom']){
   await camera(name,i,'material');

   await ready();await p.waitForTimeout(130);
   const v=await record(name);
   const picked=await p.evaluate(i=>{
    const v=HamiApp.viewer,f=v.drawn,C=HamiScene.core,m=C.mirror(f,i),s=f.s;
    const project=p=>{const pt=v.basis.project(p);return {p,pt,hit:C.pick(v.basis,f,pt[0],pt[1])}};
    const grade=C.height(s,...m.xyz.slice(0,2));
    return {i,glass:project(m.xyz),post:project([m.xyz[0],m.xyz[1],grade+1]),camera:v.saved()}
   },i);
   result.picks.push({name,...picked});
   check('face-'+name,picked.glass.hit.mirror===i,picked.glass.hit);
   if(name==='side'||name==='back')check('base-'+name,picked.post.hit.mirror===i,picked.post.hit);
   if(name==='front'||name==='side'){
    const point=(name==='front'?picked.glass:picked.post).pt;
    const r=await l('#field-canvas').boundingBox();
    await p.evaluate(()=>HamiApp.select({}));
    await p.mouse.click(r.x+point[0],r.y+point[1]);
    const pickedIndex=await p.evaluate(()=>HamiApp.pick?.i);
    check('pointer-'+name,pickedIndex===i,pickedIndex)
   }
  }
  await camera('hotspot',null,'margin');
  for(const layer of ['margin','fd','afd','ratio'])await sampleReceiver(layer);
  await memory('receiver');
  await camera('salt',null,'ratio');
  const probes=await p.evaluate(()=>{
   const v=HamiApp.viewer,f=v.drawn,C=HamiScene.core,s=f.s;
   const w=v.canvas.clientWidth,h=v.canvas.clientHeight;
   const at=(eye,target)=>C.pick(C.basis(C.view(eye,target,40),w,h),f,w/2,h/2);
   const pair=(a,b)=>a.map((v,i)=>v+b[i]);
   const [nz,na]=s.grid;
   const shots=[0,na-1,na*(nz-1),na*nz-1,Math.floor(na*13.5/16)+na*Math.floor(nz/2)].map(cell=>{
    const q=C.spotOf(s,cell),a=q.az*Math.PI/180,pt=C.polar(a,s.receiver.radius,q.z),eye=C.polar(a,31,q.z);
    const got=at(eye,pt);
    return {cell,where:q,hit:got,fd:f.fd[cell],afd:f.afd[cell],margin:f.margin[cell],ratio:f.ratio[cell]}
   });
   const first=C.mirror(f,0),eye=C.add(first.xyz,C.mul(first.normal,9));
   const other=C.pos(s.xyz,0);
   const behind=at([-other[0],-other[1],32],other);
   const empty=at([0,44,260],[0,30,850]);
   const a=f.c.on.findIndex((x,i)=>x&&f.light[i]>0&&f.c.power[i]>0),inactive=f.c.on.indexOf(0);
   const ray=(i,rays)=>C.fieldKit.rays(f,{mirror:i,top:null,rays});
   const policy={incident:true,reflected:true,selected:true,contributors:false,count:0,opacity:.61};
   const light=ray(a,policy),selected=C.mirror(f,a),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
   const r=C.add(C.mul(f.raw.sun,-1),C.mul(selected.normal,2*dot(selected.normal,f.raw.sun)));
   const error=Math.max(...r.map((v,i)=>Math.abs(v-selected.ray[i])));
   const noSource=inactive>=0?ray(inactive,policy).length:null;
   const allOff=ray(a,{...policy,incident:false,reflected:false}).length;
   return {shots,first:at(eye,first.xyz),behind,empty,sun:f.raw.sun,light,selected,a,inactive,noSource,allOff,error}
  });
  result.probes=probes;
  check('cylinder-centres',probes.shots.every(x=>x.hit.spot===x.cell),probes.shots.map(q=>q.where.panel));
  check('index-zero',probes.first.mirror===0,probes.first);
  check('hidden-behind-tower',probes.behind.mirror!==0,probes.behind);
  check('empty-sky',Object.keys(probes.empty).length===0,probes.empty);
  check('law-of-reflection',probes.error<1e-10&&probes.light.length===2,probes.error);
  check('rays-off',!probes.allOff&&probes.noSource===0,probes.inactive);
  const cdp=await p.context().newCDPSession(p);
  for(const [width,height,dpr] of [[1152,864,1.5],[768,920,2]]){
   await cdp.send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:dpr,mobile:false});
   await camera('aerial',null,'afd',false);
   const rec=await record('dpr-'+dpr);await capture('aerial-dpr-'+dpr);
   const border=await p.evaluate(()=>{
    const v=HamiApp.viewer,f=v.drawn,C=HamiScene.core,w=v.canvas.clientWidth,h=v.canvas.clientHeight,B=v.basis;
    let min=1;
    for(let i=0;i<f.s.ids.length;i++){
     const [x,y,z]=B.project(C.pos(f.s.xyz,i)),r=4.445*B.lens*h*.5/z;
     min=Math.min(min,(x-r)/w,(w-x-r)/w,(y-r)/h,(h-y-r)/h)
    }
    return min
   });
   check('aerial-inset-'+dpr,border>.05&&rec.dpr===dpr,border)
  }
  await cdp.send('Emulation.clearDeviceMetricsOverride');
  if(mode!=='canvas'){
   const supported=await p.evaluate(()=>{
    const v=HamiApp.viewer,gl=v.canvas.getContext('webgl2');
    const ext=gl.getExtension('WEBGL_lose_context');
    if(!ext)return false;
    v.canvas.addEventListener('webglcontextlost',()=>setTimeout(()=>ext.restoreContext(),650),{once:true});
    ext.loseContext();return true
   });
   check('context-extension',supported);
   if(supported){
    await p.waitForFunction(()=>!!HamiApp.viewer.canvas.dataset.degraded);
    const rejected=await p.evaluate(()=>{try{HamiApp.viewer.exportRows();return false}catch{return true}});
    check('no-stale-context-export',rejected);
    await p.waitForTimeout(1200);await ready();await record('restored');await capture('restored')
   }
  }
  await p.evaluate(()=>document.fullscreenElement&&document.exitFullscreen());
  await l('#camera-home').click();await p.waitForTimeout(600);
  check('reset',await p.evaluate(()=>HamiApp.viewer.mode==='hero'));
  await l('#layer').selectOption('ratio');
  await ready();
  const [download]=await Promise.all([p.waitForEvent('download'),l('#scene-snapshot').click()]);
  await download.saveAs(file('export.png'));
  check('png',fs.statSync(file('export.png')).size>5000);
  const vectors=await p.evaluate(async bytes=>{
   const im=new Image();im.src='data:image/png;base64,'+bytes;await im.decode();
   const c=document.createElement('canvas');c.width=im.width;c.height=im.height;
   const ctx=c.getContext('2d');ctx.drawImage(im,0,0);const w=Math.min(420,c.width-72);
   return [0,.25,.5,.75,1].map(t=>{
    const dx=Math.round(t*w),actual=[...ctx.getImageData(24+dx,c.height-64,1,1).data].slice(0,3);
    const expected=HamiScene.core.color('ratio',dx/w);
    return {t,actual,expected}
   })
  },fs.readFileSync(file('export.png')).toString('base64'));
  check('export-palette',vectors.every(s=>s.actual.every((c,i)=>c===s.expected[i])),vectors);
  check('page-errors',result.errors.length===0,result.errors.slice(0,3));
  assert(checks.every(c=>c.pass),'Review scene.json');
 }finally{save();await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});

