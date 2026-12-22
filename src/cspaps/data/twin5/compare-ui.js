'use strict';
// All selections refer to the frame which supplied the pixels. Never project
// an independent archive check onto a display-grid centre for comparison.
const HamiInspect=(()=>{
 const C=HamiScene.core,finite=Number.isFinite;
 const layers={margin:'复核余量',fd:'入射 FD',afd:'允许 AFD',ratio:'AFD 利用率',material:'管屏材质'};
 const targets={margin:'最小余量',fd:'最高 FD',afd:'最低 AFD',ratio:'最高利用率'};
 function stamp(f,side='left',session=null){
  const r=f.raw;
  return {source:r.kind,session:r.run||session,case:r.case||null,side,branch:r.branch||r.kind,frame:r.id,
    requested:r.requestSecond??r.offset??r.simAt,actual:r.at??r.simAt,phase:r.side,issue:r.forecastId||null,
    layout:f.s.id,grid:f.s.grid.join('x'),version:r.review?.protocol||'legacy',check:f.s.check};
 }
 function pick(hit,f,side,session){
  const meta=stamp(f,side,session);
  if(Number.isInteger(hit.spot)&&hit.spot>=0&&hit.spot<f.fd.length)
   return {...meta,type:'spot',cell:hit.spot,lock:hit.lock!==false};
  if(Number.isInteger(hit.mirror)&&f.s.kks[hit.mirror]!=null)
   return {...meta,type:'mirror',i:hit.mirror,kks:f.s.kks[hit.mirror],lock:true};
  return null;
 }
 function bind(p,f,session,layer){
  if(!p||!f||p.layout!==f.s.id||p.grid!==f.s.grid.join('x')||
     p.source!==f.raw.kind||p.session!==(f.raw.run||session)||p.branch!==(f.raw.branch||f.raw.kind))return null;
  if(p.type==='mirror'&&p.kks!==f.s.kks[p.i])return null;
  const cell=p.lock?p.cell:C.extreme(f,layer).index;
  return pick(p.type==='mirror'?{mirror:p.i}:{spot:cell,lock:p.lock},f,p.side,session)
 }
 function key(ev,f,layer,cell){
  if(!f||layer==='material')return;
  if(['Enter',' ','Home'].includes(ev.key)){ev.preventDefault();return C.extreme(f,layer).index}
  if(!['ArrowUp','ArrowDown','ArrowRight','ArrowLeft'].includes(ev.key))return;
  ev.preventDefault();
  const [nz,na]=f.s.grid,j=cell??C.extreme(f,layer).index;if(j==null)return;
  const x=j%na,y=Math.floor(j/na);
  return Math.min(nz-1,Math.max(0,y+(ev.key==='ArrowUp'?1:ev.key==='ArrowDown'?-1:0)))*na+
    (na+x+(ev.key==='ArrowRight'?1:ev.key==='ArrowLeft'?-1:0))%na
 }
 function source(f,side){
  const r=f.raw;
  return (side==='right'?'右窗 · ':side==='left'?'左窗 · ':'')+
    (r.kind==='forecast'?(r.branch==='advice'?'建议':'保持')+'预演 +'+r.offset+' s':
      r.kind==='case'?r.case+' / '+r.branch+' · '+r.at+' s · '+(r.side==='before'?'动作前':'动作后'):
       (f.s.dataset==='synthetic'?'合成示例':'虚拟实时')+' · '+(r.simAt?.slice(11,19)||'—'));
 }
 function download(body,name,mime='text/csv;charset=utf-8'){
  const a=document.createElement('a');a.download=name.replace(/[\\/:*?"<>|]/g,'-');
  a.href=URL.createObjectURL(body instanceof Blob?body:new Blob([body],{type:mime}));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000)
 }
 function csv(rows){
  return '\ufeff'+rows.map(row=>row.map(x=>{
   if(x==null||typeof x==='number'&&!finite(x))return '';
   const s=typeof x==='string'&&/^[\t\r\n =+@-]/.test(x)?"'"+x:String(x);
   return '"'+s.replaceAll('"','""')+'"'
  }).join(',')).join('\r\n')+'\r\n'
 }
 function grid(f,layer,side,p){
  const s=stamp(f,side,p?.session),x=C.extreme(f,layer),rows=[
   ['dataset','layout','session','kind','frame','side','branch','actual','requested','grid','checkRatio','layer','extreme','selected','index',
    'panel','az_deg','z_m','FD_kW_m2','AFD_kW_m2','C_kW_m2','rawMargin','checkMargin','FD/AFD','FD/C','flags','palette']];
  const base=[f.s.dataset||'candidate',s.layout,s.session,s.source,s.frame,s.side,s.branch,s.actual,s.requested,s.grid,s.check,layer];
  f.fd.forEach((q,i)=>{
    const pos=C.spotOf(f.s,i),L=f.afd[i],check=s.check*L;
    rows.push([...base,+(i===x.index),+(i===p?.cell),i,pos.panel,pos.az,pos.z,q,L,check,L-q,f.margin[i],f.ratio[i],
               check>0?q/check:null,f.flags?.[i],HamiColorBook.version])
  });
  download(csv(rows),'APS-'+s.source+'-'+s.frame+'-'+s.side+'-'+layer+'.csv')
 }
 function pointReadout(A,f,cell,side,ordered){
  const n=A.number,e=A.escape,sign=A.signed,p=C.spotOf(f.s,cell),s=f.raw.panelState?.[p.panel];
  const L=f.afd[cell],q=f.fd[cell],check=L*f.s.check,ratio=v=>v>0?n(q/v*100,3)+'%':'无定义';
  const sums=ordered.reduce((a,x,j)=>{a[j<12?0:1]+=x.q;return a},[0,0]);
  const w=f.raw.witness||f.raw.limiting;
  const flag=f.flags?.[cell],valid=f.raw.review?.valid!==false;
  const verdict=!valid?'不在限值有效域':flag&1?(q>0?'禁照区有光':'禁照区无光'):flag&2?'零容量':
      flag&128?'超过原始 AFD':flag&64?'超过复核线':flag&8?'触及复核线':flag&32?'超过求解线':'未越复核线';
  const at=f.raw.simAt||f.raw.at;
  return `<p>${e(source(f,side))} · ${e(at)} · 网格 #${cell} · ${e(verdict)}</p>
    <dl><dt>方位 / 标高</dt><dd>${n(p.az,5)}° / ${n(p.z,5)} m</dd>
    <dt>入射 FD / 允许 AFD</dt><dd>${n(q,4)} / ${n(L,4)} kW/m²</dd>
    <dt>复核线 / 求解线</dt><dd>${n(check,4)} / ${n(f.raw.review?.solve*L,4)} kW/m²</dd>
    <dt>原始余量 / 复核余量</dt><dd>${sign(L-q,4)} / ${sign(check-q,4)} kW/m²</dd>
    <dt>FD / AFD、FD / 复核线</dt><dd>${ratio(L)}、${ratio(check)}</dd>
    <dt>该屏盐温 / 分支流量</dt><dd>${n(s?.temperature,2)} ℃ / ${n(s?.flow,2)} kg/s</dd></dl>
    ${w?`<div class="inspector-empty">独立检查点 · ${e(w.panel)} · ${n(w.az_deg,5)}° / ${n(w.z_m,5)} m · 余量 ${sign(w.margin??f.raw.minMargin,4)} kW/m²。此值与以上显示格分别计算。</div>`:''}
    <h3>主要贡献镜 · 降序</h3><table><thead><tr><th>镜号 / KKS</th><th>来源扇区</th><th>入射 kW/m²</th></tr></thead><tbody>
    ${ordered.slice(0,12).map(({i,q})=>`<tr><td>${e(f.s.kks[i])}</td><td>${e(f.s.panels[f.s.sectors[i]])}</td><td>${n(q,5)}</td></tr>`).join('')}
    <tr><td>其余合计</td><td>${n(Math.max(0,ordered.length-12))} 面</td><td>${n(sums[1],5)}</td></tr></tbody></table>
    <p>逐镜重算 ${n(sums[0]+sums[1],6)} kW/m²，与后端显示格之差 ${sign(sums[0]+sums[1]-q,6)} kW/m²。镜姿态以传输精度重算，封存网格可含插值或截尾。</p>`
 }
 return {layers,targets,stamp,pick,bind,key,source,download,csv,grid,pointReadout}
})();

