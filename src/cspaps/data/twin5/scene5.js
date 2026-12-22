/* Hami V5 real-time renderer. Based on the V4 ENU geometry and optical footprint viewer. */
'use strict';
const Twin5Core=(()=>{
const pi=Math.PI,rad=pi/180,T=2*pi,clamp=(x,l=0,h=1)=>Math.min(h,Math.max(l,x)),mix=(a,b,t)=>a+(b-a)*t;
const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,k)=>a.map(x=>x*k);
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],unit=a=>mul(a,1/(Math.hypot(...a)||1)),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const polar=(a,r,z)=>[Math.sin(a)*r,Math.cos(a)*r,z];
function arr(s,Type=Float64Array){
 const a=atob(s),b=new Uint8Array(a.length);
 for(let i=0;i<a.length;i++)b[i]=a.charCodeAt(i);
 return new Type(b.buffer)
}
function pos(a,i){return [a[3*i],a[3*i+1],a[3*i+2]]}
function index(a,t,key=v=>v){
 let lo=0,hi=a.length;while(lo<hi){const j=(lo+hi)>>1;if(key(a[j])<=t+1e-8)lo=j+1;else hi=j}
 return Math.max(0,lo-1)
}
function decode(s){
 let n=s.kks.length,L=s.grid[0]*s.grid[1];
 s.xyz=arr(s.xyz);s.shape=arr(s.shape);s.trans=arr(s.trans);s.terrain=arr(s.terrain,Float32Array);
 s.sectors=arr(s.sectors,Uint8Array);s.available=arr(s.available,Uint8Array);
 for(const [id,c] of Object.entries(s.controls)){
   c.on=arr(c.on,Uint8Array);c.q=arr(c.q);
   if(c.shared_pose&&(!s.pacing||id==="0"))throw Error('分批镜面基准不匹配');
   for(const k of ['pose','power','sigma']){
     if(c.motion_patch){
       const idx=s.motion?.indices,chunk=arr(c[k]),stride=k==='pose'?2:1;
       if(!idx?.length||id==='0'||chunk.length!==idx.length*stride||idx.some(i=>!Number.isInteger(i)||i<0||i>=n))throw Error('改瞄镜组与运动记录不符');
       c[k]=s.controls[0][k].slice();
       idx.forEach((i,j)=>c[k].set(chunk.subarray(j*stride,(j+1)*stride),i*stride))
     }else c[k]=c.shared_pose?s.controls[0][k]:arr(c[k])
   }
   c.q_first??=0;
   if(c.on.length!==n||c.on.reduce((a,b)=>a+b,0)!==c.count||c.pose.length!==2*n||
      !Number.isInteger(c.q_first)||c.q_first<0||c.q.length%L||c.q.length<2*L||
      c.q_first+c.q.length/L>s.knots.length||!s.pacing&&!s.motion&&c.q.length!==L*s.knots.length||
      c.on.some((x,i)=>x>s.available[i]))throw Error('逐镜姿态、可用性或热图不一致')
 }
 if(s.xyz.length!==3*n||s.trans.length!==s.knots.length*n||s.shape.length!==L||s.panels.length!==16)throw Error('镜位或网格维度不匹配')
 for(const [name,b] of Object.entries(s.branches)){
   if(b.id!==s.id||b.branch!==name||b.frames[0].t!==s.start||b.frames.at(-1).t!==s.end||
    b.frames.some((v,i)=>!s.controls[v.action]||!Number.isFinite(v.t)||i&&v.t<b.frames[i-1].t))throw Error('分支编号或事件时钟不匹配')
    if(s.pacing||s.motion){
      for(const r of [...b.frames,...b.decisions.flatMap(d=>[...d.projection,...(d.selected?.forecast||[])])]){
        const c=s.controls[r.action],j=Math.min(index(s.knots,r.phase),s.knots.length-2)-c.q_first;
        if(j<0||(j+2)*L>c.q.length)throw Error('该帧的分批热图缺失');
      }
    }
 }
 return s
}
function frame(s,r){
 const n=s.kks.length,k=Math.min(index(s.knots,r.phase),s.knots.length-2),
 u=clamp((r.phase-s.knots[k])/(s.knots[k+1]-s.knots[k])),c=s.controls[r.action],L=s.shape.length,j=k-(c.q_first||0);
 if(j<0||(j+2)*L>c.q.length)throw Error('该帧的分批热图缺失');
 const light=new Float64Array(n),fd=new Float64Array(L),afd=new Float64Array(L),margin=new Float64Array(L),ratio=new Float64Array(L);
 let shade=0,dni=0,min=Infinity,spot=0,peak=-1,hot=0;
 for(let i=0;i<n;i++){
   let x=light[i]=mix(s.trans[k*n+i],s.trans[(k+1)*n+i],u);
   shade+=+(x<.95&&c.on[i]);dni+=x
 }
 for(let i=0;i<L;i++){
   const p=Math.floor((i%s.grid[1])*16/s.grid[1]),m=r.factor[p];
   fd[i]=mix(c.q[j*L+i],c.q[(j+1)*L+i],u);afd[i]=m==null?NaN:m*s.shape[i];
   margin[i]=s.check*afd[i]-fd[i];ratio[i]=afd[i]>0?fd[i]/afd[i]:NaN;
   if(margin[i]<min){min=margin[i];spot=i}
   if(fd[i]>peak){peak=fd[i];hot=i}
 }
 return {s,r,k,u,c,light,fd,afd,ratio,margin,spot,hot,shade,dni:dni*s.cfg.dni/n}
}
function mirror(f,i){
 const {s,c}=f,xyz=pos(s.xyz,i),a=c.pose[2*i]*rad,h=c.pose[2*i+1],aim=polar(a,s.receiver.radius,h);
 const ray=unit(sub(aim,xyz)),normal=c.on[i]?unit(add(ray,f.raw?.sun||s.sun)):[0,0,1];
 return {xyz,aim,normal,ray}
}
function spotOf(s,i){
 const [nz,na]=s.grid,az=(i%na+.5)*360/na,z=s.receiver.bottom+(Math.floor(i/na)+.5)*s.receiver.height/nz;
 return {az,z,panel:s.panels[Math.floor(az/22.5)],index:i}
}
function contributions(f,spot){
 const {s,c}=f,a=spot.az*rad,g=polar(a,s.receiver.radius,spot.z),n=polar(a,1,0),rows=[];
 for(let i=0;i<s.kks.length;i++){
   if(!c.on[i]||!f.light[i])continue;
   const az=c.pose[2*i]*rad,ax=s.receiver.radius*Math.sin(az),ay=s.receiver.radius*Math.cos(az),h=c.pose[2*i+1];
   const tx=ax-s.xyz[i*3],ty=ay-s.xyz[i*3+1],tz=h-s.xyz[i*3+2],len=Math.sqrt(tx*tx+ty*ty+tz*tz);
   const cos=-(tx*n[0]+ty*n[1])/len;if(cos<=0)continue;
   const dx=g[0]-ax,dy=g[1]-ay,dz=g[2]-h,proj=(dx*tx+dy*ty+dz*tz)/len,ds=Math.max(0,dx*dx+dy*dy+dz*dz-proj*proj);
   const inv=.5/c.sigma[i]**2,q=Math.exp(-ds*inv)*cos*c.power[i]*f.light[i]*inv/(1000*pi);
   if(q>0)rows.push({i,q})
 }
 return rows.sort((a,b)=>b.q-a.q)
}
const {ramps,scales}=HamiColorBook;
function extreme(f,layer="margin",panel=null){
 if(!f||layer==='material'||!f[layer])return {index:null,missing:0,count:0,blocked:0};
 const data=f[layer],na=f.s.grid[1],direction=(layer==='margin'||layer==='afd')?-1:1;
 let index=null,score=-Infinity,missing=0,count=0,blocked=0,violation=null;
 for(let i=0;i<data.length;i++){
   if(panel!==null&&Math.floor((i%na)*16/na)!==panel)continue;
   if(f.validMask?.[i]===0){missing++;continue}
   if((f.flags?.[i]&1)&&f.fd[i]>0){
    blocked++;
    if(violation===null||f.fd[i]>f.fd[violation])violation=i;
   }
   if(!Number.isFinite(data[i])){missing++;continue}
   count++;
   const v=direction*data[i];
   if(v>score){score=v;index=i}
 }
 return {index:violation??index,ordinary:index,violation,missing,count,blocked}
}
function legend(layer,check,flags){
 if(layer==='material')return '结构示意 · 无定量图层';
 const [lo,hi]=scales[layer],mark=layer==='ratio'&&Number.isFinite(check);
 const gradient=ramps[layer].map(([v,r,g,b])=>'rgb('+[r,g,b]+') '+(100*v)+'%').join(',');
 const ticks=HamiColorBook.ticks[layer].map((v,j)=>{
  const x=100*(v-lo)/(hi-lo),p=layer==='ratio'?Math.round(v*100):v;
  return '<b style="left:'+x+'%" class="'+(v===0&&lo<0?'zero':'')+'">'+(p<0?'−'+(-p):p)+(v===hi?'+':'')+'</b>';
 }).join('');
 return '<span class="scale-key"><i style="background:linear-gradient(90deg,'+gradient+')"></i>'+ticks+
 (mark?'<em style="left:'+(100*(check-lo)/(hi-lo))+'%"></em>':'')+'</span><span class="scale-unit">'+HamiColorBook.unit[layer]+
 (mark?' · 复核 '+Number((check*100).toFixed(3))+'%':'')+(flags?.some(v=>v&1)?' · ／禁照':'')+'</span>'
}
function color(layer,x){
 if(!Number.isFinite(x))return HamiColorBook.missing;
 const [lo,hi]=scales[layer],t=clamp((x-lo)/(hi-lo)),r=ramps[layer];let j=1;
 while(j<r.length-1&&t>r[j][0])j++;
 const p=r[j-1],q=r[j],f=(t-p[0])/(q[0]-p[0]);
 return [1,2,3].map(i=>Math.round(mix(p[i],q[i],f)))
}
function texture(f,layer,atlas=false){
 const L=f.fd.length,z=new Uint8Array(L*4);
 for(let i=0;i<L;i++){const c=(f.flags?.[i]&1)?HamiColorBook.blocked:color(layer,f[layer][i]);z[i*4]=c[0];z[i*4+1]=c[1];z[i*4+2]=c[2];z[i*4+3]=atlas&&(f.flags?.[i]&1)?0:255}
 return z
}
function view(eye,to,fov=43){
 const a=sub(eye,to),radius=Math.hypot(...a);
 return {to,radius,yaw:Math.atan2(a[0],a[1]),pitch:Math.asin(a[2]/radius),fov}
}
function basis(camera,w,h){
 const {to,radius:r,yaw:a,pitch:b}=camera;
 const eye=add(to,polar(a,r*Math.cos(b),r*Math.sin(b)));
 const d=unit(sub(to,eye)),x=Math.abs(d[2])>.9999999?[Math.cos(a)*-1,Math.sin(a),0]:unit(cross(d,[0,0,1])),y=cross(x,d),lens=1/Math.tan(camera.fov*rad/2);
 if(camera.orthographic){
   const scale=camera.orthographic/Math.min(w,h),u=mul(x,2/(scale*w)),v=mul(y,2/(scale*h)),z=mul(d,2/64000);
   const mat=new Float32Array([u[0],v[0],z[0],0,u[1],v[1],z[1],0,u[2],v[2],z[2],0,-dot(u,eye),-dot(v,eye),-1-dot(z,eye),1]);
   const origin=(sx,sy)=>add(eye,add(mul(x,(sx-w/2)*scale),mul(y,(h/2-sy)*scale)));
   const project=p=>{const delta=sub(p,eye);return [w*.5+dot(x,delta)/scale,h*.5-dot(y,delta)/scale,dot(d,delta)]};
   return {eye,d,x,y,lens:2*r/(scale*h),mat,origin,ray:()=>d,project,scale}
 }
 const u=mul(x,lens*h/w),v=mul(y,lens),far=61000,near=clamp(r*.0005,.08,1.1),A=(far+near)/(far-near),B=-2*far*near/(far-near);
 const mat=new Float32Array([u[0],v[0],A*d[0],d[0],u[1],v[1],A*d[1],d[1],u[2],v[2],A*d[2],d[2],
   -dot(u,eye),-dot(v,eye),B-A*dot(d,eye),-dot(d,eye)]);
 const ray=(sx,sy)=>unit(add(d,add(mul(x,(2*sx/w-1)*w/h/lens),mul(y,(1-2*sy/h)/lens))));
 const project=p=>{const a=sub(p,eye),z=dot(a,d);return [(1+dot(u,a)/z)*.5*w,(1-dot(v,a)/z)*.5*h,z]};
 return {eye,d,x,y,lens,mat,origin:()=>eye,ray,project}
}
function cam(name,f,index=0,panel=0){
 const {s}=f,a=(panel+.5)*pi/8,ground=pos(s.xyz,index),g=add(ground,[0,0,1]);
 const start=f.s.clouds[f.k]?.[0]||[170,720],end=f.s.clouds[f.k+1]?.[0]||start;
 const center=[mix(start[0],end[0],f.u),mix(start[1],end[1],f.u)];
 switch(name){
  case '1':return view([-260,1370,1850],[0,295,0],54);
  case '2':return view([108,346,10],[0,0,86],63);
  case '3':return view([-245,437,188],[23,50,116],42);
  case '4':return view(add(g,[6,-12,6]),[0,0,196],32);
  case '5':return view(polar(a,35,202),polar(a,3,200),41);
  case '6':return view([center[0]-280,center[1]+410,820],[center[0],center[1]-120,-3],60);
  case '7':return view([350,940,348],[102,515,50],55);
  case '8':return view(polar(a,28,200),polar(a,6.6,200),43);
  case 'mirror':return view(add(g,[9,14,7]),ground,46);
  default:return view([-245,437,188],[23,50,116],42)
 }
}
function interpolate(a,b,t){
 const y=Math.atan2(Math.sin(b.yaw-a.yaw),Math.cos(b.yaw-a.yaw));
 return {to:a.to.map((v,i)=>mix(v,b.to[i],t)),radius:Math.exp(mix(Math.log(a.radius),Math.log(b.radius),t)),
         yaw:a.yaw+y*t,pitch:mix(a.pitch,b.pitch,t),fov:mix(a.fov,b.fov,t)}
}
function height(s,x,y){
 const i=clamp((x+1600)/25,0,127.999),j=clamp((y+1600)/25,0,127.999),k=Math.floor(j)*129+Math.floor(i),
 u=i%1,v=j%1,a=s.terrain;
 return a[k]*(1-Math.max(u,v))+a[k+130]*Math.min(u,v)+a[k+1]*Math.max(0,u-v)+a[k+129]*Math.max(0,v-u)
}
function groundPick(s,B,x,y){
 const ray=B.ray(x,y);if(ray[2]>=-.001)return;
 let v=0,p;
 const eye=B.origin(x,y);
 for(let i=0;i<5;i++){p=add(eye,mul(ray,(v-eye[2])/ray[2]));v=height(s,p[0],p[1])}
 return p
}
function geometry(s){
 const V=[];
 const send=(a,n,c,t)=>V.push(...a,...n,...c,t);
 const tri=(a,b,c,color,kind=0,normal=null)=>{
   const n=normal||unit(cross(sub(b,a),sub(c,a)));
   if(Array.isArray(n[0])){send(a,n[0],color,kind);send(b,n[1],color,kind);send(c,n[2],color,kind)}
   else{send(a,n,color,kind);send(b,n,color,kind);send(c,n,color,kind)}
 };
 const quad=(a,b,c,d,col,kind=0,n=null)=>{tri(a,b,c,col,kind,n);tri(a,c,d,col,kind,n)};
 const steel=[.28,.34,.39],light=[.76,.81,.82],dark=[.08,.12,.17],ice=[.37,.88,.95],red=[.94,.37,.22];
 function cyl(x,y,r,z1,z2,c,r2=r,n=48,t=0){
   const p=(a,r,z)=>[x+r*Math.sin(a),y+r*Math.cos(a),z];
   for(let j=0;j<n;j++){
     let a=j*T/n,b=(j+1)*T/n;
     quad(p(a,r,z1),p(a,r2,z2),p(b,r2,z2),p(b,r,z1),c,t,unit(polar((a+b)/2,1,(r-r2)/(z2-z1))));
     if(t!==4)tri([x,y,z2],p(b,r2,z2),p(a,r2,z2),c,t,[0,0,1])
   }
 }
 function beam(a,b,r,c,kind=0){
   const D=unit(sub(b,a)),x=mul(unit(cross(D,Math.abs(D[2])>.94?[1,0,0]:[0,0,1])),r),y=cross(D,x);
   const e=[x,y,mul(x,-1),mul(y,-1)];
   for(let i=0;i<4;i++){const j=(i+1)%4;quad(add(a,e[i]),add(a,e[j]),add(b,e[j]),add(b,e[i]),c,kind,unit(add(e[i],e[j])))}
 }
 const at=(i,j)=>[25*i-1600,25*j-1600,s.terrain[j*129+i]];
 const normals=Array.from({length:129*129},(_,idx)=>{
   const i=idx%129,j=(idx/129)|0;
   return unit(cross(sub(at(Math.min(128,i+1),j),at(Math.max(0,i-1),j)),
     sub(at(i,Math.min(128,j+1)),at(i,Math.max(0,j-1)))))
 });
 const earth=[.67,.54,.41];
 for(let j=0;j<128;j++)for(let i=0;i<128;i++){
    const a=at(i,j),b=at(i+1,j),c=at(i+1,j+1),d=at(i,j+1),k=i+j*129;
    const [na,nb,nc,nd]=[normals[k],normals[k+1],normals[k+130],normals[k+129]];
    tri(a,b,c,earth,1,[na,nb,nc]);tri(a,c,d,earth,1,[na,nc,nd])
 }
 if(s.farTerrain){
   const {heights,stepM:step,extentM:extent,shape:[n]}=s.farTerrain;
   const xyz=new Array(n*n);
   for(let j=0;j<n;j++)for(let i=0;i<n;i++){
     const x=i*step-extent,y=j*step-extent,k=j*n+i;
     const edge=Math.max(Math.abs(x),Math.abs(y)),t=clamp((edge-1600)/1450);
     xyz[k]=[x,y,mix(height(s,x,y),heights[k],t*t*(3-2*t))];
   }
   const norm=xyz.map((_,k)=>{
     const i=k%n,j=(k/n)|0;
     return unit(cross(sub(xyz[Math.min(n-1,i+1)+n*j],xyz[Math.max(0,i-1)+n*j]),
       sub(xyz[i+n*Math.min(n-1,j+1)],xyz[i+n*Math.max(0,j-1)])))
   });
   const inner=(extent-1600)/step,outer=(extent+1600)/step;
   for(let j=0;j<n-1;j++)for(let i=0;i<n-1;i++){
     if(i>=inner&&i<outer&&j>=inner&&j<outer)continue;
     const k=j*n+i,ix=[k,k+1,k+n+1,k+n];
     const [a,b,c,d]=ix.map(z=>xyz[z]),[na,nb,nc,nd]=ix.map(z=>norm[z]);
     tri(a,b,c,earth,6,[na,nb,nc]);tri(a,c,d,earth,6,[na,nc,nd]);
   }
   // A thin ground skirt follows the measured field boundary and covers
   // the spacing change from the 25 m field mesh to the 400 m DEM mesh.
   for(let i=0;i<128;i++)for(let k=0;k<4;k++){
     const p=j=>k===0?at(0,j):k===1?at(128,j):k===2?at(j,0):at(j,128);
     const a=p(i),b=p(i+1),q=v=>[v[0]*(1+48/1600),v[1]*(1+48/1600),v[2]-.38];
     quad(a,b,q(b),q(a),earth,1,[0,0,1]);
   }
 }else{
 for(let i=0;i<128;i++){
   for(let k=0;k<4;k++){
    const p=j=>k===0?at(0,j):k===1?at(128,j):k===2?at(j,0):at(j,128);
    const a=p(i),b=p(i+1);
    quad(a,b,[b[0]*6,b[1]*6,-60],[a[0]*6,a[1]*6,-60],[.67,.54,.41],1,[0,0,1])
   }
 }
 }
 const rb=s.receiver.bottom,rt=rb+s.receiver.height,R=s.receiver.radius;
 const m=HamiKit.manifest,assembly=m.tower,extra=Math.max(.08,(m.receiver.structureHeightM-s.receiver.height)/2);
 const warm=[.90,.585,.218],wrap=[.72,.77,.78];
 const colors={white:[.786,.771,.724],carbon:[.204,.262,.301],steel:[.392,.454,.492],grey:[.562,.599,.617]};
 const rings=(z,r,radius,c,n=72)=>{
   for(let i=0;i<n;i++)beam(polar(i*T/n,r,z),polar((i+1)*T/n,r,z),radius,c)
 };
 cyl(0,0,assembly.basePad,-3,.46,[.566,.52,.46],assembly.basePad,96,7);
 for(const [offset,rows] of [[0,assembly.shaft],[rt,assembly.crown]]){
   for(const [r,z0,z1,key,r1] of rows)cyl(0,0,r,z0+offset,z1+offset,colors[key],r1,96,key==='white'?3:0);
 }
 cyl(0,0,8.91,189.5,rb-extra,colors.steel,R+.52,96);
 cyl(0,0,R+.52,rt+extra,rt+2.55,colors.steel,8.44,96);
 cyl(0,0,R,rb,rt,[.22,.25,.28],R,256,4);
 // Separate headers keep the 15.69 m measurement surface unobstructed.
 for(const [z,sign] of [[rb,-1],[rt,1]]){
   const lo=Math.min(z,z+sign*extra),hi=Math.max(z,z+sign*extra);
   cyl(0,0,R+.39,lo,hi,wrap,R+.39,128);
   for(const k of [0,.28,.92])rings(z+sign*(.063+k*extra),R+.405,.047,steel);
   for(let i=0;i<16;i++){
     const a=i*T/16,b=a+T/32,seat=(r,h)=>polar(b,R+r,z+sign*h);
     beam(polar(a,R+.405,lo),polar(a,R+.405,hi),.026,dark);
     beam(seat(.18,.16),seat(.44,.51),.117,steel);
     beam(seat(.44,.51),seat(.72,1.04),.117,steel);
     beam(seat(.72,1.04),seat(.72,1.47),.117,steel);
     beam(seat(.72,1.16),seat(.72,1.26),.16,light);
   }
 }
 for(let i=0;i<32;i++){
   const a=i*T/32,b=a+T/72;
   beam(polar(a,10.01,184.8),polar(b,9.11,189.35),.10,light);
   beam(polar(a,8.32,rt+2.71),polar(b,7.60,rt+7),.10,steel);
   beam(polar(a,8.25,rt+2.82),polar(a,7.55,rt+7),.062,colors.grey);
   beam(polar(a,9.01,189.68),polar(a,R+.61,rb-extra),.082,light);
   beam(polar(a,R+.60,rt+extra),polar(a,8.53,rt+2.44),.082,light);
   if(i%8===0){
     for(let j=0;j<5;j++)beam(polar(a,8.5,rt+2.7+2.85*j),polar(a,8.5,rt+5.55+2.85*j),.119,j%2?red:light);
     beam(polar(a,8.5,rt+16.9),polar(a,8.5,rt+assembly.beaconTop),.166,red,5)
   }
 }
 for(const [z,r] of [...assembly.platforms,...assembly.upperPlatforms.map(([d,r])=>[d+rt,r])]){
   cyl(0,0,r,z,z+.28,steel,r,96);
   rings(z+.26,r,.075,light);
   for(const dz of [.64,1.31])rings(z+dz,r-.05,.046,warm);
   for(let i=0;i<36;i++){
     const a=i*T/36;
     beam(polar(a,r-.04,z+.22),polar(a,r-.04,z+1.33),.046,warm);
     beam(polar(a,r-1.32,z-1.23),polar(a,r-.16,z),.068,steel);
   }
 }
 for(const angle of [63,65,68,71,247,249,252,255]){
   const p=(r,z)=>polar(angle*pi/180,r,z);
   beam(p(13.92,5),p(7.9,167),.173,steel);
   beam(p(7.9,167),p(8.7,177),.173,steel);
   beam(p(8.7,177),p(10.24,184.5),.173,steel)
 }
 return new Float32Array(V)
}

// Generate GLSL from the same fixed W/m² scale as the plan-view maps.
const dniShader=ramps.dni.map(([x,r,g,b],i)=>{
 const rgb='vec3('+[r,g,b].map(y=>(y/255).toFixed(5)).join(',')+')';
 if(!i)return 'vec3 col='+rgb+';';
 const prev=ramps.dni[i-1][0];
 return 'col=mix(col,'+rgb+',clamp((t-'+prev.toFixed(3)+')/'+(x-prev).toFixed(3)+',0.,1.));'
}).join('\n');
const common=`
precision highp float;
uniform vec3 eye,sun;
uniform vec4 clouds[6];
uniform float phase,edge;
uniform bool dniMap;
uniform float clearDni;
uniform vec4 dniBounds;
vec3 dniColor(float light){
 float t=light*clearDni/${scales.dni[1].toFixed(1)};
 ${dniShader}
 return col;
}
float hash(vec2 p){
 vec3 p3=fract(vec3(p.xyx)*.1031);
 p3+=dot(p3,p3.yzx+33.33);
 return fract((p3.x+p3.y)*p3.z);
}
float noise(vec2 p){
 vec2 i=floor(p),u=fract(p);u=u*u*(3.-2.*u);
 return mix(mix(hash(i),hash(i+vec2(1,0)),u.x),mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),u.x),u.y);
}
float fbm(vec2 p){
 float v=0.,a=.53;mat2 r=mat2(1.7,-1.23,1.23,1.7);
 for(int i=0;i<5;i++){v+=noise(p)*a;p=r*p+9.13;a*=.50;}
 return v;
}
float cloud(vec2 p,int start){
 float a=1.;
 for(int i=0;i<3;i++){
  vec4 c=clouds[i+start];
  if(c.w>0.)a*=1.-c.w*smoothstep(0.,edge,1.-distance(p,c.xy)/max(1.,c.z));
 }
 return a;
}
float illumination(vec2 p){return mix(cloud(p,0),cloud(p,3),phase);}
vec3 sky(vec3 d){
 float ge=clamp(sun.z*1.35,0.,1.);
 vec3 horizon=mix(vec3(1.,.724,.49),vec3(.921,.878,.78),ge);
 vec3 high=mix(vec3(.12,.25,.40),vec3(.094,.298,.515),ge);
 float g=pow(1.-clamp(d.z,0.,1.),4.0);
 vec3 c=mix(high,vec3(.40,.668,.83),pow(1.-max(0.,d.z),1.85));
 c=mix(c,horizon,g*g);
 float glare=max(dot(sun,d),0.);
 c*=mix(.68,1.01,clamp(.51+sun.z*1.13,0.,1.));
 return c+vec3(1,.9,.65)*(.14*pow(glare,4.)+1.6*pow(glare,620.)+1.6*smoothstep(.99991,.99999,glare));
}
vec3 fog(vec3 col,vec3 p){
 float r=distance(p,eye);
 vec3 haze=mix(vec3(.78,.764,.711),vec3(.737,.802,.843),clamp(sun.z,0.,1.));
 float f=1.-exp(-.000126*min(r,1800.)-.000019*max(0.,r-1800.));
 return mix(col,haze,f);
}
`;
const vSky=`#version 300 es
precision highp float;
out vec2 uv;
void main(){
 uv=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);
 gl_Position=vec4(uv,.99999,1.);
}`;
const fSky=`#version 300 es
`+common+`
uniform vec3 forward,dx,dy;
in vec2 uv;out vec4 outColor;
void main(){
 vec3 d=normalize(forward+uv.x*dx+uv.y*dy);
 vec3 c=sky(d);
 if(d.z>.001){
   vec2 p=eye.xy+d.xy*(2250.-eye.z)/d.z;
   float cloudHigh=smoothstep(.47,.75,fbm(p*vec2(.00023,.00044)+5.));
   c=mix(c,vec3(.966,.959,.912),cloudHigh*min(1.,d.z*10.)*.75);
 }
 if(d.z>.001&&eye.z<505.){
   vec2 pt=eye.xy+d.xy*(510.-eye.z)/d.z-sun.xy*(510./max(sun.z,.12));
   float shadow=1.-illumination(pt);
   float detail=fbm(pt*.012)-.55;
   c=mix(c,mix(vec3(.34,.42,.53),vec3(.94,.949,.96),clamp(.65+detail,.0,1.)),smoothstep(.0,.6,shadow*(1.+detail)));
 }
 outColor=vec4(c,1);
}`;
const vSite=`#version 300 es
precision highp float;
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec3 c;
layout(location=3) in float kind;
uniform mat4 vp;
out vec3 P,N,C;flat out int K;
void main(){ P=p;N=n;C=c;K=int(kind);gl_Position=vp*vec4(p,1.); }`;
const fSite=`#version 300 es
`+common+`
in vec3 P,N,C;flat in int K;out vec4 outColor;
uniform vec2 rec;
uniform bool heat;
uniform sampler2D atlas;
const float tau=6.28318530718;
void main(){
 vec3 n=normalize(N),d=normalize(P-eye),c=C;
 float sunlit=illumination(P.xy-P.z*sun.xy/max(sun.z,.08)),diffuse=max(dot(n,sun),0.);
 float bend=fract(atan(P.x,P.y)/tau+1.);
 if(K==1||K==6||K==7){
   float r=length(P.xy),drift=fbm(P.xy*.00165),farField=smoothstep(1250.,4200.,r);
   vec2 gravel=P.xy+vec2(28.*drift,8.*drift);
   float tex=fbm(gravel*.014+vec2(19.,47.)),pebble=noise(P.xy*.61);
   float fade=1.-smoothstep(.05,1.9,length(fwidth(P.xy)));
   float grit=noise(P.xy*9.3)*.57+noise(P.xy*2.04+19.56)*.43;
   float gravelHue=fbm(vec2(P.x+.4*P.y,P.y-.38*P.x)*.075);
   float sediment=fbm(gravel*vec2(.0032,.007)+vec2(34.,8.));
   float ravine=(1.-smoothstep(.005,.064,abs(sediment-.41)))*smoothstep(1060.,2200.,r);
   c=mix(vec3(.455,.349,.275),vec3(.855,.737,.548),.26*drift+.39*tex+.35*sediment);
   c+=(1.-farField)*(.068*(pebble-.5)+.19*(gravelHue-.5)+fade*.19*(grit-.5));
   c*=1.-.068*ravine;
   float high=smoothstep(120.,810.,P.z),slope=clamp(1.-n.z,0.,1.);
   float uplift=smoothstep(3800.,13900.,r);
   float shale=fbm(vec2((P.x+P.y*.34)*.0028,P.z*.015+drift*3.));
   vec3 rock=mix(vec3(.40,.34,.29),vec3(.234,.281,.372),high*.7+shale*.23);
   rock*=.51+diffuse*.69+.28*shale+min(.26,2.*slope);
   c=mix(c,rock,uplift*clamp(high*.89+slope*3.4+.10,0.,1.));
   if(K==7){
     c=mix(c,vec3(.525,.498,.451),.69)+.08*(tex-.5);
     c*=1.-.13*(1.-smoothstep(.02,.14,abs(r-19.8)));
   }
   vec2 axis=-sun.xy*218./max(sun.z,.08);float u=clamp(dot(axis,P.xy)/max(dot(axis,axis),.01),0.,1.);
   float radius=mix(13.6,7.5,smoothstep(.01,.8,u))+2.*smoothstep(.8,.9,u);
   float ts=smoothstep(radius-1.25,radius+1.1,length(P.xy-u*axis));
   float baseShadow=.49+.51*smoothstep(14.,37.,r);
   c*=vec3(.99,.974,.98)*(.50+.54*diffuse)*mix(vec3(.275,.365,.53),vec3(1.),ts)*baseShadow;
   c*=mix(vec3(.41,.488,.57),vec3(1.),sunlit);
   if(dniMap && all(greaterThanEqual(P.xy,dniBounds.xy)) && all(lessThanEqual(P.xy,dniBounds.zw))){
     // ENU footprint on the weather plane, independent of tower/terrain shadows.
     vec3 irradiance=dniColor(illumination(P.xy));
     outColor=vec4(irradiance,1.);
     return;
   }
 }else if(K==2){
   float rock=fbm(P.xy*.006+P.z*.002);
   float strata=noise(vec2(P.x*.02+P.y*.01,P.z*.045));
   c*=.69+.29*diffuse+.18*rock+.095*strata;
 }else if(K==4){
   vec2 uv=vec2(bend,clamp((P.z-rec.x)/rec.y,0.,1.));
   float freq=abs(fwidth(P.x)+fwidth(P.y));
   float ribs=(1.-smoothstep(.018,.095,freq))*(.24*(noise(P.xy*17.)-.5));
   float seam=abs(fract(bend*16.+.5)-.5);
   if(heat){
     vec4 sampleColor=texture(atlas,uv);
     if(sampleColor.a<.5&&mod(gl_FragCoord.x-gl_FragCoord.y,7.)<1.6)sampleColor.rgb=vec3(.314,.204,.337);
     outColor=vec4(sampleColor.rgb,1.);return;
   }
   else c=(vec3(.174,.205,.231)+.148*diffuse+vec3(.13,.14,.16)*pow(max(dot(-d,reflect(-sun,n)),0.),9.))*(1.-ribs);
   float seamAA=min(.04,max(.002,fwidth(bend)*14.));
   c*=.51+.49*smoothstep(.002,.008+seamAA,seam);
   c*=.64+.36*smoothstep(.0,.044,min(uv.y,1.-uv.y));

 }else if(K==5){
   c*=1.22;
 }else{
   if(K==3){
     float marks=abs(fract((P.z-5.)/5.078125+.5)-.5);
     c*=.983+noise(P.xz*1.6)*.035-.038*(1.-smoothstep(.01,.08,marks));
     c*=1.-.13*(1.-smoothstep(.014,.028,abs(fract(bend*8.)-.5)));
   }
   vec3 tint=mix(vec3(.48,.58,.69),vec3(.64,.678,.742),sunlit);
   c*=tint+vec3(.67,.58,.438)*diffuse*sunlit;
   c+=.11*pow(max(dot(-d,reflect(-sun,n)),0.),24.);
   c*=.88+.12*smoothstep(0.,28.,P.z);
 }
 c*=mix(vec3(.085,.125,.2),vec3(1.),smoothstep(-.12,.08,sun.z));
 outColor=vec4(fog(c,P),1);
}`;
const fieldKit=HamiField({common,arr,pos,add,sub,mul,dot,cross,unit,mirror,height,clamp,polar,view});
const vLine=`#version 300 es
precision highp float;
layout(location=0) in vec3 p;layout(location=1) in vec4 color;
uniform mat4 vp;
out vec4 c;
void main(){c=color;gl_Position=vp*vec4(p,1.);}
`;
const fLine=`#version 300 es
precision highp float;
in vec4 c;out vec4 outColor;
void main(){outColor=c;}`;
// Annotation targets are physical ENU points. A circle is a selected display
// cell, a diamond is an independently projected witness. Do not snap one to
// the other or use a selected cell's value for the off-grid witness.
function locatorBars(f,o,B,h){
 const bars=[],s=f.s,r=s.receiver.radius;
 B.markers=[];
 if(o.layer==='material'||o.dniMap||o.spot==null&&o.reference==null)return bars;
 const mark=(az,z,witness)=>{
  if(!Number.isFinite(az)||!Number.isFinite(z))return;
  const angle=az*rad,normal=polar(angle,1,0),pt=polar(angle,r,z);
  if(dot(normal,B.eye)<=r+.25)return;
  const [sx,sy,depth]=B.project(pt);
  if(depth<=0)return;
  const mpp=B.scale||2*depth/(B.lens*h);
  if(mpp>.38)return;
  const radius=mpp*(witness?14:9),n=witness?4:40,col=witness?[1,.84,.47]:[.94,.98,1.];
  const point=i=>{
   const phi=i*T/n;
   return polar(angle+Math.sin(phi)*radius/r,r+.037,z+radius*Math.cos(phi))
  };
  B.markers.push({az,z,x:sx,y:sy,witness,radius:radius/mpp});
  for(let i=0;i<n;i++)bars.push({a:point(i),b:point(i+1),col,width:2.1*mpp});
 };
 if(o.reference)mark(o.reference.az_deg,o.reference.z_m,false);
 else if(Number.isInteger(o.spot)&&o.spot>=0&&o.spot<f.fd.length){
  const q=spotOf(s,o.spot);mark(q.az,q.z,false)
 }
 const witness=o.layer==='margin'&&(o.independent||f.raw?.witness);
 if(witness)mark(witness.az_deg,witness.z_m,true);
 return bars
}
// Local arrows only connect adjacent screens. A fourth-to-fifth switch
// crosses the vessel, and its physical routing is unknown. Show the two
// corresponding end markers and the ordered schematic outside the cylinder.
function saltLinks(s,B,h){
 const bars=[],nodes=[],r=s.receiver.radius+.18,z0=s.receiver.bottom,H=s.receiver.height;
 const pixelRatio=B.scale?1/B.scale:h*B.lens/(2*Math.max(1,B.project([0,0,z0+H*.5])[2]));
 if(pixelRatio*r<36)return {bars,nodes};
 for(const [j,key] of ['A','B'].entries()){
  const path=s.paths?.[key];if(!path)continue;
  const z=z0+H*(j?.285:.705),col=j?[1,.724,.471]:[.41,.984,.835];
  const phi=path.map(name=>(s.panels.indexOf(name)+.5)*T/16);
  const front=a=>dot(polar(a,1,0),B.eye)>r;
  const radius=clamp(3.1/pixelRatio,.085,.23);
  const stroke=(a,b,weight=1)=>bars.push({a,b,col,width:radius*weight,key});
  for(let k=0;k<path.length;k++){
   const a=phi[k],p=polar(a,r,z);
   if(front(a)){
    nodes.push({panel:path[k],xyz:p,key,k});
    const d=radius*(k===7?2.28:k===3||k===4?1.86:1.38);
    stroke(polar(a,r,z-d),polar(a,r,z+d),k===7?2.2:1.47);
    if(k===7)stroke(polar(a,r,z+d),polar(a+.05,r,z+d))
   }
   if(k+1===phi.length||k===3)continue;
   const diff=Math.atan2(Math.sin(phi[k+1]-a),Math.cos(phi[k+1]-a));
   const point=(t,dz=0)=>polar(a+t*diff,r,z+dz);
   for(let t=0;t<16;t++){
    if(!front(a+(t+.5)/16*diff)||(j&&t%4===3))continue;
    stroke(point(t/16),point((t+1)/16))
   }
   if(front(a+.58*diff)){
    const size=clamp(3.2*radius,.25,.47);
    stroke(point(.58-size/(Math.abs(diff)*r),size*.78),point(.58));
    stroke(point(.58-size/(Math.abs(diff)*r),-size*.78),point(.58))
   }
  }
 }
 return {bars,nodes};
}
function renderer(canvas){
 const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,preserveDrawingBuffer:true,powerPreference:'high-performance',desynchronized:true});
 if(!gl)return fallback(canvas);
 const G=gl;
 const shader=(type,source)=>{
   let s=G.createShader(type);G.shaderSource(s,source);G.compileShader(s);
   if(!G.getShaderParameter(s,G.COMPILE_STATUS))throw Error(G.getShaderInfoLog(s));
   return s
 };
 function program(v,f){
   let p=G.createProgram(),a=shader(G.VERTEX_SHADER,v),b=shader(G.FRAGMENT_SHADER,f);
   G.attachShader(p,a);G.attachShader(p,b);G.linkProgram(p);G.deleteShader(a);G.deleteShader(b);
   if(!G.getProgramParameter(p,G.LINK_STATUS))throw Error(G.getProgramInfoLog(p));
   const vao=G.createVertexArray();let buffer=G.createBuffer(),loc={};
   return {p,vao,buffer,at:n=>loc[n]??(loc[n]=G.getUniformLocation(p,n))}
 }
 function bind(o,data,items,divisor=0,buf=o.buffer){
    G.bindVertexArray(o.vao);G.bindBuffer(G.ARRAY_BUFFER,buf);
    if(data)G.bufferData(G.ARRAY_BUFFER,data,G.STATIC_DRAW);
    let offset=0,sz=items.reduce((a,b)=>a+b[1],0)*4;
    for(const [a,n] of items){
     G.enableVertexAttribArray(a);G.vertexAttribPointer(a,n,G.FLOAT,false,sz,offset);G.vertexAttribDivisor(a,divisor);offset+=n*4
    }
 }
 const skyP=program(vSky,fSky),site=program(vSite,fSite),line=program(vLine,fLine);
 const fieldEngine=fieldKit.renderer(G,program,bind),atlas=G.createTexture();
 bind(line,null,[[0,3],[1,4]]);
 G.bindTexture(G.TEXTURE_2D,atlas);
 for(let v of [G.TEXTURE_MAG_FILTER,G.TEXTURE_MIN_FILTER])G.texParameteri(G.TEXTURE_2D,v,G.NEAREST);
 G.texParameteri(G.TEXTURE_2D,G.TEXTURE_WRAP_S,G.REPEAT);G.texParameteri(G.TEXTURE_2D,G.TEXTURE_WRAP_T,G.CLAMP_TO_EDGE);
 let loaded=null,vertices=0,prevTex=null,prevLayer=null;
 function draw(f,camera,o){
   const {s,c}=f,n=s.kks.length;
   if(loaded!==s){
     const geometryData=geometry(s);vertices=geometryData.length/10;
     bind(site,geometryData,[[0,3],[1,3],[2,3],[3,1]]);
     loaded=s;prevTex=null
   }
   const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight),B=basis(camera,w,h);
   const ratio=Math.min(devicePixelRatio||1,o.fast?1:1.75,Math.sqrt((o.fast?(native?2.10e6:.82e6):3.1e6)/(w*h)));
   const W=Math.round(w*ratio),H=Math.round(h*ratio);
   if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
   G.viewport(0,0,W,H);G.clearColor(.21,.36,.48,1);G.clear(G.COLOR_BUFFER_BIT|G.DEPTH_BUFFER_BIT);
   const clouds=new Float32Array(24);
   for(let j=0;j<2;j++)((f.raw.clouds||s.clouds)[f.k+j]||[]).forEach((a,i)=>clouds.set(a,j*12+i*4));
   function use(z){
    G.useProgram(z.p);G.bindVertexArray(z.vao);
    G.uniformMatrix4fv(z.at('vp'),false,B.mat);G.uniform3fv(z.at('eye'),B.eye);G.uniform3fv(z.at('sun'),f.raw.sun);
    G.uniform4fv(z.at('clouds[0]'),clouds);G.uniform1f(z.at('phase'),f.u);G.uniform1f(z.at('edge'),s.edge||.32);
    const field=f.raw?.ground;
    G.uniform1i(z.at('dniMap'),!!(o.dniMap&&field));
    if(field){G.uniform1f(z.at('clearDni'),field.clear);G.uniform4fv(z.at('dniBounds'),field.bounds)}
   }
   G.disable(G.DEPTH_TEST);use(skyP);
   G.uniform3fv(skyP.at('forward'),B.d);G.uniform3fv(skyP.at('dx'),mul(B.x,w/h/B.lens));G.uniform3fv(skyP.at('dy'),mul(B.y,1/B.lens));
   G.drawArrays(G.TRIANGLES,0,3);G.enable(G.DEPTH_TEST);G.depthFunc(G.LEQUAL);use(site);
   G.uniform2f(site.at('rec'),s.receiver.bottom,s.receiver.height);G.uniform1i(site.at('heat'),o.layer!=='material');G.uniform1i(site.at('atlas'),0);
   if(prevTex!==f||prevLayer!==o.layer){
     G.texImage2D(G.TEXTURE_2D,0,G.RGBA,s.grid[1],s.grid[0],0,G.RGBA,G.UNSIGNED_BYTE,texture(f,o.layer==='material'?'fd':o.layer,true));
     prevTex=f;prevLayer=o.layer
   }
   G.drawArrays(G.TRIANGLES,0,vertices);
   const lines=[];
   const ray=(p,q,co,a,b=a)=>lines.push(...p,...co,a,...q,...co,b);
   fieldEngine.draw(f,o,B,w,h,use);
   B.rays=fieldKit.rays(f,o);
   for(const v of B.rays){
    const c=v.kind==='incident'?[1,.77,.34]:v.focus?[.21,.95,.9]:[1,.965,.79];
    ray(v.a,v.b,c,v.alpha*.62,v.alpha)
   }
   if(o.sectors&&!o.dniMap)for(let a=0;a<16;a++){
     const v=a*pi/8,extent=980+300*Math.cos(v);
     for(let r=74;r<extent;r+=26){
       const p=polar(v,r,0),q=polar(v,r+18,0);p[2]=height(s,p[0],p[1])+6;q[2]=height(s,q[0],q[1])+6;
       ray(p,q,a===0||a===1?[.07,.91,.93]:[.89,.94,1],.72)
     }
   }
   const markers=locatorBars(f,o,B,h);
   if(o.saltPaths||markers.length){
    const links=o.saltPaths?saltLinks(s,B,h):{nodes:[],bars:[]},ribbons=[];
    B.salt=links.nodes;
    // GL implementations commonly clamp LINES to 1 physical pixel. Use
    // short, depth-tested triangles with a dark keyline for a readable path.
    for(const outline of [true,false])for(const {a,b,col,width} of [...links.bars,...markers]){
     const span=mul(unit(cross(sub(b,a),B.d)),width*(outline?.95:.50));
     const p=add(a,span),q=sub(a,span),t=add(b,span),u=sub(b,span);
     for(const pt of [p,q,t,t,q,u])ribbons.push(...pt,...(outline?[.025,.075,.128]:col),outline?.69:.98);
    }
    if(ribbons.length){
     use(line);G.bindBuffer(G.ARRAY_BUFFER,line.buffer);G.bufferData(G.ARRAY_BUFFER,new Float32Array(ribbons),G.DYNAMIC_DRAW);
     G.enable(G.BLEND);G.blendFunc(G.SRC_ALPHA,G.ONE_MINUS_SRC_ALPHA);G.depthMask(false);
     G.drawArrays(G.TRIANGLES,0,ribbons.length/7);G.depthMask(true);G.disable(G.BLEND)
    }
   }
   if(lines.length){
     use(line);G.bindBuffer(G.ARRAY_BUFFER,line.buffer);G.bufferData(G.ARRAY_BUFFER,new Float32Array(lines),G.DYNAMIC_DRAW);
     G.enable(G.BLEND);G.blendFunc(G.SRC_ALPHA,G.ONE_MINUS_SRC_ALPHA);G.depthMask(false);G.drawArrays(G.LINES,0,lines.length/7);G.depthMask(true);G.disable(G.BLEND)
   }
   return B
 }
 const ext=G.getExtension('WEBGL_debug_renderer_info');
 const native=ext&&!/SwiftShader|llvmpipe|software/i.test(G.getParameter(ext.UNMASKED_RENDERER_WEBGL));
 function close(){
  for(const o of [skyP,site,line]){
   G.deleteProgram(o.p);G.deleteVertexArray(o.vao);G.deleteBuffer(o.buffer)
  }
  fieldEngine.close();G.deleteTexture(atlas);G.getExtension('WEBGL_lose_context')?.loseContext()
 }
 return {draw,close,exportRows:fieldEngine.exportRows,mode:'WebGL 2',renderer:ext?G.getParameter(ext.UNMASKED_RENDERER_WEBGL):G.getParameter(G.RENDERER)}
}

// Canvas uses the same ENU camera, weather grid and actual mirror normals as
// WebGL. Rasterize the horizontal weather plane by scanline so the cloud edge
// is smooth and coincides with the north-up inset, including perspective views.
function fallback(canvas){
 const ctx=canvas.getContext('2d',{alpha:false}),surface=document.createElement('canvas'),sc=surface.getContext('2d');
 const lut=Array.from({length:scales.dni[1]+1},(_,v)=>color('dni',v));
 const pentagon=Array.from({length:5},(_,i)=>[Math.cos((72*i+18)*rad),Math.sin((72*i+18)*rad)]);
 const radius=fieldKit.R;
 const rgb=(r,g,b)=>'rgb('+Math.round(r)+','+Math.round(g)+','+Math.round(b)+')';
 const grit=new Float32Array(256*256);
 let seed=2143;
 for(let k=0;k<grit.length;k++){seed=(1664525*seed+1013904223)>>>0;grit[k]=seed/4294967296-.5}
 const grain=(x,y)=>grit[(x&255)+((y&255)<<8)];
 let plane=null,instances=null;
 function draw(f,camera,o){
   const w=Math.max(canvas.clientWidth,1),h=Math.max(canvas.clientHeight,1),B=basis(camera,w,h),{s,c}=f;
   const dpr=Math.min(devicePixelRatio||1,o.fast?1:1.65,Math.sqrt(1800000/(w*h)));
   const W=Math.round(w*dpr),H=Math.round(h*dpr);
   if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
   ctx.setTransform(dpr,0,0,dpr,0,0);
   const sun=f.raw.sun,day=clamp((sun[2]+.11)/.25),ortho=!!camera.orthographic,proj=.5*h*B.lens;
   const horizon=clamp(h*.5+proj*B.d[2]/Math.max(.001,B.y[2]),0,h);
   const z0=s.receiver.bottom,roof=z0+s.receiver.height,R=s.receiver.radius;
   const g=f.raw.ground,field=o.dniMap&&g;
   const bg=ctx.createLinearGradient(0,0,0,Math.max(2,horizon));
   bg.addColorStop(0,'#5696c8');bg.addColorStop(.76,'#abcddd');bg.addColorStop(1,'#f7e6ce');
   ctx.fillStyle=ortho?'#9d876f':bg;ctx.fillRect(0,0,w,h);
   // Project the same distant DEM as the GPU view. Restrict work to the sky band.
   if(s.farTerrain&&!ortho&&horizon>0){
    const {heights,stepM,extentM,shape:[n]}=s.farTerrain;
    function terrain(x,y){
     const u=clamp((x+extentM)/stepM,0,n-1.001),v=clamp((y+extentM)/stepM,0,n-1.001),k=(u|0)+(v|0)*n;
     return mix(mix(heights[k],heights[k+1],u%1),mix(heights[k+n],heights[k+n+1],u%1),v%1)
    }
    for(let band=3;band>=0;band--){
     const fill=ctx.createLinearGradient(0,Math.max(0,horizon-h*.11),0,horizon+8);
     fill.addColorStop(0,['#89796d','#837e7b','#99979b','#a5afba'][band]);
     fill.addColorStop(1,['#c4ad94','#cfbaa7','#d4c8bb','#ded4ca'][band]);
     ctx.beginPath();ctx.moveTo(-2,horizon+8);
     for(let col=-2;col<w+4;col+=o.fast?5:2){
      const sight=B.ray(col,horizon),k=1/Math.max(.01,Math.hypot(sight[0],sight[1]));
      let high=horizon+6;
      for(let r=3500+band*7800;r<11300+band*7800;r+=650){
       const x=B.eye[0]+sight[0]*k*r,y=B.eye[1]+sight[1]*k*r;
       const alt=terrain(x,y)+grain(x/105|0,y/105|0)*r*.0015;
       high=Math.min(high,B.project([x,y,alt])[1])
      }
      ctx.lineTo(col,high)
     }
     ctx.lineTo(w+2,horizon+8);ctx.fillStyle=fill;ctx.fill()
    }
   }
   if(g){
    const [west,south,east,north]=g.bounds,n=g.size;
    const grid=g.raster?arr(g.raster,Uint16Array):null;
    const [ex,ey,ez]=B.eye,[dx,dy,dz]=B.d,[ux,uy]=B.x,[vx,vy,vz]=B.y;
    const key=[w,h,...B.eye,...B.d,...B.x,B.lens,B.scale,o.fast,!!field,g.clear,
               g.constant??JSON.stringify(f.raw.clouds),f.u,...sun].join('/');
    if(plane!==key){
     // Bound the software rasterizer independently of screen DPI.
     const rate=Math.min(1,Math.sqrt((o.fast?97000:540000)/(w*h)));
     const cw=surface.width=Math.ceil(w*rate),ch=surface.height=Math.ceil(h*rate);
     const pixels=sc.createImageData(cw,ch),data=pixels.data;
     const start=ortho?0:Math.max(0,Math.floor(horizon*ch/h));
     for(let j=start;j<ch;j++){
      const yScreen=(.5-(j+.5)/ch)*h,rayZ=ortho?dz:dz+vz*yScreen/proj;
      if(rayZ>=-.00001)continue;
      const dist=ortho?-(ez+yScreen*B.scale*vz)/dz:-ez/rayZ;
      if(dist<0)continue;
      const k=ortho?B.scale:dist/proj;
      const rx=k*w/cw*ux,ry=k*w/cw*uy;
      let x=ex+dist*dx+k*(vx*yScreen+ux*(.5/cw-.5)*w);
      let y=ey+dist*dy+k*(vy*yScreen+uy*(.5/cw-.5)*w);
      const fog=ortho?0:clamp((dist-1150)/5600);
      for(let i=0,idx=j*cw*4;i<cw;i++,idx+=4,x+=rx,y+=ry){
       const inside=x>=west&&x<=east&&y>=south&&y<=north;
       let dni=g.constant??g.clear;
       if(grid&&inside){
        const u=Math.min(n-1.000001,(x-west)/g.step),v=Math.min(n-1.000001,(north-y)/g.step);
        const l=(u|0)+(v|0)*n,t=u%1;
        dni=mix(mix(grid[l],grid[l+1],t),mix(grid[l+n],grid[l+n+1],t),v%1)*g.scale
       }
       if(field&&inside){
        const col=lut[clamp(Math.round(dni),0,lut.length-1)];
        data[idx]=col[0];data[idx+1]=col[1];data[idx+2]=col[2]
       }else{
        const noise=grain(x*.045|0,y*.045|0)*9+grain(x*1.37|0,y*1.37|0)*15+grain(i,j)*7;
        const light=g.clear>0?dni/g.clear:0;
        const soil=clamp(.7+.27*Math.max(0,sun[2]))*(.5+.5*light);
        const contrast=field?.61:1;
        data[idx]=mix((184+noise)*soil,221,fog)*contrast;
        data[idx+1]=mix((153+noise)*soil,205,fog)*contrast;
        data[idx+2]=mix((122+noise)*(.26+.74*soil),187,fog)*contrast
       }
       data[idx+3]=255
      }
     }
     sc.putImageData(pixels,0,0);plane=key
    }
    ctx.drawImage(surface,0,0,w,h)
   }
   const path=(pts,fill,stroke,width)=>{
    if(pts.some(p=>p[2]<.1))return;
    ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);
    for(let k=1;k<pts.length;k++)ctx.lineTo(pts[k][0],pts[k][1]);
    if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
    if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}
   };
   const poly=(list,fill,line,lineWidth=.5)=>path(list.map(B.project),fill,line,lineWidth);
   const line=(a,b,stroke,width=1)=>poly([a,b],null,stroke,width);
   const disc=(r,z,fill,stroke,width)=>poly(Array.from({length:56},(_,j)=>polar(T*j/56,r,z)),fill,stroke,width);
   const size=depth=>ortho?1/B.scale:proj/depth;
   if(!field){
    disc(62,.02,'#978778','#695f54',1);
    if(sun[2]>.01){
     const axis=mul(sun,-(roof+12)/Math.max(.08,sun[2])),u=unit([-sun[1],sun[0],0]);
     axis[2]=0;
     poly([mul(u,14),add(axis,mul(u,8)),add(axis,mul(u,-8)),mul(u,-14)],'#23283b9c')
    }
    disc(26,0,'#242a3455');disc(20,.3,'#3d4852')
   }
   if(o.sectors&&!field){
    ctx.setLineDash([4,5]);
    for(let i=0;i<16;i++)line(polar(i*pi/8,72,0),polar(i*pi/8,980+300*Math.cos(i*pi/8),0),'#d0fffaad');
    ctx.setLineDash([])
   }
   function tower(){
    // Elliptical projected caps and tapered, sunlit flanks. The heat texture
    // remains aligned with the ENU panel azimuth even in close-up views.
    const a0=Math.atan2(B.eye[0],B.eye[1]),rpx=size(Math.max(1,B.project([0,0,196])[2]));
    function shaft(a,b,ra,rb,base){
     const count=clamp(Math.ceil(ra*rpx*2),12,50);
     for(let j=0;j<count;j++){
      const a1=a0+pi*(j/count-.5),a2=a1+pi/count;
      const sunlit=dot(polar((a1+a2)*.5,1,0),sun);
      const m=.62+.26*sun[2]+.40*sunlit+.05*Math.cos(a1-a0);
      const col=rgb(base[0]*m,base[1]*m,base[2]*m);
      poly([polar(a1,ra,a),polar(a2,ra,a),polar(a2,rb,b),polar(a1,rb,b)],col,col,.65)
     }
     if(B.eye[2]>b)disc(rb,b,rgb(...base))
    }
    const steel=[94,107,119],concrete=[202,201,192],dark=[54,70,81];
    const spec=HamiKit.manifest.tower,styles={steel,grey:[148,154,158],white:concrete,carbon:dark};
    const header=Math.max(.08,(HamiKit.manifest.receiver.structureHeightM-s.receiver.height)/2);
    for(const [r,a,b,m,t] of spec.shaft)shaft(a,b,r,t,styles[m]);
    shaft(189.5,z0-header,8.91,R+.52,steel);
    shaft(z0-header,z0,R+.39,R+.39,[184,197,199]);
    if(!ortho||Math.abs(B.d[2])<.995){
     const [nz,na]=s.grid,rows=Math.min(nz,Math.max(3,Math.ceil(s.receiver.height*rpx*1.35)));
     const stride=Math.max(1,Math.min(4,Math.floor(na/(Math.max(1,rpx)*52))));
     for(let j=0;j<na;j+=stride){
      const a=T*j/na,b=T*Math.min(j+stride,na)/na;
      if(dot(polar((a+b)*.5,1,0),B.eye)<R)continue;
      for(let k=0;k<rows;k++){
       const z=z0+k*s.receiver.height/rows,end=z+s.receiver.height/rows;
       const offset=j+Math.floor((k+.5)*nz/rows)*na+Math.min(na-j-1,stride>>1);
       const col=o.layer==='material'?'#46596a':rgb(...((f.flags?.[offset]&1)?HamiColorBook.blocked:color(o.layer,f[o.layer][offset])));
       poly([polar(a,R,z),polar(b,R,z),polar(b,R,end),polar(a,R,end)],col,col,.62);
       if(o.layer!=='material'&&(f.flags?.[offset]&1))line(polar(a,R,z),polar(b,R,end),'#503456',1)
      }
     }
     for(let j=0;j<16;j++){
      const a=j*T/16;
      if(o.layer==='material'&&dot(polar(a,1,0),B.eye)>R)line(polar(a,R+.02,z0),polar(a,R+.02,roof),'#0920339e',Math.max(.4,.11*rpx))
     }
    }
    shaft(roof,roof+header,R+.39,R+.39,[184,197,199]);
    shaft(roof+header,roof+2.55,R+.52,8.44,steel);
    for(const [r,a,b,m,t] of spec.crown)shaft(roof+a,roof+b,r,t,styles[m]);
    for(const [z,r] of [...spec.platforms,...spec.upperPlatforms.map(([d,r])=>[d+roof,r])]){
     shaft(z,z+.28,r,r,[143,155,164]);
     if(rpx>2.3){
      for(let k=0;k<36;k++){
       const a=T*k/36;
       if(dot(polar(a,1,0),B.eye)<r)continue;
       const p=(v,da=0)=>polar(a+da,r-.04,z+v);
       line(p(.22),p(1.33),'#f4b05d',.9);
       for(const h of [.64,1.31])line(p(h),p(h,T/36),'#ffb75c',1)
      }
     }
    }
    if(o.saltPaths){
     const links=saltLinks(s,B,h);
     B.salt=links.nodes;
     for(const outline of [true,false])for(const {a,b,key,width} of links.bars){
      line(a,b,outline?'#051620be':key==='A'?'#69fbd5':'#ffb979',Math.max(1,width*rpx)+(outline?1.8:0))
     }
    }
   }
   instances=fieldKit.prepare(fieldKit.instances(f,instances,Float64Array),B,w,h,{...o,software:true});
   const points=[],buf=instances.buffer;
   const unitOrEast=(x,y)=>Math.hypot(x,y)<1e-6?[1,0,0]:unit([y,-x,0]);
   for(let i=0;i<s.kks.length;i++){
    if(!instances.visible[i])continue;
    const k=fieldKit.stride*i,[x,y,z]=B.project([buf[k],buf[k+1],buf[k+2]]),r=radius*size(z);
    points.push([buf[k+11],x,y,z,r])
   }
   points.sort((a,b)=>b[3]-a[3]);
   const towerDepth=B.project([0,0,0])[2];
   let towerVisible=towerDepth>0;
   for(const [i,x,y,z,r] of points){
    if(towerVisible&&z<towerDepth){tower();towerVisible=false}
    const on=!!c.on[i],light=f.light[i],pick=o.top?.has(i)||o.mirror===i,change=o.changed?.has(i);
    const level=instances.lod[i],detail=r>=(o.fast?9:2.4)||pick||level>0;
    const m=detail||!field&&on?mirror(f,i):null;
    const offset=i*fieldKit.stride,grade=buf[offset+10];
    if(m)m.xyz=[buf[offset],buf[offset+1],buf[offset+2]];
    let col;
    if(pick&&r<12)col='#32fff2';
    else if(change)col='#ff7b1c';
    else if(!on)col='#46515c';
    else if(field){
     const [r,g,b]=lut[clamp(Math.round(light*field.clear),0,lut.length-1)];
     col=rgb(r,g,b)
    }else{
     const n=m.normal,view=ortho?mul(B.d,-1):unit(sub(B.eye,m.xyz)),facing=dot(view,n);
     const ref=sub(mul(n,2*facing),view);
     const sky=clamp((ref[2]+.09)*4),glint=Math.max(0,dot(ref,sun))**65;
     const dust=.94+.06*((53*i)%109)/109,haze=clamp((z-90)/3800,0,.37);
     const b=dust*(.44+.56*light*buf[offset+13]),t=clamp(ref[2]);
     const reflection=(ground,high,low)=>mix(ground,mix(low,high,t),sky)+100*glint;
     const shade=facing<0?[72,92,108]:[reflection(151,55,206),reflection(129,128,233),reflection(104,187,247)];
     col=rgb(...shade.map((v,j)=>mix(v*b+j*(1-light)*8,193+j*9,haze)))
    }
    if(!detail){
     const width=Math.max(change?2.4:1.1,r*1.72),thick=Math.max(change?1.7:.85,r*(ortho?1.46:1.18));
     if(!field&&r>1.24&&!o.fast&&sun[2]>.04){
      const pt=pos(s.xyz,i),shade=B.project(sub(pt,mul(sun,(pt[2]-grade)/sun[2])));
      ctx.fillStyle='rgba(30,37,53,'+(.35*light)+')';ctx.fillRect(shade[0]-width*.48,shade[1]-.32*thick,width,.63*thick)
     }
     ctx.fillStyle=col;
     if(r>1.7&&!o.fast){
      const pt=pos(s.xyz,i),u=unitOrEast(buf[offset+3],buf[offset+4]),v=cross([buf[offset+3],buf[offset+4],buf[offset+5]],u);
      poly(pentagon.map(([a,b])=>add(pt,add(mul(u,a*radius),mul(v,b*radius)))),col)
     }else ctx.fillRect(x-width*.5,y-thick*.5,width,thick);
     continue
    }
    const n=m.normal,u=Math.abs(n[2])>.99999?[1,0,0]:unit(cross(n,[0,0,1])),v=cross(n,u);
    const pts=pentagon.map(([a,b])=>add(m.xyz,add(mul(u,a*radius),mul(v,b*radius))));
    const corners=pts.map(B.project);
    if(!field&&!o.fast&&r>2.7){
     const pivot=[m.xyz[0],m.xyz[1],grade];
     if(sun[2]>.05){
      function shadow(pt){
       let q=pt;
       for(let j=0;j<2;j++)q=sub(pt,mul(sun,(pt[2]-height(s,q[0],q[1]))/sun[2]));
       return q
      }
      poly(pts.map(shadow),'rgba(23,31,47,'+(.03+.35*light)+')');
      if(r>9){
       line(pivot,shadow(m.xyz),'rgba(26,38,45,'+(.1+.27*light)+')',Math.max(1,.35*size(z)));
       poly(Array.from({length:12},(_,j)=>add(pivot,polar(j*T/12,.72,.02))),'#221f1f4e')
      }
     }
     if(level===0)line(pivot,m.xyz,'#455562',Math.max(.7,r*.09));
    }
    let glass=col;
    if(on&&!field&&!o.fast&&r>5&&!change&&dot(sub(B.eye,m.xyz),n)>0){
     const grad=ctx.createLinearGradient(x-r*.4,y-r,x+r*.4,y+r);
     grad.addColorStop(0,light>.85?'#dfedf6':col);
     grad.addColorStop(.45,col);grad.addColorStop(1,light>.85?'#7295ac':'#324962');glass=grad
    }
    const rim=pick?'#e0ffff':change?'#ffcf73':'#324657bd';
    const toward=dot(sub(B.eye,m.xyz),n)>0;
    if(o.fast&&!level&&r>8){
     line([m.xyz[0],m.xyz[1],grade],m.xyz,'#455562',Math.max(.7,r*.09))
    }
    if(level>0&&toward)fieldKit.canvasParts(ctx,m,grade,glass,level,B,light,sun,path);
    if(level!==2||!toward)path(corners,glass,rim,Math.min(1.7,Math.max(.42,r*.015)));
    else path(corners,null,rim,1.1);
    if(level>0&&!toward)fieldKit.canvasParts(ctx,m,grade,glass,level,B,light,sun,path);
    if(r>10&&!o.fast&&level!==2){
     for(const corner of corners)path([[x,y,z],corner],null,'#28425495',Math.max(.45,r*.009));
     path([corners[0],corners[1],corners[2]],null,'#efffffab',Math.max(.62,r*.009))
    }
    if(pick&&r<10){
     ctx.strokeStyle='#143445';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y,5,0,T);ctx.stroke();
     ctx.strokeStyle='#62fff9';ctx.lineWidth=1.5;ctx.stroke()
    }
   }
   if(towerVisible)tower();
   const markers=locatorBars(f,o,B,h);
   for(const outline of [true,false])for(const {a,b,col} of markers){
    line(a,b,outline?'#051620ce':rgb(...col.map(x=>255*x)),outline?4:2)
   }
   B.rays=fieldKit.rays(f,o);
   for(const v of B.rays){
    const c=v.kind==='incident'?'255,209,111':v.focus?'73,255,246':'255,243,185';
    line(v.a,v.b,'rgba('+c+','+v.alpha+')',v.focus?1.5:.78)
   }
   return B
 }
 return {draw,mode:'兼容投影',exportRows(){
  const result=fieldKit.evidence(instances,instances.buffer);
  return {...result,source:'Canvas ENU draw instances',precision:'float64',subsets:instances.groups.map(v=>v.length)}
 }}
}
const pick=fieldKit.pick;
return {fieldKit,arr,decode,frame,mirror,contributions,spotOf,ramps,scales,color,extreme,legend,texture,view,basis,cam,interpolate,height,groundPick,renderer,pick,polar,unit,index,clamp,add,sub,mul,pos}
})();

/* Convert a sealed V5/archived sample to the single drawing representation. */
const HamiScene=(()=>{
'use strict';
const C=Twin5Core,{clamp}=C,T=2*Math.PI;
const cameraSets={
 hero:()=>C.view([422,535,165],[8,4,101],28),
 aerial:(f,i,p,aspect)=>C.fieldKit.aerial(f,aspect),
 overhead:()=>({to:[0,95,0],radius:2400,yaw:Math.PI,pitch:Math.PI/2,fov:53,orthographic:2760}),
 dni:()=>({to:[0,380,0],radius:2400,yaw:Math.PI,pitch:Math.PI/2,fov:53,orthographic:2190}),
 low:()=>C.view([-130,393,28],[21,75,111],64),
 tower:f=>C.cam("3",f),
 mirror:(f,i)=>C.fieldKit.camera(f,i),
 front:(f,i)=>C.fieldKit.camera(f,i,'front'),back:(f,i)=>C.fieldKit.camera(f,i,'back'),
 side:(f,i)=>C.fieldKit.camera(f,i,'side'),bottom:(f,i)=>C.fieldKit.camera(f,i,'bottom'),
 hotspot:(f,i,p)=>C.cam("5",f,i,p),
 salt:(f,i,p)=>{
   const z=f.s.receiver.bottom+f.s.receiver.height/2;
   const a=Math.round((p+.5)/8)*Math.PI;
   return C.view(C.polar(a,34,z+1.4),[0,0,z],40)
 },
};
function layout(data){
 if(!data?.id||!Array.isArray(data.grid)||data.panels?.length!==16)throw Error('镜场几何不完整');
 if(data.assets&&data.assets.assetSha!==HamiKit.manifest.assetSha)throw Error('机械资产版本不一致，请刷新应用');
 if(data.ids?.length!==data.kks?.length||new Set(data.ids).size!==data.ids.length)throw Error('实例镜号缺失或重复');
 const far=data.farTerrain;
 let remote=null;
 if(far&&far.shape?.join()==='181,181'&&far.stepM===400&&far.extentM===36000){
   const heights=C.arr(far.heights,Float32Array);
   if(heights.length===181*181&&heights.every(Number.isFinite))remote={...far,heights};
 }
 return {...data,xyz:C.arr(data.xyz),terrain:C.arr(data.terrain,Float32Array),
  sectors:C.arr(data.sectors,Uint8Array),available:C.arr(data.available,Uint8Array),
  farTerrain:remote,clouds:[[],[]],sun:[0,0,1],controls:{}};
}
function response(raw,l){
 if(raw.layout!==l.id||l.grid.join()!==raw.grid.join())throw Error('镜位或分析网格与当前画面不匹配');
 const n=l.kks.length,L=raw.grid.reduce((a,b)=>a*b,1),float=v=>C.arr(v,Float32Array);
 const c={pose:float(raw.pose),power:float(raw.power),sigma:float(raw.sigma),on:C.arr(raw.on,Uint8Array)};
 const review=raw.review,fd=review?.fd64?C.arr(review.fd64):float(raw.fd),afd=review?.afd64?C.arr(review.afd64):float(raw.afd),light=float(raw.trans);
 const flags=review?.flags?C.arr(review.flags,Uint8Array):null;
 if(review&&(review.protocol!=='incident-afd/2'||review.check!==l.check||(flags&&flags.length!==L)))throw Error('限值版本或网格不匹配');
 if(c.pose.length!==2*n||c.on.length!==n||c.sigma.length!==n||c.power.length!==n||light.length!==n||fd.length!==L||afd.length!==L)throw Error('镜面姿态、热图或逐镜 DNI 维度不一致');
 if(!raw.sun?.every(Number.isFinite))throw Error('太阳位置无效');
 if(review?.valid===false||raw.limitValid===false)afd.fill(NaN);
 const margin=new Float64Array(L),ratio=new Float64Array(L);
 for(let i=0;i<L;i++){margin[i]=l.check*afd[i]-fd[i];ratio[i]=afd[i]>0?fd[i]/afd[i]:NaN}
 return {s:l,c,light,fd,afd,ratio,margin,flags,k:0,u:raw.phase||0,raw,visibility:raw.visibility?float(raw.visibility):null,towerShadow:raw.towerShadow?float(raw.towerShadow):null,spot:raw.low,hot:raw.hot};
}
function aimCell(f,i){
 const p=f.c.pose[i*2],z=f.c.pose[i*2+1],s=f.s;
 const gx=Math.floor((((p%360)+360)%360)/360*s.grid[1]);
 const gy=Math.min(s.grid[0]-1,Math.max(0,Math.floor((z-s.receiver.bottom)/s.receiver.height*s.grid[0])));
 return gy*s.grid[1]+gx;
}
function cloneCamera(camera){
 return {...camera,to:camera.to.slice()};
}
class Viewer{
 constructor(canvas,{picked,dragged}={}){
  this.canvas=canvas;this.drawEngine=C.renderer(canvas);this.picked=picked;this.dragged=dragged;
  this.options={layer:"margin",rays:false,sectors:false,saltPaths:false,top:null,mirror:null,changed:null,fast:false};
  this.mode='hero';this.cam=undefined;this.frame=null;this.basis=null;this.rAF=0;this.fastUntil=0;this.pointers=new Map();
  this.abort=new AbortController();
  const listen=(kind,fn,ext={})=>canvas.addEventListener(kind,fn,{signal:this.abort.signal,...ext});
  listen('pointerdown',e=>{
   if(canvas.hidden||!this.frame)return;
   canvas.setPointerCapture(e.pointerId);
   this.pointers.set(e.pointerId,{x:e.clientX,y:e.clientY,sx:e.clientX,sy:e.clientY,panning:e.shiftKey||e.button===1});
  });
  listen('pointermove',e=>{
   const p=this.pointers.get(e.pointerId);if(!p||!this.cam)return;
   const dx=e.clientX-p.x,dy=e.clientY-p.y;if(dx||dy)this.motion=null;
   if(this.pointers.size>1){
    const other=[...this.pointers.values()].find(x=>x!==p);
    const k=Math.hypot(other.x-p.x,other.y-p.y)/Math.max(1,Math.hypot(other.x-e.clientX,other.y-e.clientY));
    this.zoom(k)
   }else if(p.panning){
    const f=this.cam.radius*.0016,B=this.basis;
    if(B)this.cam.to=C.add(this.cam.to,C.add(C.mul(B.x,-dx*f),C.mul(B.y,dy*f)));
   }else{
    this.cam.yaw-=dx*.0045;this.cam.pitch=clamp(this.cam.pitch+dy*.0038,-.33,1.566)
   }
   if(dx||dy){p.x=e.clientX;p.y=e.clientY;this.fastUntil=performance.now()+200;this.mode='free';this.dragged?.(this.cam);this.invalidate()}
  });
  listen('pointerup',e=>{
   const p=this.pointers.get(e.pointerId);this.pointers.delete(e.pointerId);
   if(p&&this.basis&&this.drawn&&Math.hypot(e.clientX-p.sx,e.clientY-p.sy)<5&&!p.panning){
    const r=canvas.getBoundingClientRect(),hit=C.pick(this.basis,this.drawn,e.clientX-r.left,e.clientY-r.top);
    if(hit.spot!=null||hit.mirror!=null)this.picked?.(hit,this.drawn);
   }
   this.invalidate();
  });
  listen('pointercancel',e=>this.pointers.delete(e.pointerId));
  listen('wheel',e=>{
   if(!this.frame)return;e.preventDefault();
   this.zoom(Math.exp(clamp(e.deltaY,-160,160)*.0017));this.dragged?.(this.cam)
  },{passive:false});
  listen('contextmenu',e=>e.preventDefault());
  listen('webglcontextlost',e=>{e.preventDefault();canvas.dataset.degraded='true'});
  listen('webglcontextrestored',()=>{this.drawEngine=C.renderer(canvas);delete canvas.dataset.degraded;this.invalidate()});
  canvas.addEventListener('dblclick',()=>this.setCamera('hero'),{signal:this.abort.signal});
  this.observer=new ResizeObserver(()=>this.invalidate());this.observer.observe(canvas)
 }
 zoom(k){if(!this.cam)return;this.motion=null;this.cam.radius=clamp(this.cam.radius*k,6,6500);if(this.cam.orthographic)this.cam.orthographic=clamp(this.cam.orthographic*k,10,9500);this.mode='free';this.fastUntil=performance.now()+220;this.invalidate()}
 setCamera(name,i=0,p=0){
  if(!this.frame||name==="free")return;
  const aspect=this.canvas.clientWidth/Math.max(1,this.canvas.clientHeight);
  const target=(cameraSets[name]||cameraSets.hero)(this.frame,i,p,aspect);
  if(!target){this.canvas.dispatchEvent(new CustomEvent('hami-camera-error',{bubbles:true,detail:'相邻镜遮挡该角度，请选择其他观察面'}));return false}
  this.aspect=aspect;
  if(this.cam&&!target.orthographic&&!this.cam.orthographic&&!matchMedia('(prefers-reduced-motion: reduce)').matches){
   this.motion={start:performance.now(),a:cloneCamera(this.cam),b:target,duration:410};
  }else{this.motion=null;this.cam=target}
  this.mode=name;this.invalidate()
 }
 share(camera){
  this.motion=null;this.cam=cloneCamera(camera);this.mode='free';this.invalidate()
 }
 set(frame){
  this.frame=frame;
  if(!this.cam)this.cam=cameraSets.hero(frame);
  this.invalidate()
 }
 exportRows(){
  if(!this.frame||!this.basis||this.canvas.dataset.degraded)throw Error('没有已绘制的可靠实例');
  const data=this.drawEngine.exportRows();
  if(data.frame!==this.drawn?.raw.id||data.layout!==this.frame.s.id)throw Error('请等待场景切换完成');
  return data
 }
 clear(){
  this.frame=null;this.basis=null;this.drawn=null;
  const gl=this.drawEngine.mode==='WebGL 2'&&this.canvas.getContext('webgl2');
  if(gl){gl.clearColor(.04,.08,.12,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)}
  else if(!this.canvas.dataset.degraded)this.canvas.getContext('2d')?.clearRect(0,0,this.canvas.width,this.canvas.height)
 }
 setOptions(options){Object.assign(this.options,options);this.invalidate()}
 saved(){return this.cam?cloneCamera(this.cam):null}
 invalidate(){
  if(!this.rAF)this.rAF=requestAnimationFrame(t=>this.draw(t));
 }
 draw(now){
  this.rAF=0;const f=this.frame,s=f?.s;
  if(!f||!this.cam||this.canvas.hidden||this.canvas.dataset.degraded||this.canvas.clientWidth<2||!this.canvas.isConnected)return;
  const aspect=this.canvas.clientWidth/Math.max(1,this.canvas.clientHeight);
  if(this.mode==='aerial'&&Math.abs((this.aspect||0)-aspect)>.001){
   this.motion=null;this.cam=C.fieldKit.aerial(f,aspect);this.aspect=aspect
  }
  let again=false;
  if(this.motion){
   const p=clamp((now-this.motion.start)/this.motion.duration);
   this.cam=C.interpolate(this.motion.a,this.motion.b,p*p*(3-2*p));
   if(p<1)again=true;else this.motion=null;
  }
  const fast=(this.pointers.size>0||now<this.fastUntil||again);
  const wasFast=this.wasFast;this.wasFast=fast;
  try{
   this.basis=this.drawEngine.draw(f,this.cam,{...this.options,fast});
   this.drawn=f;this.canvas.dataset.renderer=this.drawEngine.mode;
  }catch(error){console.error(error);this.canvas.dataset.degraded='true'}
  if(again||(fast&&this.pointers.size===0)||wasFast&&fast)this.invalidate();
 }
 close(){cancelAnimationFrame(this.rAF);this.observer.disconnect();this.abort.abort();this.clear();this.drawEngine.close?.()}
}
return {Viewer,layout,response,aimCell,core:C,cameraSets}
})();
