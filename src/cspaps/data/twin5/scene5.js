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
   if(q>1e-12)rows.push({i,q})
 }
 return rows.sort((a,b)=>b.q-a.q)
}
const ramps={
 dni:[[0,19,34,74],[.2,34,85,158],[.36,25,162,197],[.5,76,211,190],[.67,255,218,116],[.83,250,146,73],[1,220,70,63]],
 dniChange:[[0,25,58,157],[.24,30,141,212],[.39,114,196,225],[.50,204,218,222],[.61,255,200,122],[.76,245,125,46],[1,174,51,27]],
 fd:[[0,9,28,53],[.2,22,82,150],[.39,25,182,201],[.58,255,213,101],[.76,255,113,42],[.91,241,61,61],[1,255,232,225]],
 afd:[[0,12,25,60],[.38,29,79,148],[.65,60,190,224],[.81,159,236,202],[1,250,242,179]],
 ratio:[[0,15,37,63],[.5,26,135,177],[.70,71,217,190],[.86,255,209,94],[.95,249,110,60],[1,255,38,61]],
 margin:[[0,174,17,53],[.16,255,76,78],[.2,255,201,101],[.28,150,233,200],[.48,30,187,190],[.75,28,104,161],[1,15,47,83]]
};
const scales={dni:[0,1200],dniChange:[-1200,1200],fd:[0,1100],afd:[0,1450],ratio:[0,1],margin:[-50,200]};
function color(layer,x){
 const [lo,hi]=scales[layer],t=clamp((x-lo)/(hi-lo)),r=ramps[layer];let j=1;
 if(!Number.isFinite(t))return [105,100,124];
 while(j<r.length-1&&t>r[j][0])j++;
 const p=r[j-1],q=r[j],f=(t-p[0])/(q[0]-p[0]);
 return [1,2,3].map(i=>Math.round(mix(p[i],q[i],f)))
}
function texture(f,layer){
 const L=f.fd.length,z=new Uint8Array(L*4);
 for(let i=0;i<L;i++){const c=color(layer,f[layer][i]);z[i*4]=c[0];z[i*4+1]=c[1];z[i*4+2]=c[2];z[i*4+3]=255}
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
 return mix(mix(a[k],a[k+1],u),mix(a[k+129],a[k+130],u),v)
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
 function box(x,y,z,w,d,h,c){
   const pts=[[-w,-d],[-w,d],[w,d],[w,-d]].map(([u,v])=>[x+u/2,y+v/2,z]);
   const top=pts.map(p=>add(p,[0,0,h]));
   quad(...top,c,0,[0,0,1]);
   for(let j=0;j<4;j++){let i=(j+1)%4;quad(pts[j],top[j],top[i],pts[i],c)}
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
 function mountain(i,j,l){
    const a=T*i/480,r=3200+l*2250+j*300+105*Math.sin(a*21+2*l+j),
     h=200+86*Math.sin(7*a+l*1.72)+64*Math.sin(15*a+l*.7)+48*Math.sin(31*a+l)+26*Math.sin(79*a+l*2)+18*Math.cos(133*a+l*3);
    return polar(a,r,j===0?-78:(h+12*Math.cos(a*153+j*1.4)+8*Math.sin(a*213+l*2))*[0,.31,.68,1,.64][j]*(1+l*.99))
 }
 for(let l=0;l<3;l++){
   const normals=Array.from({length:480*5},(_,k)=>{
     const i=k%480,j=(k/480)|0;
     const n=unit(cross(sub(mountain(i+1,j,l),mountain(i-1,j,l)),
                        sub(mountain(i,Math.min(4,j+1),l),mountain(i,Math.max(0,j-1),l))));
     return n[2]<0?mul(n,-1):n
   });
   const clr=[.40+.035*l,.377+.04*l,.353+.075*l]
   for(let i=0;i<480;i++)for(let j=0;j<4;j++){
     const a=mountain(i,j,l),b=mountain(i+1,j,l),c=mountain(i+1,j+1,l),d=mountain(i,j+1,l),m=(i+1)%480;
     const na=normals[j*480+i],nb=normals[j*480+m],nc=normals[(j+1)*480+m],nd=normals[(j+1)*480+i];
     tri(a,b,c,clr,2,[na,nb,nc]);tri(a,c,d,clr,2,[na,nc,nd])
   }
 }
 }
 const rb=s.receiver.bottom,rt=rb+s.receiver.height,R=s.receiver.radius;
 cyl(0,0,61,.04,.23,[.55,.48,.4],61,96,7);
 cyl(0,0,22,.24,2.4,steel,20);cyl(0,0,17,2.4,6,light,16);
 cyl(0,0,13.4,6,166,[.78,.78,.73],7.35,96,3);cyl(0,0,7.35,166,178,light,8.35,96,3);
 cyl(0,0,8.35,178,185,steel,10);cyl(0,0,10,185,190,dark,8.9,64);
 cyl(0,0,7.25,189,rb,dark);cyl(0,0,R,rb,rt,[.22,.25,.28],R,128,4);cyl(0,0,7.2,rt,rt+2.7,dark,8.6);
 cyl(0,0,8.6,rt+2.7,rt+7.7,steel,7.5);cyl(0,0,7.5,rt+7.7,rt+9.2,light,5.1);
 cyl(0,0,5.1,rt+9.2,rt+13.8,light,4.7);cyl(0,0,4.8,rt+13.8,rt+14.5,dark);
 for(let i=0;i<16;i++){
   const a=i*T/16;
   beam(polar(a,R+.09,rb-.25),polar(a,R+.09,rt+.25),.095,dark);
   beam(polar(a,9.82,185),polar(a,8.78,190.6),.14,light);
   beam(polar(a,7.35,rt+.2),polar(a,8.43,rt+2.8),.085,light);
   if(i%4===0){
     beam(polar(a,8.65,rt+3),polar(a,8.65,rt+18),.108,light);
     beam(polar(a,8.65,rt+18),polar(a,8.65,rt+18.47),.19,red,5)
   }
 }
 for(const [z,r] of [[11,14],[164,8.1],[177.4,9.3],[184,10.6],[189.3,9.8],[rt+2.2,9.6],[rt+7.6,8.8],[rt+13.8,5.6]]){
   cyl(0,0,r,z,z+.43,dark,r,64);cyl(0,0,r,z+.43,z+.56,light,r,64);
   for(let i=0;i<48;i++){
     let a=i*T/48,b=(i+1)*T/48;
     beam(polar(a,r-.06,z+.51),polar(a,r-.06,z+1.53),.041,steel);
     beam(polar(a,r-.06,z+1.53),polar(b,r-.06,z+1.53),.047,light)
   }
 }
 for(let z of [rb-.17,rt+.04])cyl(0,0,R+.32,z,z+.13,light,R+.32,64);
 for(let a of [1.71,1.76,4.85,4.9]){
   beam(polar(a,13.65,6),polar(a,7.66,166),.28,steel);
   beam(polar(a,7.66,166),polar(a,9,179),.28,steel)
 }
 for(let j=1;j<11;j++)cyl(0,0,13.4-j*.55+.07,6+j*14.545,6+j*14.545+.18,[.57,.58,.56],undefined,64);
 // Schematic service structures. No part of this cladding enters the solver.
 for(let j=0;j<5;j++){
   const y=(-2+j)*9;
   box(31,y,.28,15,7.8,6,light);box(31,y,6.28,15.6,8.2,.38,steel);
   for(let k=0;k<6;k++){
     box(24.9+k*2.4,y+3.91,3.1,1.8,.1,1.3,dark);
     box(38.55,y-3+k*1.2,.28,.18,.3,6,steel);
     if(k%2)box(25+k*2,y,6.69,1.8,2.4,.56,light)
   }
 }
 for(let j=0;j<2;j++){
   const y=18-j*36;
   cyl(-33,y,12,.3,13,[.64,.69,.71],12,64);cyl(-33,y,12.1,13,15,steel,8,64);
   for(let i=1;i<6;i++)cyl(-33,y,12.06,i*2.4,i*2.4+.14,steel,12.06,64);
   cyl(-33,y,2.2,15,15.7,light,2.1,24);
   for(let i=0;i<36;i++){
     const pt=(i,h)=>add([-33,y,0],polar(i*T/36,11.97,h));
     beam(pt(i,13.2),pt(i,14.3),.08,steel);
     beam(pt(i,14.3),pt(i+1,14.3),.075,light)
   }
 }
 for(const x of [-21,21]){
   for(let j=-5;j<=5;j++){
     beam([x,j*7,.3],[x,j*7,4.5],.26,steel);
     beam([x-2,j*7,4.5],[x+2,j*7,4.5],.23,steel)
   }
   for(let j=-1;j<=1;j++)beam([x+j,-35,5],[x+j,35,5],.45,j===0?[.71,.54,.29]:light)
 }
 for(let j=0;j<48;j++){
   const a=j*T/48,b=(j+1)*T/48;
   beam(polar(a,56.5,.32),polar(b,56.5,.32),.31,steel);
   if(j%4===0){
     beam(polar(a,55,.5),polar(a,55,6.4),.13,steel);
     beam(polar(a,55,6.4),polar(a,53,6.4),.15,light)
   }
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
   float sediment=fbm(gravel*vec2(.0032,.007)+vec2(34.,8.));
   float ravine=(1.-smoothstep(.005,.064,abs(sediment-.41)))*smoothstep(1060.,2200.,r);
   c=mix(vec3(.455,.349,.275),vec3(.855,.737,.548),.26*drift+.39*tex+.35*sediment);
   c+=(1.-farField)*(.068*(pebble-.5)+.022*(hash(gl_FragCoord.xy)-.5));
   c*=1.-.17*ravine;
   float high=smoothstep(120.,810.,P.z),slope=clamp(1.-n.z,0.,1.);
   float uplift=smoothstep(3800.,13900.,r);
   float shale=fbm(vec2((P.x+P.y*.34)*.0028,P.z*.015+drift*3.));
   vec3 rock=mix(vec3(.40,.34,.29),vec3(.234,.281,.372),high*.7+shale*.23);
   rock*=.51+diffuse*.69+.28*shale+min(.26,2.*slope);
   c=mix(c,rock,uplift*clamp(high*.89+slope*3.4+.10,0.,1.));
   float road=abs(fract(bend*16.+.5)-.5)*tau/16.*r;
   float dist=min(min(road,abs(P.x+32.)),abs(r-89.));
   float track=(1.-smoothstep(2.3,4.2,dist))*(1.-smoothstep(1150.,1450.,r));
   c=mix(c,vec3(.76,.61,.464),track*.84);
   c*=1.-.092*track*(1.-smoothstep(.22,.58,abs(dist-1.09)));
   if(K==7){
     c=mix(c,vec3(.525,.498,.451),.69)+.08*(tex-.5);
     c*=1.-.24*(1.-smoothstep(.18,1.,abs(r-53.)));
     c*=.66+.34*smoothstep(10.,16.,length(vec2(P.x+33.,abs(P.y)-18.)));
     c*=.68+.32*smoothstep(0.,2.7,length(max(abs(P.xy-vec2(31.,0.))-vec2(7.45,22.),0.)));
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
     outColor=vec4(mix(irradiance,c,.09+.12*track),1.);
     return;
   }
 }else if(K==2){
   float rock=fbm(P.xy*.006+P.z*.002);
   float strata=noise(vec2(P.x*.02+P.y*.01,P.z*.045));
   c*=.69+.29*diffuse+.18*rock+.095*strata;
 }else if(K==4){
   vec2 uv=vec2(bend,clamp((P.z-rec.x)/rec.y,0.,1.));
   float w=abs(fract(bend*16.*62.)-.5),f=fwidth(bend)*16.*62.;
   float ribs=(1.-smoothstep(.12,1.,f))*(.36*smoothstep(.25,.5,w));
   if(heat)c=texture(atlas,uv).rgb*(1.-.4*ribs);
   else c=(vec3(.105,.129,.15)+.15*diffuse+vec3(.2,.21,.23)*pow(max(dot(-d,reflect(-sun,n)),0.),12.))*(1.-ribs);
   c*=.83+.17*smoothstep(.0,.012,abs(fract(bend*16.+.5)-.5));
 }else if(K==5){
   c*=1.22;
 }else{
   if(K==3){
     float marks=abs(fract(P.z/2.5+.5)-.5);
     c*=.983+noise(P.xz*1.6)*.035-.038*(1.-smoothstep(.01,.08,marks));
     c*=1.-.13*(1.-smoothstep(.014,.028,abs(fract(bend*20.)-.5)));
   }
   vec3 tint=mix(vec3(.48,.58,.69),vec3(.64,.678,.742),sunlit);
   c*=tint+vec3(.67,.58,.438)*diffuse*sunlit;
   c+=.11*pow(max(dot(-d,reflect(-sun,n)),0.),24.);
   c*=.88+.12*smoothstep(0.,28.,P.z);
 }
 c*=mix(vec3(.085,.125,.2),vec3(1.),smoothstep(-.12,.08,sun.z));
 outColor=vec4(fog(c,P),1);
}`;
const vMirror=`#version 300 es
precision highp float;
layout(location=0) in vec3 local;
layout(location=1) in vec3 pivot;
layout(location=2) in vec3 attitude;
layout(location=3) in vec4 info;
uniform mat4 vp;uniform vec3 sun,eye;
out vec3 P,N;
out vec2 uv;flat out vec4 meta;flat out int side;
void main(){
 vec3 n=attitude;
 vec3 u=abs(n.z)>.99999?vec3(1,0,0):normalize(cross(n,vec3(0,0,1)));
 vec3 v=cross(n,u);
 side=int(local.z);P=pivot+local.x*u+local.y*v;
 uv=local.xy;
 if(side==1){
   P-=sun*(P.z-pivot.z+4.49)/max(.13,sun.z);
 }else if(side==2){
   vec3 right=normalize(vec3(pivot.y-eye.y,eye.x-pivot.x,.000001));P=pivot+right*local.x+vec3(0.,0.,local.y);
 }
 N=n;meta=info;gl_Position=vp*vec4(P,1);
}`;
const fMirror=`#version 300 es
`+common+`
in vec3 P,N;
in vec2 uv;flat in vec4 meta;flat in int side;out vec4 outColor;
void main(){
 vec3 d=normalize(P-eye),n=normalize(N),c;
 if(side==1)c=vec3(.199,.209,.219)*(.53+.47*meta.x);
 else if(side==2)c=vec3(.34,.348,.36);
 else{
   vec3 ref=reflect(d,n);
   float dust=1.-meta.z*.115,edgeLight=pow(1.-max(0.,dot(-d,n)),5.);
   float environment=fbm((P.xy+ref.xy*(2250.-P.z)/max(.04,ref.z))*vec2(.00023,.00044)+5.);
   c=mix(vec3(.48,.407,.31),sky(ref),smoothstep(-.18,.04,ref.z));
   c=mix(c,vec3(.92,.945,.98),smoothstep(.44,.70,environment)*smoothstep(-.06,.28,ref.z)*.8);
   c=mix(c,vec3(.62,.733,.80),.14);
   c+=vec3(1.,.92,.67)*(.48*pow(max(dot(ref,sun),0.),54.)+.1*edgeLight);
   c*=dust*mix(vec3(.331,.409,.54),vec3(1.),meta.x);
   if(dot(-d,n)<0.)c=mix(vec3(.178,.215,.249),vec3(.451,.524,.593),meta.x*(.56+.21*meta.z));
   if(meta.y<.5)c=vec3(.215,.237,.27);
   if(dniMap&&meta.y>.5)c=mix(c,dniColor(meta.x)*.61,.64);
   float seams=1.,edgeDist=100.;
   for(int i=0;i<5;i++){
      float a=1.5707963+float(i)*1.256637;vec2 u=vec2(cos(a),sin(a));
      float d=dot(uv,u);
      edgeDist=min(edgeDist,3.724+d);
      if(d>0.)seams=min(seams,abs(dot(uv,vec2(-u.y,u.x))));
   }
   seams=min(seams,min(abs(abs(uv.x)-1.66),abs(uv.y+.68)));
   float aa=max(max(fwidth(uv.x),fwidth(uv.y)),.021);
   float lines=(1.-smoothstep(.012,.018+aa,seams))*(1.-smoothstep(.16,.52,aa));
   float trim=(1.-smoothstep(.027,.060+aa,edgeDist))*(1.-smoothstep(.16,.72,aa));
   c=mix(c,c*.31,max(lines*.88,trim));
   c+=vec3(.39,.385,.355)*(1.-smoothstep(.01,.03+aa,edgeDist))*(1.-smoothstep(.28,1.8,aa));
   if(meta.w>.5)c=mix(c,meta.w>1.5?vec3(1.0,.48,.12):vec3(.02,1.1,1.),.86);
 }
 c*=mix(vec3(.085,.125,.2),vec3(1.),smoothstep(-.12,.08,sun.z));
 outColor=vec4(fog(c,P),1.);
}`;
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
function mirrorGeo(){
 let a=[],r=Math.sqrt(2*48.5/(5*Math.sin(T/5))),pt=(i,z)=>[Math.cos((i*72+18)*rad)*r,Math.sin((i*72+18)*rad)*r,z];
 for(let z of [1,0])for(let i=1;i<4;i++)a.push(...pt(0,z),...pt(i,z),...pt(i+1,z));
 for(let v of [[-.19,0],[.19,0],[.24,-4.9],[.24,-4.9],[-.26,-4.9],[-.19,0]])a.push(...v,2);
 return new Float32Array(a)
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
 const skyP=program(vSky,fSky),site=program(vSite,fSite),mirrors=program(vMirror,fMirror),line=program(vLine,fLine);
 const instance=G.createBuffer(),atlas=G.createTexture(),mgeo=mirrorGeo();
 bind(mirrors,mgeo,[[0,3]]);bind(mirrors,null,[[1,3],[2,3],[3,4]],1,instance);bind(line,null,[[0,3],[1,4]]);
 G.bindTexture(G.TEXTURE_2D,atlas);
 for(let v of [G.TEXTURE_MAG_FILTER,G.TEXTURE_MIN_FILTER])G.texParameteri(G.TEXTURE_2D,v,G.NEAREST);
 G.texParameteri(G.TEXTURE_2D,G.TEXTURE_WRAP_S,G.REPEAT);G.texParameteri(G.TEXTURE_2D,G.TEXTURE_WRAP_T,G.CLAMP_TO_EDGE);
 let loaded=null,vertices=0,buf,prevCtrl=null,prevTex=null,prevLayer=null;
 function draw(f,camera,o){
   const {s,c}=f,n=s.kks.length;
   if(loaded!==s){
     const geometryData=geometry(s);vertices=geometryData.length/10;
     bind(site,geometryData,[[0,3],[1,3],[2,3],[3,1]]);
     buf=new Float32Array(n*10);loaded=s;prevCtrl=null;prevTex=null
   }
   const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight),B=basis(camera,w,h);
   const ratio=Math.min(devicePixelRatio||1,o.fast?1:1.75,Math.sqrt((o.fast?1.05e6:3.1e6)/(w*h)));
   const W=Math.round(w*ratio),H=Math.round(h*ratio);
   if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
   G.viewport(0,0,W,H);G.clearColor(.21,.36,.48,1);G.clear(G.COLOR_BUFFER_BIT|G.DEPTH_BUFFER_BIT);
   const clouds=new Float32Array(24);
   for(let j=0;j<2;j++)(s.clouds[f.k+j]||[]).forEach((a,i)=>clouds.set(a,j*12+i*4));
   function use(z){
    G.useProgram(z.p);G.bindVertexArray(z.vao);
    G.uniformMatrix4fv(z.at('vp'),false,B.mat);G.uniform3fv(z.at('eye'),B.eye);G.uniform3fv(z.at('sun'),s.sun);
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
     G.texImage2D(G.TEXTURE_2D,0,G.RGBA,s.grid[1],s.grid[0],0,G.RGBA,G.UNSIGNED_BYTE,texture(f,o.layer==='material'?'fd':o.layer));
     prevTex=f;prevLayer=o.layer
   }
   G.drawArrays(G.TRIANGLES,0,vertices);
   const lines=[];
   const ray=(p,q,co,a,b=a)=>lines.push(...p,...co,a,...q,...co,b);
   for(let i=0;i<n;i++){
     let k=i*10;
     if(c!==prevCtrl){
       const m=mirror(f,i);buf.set(m.xyz,k);buf.set(m.normal,k+3);buf[k+7]=c.on[i];buf[k+8]=((i*53)%109)/109
     }
     let bright=o.top?.has(i)||o.mirror===i,change=o.changed?.has(i);
     buf[k+6]=f.light[i];buf[k+9]=change?2:bright?1:0;
     if(c.on[i]&&(bright||o.rays&&(s.motion&&change||(s.ids[i]*37)%173===0||change&&i%7===0))){
       let {xyz,aim}=mirror(f,i),alpha=bright?.81:change?.44:.128;
       ray(xyz,aim,bright?[.14,1,.96]:change?[1,.62,.16]:[1,.893,.58],alpha*f.light[i]*.32,alpha*f.light[i])
     }
   }
   prevCtrl=c;
   use(mirrors);G.bindBuffer(G.ARRAY_BUFFER,instance);G.bufferData(G.ARRAY_BUFFER,buf,G.DYNAMIC_DRAW);
   G.drawArraysInstanced(G.TRIANGLES,0,mgeo.length/3,n);
   if(o.sectors&&!o.dniMap)for(let a=0;a<16;a++){
     const v=a*pi/8,extent=980+300*Math.cos(v);
     for(let r=74;r<extent;r+=26){
       const p=polar(v,r,0),q=polar(v,r+18,0);p[2]=height(s,p[0],p[1])+6;q[2]=height(s,q[0],q[1])+6;
       ray(p,q,a===0||a===1?[.07,.91,.93]:[.89,.94,1],.72)
     }
   }
   if(o.saltPaths){
     const sequences=Object.values(s.paths||{}),co=[[.36,1.,.78],[1.,.54,.26]];
     sequences.forEach((path,j)=>{
       const z=s.receiver.bottom+s.receiver.height*(j?.30:.67),rr=s.receiver.radius+.66,dirs=path.map(p=>(s.panels.indexOf(p)+.5)*T/16);
       for(let k=0;k<dirs.length;k++){
          const a=dirs[k],p=polar(a,rr,z),higher=polar(a,rr,z+2.3);
          ray(p,higher,co[j],.82)
          if(k+1>=dirs.length)continue;
          const b=a+Math.atan2(Math.sin(dirs[k+1]-a),Math.cos(dirs[k+1]-a));
          for(let f=0;f<12;f+=2)ray(polar(mix(a,b,f/12),rr,z),polar(mix(a,b,(f+1.65)/12),rr,z),co[j],.94)
       }
     });
   }
   if(lines.length){
     use(line);G.bindBuffer(G.ARRAY_BUFFER,line.buffer);G.bufferData(G.ARRAY_BUFFER,new Float32Array(lines),G.DYNAMIC_DRAW);
     G.enable(G.BLEND);G.blendFunc(G.SRC_ALPHA,G.ONE);G.depthMask(false);G.drawArrays(G.LINES,0,lines.length/7);G.depthMask(true);G.disable(G.BLEND)
   }
   return B
 }
 const ext=G.getExtension('WEBGL_debug_renderer_info');
 function close(){
  for(const o of [skyP,site,mirrors,line]){
   G.deleteProgram(o.p);G.deleteVertexArray(o.vao);G.deleteBuffer(o.buffer)
  }
  G.deleteBuffer(instance);G.deleteTexture(atlas);G.getExtension('WEBGL_lose_context')?.loseContext()
 }
 return {draw,close,mode:'WebGL 2',renderer:ext?G.getParameter(ext.UNMASKED_RENDERER_WEBGL):G.getParameter(G.RENDERER)}
}

// Canvas uses the same ENU camera, weather grid and actual mirror normals as
// WebGL. Rasterize the horizontal weather plane by scanline so the cloud edge
// is smooth and coincides with the north-up inset, including perspective views.
function fallback(canvas){
 const ctx=canvas.getContext('2d',{alpha:false}),surface=document.createElement('canvas'),sc=surface.getContext('2d');
 const lut=Array.from({length:scales.dni[1]+1},(_,v)=>color('dni',v));
 const pentagon=Array.from({length:5},(_,i)=>[Math.cos((72*i+18)*rad),Math.sin((72*i+18)*rad)]);
 const radius=Math.sqrt(2*48.5/(5*Math.sin(T/5)));
 const rgb=(r,g,b)=>'rgb('+Math.round(r)+','+Math.round(g)+','+Math.round(b)+')';
 const grit=new Float32Array(256*256);
 let seed=2143;
 for(let k=0;k<grit.length;k++){seed=(1664525*seed+1013904223)>>>0;grit[k]=seed/4294967296-.5}
 const grain=(x,y)=>grit[(x&255)+((y&255)<<8)];
 let plane=null;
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
    for(let i=0;i<16;i++){
     const a=i*pi/8,r=1070+310*Math.cos(a);
     for(let j=85;j<r;j+=75){
      const p=polar(a,j,0),q=polar(a,j+76,0),d=B.project(p)[2];
      if(d>0)line(p,q,'#f6d0a866',Math.max(.4,6*size(d)))
     }
    }
    disc(90,0,null,'#f7d6ad88',Math.max(.5,4*size(camera.radius)));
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
    const steel=[83,102,117],concrete=[202,204,204],dark=[42,52,66];
    shaft(.5,4,20,17,steel);shaft(4,7,17,14,concrete);shaft(7,167,13.4,7.35,concrete);
    if(rpx>.58)for(let i=1;i<11;i++){
     const a=7+i*14.55,r=13.4-(a-7)*6.05/160;
     shaft(a,a+.13,r+.09,r+.09,[151,159,169])
    }
    shaft(167,179,7.35,8.35,concrete);shaft(179,186,8.35,10,steel);
    shaft(186,z0,10,7.25,dark);
    if(!ortho||Math.abs(B.d[2])<.995){
     const [nz,na]=s.grid,rows=Math.min(nz,Math.max(3,Math.ceil(s.receiver.height*rpx*1.35)));
     const stride=Math.max(1,Math.min(4,Math.floor(na/(Math.max(1,rpx)*52))));
     for(let j=0;j<na;j+=stride){
      const a=T*j/na,b=T*Math.min(j+stride,na)/na;
      if(dot(polar((a+b)*.5,1,0),B.eye)<R)continue;
      for(let k=0;k<rows;k++){
       const z=z0+k*s.receiver.height/rows,end=z+s.receiver.height/rows;
       const offset=j+Math.floor((k+.5)*nz/rows)*na+Math.min(na-j-1,stride>>1);
       const col=o.layer==='material'?'#46596a':rgb(...color(o.layer,f[o.layer][offset]));
       poly([polar(a,R,z),polar(b,R,z),polar(b,R,end),polar(a,R,end)],col,col,.62)
      }
     }
     for(let j=0;j<16;j++){
      const a=j*T/16;
      if(dot(polar(a,1,0),B.eye)>R)line(polar(a,R+.02,z0),polar(a,R+.02,roof),'#0920339e',Math.max(.4,.11*rpx))
     }
    }
    shaft(roof,roof+3,7.2,8.6,dark);shaft(roof+3,roof+8,8.6,7.5,steel);
    shaft(roof+8,roof+14,5.1,4.7,concrete);shaft(roof+14,roof+15,4.8,4.8,dark);
    for(const [z,r] of [[164,8.1],[177.4,9.3],[184,10.6],[189.3,9.8],[roof+2.2,9.6],[roof+7.6,8.8]]){
     shaft(z,z+.56,r,r,[143,155,164])
    }
    if(o.saltPaths){
     Object.values(s.paths||{}).forEach((seq,j)=>{
      const z=z0+(j?.32:.68)*s.receiver.height;
      ctx.setLineDash([4,2]);
      for(let k=1;k<seq.length;k++){
       const a=(s.panels.indexOf(seq[k-1])+.5)*T/16,b=(s.panels.indexOf(seq[k])+.5)*T/16;
       if(dot(polar(a,1,0),B.eye)>0)line(polar(a,R+.2,z),polar(b,R+.2,z),j?'#ff9244':'#65ffd2',2)
      }
      ctx.setLineDash([])
     })
    }
   }
   const points=[],rays=[];
   for(let i=0;i<s.kks.length;i++){
    const [x,y,z]=B.project(pos(s.xyz,i)),r=radius*size(z);
    if(z>.5&&x>-r&&x<w+r&&y>-r&&y<h+2*r)points.push([i,x,y,z,r])
   }
   points.sort((a,b)=>b[3]-a[3]);
   const towerDepth=B.project([0,0,0])[2];
   let towerVisible=towerDepth>0;
   for(const [i,x,y,z,r] of points){
    if(towerVisible&&z<towerDepth){tower();towerVisible=false}
    const on=!!c.on[i],light=f.light[i],pick=o.top?.has(i)||o.mirror===i,change=o.changed?.has(i);
    const drawRay=on&&(pick||o.rays&&((s.ids[i]*37)%173===0||change&&i%7===0));
    const detail=r>=(o.fast?6.5:2.4)||pick;
    const m=detail||drawRay||!field&&on?mirror(f,i):null;
    if(drawRay)rays.push([m,pick,light]);
    let col;
    if(pick)col='#32fff2';
    else if(change)col='#ff7b1c';
    else if(!on)col='#46515c';
    else if(field){
     const [r,g,b]=lut[clamp(Math.round(light*field.clear),0,lut.length-1)];
     col=rgb(14+.42*r,24+.46*g,38+.53*b)
    }else{
     const n=m.normal,view=ortho?mul(B.d,-1):unit(sub(B.eye,m.xyz)),facing=dot(view,n);
     const ref=sub(mul(n,2*facing),view);
     const sky=clamp((ref[2]+.09)*4),glint=Math.max(0,dot(ref,sun))**65;
     const dust=.94+.06*((53*i)%109)/109,haze=clamp((z-90)/3800,0,.37);
     const b=dust*(.37+.63*light),t=clamp(ref[2]);
     const reflection=(ground,high,low)=>mix(ground,mix(low,high,t),sky)+100*glint;
     const shade=facing<0?[72,92,108]:[reflection(151,55,206),reflection(129,128,233),reflection(104,187,247)];
     col=rgb(...shade.map((v,j)=>mix(v*b+j*(1-light)*8,193+j*9,haze)))
    }
    if(!detail){
     const width=Math.max(change?2.4:1.1,r*1.72),thick=Math.max(change?1.7:.85,r*(ortho?1.46:1.18));
     if(!field&&r>1.24&&!o.fast){
      ctx.fillStyle='#202a3f65';ctx.fillRect(x-width*.48,y+.2*thick,width,.63*thick)
     }
     ctx.fillStyle=col;ctx.fillRect(x-width*.5,y-thick*.5,width,thick);continue
    }
    const n=m.normal,u=Math.abs(n[2])>.99999?[1,0,0]:unit(cross(n,[0,0,1])),v=cross(n,u);
    const pts=pentagon.map(([a,b])=>add(m.xyz,add(mul(u,a*radius),mul(v,b*radius))));
    const corners=pts.map(B.project);
    if(!field&&!o.fast&&r>2.7){
     const pivot=add(m.xyz,[0,0,-4.49]);
     if(sun[2]>.05){
      const shadows=pts.map(p=>sub(p,mul(sun,(p[2]-pivot[2])/sun[2])));
      poly(shadows,'rgba(23,31,47,'+(.12+.38*light)+')')
     }
     line(pivot,m.xyz,'#455562',Math.max(.7,r*.11));
     if(r>7)line(pivot,m.xyz,'#a3b2b8',Math.max(.4,r*.044))
    }
    let glass=col;
    if(on&&!field&&!o.fast&&r>5&&!change&&!pick){
     const grad=ctx.createLinearGradient(x-r*.4,y-r,x+r*.4,y+r);
     grad.addColorStop(0,light>.85?'#dfedf6':col);
     grad.addColorStop(.45,col);grad.addColorStop(1,light>.85?'#7295ac':'#324962');glass=grad
    }
    const rim=pick?'#e0ffff':change?'#ffcf73':'#324657bd';
    path(corners,glass,rim,Math.min(2,Math.max(.42,r*.024)));
    if(r>10&&!o.fast){
     for(const corner of corners)path([[x,y,z],corner],null,'#28425495',Math.max(.45,r*.009));
     path([corners[0],corners[1],corners[2]],null,'#efffffab',Math.max(.62,r*.009))
    }
    if(pick&&r<10){
     ctx.strokeStyle='#143445';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y,5,0,T);ctx.stroke();
     ctx.strokeStyle='#62fff9';ctx.lineWidth=1.5;ctx.stroke()
    }
   }
   if(towerVisible)tower();
   for(const [m,pick,light] of rays){
    const c=pick?'73,255,246':'255,243,185';
    line(m.xyz,m.aim,'rgba('+c+','+light*(pick?.9:.17)+')',pick?1.5:.78);
    if(pick&&sun[2]>0){
     ctx.setLineDash([5,4]);line(m.xyz,add(m.xyz,mul(sun,180)),'rgba(255,229,155,'+.64*light+')',1.4);ctx.setLineDash([])
    }
   }
   if(day<1&&!field){ctx.fillStyle='rgba(3,15,37,'+(.87*(1-day))+')';ctx.fillRect(0,0,w,h)}
   return B
 }
 return {draw,mode:'兼容投影'}
}
function pick(B,s,x,y){
 const d=B.ray(x,y),e=B.origin(x,y),R=s.receiver.radius,A=d[0]**2+d[1]**2,b=d[0]*e[0]+d[1]*e[1],c=e[0]**2+e[1]**2-R*R;
 if(b*b-A*c>=0&&A>0){
    const t=(-b-Math.sqrt(b*b-A*c))/A;
    let [xx,yy,z]=add(e,mul(d,t));
    if(t>0&&z>=s.receiver.bottom&&z<s.receiver.bottom+s.receiver.height){
      let az=(Math.atan2(xx,yy)/T+1)%1;
      return {spot:Math.floor(az*s.grid[1])+s.grid[1]*Math.floor((z-s.receiver.bottom)/s.receiver.height*s.grid[0])}
    }
 }
 let best=Infinity,mirror=null;
 for(let i=0;i<s.kks.length;i++){
   let [px,py,depth]=B.project(pos(s.xyz,i));if(depth<0)continue;
   let dist=Math.hypot(x-px,y-py);
   if(dist<best&&dist<Math.max(10,1400/depth)){best=dist;mirror=i}
 }
 return {mirror}
}
return {arr,decode,frame,mirror,contributions,spotOf,ramps,scales,color,texture,view,basis,cam,interpolate,height,groundPick,renderer,pick,polar,unit,index,clamp,add,sub,mul,pos}
})();

/* Convert a sealed V5/archived sample to the single drawing representation. */
const HamiScene=(()=>{
'use strict';
const C=Twin5Core,{clamp}=C,T=2*Math.PI;
const cameraSets={
 hero:()=>C.view([422,535,165],[8,4,101],28),
 aerial:()=>C.view([513,1761,1270],[0,95,0],56),
 overhead:()=>({to:[0,95,0],radius:2400,yaw:Math.PI,pitch:Math.PI/2,fov:53,orthographic:2760}),
 dni:()=>({to:[0,380,0],radius:2400,yaw:Math.PI,pitch:Math.PI/2,fov:53,orthographic:2190}),
 low:()=>C.view([-130,393,28],[21,75,111],64),
 tower:f=>C.cam("3",f),
 mirror:(f,i)=>C.cam("mirror",f,i),
 hotspot:(f,i,p)=>C.cam("5",f,i,p),
 salt:(f,i,p)=>C.cam("8",f,i,p),
};
function layout(data){
 if(!data?.id||!Array.isArray(data.grid)||data.panels?.length!==16)throw Error('镜场几何不完整');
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
 const fd=float(raw.fd),afd=float(raw.afd),light=float(raw.trans);
 if(c.pose.length!==2*n||c.on.length!==n||c.sigma.length!==n||c.power.length!==n||light.length!==n||fd.length!==L||afd.length!==L)throw Error('镜面姿态、热图或逐镜 DNI 维度不一致');
 if(!raw.sun?.every(Number.isFinite))throw Error('太阳位置无效');
 const margin=new Float32Array(L),ratio=new Float32Array(L);
 for(let i=0;i<L;i++){margin[i]=l.check*afd[i]-fd[i];ratio[i]=afd[i]>0?fd[i]/afd[i]:NaN}
 return {s:l,c,light,fd,afd,ratio,margin,k:0,u:raw.phase||0,raw,spot:raw.low,hot:raw.hot};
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
  this.options={layer:"fd",rays:false,sectors:false,saltPaths:false,top:null,mirror:null,changed:null,fast:false};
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
   const dx=e.clientX-p.x,dy=e.clientY-p.y;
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
   if(p&&this.basis&&this.frame&&Math.hypot(e.clientX-p.sx,e.clientY-p.sy)<5&&!p.panning){
    const r=canvas.getBoundingClientRect(),hit=C.pick(this.basis,this.frame.s,e.clientX-r.left,e.clientY-r.top);
    if(hit.spot!=null||hit.mirror!=null)this.picked?.(hit,this.frame);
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
 zoom(k){if(!this.cam)return;this.cam.radius=clamp(this.cam.radius*k,6,6500);if(this.cam.orthographic)this.cam.orthographic=clamp(this.cam.orthographic*k,10,9500);this.mode='free';this.fastUntil=performance.now()+220;this.invalidate()}
 setCamera(name,i=0,p=0){
  if(!this.frame||name==="free")return;
  const target=(cameraSets[name]||cameraSets.hero)(this.frame,i,p);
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
 clear(){this.frame=null}
 setOptions(options){Object.assign(this.options,options);this.invalidate()}
 saved(){return this.cam?cloneCamera(this.cam):null}
 invalidate(){
  if(!this.rAF)this.rAF=requestAnimationFrame(t=>this.draw(t));
 }
 draw(now){
  this.rAF=0;const f=this.frame,s=f?.s;
  if(!f||!this.cam||this.canvas.hidden||this.canvas.dataset.degraded||this.canvas.clientWidth<2||!this.canvas.isConnected)return;
  let again=false;
  if(this.motion){
   const p=clamp((now-this.motion.start)/this.motion.duration);
   this.cam=C.interpolate(this.motion.a,this.motion.b,p*p*(3-2*p));
   if(p<1)again=true;else this.motion=null;
  }
  const fast=(this.pointers.size>0||now<this.fastUntil||again);
  const wasFast=this.wasFast;this.wasFast=fast;
  s.sun=f.raw.sun;s.clouds=f.raw.clouds||[[],[]];
  try{
   this.basis=this.drawEngine.draw(f,this.cam,{...this.options,fast});
   this.canvas.dataset.renderer=this.drawEngine.mode;
  }catch(error){console.error(error);this.canvas.dataset.degraded='true'}
  if(again||(fast&&this.pointers.size===0)||wasFast&&fast)this.invalidate();
 }
 close(){cancelAnimationFrame(this.rAF);this.observer.disconnect();this.abort.abort();this.clear();this.drawEngine.close?.()}
}
return {Viewer,layout,response,aimCell,core:C,cameraSets}
})();
