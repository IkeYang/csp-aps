/* Local WebGL2 scene in east/north/up metres. No remote tiles or shaders. */
'use strict';
const Twin3D=(()=>{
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
 const ray=unit(sub(aim,xyz)),normal=c.on[i]?unit(add(ray,s.sun)):[0,0,1];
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
 fd:[[0,9,28,53],[.2,22,82,150],[.39,25,182,201],[.58,255,213,101],[.76,255,113,42],[.91,241,61,61],[1,255,232,225]],
 afd:[[0,12,25,60],[.38,29,79,148],[.65,60,190,224],[.81,159,236,202],[1,250,242,179]],
 ratio:[[0,15,37,63],[.5,26,135,177],[.70,71,217,190],[.86,255,209,94],[.95,249,110,60],[1,255,38,61]],
 margin:[[0,174,17,53],[.16,255,76,78],[.2,255,201,101],[.28,150,233,200],[.48,30,187,190],[.75,28,104,161],[1,15,47,83]]
};
const scales={fd:[0,1100],afd:[0,1450],ratio:[0,1],margin:[-50,200]};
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
 const d=unit(sub(to,eye)),x=unit(cross(d,[0,0,1])),y=cross(x,d),lens=1/Math.tan(camera.fov*rad/2);
 const u=mul(x,lens*h/w),v=mul(y,lens),far=24000,near=clamp(r*.0005,.08,.8),A=(far+near)/(far-near),B=-2*far*near/(far-near);
 const mat=new Float32Array([u[0],v[0],A*d[0],d[0],u[1],v[1],A*d[1],d[1],u[2],v[2],A*d[2],d[2],
   -dot(u,eye),-dot(v,eye),B-A*dot(d,eye),-dot(d,eye)]);
 const ray=(sx,sy)=>unit(add(d,add(mul(x,(2*sx/w-1)*w/h/lens),mul(y,(1-2*sy/h)/lens))));
 const project=p=>{const a=sub(p,eye),z=dot(a,d);return [(1+dot(u,a)/z)*.5*w,(1-dot(v,a)/z)*.5*h,z]};
 return {eye,d,x,y,lens,mat,ray,project}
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
 for(let i=0;i<5;i++){p=add(B.eye,mul(ray,(v-B.eye[2])/ray[2]));v=height(s,p[0],p[1])}
 return p
}
function geometry(s){
 const V=[];
 const send=(a,n,c,t)=>V.push(...a,...n,...c,t);
 const tri=(a,b,c,color,kind=0,normal=null)=>{
   const n=normal||unit(cross(sub(b,a),sub(c,a)));
   send(a,n,color,kind);send(b,n,color,kind);send(c,n,color,kind)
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
 for(let j=0;j<128;j++)for(let i=0;i<128;i++)quad(at(i,j),at(i+1,j),at(i+1,j+1),at(i,j+1),[.67,.54,.41],1,[0,0,1]);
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
    return polar(a,r,j===0?-90:(h+24*Math.sin(i*12+j*4))*[0,.34,.65,1,.6][j]*(1+l*.99))
 }
 for(let l=0;l<3;l++)for(let i=0;i<480;i++)for(let j=0;j<4;j++)
   quad(mountain(i,j,l),mountain(i+1,j,l),mountain(i+1,j+1,l),mountain(i,j+1,l),[.42+.034*l,.395+.035*l,.38+.065*l],2);
 const rb=s.receiver.bottom,rt=rb+s.receiver.height,R=s.receiver.radius;
 cyl(0,0,62,.05,.22,[.54,.50,.44]);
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
 for(let j=0;j<5;j++){box(28,(-2+j)*9,.3,13,7,6,light);box(28,(-2+j)*9,6.3,13.4,7.2,.3,steel)}
 for(let j=0;j<2;j++){cyl(-30,18-j*36,12,.3,13,[.66,.68,.67],12,32);cyl(-30,18-j*36,12.1,13,15,steel,8,32)}
 return new Float32Array(V)
}

const common=`
precision highp float;
uniform vec3 eye,sun;
uniform vec4 clouds[6];
uniform float phase,edge;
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
  if(c.w>.00001)a*=1.-c.w*smoothstep(0.,edge,1.-distance(p,c.xy)/max(1.,c.z));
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
 return c+vec3(1,.9,.65)*(.14*pow(glare,4.)+1.6*pow(glare,620.)+1.6*smoothstep(.99991,.99999,glare));
}
vec3 fog(vec3 col,vec3 p){
 float r=distance(p,eye);
 vec3 haze=mix(vec3(.78,.764,.711),vec3(.737,.802,.843),clamp(sun.z,0.,1.));
 return mix(col,haze,1.-exp(-.00018*r));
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
 if(K==1){
   float tex=fbm(P.xy*.021),pebble=noise(P.xy*.53),r=length(P.xy);
   c=mix(vec3(.48,.414,.342),vec3(.853,.727,.56),tex)+.046*(pebble-.5)+.043*(hash(gl_FragCoord.xy)-.5);
   float road=abs(fract(bend*16.+.5)-.5)*tau/16.*r;
   float track=smoothstep(4.,2.,min(road,abs(P.x+32.)))*smoothstep(1480.,1180.,r);
   c=mix(c,vec3(.71,.61,.482),track*.63);
   vec2 axis=-sun.xy*205./max(sun.z,.08);float u=clamp(dot(axis,P.xy)/max(dot(axis,axis),.01),0.,1.);
   float ts=smoothstep(6.,12.,length(P.xy-u*axis));
   c*=vec3(.90,.92,.99)*(.64+.36*diffuse)*mix(.57,1.,ts);
   c*=mix(vec3(.41,.488,.57),vec3(1.),sunlit);
 }else if(K==2){
   float rock=noise(P.xy*.025);
   c*=.81+.22*abs(dot(n,sun))+.1*rock;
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
   float dust=1.-meta.z*.085,edgeLight=pow(1.-max(0.,dot(-d,n)),5.);
   c=mix(sky(ref),vec3(.45,.418,.38),smoothstep(.05,-.28,ref.z));
   c=mix(c,vec3(.39,.65,.82),.19);
   c+=.17*pow(max(dot(ref,sun),0.),50.)+.07*edgeLight;
   c*=dust*mix(vec3(.331,.409,.54),vec3(1.),meta.x);
   if(dot(-d,n)<0.)c=mix(vec3(.224,.28,.315),vec3(.493,.565,.618),meta.x*.8);
   if(meta.y<.5)c=vec3(.215,.237,.27);
   vec2 cell=abs(fract(uv/vec2(1.84,1.845)+.5)-.5);
   float lines=1.-smoothstep(.004,.016,min(cell.x,cell.y));
   c*=1.-.43*lines*(1.-smoothstep(.08,.33,fwidth(uv.x)));
   if(meta.w>.5)c=mix(c,meta.w>1.5?vec3(1.0,.48,.12):vec3(.02,1.1,1.),.86);
 }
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
 const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,preserveDrawingBuffer:true,powerPreference:'high-performance'});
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
 let loaded=null,vertices=0,buf,prevCtrl=null;
 function draw(f,camera,o){
   const {s,c}=f,n=s.kks.length;
   if(loaded!==s){
     const geometryData=geometry(s);vertices=geometryData.length/10;
     bind(site,geometryData,[[0,3],[1,3],[2,3],[3,1]]);
     buf=new Float32Array(n*10);loaded=s;prevCtrl=null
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
   }
   G.disable(G.DEPTH_TEST);use(skyP);
   G.uniform3fv(skyP.at('forward'),B.d);G.uniform3fv(skyP.at('dx'),mul(B.x,w/h/B.lens));G.uniform3fv(skyP.at('dy'),mul(B.y,1/B.lens));
   G.drawArrays(G.TRIANGLES,0,3);G.enable(G.DEPTH_TEST);G.depthFunc(G.LEQUAL);use(site);
   G.uniform2f(site.at('rec'),s.receiver.bottom,s.receiver.height);G.uniform1i(site.at('heat'),o.layer!=='material');G.uniform1i(site.at('atlas'),0);
   G.texImage2D(G.TEXTURE_2D,0,G.RGBA,s.grid[1],s.grid[0],0,G.RGBA,G.UNSIGNED_BYTE,texture(f,o.layer==='material'?'fd':o.layer));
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
   if(o.sectors)for(let a=0;a<16;a++){
     const v=a*pi/8,extent=980+300*Math.cos(v);
     for(let r=74;r<extent;r+=26){
       const p=polar(v,r,0),q=polar(v,r+18,0);p[2]=height(s,p[0],p[1])+6;q[2]=height(s,q[0],q[1])+6;
       ray(p,q,a===0||a===1?[.07,.91,.93]:[.89,.94,1],.72)
     }
   }
   if(lines.length){
     use(line);G.bindBuffer(G.ARRAY_BUFFER,line.buffer);G.bufferData(G.ARRAY_BUFFER,new Float32Array(lines),G.DYNAMIC_DRAW);
     G.enable(G.BLEND);G.blendFunc(G.SRC_ALPHA,G.ONE);G.depthMask(false);G.drawArrays(G.LINES,0,lines.length/7);G.depthMask(true);G.disable(G.BLEND)
   }
   return B
 }
 return {draw,mode:'WebGL 2'}
}

function fallback(canvas){
 const ctx=canvas.getContext('2d');
 function draw(f,camera,o){
   const w=canvas.width=canvas.clientWidth,h=canvas.height=canvas.clientHeight,B=basis(camera,w,h),{s,c}=f;
   const horizon=clamp(h/2*(1+dot(B.d,[0,0,1])*B.lens),0,h);
   const bg=ctx.createLinearGradient(0,0,0,h);bg.addColorStop(0,'#4681ae');bg.addColorStop(horizon/h,'#f8e8d0');bg.addColorStop(1,'#936e50');ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
   const points=[];
   for(let i=0;i<s.kks.length;i++){
     let [x,y,z]=B.project(pos(s.xyz,i));if(z>.5&&x>-10&&x<w+10&&y>-10&&y<h+10)points.push([i,x,y,z])
   }
   function poly(pts,color){
     const xyz=pts.map(p=>B.project(p));if(xyz.some(v=>v[2]<=0))return;
     ctx.beginPath();xyz.forEach(([x,y])=>ctx.lineTo(x,y));ctx.closePath();ctx.fillStyle=color;ctx.fill()
   }
   points.sort((a,b)=>b[3]-a[3]);
   for(const [i,x,y,z] of points){
     const l=h*B.lens*3.3/z;
     ctx.fillStyle=o.changed?.has(i)?'#fc963f':o.top?.has(i)||o.mirror===i?'#12ffff':c.on[i]?'hsl(202,48%,'+(27+f.light[i]*52)+'%)':'#444e56';
     ctx.fillRect(x-l/2,y-l/3,Math.max(1,l),Math.max(1,l*.67))
   }
   for(let j=0;j<64;j++){
     let a=j*T/64,b=a+T/64;
     if(dot(polar(a,1,0),B.eye)<0)continue;
     poly([polar(a,14,0),polar(b,14,0),polar(b,7,192),polar(a,7,192)],'hsl(211,12%,'+(56+Math.cos(a+2)*20)+'%)');
     poly([polar(a,8,207),polar(b,8,207),polar(b,6,221),polar(a,6,221)],'#425260')
   }
   for(let j=0;j<s.grid[1];j++){
     let a=j*T/s.grid[1],b=(j+1)*T/s.grid[1];
     if(dot(polar(a,1,0),B.eye)<s.receiver.radius)continue;
     for(let k=0;k<s.grid[0];k++){
       let z=s.receiver.bottom+k*s.receiver.height/s.grid[0],end=z+s.receiver.height/s.grid[0];
       const rgb=o.layer==='material'?[55,61,65]:color(o.layer,f[o.layer][j+k*s.grid[1]]);
       const R=s.receiver.radius;
       poly([polar(a,R,z),polar(b,R,z),polar(b,R,end),polar(a,R,end)],'rgb('+rgb.join(',')+')')
     }
   }
   return B
 }
 return {draw,mode:'兼容投影'}
}
function pick(B,s,x,y){
 const d=B.ray(x,y),e=B.eye,R=s.receiver.radius,A=d[0]**2+d[1]**2,b=d[0]*e[0]+d[1]*e[1],c=e[0]**2+e[1]**2-R*R;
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
