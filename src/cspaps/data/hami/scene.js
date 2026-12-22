// Orthographic receiver and perspective field views share the same ENU coordinates.
const tau2=2*Math.PI, TAU_COLOR='#6bf6d7', GOLD='#ffbf61';
const polar=(deg,r,z=0)=>[r*Math.sin(deg*RAD)+M.center[0],r*Math.cos(deg*RAD)+M.center[1],z];
const northDelta=(a,b)=>(a-b+540)%360-180;
function surface(canvas,density=1){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  const d=Math.min(2.5,Math.max(density,devicePixelRatio||1));
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d); canvas.height=Math.round(h*d);
  }
  const c=canvas.getContext('2d');
  c.setTransform(d,0,0,d,0,0);
  c.clearRect(0,0,w,h);
  return [c,w,h];
}
function path(c,pts,stroke,width=1,fill=null,close=false){
  c.beginPath();
  for(let i=0;i<pts.length;i++){
    const p=pts[i];
    if(!i)c.moveTo(p[0],p[1]);else c.lineTo(p[0],p[1]);
  }
  if(close)c.closePath();
  if(fill){c.fillStyle=fill;c.fill()}
  if(stroke){c.lineWidth=width;c.strokeStyle=stroke;c.stroke()}
}
function disc(c,x,y,r,color,edge,width=1){
  c.beginPath();c.arc(x,y,r,0,tau2);
  if(color){c.fillStyle=color;c.fill()}
  if(edge){c.lineWidth=width;c.strokeStyle=edge;c.stroke()}
}
function glow(c,x,y,r,color){
  const g=c.createRadialGradient(x,y,0,x,y,r);
  g.addColorStop(0,color);g.addColorStop(1,color.slice(0,7)+'00');
  c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2);
}
function label(c,s,x,y,color='#c4dbec',size=11,align='center'){
  c.save();c.textBaseline='middle';c.textAlign=align;c.font='500 '+size+'px Consolas,"Liberation Mono","Noto Sans CJK SC",sans-serif';
  c.fillStyle=color;c.shadowColor='#03101c';c.shadowBlur=3;c.fillText(s,x,y);c.restore();
}
function tag(c,s,x,y,color='#abd3e0',size=12){
  c.save();c.font='500 '+size+'px Consolas,"Liberation Mono","Noto Sans CJK SC",sans-serif';
  const w=c.measureText(s).width+19;
  c.beginPath();c.roundRect(x-w/2,y-12,w,24,5);
  c.fillStyle='#091a29ef';c.fill();c.lineWidth=.9;c.strokeStyle=color+'66';c.stroke();
  label(c,s,x,y+.5,color,size);c.restore();
}
function pointer(c,x,y,r=8){
  c.save();c.translate(x,y);
  disc(c,0,0,r,'#07172735','#05101e',3.4);
  disc(c,0,0,r,null,'white',1.5);
  disc(c,0,0,1.7,'white','#17253a',.7);
  for(let i=0;i<4;i++){path(c,[[r*.5,0],[r*1.55,0]],'#0c1b29',2.4);path(c,[[r*.5,0],[r*1.55,0]],'#fff',1.1);c.rotate(Math.PI/2)}
  c.restore();
}
const palette=[[24,38,65],[23,73,132],[26,166,178],[119,222,195],[255,219,113],[250,114,63],[244,66,70]];
function colorAt(f){
  const pos=clamp(f,0,1)*(palette.length-1),k=Math.min(palette.length-2,Math.floor(pos));
  return palette[k].map((v,i)=>Math.round(v+(palette[k+1][i]-v)*(pos-k)));
}
const rgbLut=Array.from({length:Math.ceil(M.incident_afd_kw_m2)+1},(_,i)=>colorAt(i/M.incident_afd_kw_m2));
function pixels(state){
  if(!state.flux){
    const raw=atob(state.heat);
    state.flux=Uint16Array.from({length:raw.length/2},(_,i)=>raw.charCodeAt(2*i)+256*raw.charCodeAt(2*i+1));
    const bytes=atob(state.on);
    state.active=Uint8Array.from({length:DATA.field.length},(_,i)=>(bytes.charCodeAt(i>>3)>>(7-(i&7)))&1);
  }
  return state.flux;
}
function fluxImage(state){
  pixels(state);
  if(state.texture)return state.texture;
  const [nz,na]=M.grid;
  const tile=document.createElement('canvas');tile.width=na*3;tile.height=nz;
  const c=tile.getContext('2d'),a=c.createImageData(na*3,nz);
  for(let row=0;row<nz;row++){
    for(let col=0;col<na*3;col++){
      const q=state.flux[(nz-row-1)*na+col%na], i=4*(row*na*3+col);
      const rgb=rgbLut[Math.min(q,rgbLut.length-1)];
      a.data[i]=rgb[0];a.data[i+1]=rgb[1];a.data[i+2]=rgb[2];a.data[i+3]=255;
    }
  }
  c.putImageData(a,0,0);state.texture=tile;
  return tile;
}
function cloudTau(row,x,y){
  if(!row.cloud)return 1;
  const d=Math.hypot(x-row.cloud_x,y-row.cloud_y);
  const u=clamp((row.cloud_radius-d)/Math.max(1e-6,row.cloud_edge)+.5,0,1);
  return 1-(1-row.cloud_transmittance)*u*u*(3-2*u);
}
function drawMarker(c,frame,project,r){
  const ref=project(...frame.ref), cur=project(...frame.points[frame.p]);
  if(frame.trail.length>1){
    const points=frame.trail.map(pt=>project(...pt));
    path(c,points,'#112234b8',3.4);path(c,points,'#fff6da',1.3);
  }
  disc(c,ref[0],ref[1],4,GOLD,'#18202c',1.2);
  pointer(c,cur[0],cur[1],r);
}
function detailView(f){
  const [c,w,h]=surface($('detail'),2);
  const [nz,na]=M.grid, mid=DATA.aims[f.p][2], z=M.center[2];
  const left=w<100?21:27, width=w-left-3, top=8, height=h-27;
  const toXY=(a,b)=>[left+width*(.5+northDelta(a,mid)/45),top+height*(.5-(b-z)/M.height)];
  c.save();c.beginPath();c.roundRect(left,top,width,height,5);c.clip();
  c.imageSmoothingEnabled=true;c.imageSmoothingQuality='high';
  c.drawImage(fluxImage(f.state),na+(mid-22.5)*na/360,0,na/8,nz,left,top,width,height);
  c.fillStyle='#060f2059';c.fillRect(left,top,width/4,height);c.fillRect(left+.75*width,top,width/4,height);
  for(let i=1;i<4;i++)path(c,[[left+i*width/4,top],[left+i*width/4,top+height]],i===2?'#f4fbff4a':'#faefdfb5',.85);
  c.setLineDash([2,3]);path(c,[[left,top+height/2],[left+width,top+height/2]],'#fcfcff80');c.setLineDash([]);
  drawMarker(c,f,toXY,7);
  c.restore();
  for(const level of [207,200,193]){
    const y=toXY(mid,level)[1];
    label(c,level,left-5,y,'#92a9bf',10,'right');
  }
  label(c,panels[f.p],left+width*.5,h-7,'#d6edef',11);
  label(c,'m',left-6,h-7,'#87a0b6',10,'right');
}
const cam={view:'field',yaw:151,pitch:35,zoom:1,rays:true,hit:[],labels:[]};
function resetCamera(view,p){
  cam.view=view;cam.zoom=1;
  cam.yaw=view==='tower'?DATA.aims[p][2]:view==='top'?180:151;
  cam.pitch=view==='tower'?8:view==='top'?90:35;
}
const fieldCentre=(()=>{
  const xs=DATA.field.map(m=>m[1]),ys=DATA.field.map(m=>m[2]);
  return [(Math.min(...xs)+Math.max(...xs))/2,(Math.min(...ys)+Math.max(...ys))/2];
})();
const extents=panels.map((_,s)=>Math.max(...DATA.field.filter(m=>m[4]===s).map(m=>Math.hypot(m[1],m[2]))));
function projectField(w,h){
  const az=cam.yaw*RAD,el=cam.pitch*RAD,sa=Math.sin(az),ca=Math.cos(az),sp=Math.sin(el),cp=Math.cos(el);
  const [ox,oy]=fieldCentre, far=cam.view==='top'?1e8:3800;
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
  for(const m of DATA.field){
    const dx=m[1]-ox,dy=m[2]-oy,v=sa*dx+ca*dy;
    const k=far/(far-v*cp-m[3]*sp);
    const x=k*(-ca*dx+sa*dy),y=k*(v*sp-m[3]*cp);
    x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
  }
  const wide=w>530, padX=wide?125:76, padY=wide?116:90;
  const unit=Math.min((w-padX)/(x1-x0),(h-padY)/(y1-y0))*cam.zoom;
  const originX=w/2-(wide?19:14)-unit*(x0+x1)/2,originY=h/2+9-unit*(y0+y1)/2;
  const project=(x,y,z)=>{
    const dx=x-ox,dy=y-oy,v=sa*dx+ca*dy;
    const scale=unit*far/(far-v*cp-z*sp);
    return [originX+scale*(-ca*dx+sa*dy),originY+scale*(v*sp-z*cp),scale];
  };
  return project;
}
function drawBackground(c,w,h){
  const g=c.createRadialGradient(w*.5,h*.5,10,w*.54,h*.5,Math.max(h*.75,w*.61));
  g.addColorStop(0,'#1c3a50');g.addColorStop(.53,'#10273a');g.addColorStop(1,'#08131f');
  c.fillStyle=g;c.fillRect(0,0,w,h);
}
function fieldRing(P,r,from=0,to=360,z=-1){
  const n=Math.max(8,Math.ceil((to-from)/3));
  return Array.from({length:n+1},(_,i)=>P(...polar(from+(to-from)*i/n,r,z)));
}
function ground(c,P,p,w,h){
  for(let i=-2400;i<=2400;i+=100){
    const color=i%500===0?'#609bb829':'#6e97ba12';
    path(c,[P(i,-2400,-25),P(i,2600,-25)],color,.75);
    path(c,[P(-2400,i,-25),P(2400,i,-25)],color,.75);
  }
  for(let r=250;r<=1250;r+=250)path(c,fieldRing(P,r),'#569eb53d',.7);
  const start=M.panel_zero+p*22.5,end=start+22.5;
  for(let k=0;k<16;k++){
    const a=M.panel_zero+k*22.5;
    path(c,[P(...polar(a,116)),P(...polar(a,Math.max(extents[k],extents[(k+15)%16])+24))],'#83bbc24a',.75);
  }
  const r=extents[p]+14;
  const sector=fieldRing(P,r,start,end).concat(fieldRing(P,125,start,end).reverse());
  path(c,sector,'#64fdd8be',1,'#16e3c123',true);
  path(c,fieldRing(P,r+13,start,end),'#8fffe9',1.7);
  const grad=c.createLinearGradient(0,0,0,h);
  grad.addColorStop(0,'#08131fe6');grad.addColorStop(.19,'#08131f00');grad.addColorStop(.78,'#08131f00');grad.addColorStop(1,'#08131fc5');
  c.fillStyle=grad;c.fillRect(0,0,w,h);
}
function cloudCircle(c,P,f){
  const row=f.row;if(!row.cloud)return;
  const xy=(a,r)=>P(row.cloud_x+r*Math.sin(a),row.cloud_y+r*Math.cos(a),3);
  const ring=r=>Array.from({length:101},(_,i)=>xy(i*tau2/100,r));
  const r=row.cloud_radius;
  for(let i=-2;i<=2;i++)path(c,ring(r+i*row.cloud_edge/5),null,0,'#23246421',true);
  c.setLineDash([5,4]);path(c,ring(r),'#b0a2ffe0',1.25);c.setLineDash([]);
  path(c,ring(r+row.cloud_edge/2),'#ab9fff38',.85);
}
const colors=['#537692','#698fab','#80a8c3','#86bcd5','#97d0eb','#b1d8f4','#c9eaff','#d3f4ff'];
const accents=['#16867f','#18ae9a','#23c8a9','#39dcbc','#45f0c8','#74ffe0','#a8ffee','#ecfff9'];
function drawMirrors(c,P,f,w,h){
  const row=f.row, active=f.state.active;
  const bins=Array.from({length:19},()=>new Path2D());
  const reflection=f.points.map(([a,z])=>polar(a,M.diameter/2,z));
  const se=row.sun_el_deg*RAD,sa=row.sun_az_deg*RAD;
  const sun=[Math.cos(se)*Math.sin(sa),Math.cos(se)*Math.cos(sa),Math.sin(se)];
  const online=[],others=[],hits=[];
  for(let i=0;i<DATA.field.length;i++){
    const [id,x,y,z,p]=DATA.field[i],q=P(x,y,z);
    const [u,v,s]=q;
    if(u< -25||v< -25||u>w+25||v>h+25)continue;
    const tau=cloudTau(row,x,y), sel=p===f.p;
    const point=reflection[p],tx=point[0]-x,ty=point[1]-y,tz=point[2]-z;
    const il=1/Math.hypot(tx,ty,tz);
    const nx=sun[0]+tx*il,ny=sun[1]+ty*il,nz=sun[2]+tz*il;
    const len=Math.hypot(nx,ny,nz),pl=Math.max(.00001,Math.hypot(nx,ny));
    const size=Math.max(4.5,1.08/s),ux=-ny/pl*size,uy=nx/pl*size;
    const vx=-uy*nz/len,vy=ux*nz/len,vz=size*pl/len;
    const U=P(x+ux,y+uy,z),V=P(x+vx,y+vy,z+vz);
    const a=U[0]-u,b=U[1]-v,l=V[0]-u,m=V[1]-v;
    const shade=clamp(Math.floor(((nx*.22+ny*.19)/len+.52)*6+(id*13%23)/12),0,7);
    const idx=!active[i]?16:tau<.55?sel?18:17:(sel?8:0)+clamp(shade-Math.round(6*(1-tau)),0,7);
    const g=bins[idx];
    g.moveTo(u-l,v-m);g.lineTo(u+.95*a-.31*l,v+.95*b-.31*m);
    g.lineTo(u+.59*a+.81*l,v+.59*b+.81*m);g.lineTo(u-.59*a+.81*l,v-.59*b+.81*m);
    g.lineTo(u-.95*a-.31*l,v-.95*b-.31*m);g.closePath();
    hits.push([u,v,i,tau]);
    if(active[i]&&cam.rays){
      if(sel)online.push([q,point,tau]);
      else if(id%181===0)others.push([q,point,tau]);
    }
  }
  cam.hit=hits;
  const styles=colors.concat(accents,['#354956','#555781','#477f97']);
  for(const k of [16,17,18,...Array.from({length:16},(_,i)=>i)]){
    c.fillStyle=styles[k];c.fill(bins[k]);
    if(cam.zoom>1.8){c.strokeStyle='#c4f5ff80';c.lineWidth=.45;c.stroke(bins[k])}
  }
  cloudCircle(c,P,f);
  if(!cam.rays)return;
  c.save();c.globalCompositeOperation='lighter';
  online.sort((a,b)=>a[0][1]-b[0][1]);
  for(const [starts,quantity,color,alpha] of [[others,36,'#5a9fbf',.14],[online,46,'#73ffcf',.52]]){
    for(let i=0;i<starts.length;i+=Math.max(1,Math.ceil(starts.length/quantity))){
      const [origin,aim,tau]=starts[i],dest=P(...aim);
      c.globalAlpha=alpha*tau;path(c,[origin,dest],color,.75);
      if(starts===online){disc(c,origin[0],origin[1],1.3,'#e8fff7');c.globalAlpha=.095*tau;path(c,[origin,dest],color,3)}
    }
  }
  c.restore();
}
function towerBody(c,P,f){
  const [x,y,s]=P(...M.center),base=P(0,0,0),r=Math.max(4,14*s);
  const groundY=base[1], top=P(0,0,M.center[2]-M.height/2)[1];
  const sp=Math.sin(cam.pitch*RAD);
  function oval(y,w,col,line){
    c.beginPath();c.ellipse(x,y,w,w*sp,0,0,tau2);
    c.fillStyle=col;c.fill();if(line){c.strokeStyle=line;c.lineWidth=.9;c.stroke()}
  }
  const s2=f.row.sun_az_deg+180,ds=M.center[2]/Math.max(.12,Math.tan(f.row.sun_el_deg*RAD));
  path(c,[base,P(...polar(s2,ds))],'#03111e9c',2.1*r);
  for(let i=0;i<3;i++)oval(groundY-i*s*2,r*(2.1-.4*i),i%2?'#385a6d':'#142c40','#92b1c0');
  const steel=c.createLinearGradient(x-r,0,x+r,0);
  ['#466172','#c8dfea','#9dafb9','#53697b','#213c53'].forEach((col,i)=>steel.addColorStop(i*.25,col));
  path(c,[[base[0]-r,groundY],[x-r*.66,top],[x+r*.66,top],[base[0]+r,groundY]],null,0,steel,true);
  for(let i=0;i<3;i++)oval(top+2-i*r*.44,r*(i===1?1.35:1.13),'#314353','#89abbb');
  const hot=Math.max(2.6,s*8);
  glow(c,x,y,12*hot,'#ff9a372f');glow(c,x,y,6*hot,'#ffac427a');
  c.save();c.shadowColor='#ff8b29';c.shadowBlur=12;
  c.fillStyle='#ffdb87';c.fillRect(x-hot,y-hot,2*hot,2*hot);
  oval(y-hot,hot,'#fff7d4','#ffffff');c.restore();
  const aim=P(...polar(f.points[f.p][0],M.diameter/2,f.points[f.p][1]));
  disc(c,aim[0],aim[1],1.7,'#fff');
  disc(c,aim[0],aim[1],hot+4,null,'#ffde99b8',.9);
}
function compass(c,w,h){
  const x=w-47,y=h-48;
  c.save();c.translate(x,y);
  disc(c,0,0,19,'#0a1625d9','#526678',.8);
  c.rotate((180-cam.yaw)*RAD);
  path(c,[[0,-15],[5,8],[0,5]],null,0,'#7ef7e0',true);
  path(c,[[0,-15],[-5,8],[0,5]],null,0,'#3b9691',true);
  const a=(180-cam.yaw)*RAD;c.restore();
  label(c,'N',x+Math.sin(a)*27,y-Math.cos(a)*27,'#b8e6e1',11);
}
function annotations(c,P,f,w,h){
  cam.labels=[];
  const [cx,cy]=P(...M.center);
  const big=w>530;
  const side=cx>w*.6?-1:1;
  if(cy>75&&cy<h-25&&cx>0&&cx<w){
    const lx=clamp(cx+side*(big?84:47),58,w-68),ly=clamp(cy-(big?57:39),77,h-46);
    path(c,[[cx,cy-8],[cx,ly+11],[lx,ly+11]],'#ffc565bf',.9);
    tag(c,panels[f.p]+'   '+fmt(f.points[f.p][1],2)+' m',lx,ly,GOLD,big?12:10);
  }
  for(let p=0;p<16;p++){
    const a=DATA.aims[p][2],loc=P(...polar(a,extents[p]+55,0));
    const selected=p===f.p;
    if(!selected&&(!big||cam.zoom>1.55))continue;
    const x=loc[0],y=loc[1];
    if(y<53||y>h-27||x<15||x>w-25||x>w-58&&Math.abs(y-h/2)<95)continue;
    if(selected)tag(c,panels[p],x,y,TAU_COLOR);
    else label(c,panels[p],x,y,'#8eacbe',11);
    cam.labels.push([x,y,p]);
  }
  if(big)compass(c,w,h);
}
function fieldScene(c,w,h,f){
  const P=projectField(w,h);
  ground(c,P,f.p,w,h);drawMirrors(c,P,f,w,h);towerBody(c,P,f);annotations(c,P,f,w,h);
}
// Each visible strip on the cylindrical surface samples the corresponding azimuth
// in the full incident flux map. Clockwise azimuth runs right to left from outside.
function receiverScene(c,w,h,f){
  cam.hit=[];cam.labels=[];
  const z0=M.center[2], rad=M.diameter/2;
  const scale=Math.min((w-125)/(M.diameter*1.25),(h-123)/(M.height+3))*cam.zoom;
  const centre=w*.48,ym=h*.516;
  const a0=cam.yaw, sp=Math.sin(cam.pitch*RAD),cp=Math.cos(cam.pitch*RAD);
  const toXY=(a,z,r=rad)=>[centre-r*scale*Math.sin((a-a0)*RAD),ym+scale*(r*sp*Math.cos((a-a0)*RAD)-(z-z0)*cp)];
  const z1=z0+M.height/2,z2=z0-M.height/2;
  const rx=rad*scale,ry=rx*sp;
  const [nz,na]=M.grid,tex=fluxImage(f.state);
  const lid=(z,r,col,stroke)=>{
    c.beginPath();c.ellipse(centre,ym-(z-z0)*scale*cp,rx*r,ry*r,0,0,tau2);
    c.fillStyle=col;c.fill();c.strokeStyle=stroke;c.lineWidth=1;c.stroke();
  };
  c.save();c.globalAlpha=.38;
  for(let j=-16;j<=16;j++)path(c,[[centre+j*38,0],[centre+j*38,h]],'#365267',.65);
  for(let j=-9;j<=9;j++)path(c,[[0,ym+j*38],[w,ym+j*38]],'#365267',.65);
  c.restore();
  const steel=c.createLinearGradient(centre-rx,0,centre+rx,0);
  ['#1e3d52','#5e899c','#b7c8cd','#395365','#112838'].forEach((col,i)=>steel.addColorStop(i/4,col));
  c.fillStyle=steel;c.fillRect(centre-rx*.71,ym+scale*6,rx*1.42,h);
  for(const [z,r] of [[z2-1.4,1.24],[z2-.9,1.18],[z2-.4,1.1],[z2-.15,1.05]])lid(z,r,steel,'#7795ae');
  const slices=Math.max(200,Math.ceil(rx*3));
  for(let i=0;i<slices;i++){
    const a=a0+90-180*i/slices;
    const [x,y]=toXY(a,z1),[x1]=toXY(a-180/slices,z1);
    const col=na+((a+360)%360)*na/360;
    c.drawImage(tex,col-na*.5/slices,0,na*.5/slices,nz,x,y,x1-x+.85,M.height*scale*cp+.6);
    c.fillStyle='rgba(4,11,24,'+(.44*(1-Math.cos((a-a0)*RAD)))+')';
    c.fillRect(x,y,x1-x+.6,M.height*scale*cp);
  }
  for(let i=-88;i<=88;i+=1.4)path(c,[toXY(a0+i,z1),toXY(a0+i,z2)],'#0b213238',.6);
  for(let i=0;i<=180;i+=2){
    const a=a0-90+i;
    const col=panels[Math.floor(((a-M.panel_zero+360)%360)/22.5)];
    const color=M.paths.A.includes(col)?TAU_COLOR:GOLD;
    path(c,[toXY(a,z2-.04),toXY(a+2,z2-.04)],color,2.7);
  }
  for(let p=0;p<16;p++){
    const a=M.panel_zero+p*22.5,mid=DATA.aims[p][2];
    if(Math.abs(northDelta(a,a0))<=90)path(c,[toXY(a,z1),toXY(a,z2)],'#061628bb',1.3);
    if(Math.abs(northDelta(mid,a0))<73){
      const [x,y]=toXY(mid,z2-.1);
      label(c,panels[p],x,y+12,p===f.p?'#ffffff':'#b5cadd',11);
      cam.labels.push([x,y+12,p]);
      if(p!==f.p){
        const pt=toXY(...f.points[p]);disc(c,...pt,3,'#0d192977','#eee',1.1);
      }
    }
  }
  for(const [z,r] of [[z1+.03,1.01],[z1+.36,1.07],[z1+.65,1.1],[z1+.9,1.1]])lid(z,r,steel,'#789bac');
  lid(z1+.91,.97,'#192e43','#92b4c0');lid(z1+1,.75,'#0a1b27','#526986');
  for(let i=0;i<360;i+=15)path(c,[toXY(i,z1+1,rad*.76),toXY(i,z1+1,rad*.97)],'#6d90a6',.7);
  for(const z of [207,200,193]){
    const [x,y]=toXY(a0+90,z);
    path(c,[[x-9,y],[x-3,y]],'#9eb3c6',1);
    label(c,z+' m',x-13,y,'#aec8d9',11,'right');
  }
  if(Math.abs(northDelta(f.points[f.p][0],a0))<89){
    drawMarker(c,f,toXY,9);
    const [x,y]=toXY(...f.points[f.p]);
    if(w>465){
      const x1=Math.min(w-113,centre+rx+66),y1=clamp(y-47,82,h-65);
      path(c,[[x+15,y],[x+35,y],[x1-15,y1]],'#fff9dcce',1);
      tag(c,panels[f.p]+'  '+fmt(f.points[f.p][1])+' m',x1,y1,'#fff4ce');
    }
  }
}
function scene(f){
  if(cam.view==='blender')return;
  const [c,w,h]=surface($('field'),1.65);
  if(!w||!h)return;
  pixels(f.state);
  drawBackground(c,w,h);
  if(cam.view==='tower')receiverScene(c,w,h,f);
  else fieldScene(c,w,h,f);
}
