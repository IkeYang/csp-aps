'use strict';
const HamiPlots=(()=>{
 const finite=Number.isFinite,NS='http://www.w3.org/2000/svg';
 function spark(node,values,color){
  const W=108,H=35,v=values.filter(finite),hi=Math.max(...v),lo=Math.min(...v);
  if(v.length<2){node.replaceChildren();return}
  const range=(hi-lo)||Math.max(.001,Math.abs(hi)*.015);
  const xs=values.map((x,i)=>[i/(values.length-1)*W,H-4-(x-lo)/range*(H-12)]);
  const svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox','0 0 108 35');svg.setAttribute('aria-hidden','true');
  const area=document.createElementNS(NS,'path'),line=document.createElementNS(NS,'path');
  let d='',part=[],areas='';
  for(let i=0;i<=xs.length;i++){
   if(i<xs.length&&finite(values[i])){part.push(xs[i]);continue}
   if(!part.length)continue;
   const cds=part.map(([x,y])=>x.toFixed(1)+','+y.toFixed(1)).join(' L');
   d+=' M'+cds;
   areas+=' M'+part[0][0].toFixed(1)+','+(H-1)+' L'+cds+' L'+part.at(-1)[0].toFixed(1)+','+(H-1)+' Z';
   part=[]
  }
  line.setAttribute('d',d);line.setAttribute('stroke',color);line.setAttribute('stroke-width','1.5');line.setAttribute('fill','none');
  area.setAttribute('d',areas);area.setAttribute('fill',color);area.setAttribute('opacity','.12');
  svg.append(area,line);node.replaceChildren(svg)
 }
 function backing(c){
  const r=c.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1);
  const w=Math.max(1,Math.round(r.width)),h=Math.max(1,Math.round(r.height));
  if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d)}
  const ctx=c.getContext('2d');ctx.setTransform(d,0,0,d,0,0);
  return {ctx,w,h}
 }
 function timeseries(c, series, opts={}){
  const {ctx,w,h}=backing(c);
  ctx.clearRect(0,0,w,h);
  if(w<4||h<4)return;
  const v=series.flatMap(o=>o.points.filter(finite)),n=Math.max(...series.map(o=>o.points.length),2);
  ctx.fillStyle='#7897a9';ctx.font='11px system-ui';
  if(v.length<2){ctx.textAlign='center';ctx.fillText(opts.empty||'等待连续采样',w/2,h/2);return}
  const a=Math.min(...v),b=Math.max(...v),p=Math.max((b-a)*.20,opts.pad||1);
  const lo=a-p,hi=b+p,l=42,r=w-8,t=7,bo=h-20;
  const y=x=>bo-(x-lo)/(hi-lo)*(bo-t),x=i=>l+(r-l)*i/(n-1);
  ctx.textAlign='right';ctx.textBaseline='middle';
  for(let j=0;j<=3;j++){
   const val=lo+j*(hi-lo)/3,yy=y(val);
   ctx.strokeStyle='#233540';ctx.beginPath();ctx.moveTo(l,yy);ctx.lineTo(r,yy);ctx.stroke();
   ctx.fillText(val.toFixed(1),l-4,yy)
  }
  if(opts.current!=null){
   const now=x(opts.current);
   ctx.fillStyle='#82cbd30c';ctx.fillRect(now,t,r-now,bo-t);
   ctx.strokeStyle='#94bac785';ctx.beginPath();ctx.moveTo(now,t);ctx.lineTo(now,bo);ctx.stroke();
   if(now-l>66&&r-now>66){ctx.fillStyle='#bacbd8';ctx.textAlign='center';ctx.fillText('当前',now,bo+10)}
  }
  for(const line of series){
   ctx.setLineDash(line.dash||[]);
   let here=false;ctx.strokeStyle=line.color;ctx.lineWidth=1.7;ctx.beginPath();
   line.points.forEach((val,i)=>{if(!finite(val)){here=false;return}
    if(here)ctx.lineTo(x(i),y(val));else{ctx.moveTo(x(i),y(val));here=true}
   });ctx.stroke()
  }
  ctx.setLineDash([]);ctx.fillStyle='#91aab9';ctx.textBaseline='top';ctx.textAlign='left';ctx.fillText(opts.start||'较早采样',l,bo+4);
  ctx.textAlign='right';ctx.fillText(opts.end||'最新',r,bo+4)
 }
 function heatmap(canvas,f,layer,selection,independent=null,reference=null){
  const width=canvas.width,height=canvas.height,ctx=canvas.getContext('2d',{alpha:false});
  ctx.fillStyle='#0b1720';ctx.fillRect(0,0,width,height);
  if(!f){
   ctx.fillStyle='#9eb4c2';ctx.font='20px system-ui';ctx.textAlign='center';ctx.fillText('无可信热流帧',width/2,height/2);return
  }
  const [nz,na]=f.s.grid,tmp=document.createElement('canvas');tmp.width=na;tmp.height=nz;
  const group=canvas.dataset.group,span=group==='west'||group==='east'?na/2:na,first=group==='west'?span:0;
  const xFrom=u=>(u*na-first)/span*width;
  const tc=tmp.getContext('2d'),image=tc.createImageData(na,nz);
  const core=HamiScene.core,pixels=core.texture(f,layer==='material'?'fd':layer);
  for(let j=0;j<nz;j++)for(let i=0;i<na;i++){
   const a=4*(i+j*na),b=4*(i+(nz-1-j)*na);
   if(layer==='material'){
    image.data[b]=43+(i%3)*7;image.data[b+1]=53+(i%3)*7;image.data[b+2]=61+(i%3)*7;image.data[b+3]=255
   }else image.data.set(pixels.subarray(a,a+4),b);
  }
  tc.putImageData(image,0,0);ctx.imageSmoothingEnabled=false;
  ctx.drawImage(tmp,first,0,span,nz,0,0,width,height);
  if(layer!=='material'&&f.flags){
   ctx.strokeStyle='#503456';ctx.lineWidth=1;
   f.flags.forEach((x,i)=>{if(!(x&1))return;
    const left=xFrom((i%na)/na),bottom=(nz-Math.floor(i/na))*height/nz;
    ctx.beginPath();ctx.moveTo(left,bottom);ctx.lineTo(left+width/span,bottom-height/nz);ctx.stroke()
   })
  }
  ctx.strokeStyle='#e0f5fa57';ctx.lineWidth=1;
  for(let j=1;j<16;j++){
   ctx.beginPath();ctx.moveTo(xFrom(j/16),0);ctx.lineTo(xFrom(j/16),height);ctx.stroke();
  }
  if((Number.isInteger(selection)||reference)&&layer!=='material'){
   const sx=xFrom(reference?reference.az_deg/360:(selection%na+.5)/na),
     sy=reference?height*(1-(reference.z_m-f.s.receiver.bottom)/f.s.receiver.height):(nz-.5-Math.floor(selection/na))*height/nz;
   for(const [r,stroke,line] of [[8,'#031421',5],[8,'#eff9ff',2],[3,'#031421',2]]){
    ctx.beginPath();ctx.arc(sx,sy,r,0,2*Math.PI);ctx.lineWidth=line;ctx.strokeStyle=stroke;ctx.stroke()
   }
  }
  if(independent&&layer==='margin'&&finite(independent.az_deg)&&finite(independent.z_m)){
   const x=xFrom(independent.az_deg/360),y=height*(1-(independent.z_m-f.s.receiver.bottom)/f.s.receiver.height);
   ctx.save();ctx.translate(x,y);ctx.rotate(Math.PI/4);
   for(const [w,color] of [[4,'#1a2431'],[2,'#ffd579']]){
    ctx.lineWidth=w;ctx.strokeStyle=color;ctx.strokeRect(-8,-8,16,16)
   }
   ctx.restore()
  }
 }
 function heatIndex(canvas,f,event){
  const r=canvas.getBoundingClientRect(),[nz,na]=f.s.grid;
  const u=Math.max(0,Math.min(.999999,(event.clientX-r.left)/r.width)),
        v=Math.max(0,Math.min(.999999,1-(event.clientY-r.top)/r.height));
  const group=canvas.dataset.group,span=group==='west'||group==='east'?na/2:na,first=group==='west'?span:0;
  return Math.floor(v*nz)*na+first+Math.floor(u*span)
 }
 return {spark,timeseries,heatmap,heatIndex};
})();
