import {useEffect,useRef} from 'react';

export default function SignalField({dark}:{dark:boolean}) {
  const ref=useRef<HTMLCanvasElement>(null);
  useEffect(()=>{
    const canvas=ref.current!;
    const ctx=canvas.getContext('2d');
    if(!ctx) return;
    let points:{x:number;y:number;dx:number;dy:number;vx:number;vy:number}[]=[];
    let waves:{x:number;y:number;time:number;big:boolean}[]=[];
    let mouseX=-1000,mouseY=-1000,last=0,frame=0;
    const media=matchMedia('(prefers-reduced-motion: reduce)');
    const colors=['#7DA3BB','#B0AEC6','#8FA89B','#DDAD95'];
    function resize(){
      const ratio=devicePixelRatio||1;
      canvas.width=Math.round(innerWidth*ratio);canvas.height=Math.round(innerHeight*ratio);
      ctx!.setTransform(ratio,0,0,ratio,0,0);
      points=[];
      for(let y=13;y<innerHeight;y+=26) for(let x=13;x<innerWidth;x+=26) points.push({x,y,dx:0,dy:0,vx:0,vy:0});
      wake();
    }
    function draw(now:number){
      frame=0;
      ctx!.clearRect(0,0,innerWidth,innerHeight);
      let moving=false;
      waves=waves.filter(w=>now-w.time<(w.big?1800:540));
      points.forEach((p,i)=>{
        const x=p.x-mouseX,y=p.y-mouseY,d=Math.hypot(x,y);
        const force=media.matches?0:Math.max(0,1-d/148)**2*28;
        p.vx=(p.vx+(x/(d||1)*force-p.dx)*.12)*.77;
        p.vy=(p.vy+(y/(d||1)*force-p.dy)*.12)*.77;
        p.dx+=p.vx;p.dy+=p.vy;
        moving ||= Math.abs(p.vx)+Math.abs(p.vy)>.02;
        ctx!.fillStyle=force>.5?colors[i%4]:dark?'#ffffff32':'#47536238';
        ctx!.beginPath();ctx!.arc(p.x+p.dx,p.y+p.dy,1+force/30,0,Math.PI*2);ctx!.fill();
      });
      waves.forEach(w=>{
        const t=Math.max(0,(now-w.time)/(w.big?1800:540));
        ctx!.globalAlpha=(1-t)*.45;ctx!.strokeStyle=colors[0];
        const radius=t*(w.big?Math.hypot(innerWidth,innerHeight):54);
        for(const r of w.big?[radius,radius-15]:[radius]) if(r>0){ctx!.beginPath();ctx!.arc(w.x,w.y,r,0,Math.PI*2);ctx!.stroke();}
      });
      ctx!.globalAlpha=1;
      if(moving||waves.length) wake();
    }
    function wake(){if(!frame) frame=requestAnimationFrame(draw);}
    function input(e:PointerEvent){
      if(media.matches)return;
      mouseX=e.clientX;mouseY=e.clientY;
      const now=performance.now(),big=e.type==='pointerdown';
      if(big||now-last>110){waves=[...waves.slice(-12),{x:mouseX,y:mouseY,time:now,big}];last=now;}
      wake();
    }
    function leave(){mouseX=mouseY=-1000;wake();}
    resize();window.addEventListener('resize',resize);
    window.addEventListener('pointermove',input);window.addEventListener('pointerdown',input);document.addEventListener('pointerleave',leave);
    return ()=>{cancelAnimationFrame(frame);window.removeEventListener('resize',resize);window.removeEventListener('pointermove',input);window.removeEventListener('pointerdown',input);document.removeEventListener('pointerleave',leave);};
  },[dark]);
  return <><canvas className="signal-field" ref={ref} aria-hidden="true"/><div className="hud" aria-hidden="true"><i/><i/><i/><i/></div></>;
}
