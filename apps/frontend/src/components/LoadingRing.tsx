import {useEffect,useState,type CSSProperties} from 'react';
import type {Lang} from '../types/dataset';
import Sticker from './Sticker';

export default function LoadingRing({lang,done}:{lang:Lang;done:()=>void}){
  const [progress,setProgress]=useState(0);
  useEffect(()=>{
    const start=performance.now();
    const duration=matchMedia('(prefers-reduced-motion: reduce)').matches?140:2100;
    let frame=0;
    function tick(now:number){
      const age=now-start;
      setProgress(Math.min(100,Math.floor(100*age/duration)));
      if(age<duration+480) frame=requestAnimationFrame(tick);else done();
    }
    frame=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(frame);
  },[done]);
  return <div className={'loading-screen '+(progress===100?'finished':'')} role="status">
    <div className="loader-orbit">
      <svg viewBox="0 0 200 200" className="ring-art" aria-hidden="true"><defs><linearGradient id="ring"><stop stopColor="#7DA3BB"/><stop offset=".33" stopColor="#B0AEC6"/><stop offset=".66" stopColor="#8FA89B"/><stop offset="1" stopColor="#DDAD95"/></linearGradient></defs><circle cx="100" cy="100" r="88" fill="none" stroke="currentColor" opacity=".4" strokeWidth=".5" strokeDasharray="1 3"/><circle cx="100" cy="100" r="82" fill="none" stroke="url(#ring)" strokeWidth="1.5" pathLength="100" strokeDasharray={progress+' 100'} transform="rotate(-90 100 100)"/></svg>
      {Array.from({length:16},(_,i)=>{
        const angle=i*Math.PI/8;
        return <div key={i} className={'orbit-node '+(progress>=i*6?'on':'')} style={{left:50+48*Math.sin(angle)+'%',top:50-48*Math.cos(angle)+'%','--tilt':((i*13)%36-18)+'deg'} as CSSProperties}><Sticker index={i}/></div>;
      })}
      <em>{progress}%</em><small>{lang==='VI'?'ĐANG PHÂN TÍCH TÍN HIỆU':'ANALYZING SIGNALS'}</small><code>{['AI.CORE // 0x01','VIDEO.FRAME // 0x02','AUDIO.ASR // 0x03','DOMAIN.11 // 0x0B'][Math.min(3,Math.floor(progress/25))]}</code>
    </div>
  </div>;
}
