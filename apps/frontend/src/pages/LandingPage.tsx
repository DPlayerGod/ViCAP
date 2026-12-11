import type {CSSProperties} from 'react';
import {ArrowUpRight,Film,Users,Tags,Layers} from 'lucide-react';
import {domains,labels} from '../data/dataset';
import {useCreators} from '../data/CreatorData';
import type {Lang} from '../types/dataset';
import CountUp from '../components/CountUp';
import {RobertoVideo} from '../components/RobertoVideo';

export default function LandingPage({lang,onExplore,onDomain,triggerKey}:{lang:Lang;onExplore:()=>void;onDomain:(id:string)=>void;triggerKey:string}){
  const creators=useCreators(),vi=lang==='VI';
  const cards=[
    {name:vi?'Video thu thập':'Collected videos',n:creators.reduce((sum,c)=>sum+c.videos.length,0),icon:Film,tint:'#adcbd9'},
    {name:'Creator',n:creators.length,icon:Users,tint:'#c7bdd7'},
    {name:vi?'Nhãn chi tiết':'Detailed labels',n:labels.length,icon:Tags,tint:'#e0bea9'},
    {name:vi?'Nhóm lĩnh vực':'Content domains',n:domains.length,icon:Layers,tint:'#afc6b8'}
  ];
  return <main className="landing">
    <section className="glass-grid" aria-label={vi?'Dữ liệu nghiên cứu':'Research data'}>
    {cards.map(({name,n,icon:Icon,tint},i)=><article key={i} className="liquid-glass" style={{'--tint':tint,animationDelay:-i*1.6+'s'} as CSSProperties}><span className="metric-icon"><Icon size={21}/></span><div className="glass-value"><CountUp end={n} lang={lang} triggerKey={triggerKey}/></div><h2 className="glass-label">{name}</h2><small className="glass-note">{vi?'DỮ LIỆU NGHIÊN CỨU':'RESEARCH DATA'}</small></article>)}
    </section>
    <section className="domain-directory"><h1><button className="primary-button" onClick={onExplore}>{vi?'Khám phá Creator':'Explore Creators'}<ArrowUpRight size={17}/></button></h1><div className="domain-orbit"><div className="domain-character"><RobertoVideo/></div>{domains.map((d,i)=><button className="chip domain-link" key={d.id} style={{'--tint':d.color,'--x':(50+39*Math.sin(i*2*Math.PI/domains.length))+'%','--y':(50-43*Math.cos(i*2*Math.PI/domains.length))+'%'} as CSSProperties} onClick={()=>onDomain(d.id)}><span className="color-dot" style={{background:d.color}}/>{vi?d.vi:d.en}</button>)}</div></section>
  </main>;
}
