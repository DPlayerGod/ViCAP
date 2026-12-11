import {Cpu,Film,AudioLines,Contact,Network,Aperture,Tags,ChartNoAxesCombined,Terminal,MessageCircle,Globe,Heart,Box,SlidersHorizontal,ShieldCheck,Sparkles} from 'lucide-react';
import type {CSSProperties} from 'react';

const icons = [Cpu,Film,AudioLines,Contact,Network,Aperture,Tags,ChartNoAxesCombined,Terminal,MessageCircle,Globe,Heart,Box,SlidersHorizontal,ShieldCheck,Sparkles];
const tones = ['#adc9db','#c7bedd','#9ebdab','#edb99d'];
const marks = ['AI','9:16','ASR','ID','NET','CV','20','KPI','>_','NLP','11','♥','DB','w','✓','✦'];

export default function Sticker({index}:{index:number}) {
  const Icon = icons[index % icons.length];
  return <span className={'sticker shape-'+index%4} aria-hidden="true" style={{'--tone':tones[index%4]} as CSSProperties}>
    <Icon size="58%" strokeWidth={1.8}/><b>{marks[index%16]}</b>
  </span>;
}
