import {useCallback,useEffect,useState} from 'react';
import type {Lang,Tab} from './types/dataset';
import Navbar,{Logo} from './components/Navbar';
import LandingPage from './pages/LandingPage';
import DomainOverviewPage from './pages/DomainOverviewPage';
import CreatorProfilePage from './pages/CreatorProfilePage';
import SignalField from './components/SignalField';
import LoadingRing from './components/LoadingRing';


function getTab():Tab{
  const hash=location.hash.slice(1);
  return hash==='domains'||hash==='profile'?hash:'project';
}
export default function App(){
  const [tab,setTab]=useState<Tab>(getTab);
  const [lang,setLang]=useState<Lang>(()=>localStorage.getItem('ct-lang')==='EN'?'EN':'VI');
  const [dark,setDark]=useState(()=>localStorage.getItem('ct-theme')==='dark');
  const [selected,setSelected]=useState<string|null>(null);
  const [domain,setDomain]=useState('all');
  const [loading,setLoading]=useState(true);
  const done=useCallback(()=>setLoading(false),[]);
  useEffect(()=>{document.documentElement.classList.toggle('dark',dark);localStorage.setItem('ct-theme',dark?'dark':'light');},[dark]);
  useEffect(()=>{document.documentElement.lang=lang.toLowerCase();localStorage.setItem('ct-lang',lang);},[lang]);
  useEffect(()=>{
    const changed=()=>{setTab(getTab());window.scrollTo(0,0);};
    window.addEventListener('hashchange',changed);
    return ()=>window.removeEventListener('hashchange',changed);
  },[]);
  const go=(next:Tab)=>{setTab(next);location.hash=next;window.scrollTo(0,0);};
  const key=[tab,lang,selected,loading].join('-');
  return <>
    <SignalField dark={dark}/>
    <div className="app-shell" ref={node=>{if(node)node.inert=loading;}}>
      <Navbar tab={tab} lang={lang} dark={dark} onTab={go} onLang={()=>setLang(lang==='VI'?'EN':'VI')} onTheme={()=>setDark(!dark)}/>
      {tab==='project'?<LandingPage lang={lang} triggerKey={key} onExplore={()=>go('profile')} onDomain={id=>{setDomain(id);go('domains');}}/>:
      tab==='domains'?<DomainOverviewPage lang={lang} initialDomain={domain} triggerKey={key} onCreator={id=>{setSelected(id);go('profile');}}/>:
      <CreatorProfilePage lang={lang} selected={selected} onSelect={setSelected} triggerKey={key}/>}
      <footer className="site-footer"><Logo/><span>Đặng Quốc Cường &amp; Bùi Ngọc Thiên Thanh</span></footer>
    </div>
    {loading&&<LoadingRing lang={lang} done={done}/>}
  </>;
}

