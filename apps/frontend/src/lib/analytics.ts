import {asOf,domains,labels} from '../data/dataset';
import type {Creator,Lang,LabelStat,ProfileMode,VideoItem} from '../types/dataset';
export const tr=(lang:Lang,vi:string,en:string)=>lang==='VI'?vi:en;
export const number=(n:number,lang:Lang,decimals=0)=>n.toLocaleString(lang==='VI'?'vi-VN':'en-US',{minimumFractionDigits:decimals,maximumFractionDigits:decimals});
export const compact=(n:number|null,_lang:Lang)=>n===null?'—':n.toLocaleString('en-US',{notation:'compact',maximumFractionDigits:1});
export const labelInfo=(id:string)=>labels.find(l=>l.id===id)??{id,vi:id,en:id,color:'#C6C8BC'};
export const labelName=(id:string,lang:Lang)=>labelInfo(id)[lang==='VI'?'vi':'en'];
export const totalLikes=(vs:VideoItem[])=>vs.some(v=>v.likes===null)?null:vs.reduce((n,v)=>n+(v.likes??0),0);
export const weight=(v:VideoItem,at=Date.parse(asOf))=>v.publishedAt?Math.exp(-Math.max(0,at-Date.parse(v.publishedAt))/86400000/90):1;
export function profile(videos:VideoItem[],mode:ProfileMode='decay',at=Date.parse(asOf)):LabelStat[]{const scores=new Map<string,{score:number;count:number}>();for(const v of videos){if(v.publishedAt&&Date.parse(v.publishedAt)>at)continue;for(const p of v.predictions){const prev=scores.get(p.label)??{score:0,count:0};scores.set(p.label,{score:prev.score+(mode==='decay'?weight(v,at):1),count:prev.count+1});}}const total=[...scores.values()].reduce((s,p)=>s+p.score,0);return [...scores].map(([label,p])=>({label,...p,percentage:total?p.score/total*100:0})).sort((a,b)=>b.percentage-a.percentage);}
// id: 'all', id domain (vd 'food') hoặc id nhãn con (vd 'Food_Cooking')
export const domainVideos=(c:Creator,id:string)=>{if(id==='all')return c.videos;const ids=domains.find(d=>d.id===id)?.labels.map(l=>l.id)??[id];return c.videos.filter(v=>v.predictions.some(p=>ids.includes(p.label)));};
export const normalize=(s:string)=>s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/^@/,'').trim();
export const matches=(c:Creator,q:string)=>normalize([c.username,...c.videos.flatMap(v=>v.predictions.flatMap(p=>[p.label,labelInfo(p.label).vi,labelInfo(p.label).en]))].join(' ')).includes(normalize(q));
export function searchCreators(
  items: Creator[],
  query: string,
  limit = 8
): Creator[] {
  const term = normalize(query.trim());
  if (!term) return [];

  // Profile autocomplete matches usernames, never unrelated video labels.
  return items
    .map(creator => ({creator, username: normalize(creator.username)}))
    .filter(({username}) => username.includes(term))
    .sort((a, b) => {
      const rank = (name: string) => name === term ? 0 : name.startsWith(term) ? 1 : 2;
      return rank(a.username) - rank(b.username) || a.username.localeCompare(b.username);
    })
    .slice(0, limit)
    .map(({creator}) => creator);
}
