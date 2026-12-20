import {useEffect, useState} from 'react';
import {ImageOff} from 'lucide-react';
import type {Lang, VideoItem} from '../types/dataset';
import {tr} from '../lib/analytics';

export default function VideoThumbnail({video, lang, color}: {
  video: VideoItem; lang: Lang; color: string;
}) {
  const [failed, setFailed] = useState(false);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => { setFailed(false); setLoaded(false); }, [video.thumbnail]);
  if (video.thumbnail && !failed) {
    return <>
      {!loaded && <span className="thumb-skeleton" aria-hidden="true"/>}
      <img src={video.thumbnail} alt={tr(lang, 'Ảnh bìa: ', 'Thumbnail: ') + video.title}
        className={`thumb-img ${loaded ? 'loaded' : ''}`}
        loading="lazy" decoding="async" onLoad={() => setLoaded(true)} onError={() => setFailed(true)}/>
    </>;
  }
  return <span className="absolute inset-0 flex flex-col items-center justify-end gap-2 p-4 pb-8"
    style={{background: `linear-gradient(145deg, ${color}, #303848)`, color: '#fff'}}>
    <ImageOff size={28} aria-hidden="true"/>
    <span className="text-xs">{tr(lang, 'Chưa có ảnh bìa', 'Thumbnail unavailable')}</span>
  </span>;
}
