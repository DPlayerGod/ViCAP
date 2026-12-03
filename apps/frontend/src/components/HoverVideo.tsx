import {useEffect, useRef, useState} from 'react';
import {Play} from 'lucide-react';
import VideoThumbnail from './VideoThumbnail';
import type {Lang, VideoItem} from '../types/dataset';
import {tr} from '../lib/analytics';

export default function HoverVideo({video, lang, color, weightText, onOpen}: {
  video: VideoItem; lang: Lang; color: string; weightText: string; onOpen: () => void;
}) {
  const [hovered, setHovered] = useState(false);
  const [active, setActive] = useState(false);
  const [status, setStatus] = useState<'loading' | 'playing' | 'unavailable'>('loading');
  const frame = useRef<HTMLIFrameElement>(null);
  const container = useRef<HTMLDivElement>(null);
  const eligible = !!video.url && /^[0-9]+$/.test(video.id);

  useEffect(() => {
    if (!hovered || !eligible) {
      setActive(false);
      setStatus('loading');
      return;
    }
    // Avoid loading a player when the pointer merely passes over a card.
    const timer = window.setTimeout(() => setActive(true), 450);
    return () => window.clearTimeout(timer);
  }, [hovered, eligible]);

  useEffect(() => {
    const stop = () => setHovered(false);
    const onVisibility = () => { if (document.hidden) stop(); };
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => !entry.isIntersecting)) stop();
    });
    if (container.current) observer.observe(container.current);
    window.addEventListener('blur', stop);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      observer.disconnect();
      window.removeEventListener('blur', stop);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, []);

  useEffect(() => {
    if (!active) return;
    const timer = window.setTimeout(() => setStatus(value => value === 'loading' ? 'unavailable' : value), 12000);
    const receive = (event: MessageEvent) => {
      if (event.origin !== 'https://www.tiktok.com' || event.source !== frame.current?.contentWindow) return;
      if (!event.data || event.data['x-tiktok-player'] !== true) return;
      if (event.data.type === 'onPlayerReady') {
        frame.current?.contentWindow?.postMessage({'x-tiktok-player': true, type: 'mute'}, 'https://www.tiktok.com');
        frame.current?.contentWindow?.postMessage({'x-tiktok-player': true, type: 'play'}, 'https://www.tiktok.com');
      }
      if (event.data.type === 'onStateChange' && event.data.value === 1) {
        window.clearTimeout(timer);
        setStatus('playing');
      }
      if (event.data.type === 'onPlayerError' || event.data.type === 'onError') {
        window.clearTimeout(timer);
        setStatus('unavailable');
      }
    };
    window.addEventListener('message', receive);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('message', receive);
    };
  }, [active]);

  const playing = active && status === 'playing';
  return <div className="hover-video" ref={container}
    onPointerEnter={event => { if (event.pointerType === 'mouse') setHovered(true); }}
    onPointerLeave={() => setHovered(false)}>
    <button className="video-thumb" style={{background: color}}
      onClick={() => { setHovered(false); setActive(false); onOpen(); }}
      aria-label={`${tr(lang, 'Xem chi tiết', 'View details')}: ${video.title}`}>
      <VideoThumbnail video={video} lang={lang} color={color}/>
      <span className="weight-badge" title={tr(lang,
        'Trọng số thời gian: video mới đóng góp nhiều hơn. Mở chi tiết để xem giải thích.',
        'Time weight: newer videos contribute more. Open details for an explanation.')}>
        {tr(lang, 'Trọng số', 'Weight')} {weightText}
      </span>
      {!playing && <span className="play-badge"><Play size={20} fill="currentColor"/></span>}
      <span className="hover-preview-hint">{active
        ? status === 'unavailable' ? tr(lang, 'Chưa xem trước được · Bấm xem chi tiết', 'Preview unavailable · Click for details')
          : playing ? tr(lang, 'Đang xem · Tắt tiếng', 'Playing · Muted') : tr(lang, 'Đang tải video…', 'Loading video…')
        : tr(lang, 'Rê chuột để xem · Bấm xem chi tiết', 'Hover to preview · Click for details')}</span>
    </button>
    {active && status !== 'unavailable' && <iframe ref={frame}
      className={`hover-video-player ${playing ? 'is-playing' : ''}`}
      title={tr(lang, 'Video xem trước', 'Video preview')}
      src={`https://www.tiktok.com/player/v1/${video.id}?autoplay=1&force_muted=1&loop=1&controls=0&description=0&music_info=0&rel=0`}
      allow="autoplay; encrypted-media" tabIndex={-1} aria-hidden="true"
      onError={() => setStatus('unavailable')}/>}
  </div>;
}
