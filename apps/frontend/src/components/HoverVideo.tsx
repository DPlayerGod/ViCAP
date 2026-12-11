import {useEffect, useRef, useState} from 'react';
import {Play} from 'lucide-react';
import VideoThumbnail from './VideoThumbnail';
import type {Lang, VideoItem} from '../types/dataset';
import {tr} from '../lib/analytics';

const localVideos = new Set(Object.keys(import.meta.glob('/public/videos/*.mp4')));

export default function HoverVideo({video, lang, color, weightText}: {
  video: VideoItem; lang: Lang; color: string; weightText: string;
}) {
  const [hovered, setHovered] = useState(false);
  const [active, setActive] = useState(false);
  const [status, setStatus] = useState<'loading' | 'slow' | 'playing' | 'unavailable'>('loading');
  const frame = useRef<HTMLIFrameElement>(null);
  const container = useRef<HTMLDivElement>(null);
  const [localFailed, setLocalFailed] = useState(false);
  // mp4 gốc: ưu tiên API (/api/videos/{id}, đọc từ MinIO), sau đó tệp đặt tay trong public/videos/.
  // Lỗi (bài slideshow không có mp4, MinIO tắt…) thì lùi về trình phát TikTok.
  const bundled = '/videos/' + video.id + '.mp4';
  const localPath = video.video || (localVideos.has('/public' + bundled) ? bundled : null);
  const useLocal = !localFailed && !!localPath;
  const eligible = (useLocal || !!video.url) && /^[0-9]+$/.test(video.id);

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

    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      observer.disconnect();

      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, []);

  useEffect(() => {
    if (!active || useLocal) return;
    const timer = window.setTimeout(() => setStatus(value => value === 'loading' ? 'slow' : value), 12000);
    const receive = (event: MessageEvent) => {
      if (event.origin !== 'https://www.tiktok.com' || event.source !== frame.current?.contentWindow) return;
      if (!event.data || event.data['x-tiktok-player'] !== true) return;
      if (event.data.type === 'onPlayerReady') {
        frame.current?.contentWindow?.postMessage({'x-tiktok-player': true, type: 'mute'}, 'https://www.tiktok.com');
        frame.current?.contentWindow?.postMessage({'x-tiktok-player': true, type: 'play'}, 'https://www.tiktok.com');
      }
      if ((event.data.type === 'onStateChange' && event.data.value === 1) ||
          (event.data.type === 'onCurrentTime' && event.data.value?.currentTime > 0)) {
        window.clearTimeout(timer);
        setStatus('playing');
      }
      if (event.data.type === 'onPlayerError' || event.data.type === 'onError') {
        window.clearTimeout(timer);
        setStatus(event.data.value?.errorCode === 3002 ? 'slow' : 'unavailable');
      }
    };
    window.addEventListener('message', receive);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('message', receive);
    };
  }, [active, useLocal]);

  const playing = active && status === 'playing';
  return <div className="hover-video" ref={container}
    onPointerEnter={event => { if (event.pointerType === 'mouse') setHovered(true); }}
    onPointerLeave={() => setHovered(false)}>
    <div className="video-thumb" style={{background: color}}>
      <VideoThumbnail video={video} lang={lang} color={color}/>
      <span className="weight-badge" title={tr(lang,
        'Trọng số thời gian: video mới đóng góp nhiều hơn.',
        'Time weight: newer videos contribute more.')}>
        {tr(lang, 'Trọng số', 'Weight')} {weightText}
      </span>
      {!playing && <span className="play-badge"><Play size={20} fill="currentColor"/></span>}
      <span className="hover-preview-hint">{active
        ? status === 'unavailable' ? tr(lang, 'Chưa xem trước được', 'Preview unavailable')
          : status === 'slow' ? tr(lang, 'Nếu trình phát hiện ra, bấm ▶ để phát', 'Press ▶ in the player if available')
          : playing ? tr(lang, 'Đang xem · Tắt tiếng', 'Playing · Muted') : tr(lang, 'Đang tải video…', 'Loading video…')
        : tr(lang, 'Rê chuột để xem', 'Hover to preview')}</span>
    </div>
    {video.url && <a
      className="absolute left-2 top-2 z-10 rounded-md bg-black/75 px-2 py-1 text-xs text-white"
      href={video.url} target="_blank" rel="noopener noreferrer">
      {tr(lang, 'Mở trên TikTok ↗', 'Open on TikTok ↗')}
    </a>}
    {active && useLocal && <video className={`hover-video-player ${playing ? 'is-playing' : ''}`}
      src={localPath!} preload="auto" muted autoPlay playsInline loop onPlaying={() => setStatus('playing')}
      onError={() => {setStatus('loading'); setLocalFailed(true);}}/>}
    {active && !useLocal && status !== 'unavailable' && <iframe ref={frame}
      className={`hover-video-player ${playing || status === 'slow' ? 'is-playing' : ''}`}
      title={tr(lang, 'Video xem trước', 'Video preview')}
      src={`https://www.tiktok.com/player/v1/${video.id}?autoplay=1&force_muted=1&loop=1&controls=1&description=0&music_info=0&rel=0`}

      style={{pointerEvents: status === 'slow' ? 'auto' : 'none'}}
      allow="autoplay; encrypted-media" tabIndex={-1} aria-hidden="true"
      onError={() => setStatus('unavailable')}/>}
  </div>;
}
