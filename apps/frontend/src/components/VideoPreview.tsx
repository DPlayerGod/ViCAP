import {useEffect, useRef, useState} from 'react';
import type {Lang} from '../types/dataset';
import {tr} from '../lib/analytics';

export default function VideoPreview({id, lang}: {id: string; lang: Lang}) {
  const [status, setStatus] = useState<'loading' | 'slow' | 'ready' | 'error'>('loading');
  const frame = useRef<HTMLIFrameElement>(null);
  useEffect(() => {
    setStatus('loading');
    const timer = window.setTimeout(() => setStatus(value => value === 'loading' ? 'slow' : value), 12000);
    const receive = (event: MessageEvent) => {
      if (event.origin !== 'https://www.tiktok.com' || event.source !== frame.current?.contentWindow) return;
      if (!event.data || event.data['x-tiktok-player'] !== true) return;
      if (event.data.type === 'onPlayerReady') setStatus('ready');
      if (event.data.type === 'onPlayerError' || event.data.type === 'onError') setStatus('error');
    };
    window.addEventListener('message', receive);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('message', receive);
    };
  }, [id]);

  if (!/^[0-9]+$/.test(id)) return null;
  return <section className="video-preview" aria-label={tr(lang, 'Xem video', 'Video preview')}>
      <iframe ref={frame} className="video-player" title={tr(lang, 'Trình phát video TikTok', 'TikTok video player')}
        src={`https://www.tiktok.com/player/v1/${id}?autoplay=1&force_muted=1&controls=1&description=0&music_info=0&rel=0`}
        allow="autoplay; fullscreen; encrypted-media; picture-in-picture" allowFullScreen
        onError={() => setStatus('error')}/>
      {status !== 'ready' && <p className="text-xs text-muted mt-2" role="status">
        {status === 'loading' ? tr(lang, 'Đang tải trình phát TikTok…', 'Loading TikTok player…')
          : status === 'slow' ? tr(lang, 'Trình phát chưa phản hồi.', 'The player has not responded.')
          : tr(lang, 'Không phát được video tại đây.', 'Unable to play here.')}
      </p>}
  </section>;
}
