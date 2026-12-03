import {CalendarDays, Heart, MessageCircle} from 'lucide-react';
import type {Lang, VideoItem} from '../types/dataset';
import {compact, number, tr} from '../lib/analytics';

export function videoCaption(video: VideoItem, lang: Lang) {
  return video.caption?.trim() || tr(lang, 'Chưa có caption', 'Caption unavailable');
}

export default function VideoMetadata({v, lang}: {v: VideoItem; lang: Lang}) {
  const date = v.publishedAt ? new Date(v.publishedAt) : null;
  const count = (value: number | null | undefined) => value == null ? '—' : compact(value, lang);
  return <div className="mt-3 space-y-2 text-xs text-muted">
    <p className="flex items-center gap-1.5"><CalendarDays size={14}/>
      {date && Number.isFinite(date.getTime())
        ? date.toLocaleDateString(lang === 'VI' ? 'vi-VN' : 'en-US', {timeZone: 'UTC'})
        : tr(lang, 'Chưa có ngày đăng', 'Publication date unavailable')}
    </p>
    <div className="flex flex-wrap gap-x-4 gap-y-2">
      <span className="flex items-center gap-1.5" title={v.likes == null ? tr(lang, 'Chưa có dữ liệu lượt thích', 'Like count unavailable') : number(v.likes, lang)}>
        <Heart size={14}/>{count(v.likes)} {tr(lang, 'lượt thích', 'likes')}
      </span>
      <span className="flex items-center gap-1.5" title={v.comments == null ? tr(lang, 'Chưa có dữ liệu bình luận', 'Comment count unavailable') : number(v.comments, lang)}>
        <MessageCircle size={14}/>{count(v.comments)} {tr(lang, 'bình luận', 'comments')}
      </span>
    </div>
  </div>;
}
