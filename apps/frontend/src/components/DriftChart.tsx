import {useId} from 'react';
import type {Creator, Lang, ProfileMode} from '../types/dataset';
import {asOf} from '../data/dataset';
import {labelInfo, labelName, profile, tr} from '../lib/analytics';

const DAY = 86_400_000;
const MIN_SPAN_DAYS = 30; // ngắn hơn thì các điểm gần như trùng nhau, không đáng vẽ
const POINTS = 6;

/** Diễn biến top 3 nhãn: trục thời gian từ video cũ nhất tới video mới nhất (tối đa 12 tháng), chia 6 mốc.
 *  Sau video cuối hồ sơ không đổi (trọng số chuẩn hoá), nên không kéo trục tới hôm nay. */
export default function DriftChart({creator, mode, lang, triggerKey}: {
  creator: Creator; mode: ProfileMode; lang: Lang; triggerKey: string;
}) {
  const titleId = useId();
  const dates = creator.videos.map(v => (v.publishedAt ? Date.parse(v.publishedAt) : NaN))
    .filter(t => Number.isFinite(t) && t <= Date.parse(asOf));
  const end = Math.max(...dates);
  const first = Math.max(Math.min(...dates), end - 365 * DAY);
  const spanDays = dates.length ? Math.round((end - first) / DAY) : 0;

  if (spanDays < MIN_SPAN_DAYS) {
    return <p className="text-xs text-muted leading-relaxed">{tr(lang,
      `Các video chỉ trải ${spanDays} ngày; cần ít nhất ${MIN_SPAN_DAYS} ngày lịch sử để thấy nội dung thay đổi.`,
      `Videos span only ${spanDays} days; at least ${MIN_SPAN_DAYS} days of history are needed to show change.`)}</p>;
  }

  // mốc đầu cách video cũ nhất 1/6 khoảng để điểm đầu đã có vài video
  const times = Array.from({length: POINTS}, (_, i) => first + ((end - first) * (i + 1)) / POINTS);
  const byMonth = spanDays > 150;
  const tick = (t: number) => {
    const d = new Date(t);
    if (byMonth) return lang === 'VI' ? `T${d.getMonth() + 1}` : d.toLocaleString('en-US', {month: 'short'});
    return `${d.getDate()}/${d.getMonth() + 1}`;
  };
  const ids = profile(creator.videos, mode).slice(0, 3).map(s => s.label);
  const histories = times.map(t => profile(creator.videos, mode, t));

  return <div>
    <svg key={triggerKey} viewBox="0 0 300 170" className="w-full" role="img" aria-labelledby={titleId}>
      <title id={titleId}>{tr(lang, 'Phân bố nhãn theo thời gian', 'Label composition over time')}</title>
      {[0, 25, 50, 75, 100].map(p => <g key={p}>
        <line x1="33" x2="288" y1={138 - p * 1.2} y2={138 - p * 1.2} stroke="currentColor" opacity=".1" strokeDasharray="3 3"/>
        <text x="27" y={141 - p * 1.2} textAnchor="end" fill="currentColor" opacity=".6" fontSize="9">{p}%</text>
      </g>)}
      {ids.map(id => {
        const points = histories
          .map((h, i) => (h.length ? {x: 35 + i * 49, y: 138 - (h.find(s => s.label === id)?.percentage ?? 0) * 1.2} : null))
          .filter((p): p is {x: number; y: number} => p !== null);
        return <g key={id}>
          {points.length > 1 && <polyline className="chart-draw" points={points.map(p => `${p.x},${p.y}`).join(' ')}
            fill="none" stroke={labelInfo(id).color} strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" pathLength="1"/>}
          {points.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r="2.8" fill={labelInfo(id).color}/>)}
        </g>;
      })}
      {times.map((t, i) => <text key={i} x={35 + i * 49} y="157" fontSize="9" textAnchor="middle" fill="currentColor" opacity=".65">{tick(t)}</text>)}
    </svg>
    <div className="flex flex-wrap gap-x-3 gap-y-1">
      {ids.map(id => <span className="text-xs text-muted" key={id}>
        <span className="color-dot" style={{background: labelInfo(id).color}}/> {labelName(id, lang)}
      </span>)}
    </div>
    <p className="text-[10px] text-muted mt-2">{tr(lang,
      'Tính từ ngày đăng và nhãn của từng video; minh hoạ, chưa đánh giá thực nghiệm.',
      'Computed from publish dates and video labels; illustrative, not experimentally evaluated.')}</p>
  </div>;
}
