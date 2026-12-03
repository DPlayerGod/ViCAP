import {useEffect, useState} from 'react';
import type {Creator} from '../types/dataset';

// Avatar TikTok do crawler lưu (/api/avatars/{username}); chưa có hoặc lỗi thì hiện 2 chữ đầu username.
export default function Avatar({creator, color, large = false}: {creator: Creator; color: string; large?: boolean}) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [creator.avatar]);
  return <span className={large ? 'avatar large' : 'avatar'} style={{background: color}}>
    {creator.avatar && !failed
      ? <img src={creator.avatar} alt="" loading="lazy" decoding="async" onError={() => setFailed(true)}/>
      : creator.username.slice(0, 2).toUpperCase()}
  </span>;
}
