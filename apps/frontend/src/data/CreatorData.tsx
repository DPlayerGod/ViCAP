import {createContext, useContext, useEffect, useState, type ReactNode} from 'react';
import type {Creator} from '../types/dataset';

const CreatorContext = createContext<Creator[]>([]);
export const useCreators = () => useContext(CreatorContext);

export function CreatorDataProvider({children}: {children: ReactNode}) {
  const [creators, setCreators] = useState<Creator[] | null>(null);
  const [error, setError] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError(false);
    fetch('/api/creators', {signal: controller.signal})
      .then(response => {
        if (!response.ok) throw new Error(`ViCAP: ${response.status}`);
        return response.json() as Promise<Creator[]>;
      })
      .then(setCreators)
      .catch(() => { if (!controller.signal.aborted) setError(true); });
    return () => controller.abort();
  }, [attempt]);
  if (error) return <main className="page"><p role="alert">Không tải được dữ liệu ViCAP / Unable to load ViCAP data.</p><button className="secondary-button" onClick={() => setAttempt(value => value + 1)}>Thử lại / Retry</button></main>;
  if (creators === null) return <main className="page" role="status">Đang tải dữ liệu ViCAP… / Loading ViCAP data…</main>;
  return <CreatorContext.Provider value={creators}>{children}</CreatorContext.Provider>;
}
