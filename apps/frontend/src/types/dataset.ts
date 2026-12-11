// export type Lang = 'VI' | 'EN';
// export type Tab = 'project' | 'domains' | 'profile';
// export type ProfileMode = 'decay' | 'uniform';
// export interface MacroDomain { id:string; en:string; vi:string; color:string; labels: {id:string;vi:string;en:string;color:string}[] }
// export interface Prediction {label:string;confidence:number|null}
// export interface VideoItem { id:string; title:string; publishedAt:string; likes:number; views:number; predictions:Prediction[]; thumbnail?:string; url?:string; caption:string; visualCues?:string; ocr?:string; transcript?:string }
// export interface Creator {id:string;username:string;bio:{VI:string;EN:string};followers:number;videos:VideoItem[];demo:boolean}
// export interface LabelStat {label:string;percentage:number;count:number;score:number}
export type Lang = 'VI' | 'EN';
export type Tab = 'project' | 'domains' | 'profile';
export type ProfileMode = 'decay' | 'uniform';
export interface MacroDomain { id: string; en: string; vi: string; color: string; labels: {id: string; vi: string; en: string; color: string}[] }
export interface Prediction { label: string; confidence: number | null }
export interface LabelStat { label: string; percentage: number; count: number; score: number }
export interface VideoItem {
  id: string;
  title: string;
  publishedAt: string | null;

  likes: number | null;
  comments?: number | null;
  shares?: number | null;
  saves?: number | null;
  views: number | null;

  thumbnail?: string | null;
  /** mp4 gốc qua API (/api/videos/{id}); bài slideshow trả 404 → FE lùi về TikTok. */
  video?: string | null;
  url?: string;
  caption: string | null;

  labelSource?: "annotation" | "inference";
  reviewStatus?: string;

  predictions: Prediction[];

  visualCues?: string;
  ocr?: string;
  transcript?: string;
}

export interface Creator {
  id: string;
  username: string;
  nickname?: string | null;
  avatar?: string | null;
  stats?: CreatorStats | null;
  engagement?: Engagement | null;

  bio: {
    VI: string;
    EN: string;
  };

  followers: number | null;
  videos: VideoItem[];
  demo: boolean;

  // Hồ sơ do pipeline ViCAP tính (vicap.creator_profiles); null nếu chưa chạy bước profile
  profile?: CreatorProfile | null;
}

// Hồ sơ TikTok ở lần crawl mới nhất (vicap.creator_meta)
export interface CreatorStats {
  following: number | null;
  hearts: number | null;     // tổng lượt thích mọi video
  videos: number | null;     // tổng số video trên TikTok
  verified: boolean;
  crawledAt: string | null;
}

// Tính trên các video đã crawl
export interface Engagement {
  videos: number;
  avgViews: number;
  avgLikes: number;
  avgComments: number;
  rate: number;              // (thích + bình luận + chia sẻ + lưu) / lượt xem
}

export interface CreatorProfile {
  nVideos: number;
  labelRatios: Record<string, number>;
  mainLabel: string | null;
  confidence: 'low' | 'medium' | 'high';
  updatedAt: string | null;
}
