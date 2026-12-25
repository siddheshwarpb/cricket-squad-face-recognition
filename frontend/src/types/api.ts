export interface ImageDimensions {
  width: number;
  height: number;
}

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectFaceItem {
  face_id: number;
  bbox: BoundingBox;
  det_score: number;
  is_low_quality: boolean;
  warnings: string[];
  quality_metrics: Record<string, number>;
}

export interface DetectResponse {
  image: ImageDimensions;
  processing_ms: number;
  detector: string;
  faces: DetectFaceItem[];
}

export interface PlayerRef {
  slug: string;
  name: string;
}

export interface TopMatchItem {
  slug: string;
  name: string;
  similarity: number;
}

export interface CareerSummary {
  role: string;
  era: string;
  country: string;
  jersey_number: string;
  test_matches: number | null;
  odi_matches: number | null;
  t20i_matches: number | null;
  total_runs: number;
  total_wickets: number;
  portrait_url: string | null;
  as_of: string;
}

export interface IdentifyFaceItem {
  face_id: number;
  bbox: BoundingBox;
  status: "identified" | "unknown" | "low_quality";
  player: PlayerRef | null;
  similarity: number;
  confidence_pct: number | null;
  margin: number;
  top_matches: TopMatchItem[];
  career_summary: CareerSummary | null;
  warnings: string[];
}

export interface IdentifyResponse {
  image: ImageDimensions;
  processing_ms: number;
  model_version: string;
  threshold: number;
  faces: IdentifyFaceItem[];
}

export interface SampleQuickPick {
  slug: string;
  name: string;
  filename: string;
  image_url: string;
  split: string;
}

export interface PlayerListItem {
  slug: string;
  name: string;
  role: string;
  era: string;
  country: string;
  batting_style: string;
  bowling_style: string;
  jersey_number: string;
  reference_image_count: number;
  is_core_15: boolean;
  portrait_url: string | null;
  as_of: string;
}

export interface PlayerListResponse {
  total: number;
  as_of_note: string;
  players: PlayerListItem[];
}

export interface FormatStat {
  format_name: string;
  matches: number | null;
  innings: number | null;
  runs: number | null;
  highest_score: string | null;
  batting_avg: number | null;
  strike_rate: number | null;
  hundreds: number | null;
  fifties: number | null;
  wickets: number | null;
  best_bowling: string | null;
  bowling_avg: number | null;
  economy: number | null;
  five_wickets: number | null;
  catches: number | null;
  stumpings: number | null;
  as_of: string;
  source_url: string;
}

export interface PlayerRecord {
  title: string;
  format_name: string;
  year: string;
  detail: string;
  as_of: string;
  source_url: string;
}

export interface PlayerMoment {
  year: string;
  title: string;
  venue: string;
  opponent: string;
  format_name: string;
  description: string;
  as_of: string;
  source_url: string;
}

export interface PlayerDossier {
  slug: string;
  name: string;
  full_name: string;
  role: string;
  era: string;
  country: string;
  batting_style: string;
  bowling_style: string;
  born: string;
  jersey_number: string;
  bio: string;
  reference_image_count: number;
  is_core_15: boolean;
  portrait_url: string | null;
  as_of: string;
  source_url: string;
  format_stats: FormatStat[];
  records: PlayerRecord[];
  moments: PlayerMoment[];
}

export interface NewsItem {
  headline: string;
  source: string;
  published_at: string;
  url: string;
  is_fallback: boolean;
}

export interface PlayerNewsResponse {
  slug: string;
  player_name: string;
  cache_status: string;
  as_of_note: string;
  items: NewsItem[];
}

export interface TickerItem {
  id: string;
  category: string;
  text: string;
  source: string;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  classifier_loaded: boolean;
  model_version: string;
  enrolled_players: number;
  gallery_vectors: number;
  db_players: number;
}
