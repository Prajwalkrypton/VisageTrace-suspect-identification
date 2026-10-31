// CONTRACT: TypeScript mirror of api_schemas.py. Owner of shapes: backend. Consumer: frontend.
// Location in repo after Master Phase 0: frontend/src/api/types.ts
// Keep field names identical (snake_case). Change both files in the same commit.

export type FusionMethodIn = "auto" | "fixed" | "quality" | "score" | "sketch_only" | "cctv_only";
export type FusionMethodOut = "gate" | "fixed" | "quality" | "score" | "sketch_only" | "cctv_only";
export type StageKey =
  | "sketch_input" | "sketch_aligned" | "sketch_photo"
  | "cctv_input" | "cctv_enhanced" | "cctv_occlusion_mask" | "cctv_restored";
export type Split = "train" | "val" | "test" | "distractor" | "sanity" | "enrolled";

export const STAGE_ORDER: StageKey[] = [
  "sketch_input", "sketch_aligned", "sketch_photo",
  "cctv_input", "cctv_enhanced", "cctv_occlusion_mask", "cctv_restored",
];
export const REGIONS = ["eyes", "brows", "nose", "mouth", "jaw"] as const;

export interface ErrorResponse { error: string; detail: string; request_id?: string | null }
export interface Page<T> { items: T[]; total: number; limit: number; offset: number }

export interface HealthResponse {
  status: "ok" | "degraded";
  model_mode: "mock" | "real";
  model_version: string;
  db: "ok" | "down";
  gallery_size: number;
  threshold: number;
  temperature: number;
}

export interface Stage { key: StageKey; label: string; image_url: string; ms: number }
export interface Branch { available: boolean; quality: Record<string, number>; quality_score: number }
export interface Fusion {
  method: FusionMethodOut;
  alpha: number | null;
  gate_hist: number[];
  score_weights: Record<string, number> | null;
}
export interface Subject {
  id: number; subject_code: string; display_name: string; split: Split;
  photo_url: string; attributes: Record<string, string>;
}
export interface Match {
  rank: number; subject: Subject; cosine: number; probability: number;
  above_threshold: boolean; region_scores: Record<string, number>;
}
export interface IdentifyResponse {
  query_id: string; created_at: string; model_version: string;
  stages: Stage[]; sketch: Branch; cctv: Branch; fusion: Fusion;
  results: Match[]; threshold: number; timings_ms: Record<string, number>; round: number;
}
export interface QueryHistoryItem {
  query_id: string; created_at: string; fusion_method: FusionMethodOut;
  has_sketch: boolean; has_cctv: boolean; top1: Match | null;
  feedback_count: number; thumbnail_url: string | null;
}
export interface FeedbackRequest { subject_id: number; label: -1 | 0 | 1 }
export interface FeedbackResponse { query_id: string; round: number; results: Match[] }
export interface RunSummary {
  run_id: string; phase: string; title: string; started_at: string | null;
  best_epoch: number | null; best: Record<string, number>;
}
export interface RunDetail extends RunSummary {
  config: Record<string, unknown>;   // full resolved config.yaml (hyperparameters), nested
  summary: Record<string, unknown>;  // summary.json
}
export interface SeriesPoint { x: number; y: number | null }
export interface RunSeries { run_id: string; level: "epoch" | "step"; series: Record<string, SeriesPoint[]> }
export interface Artifact { kind: "plot" | "sample" | "gif" | "report" | "json"; name: string; url: string }
export interface EvalReport { name: string; created_at: string; payload: Record<string, unknown> }
export interface DemoSample {
  id: string; title: string; sketch_url: string | null; cctv_url: string | null;
  condition: string | null; expected_subject_code: string | null;
}
