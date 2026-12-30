export type InspectionStatus = 'NORMAL' | 'ANOMALOUS' | 'ANOMALY_DETECTED' | 'ESCALATE_TO_HUMAN' | 'UNCERTAIN' | 'OOD' | 'ERROR';

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  area: number;
  spatial_score: number;
  confidence?: number;
  label?: string;
}

export interface CandidateRanking {
  label: string;
  score: number;
  prompt: string;
}

export interface RegionFinding {
  box: [number, number, number, number];
  area: number;
  spatial_anomaly_score: number;
  top_defect_label: string;
  top_similarity_score: number;
  confidence_margin: number;
  is_ambiguous: boolean;
  metric_type?: string;
  verification_weights_status?: string;
  candidate_rankings: CandidateRanking[];
}

export interface ReliabilityIndicators {
  is_calibrated?: boolean;
  calibrated_threshold: number | null;
  conformal_p_value: number | null;
  target_false_alarm_rate: number;
  is_ood: boolean;
  ood_distance: number;
  ood_threshold: number;
  in_uncertainty_band: boolean;
  operational_state?: string;
  disposition?: string;
  guarantee_status?: string;
  human_review_recommended: boolean;
  review_reason: string;
}

export interface InspectionResponse {
  inspection_id: string;
  timestamp: string;
  category: string;
  status: InspectionStatus;
  image_anomaly_score: number;
  is_anomaly: boolean;
  threshold: number;
  num_defects_found: number;
  bounding_boxes: BoundingBox[];
  region_findings: RegionFinding[];
  textual_interpretation: string;
  reliability: ReliabilityIndicators;
  heatmap_base64?: string | null;
  mask_base64?: string | null;
  execution_time_ms?: number;
  model_version?: string;
  model_track?: string;
  backbone_weights_status?: string;
  clip_verification_status?: string;
  device?: string;
  data_provenance?: string;
  safety_scope?: string;
}

export interface HealthResponse {
  status: string;
  system_version: string;
  device: string;
  backbone: string;
  backbone_weights_status: string;
  clip_verification_status: string;
  models_loaded: boolean;
  model_state: string;
  calibrated_categories: string[];
  safety_scope: string;
}

export interface VerifyResponse {
  verification_status: string;
  advisory_only: boolean;
  metric_type: string;
  category: string;
  top_label: string | null;
  top_similarity: number | null;
  similarity_margin: number | null;
  is_ambiguous: boolean;
  rankings: Array<{ label: string; cosine_similarity: number; prompt: string }>;
  clip_weights_status: string;
  safety_scope: string;
}

export interface BaselineMetric {
  method: string;
  category: string;
  image_auroc: number;
  pixel_auroc: number;
  pixel_aupro: number;
  fps: number;
  supervision: string;
}

export interface AblationVariant {
  name: string;
  image_auroc: number;
  pixel_auroc: number;
  pixel_aupro: number;
  fps: number;
  description: string;
}

export interface FewShotPoint {
  k: number;
  image_auroc: number;
  pixel_auroc: number;
  pixel_aupro: number;
}
