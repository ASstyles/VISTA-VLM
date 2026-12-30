from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class InspectionStatus(str, Enum):
    NORMAL = "NORMAL"
    ANOMALY_DETECTED = "ANOMALY_DETECTED"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"
    OOD = "OOD"
    ERROR = "ERROR"

class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    area: int
    spatial_score: float

class CandidateRanking(BaseModel):
    label: str
    score: float
    prompt: str

class RegionFinding(BaseModel):
    box: List[int] # [x1, y1, x2, y2]
    area: int
    spatial_anomaly_score: float
    top_defect_label: str
    top_similarity_score: float
    confidence_margin: float
    is_ambiguous: bool
    metric_type: str = "cosine_similarity_not_probability"
    verification_weights_status: str = "unknown"
    candidate_rankings: List[CandidateRanking] = Field(default_factory=list)

class ReliabilityIndicators(BaseModel):
    is_calibrated: bool = True
    calibrated_threshold: Optional[float] = None
    conformal_p_value: Optional[float] = None
    target_false_alarm_rate: float
    is_ood: bool
    ood_distance: float
    ood_threshold: float
    in_uncertainty_band: bool
    operational_state: str = "NORMAL"
    disposition: str = "ACCEPT"  # ACCEPT, REJECT, HOLD, QUARANTINE, HUMAN_REVIEW
    human_review_recommended: bool
    review_reason: str

class InspectionResponse(BaseModel):
    inspection_id: str
    timestamp: str
    category: str
    status: InspectionStatus
    image_anomaly_score: float
    is_anomaly: bool
    threshold: float
    num_defects_found: int
    bounding_boxes: List[BoundingBox] = Field(default_factory=list)
    region_findings: List[RegionFinding] = Field(default_factory=list)
    textual_interpretation: str
    reliability: ReliabilityIndicators
    heatmap_base64: Optional[str] = None
    mask_base64: Optional[str] = None
    execution_time_ms: float
    model_version: str = "8.1.0"
    model_track: str = "VISTA-Full"
    precision_mode: str = "fp32"
    backbone_weights_status: str = "unknown"
    clip_verification_status: str = "unknown"
    device: str = "cpu"
    data_provenance: str = "inference_upload"
    safety_scope: str = "advisory_only_not_sil_or_pl_certified"

class BatchInspectionRequest(BaseModel):
    category: str
    image_paths: List[str]

class BatchInspectionResponse(BaseModel):
    total_images: int
    inspections: List[InspectionResponse]
    total_execution_time_ms: float

class HealthResponse(BaseModel):
    status: str
    system_version: str = "8.1.0"
    device: str
    precision_mode: str = "fp32"
    backbone: str
    backbone_weights_status: str = "unknown"
    clip_verification_status: str = "unknown"
    models_loaded: bool
    model_state: str = "READY"
    calibrated_categories: List[str]
    safety_scope: str = "advisory_only_not_sil_or_pl_certified"

class ModelInfoResponse(BaseModel):
    version: str = "8.1.0"
    architecture: str
    available_tracks: List[str] = Field(default_factory=lambda: ["VISTA-Memory", "VISTA-Full", "VISTA-Verify"])
    active_track: str = "VISTA-Full"
    precision_mode: str = "fp32"
    checkpoint_path: Optional[str] = None
    backbone: str
    backbone_weights_status: str = "unknown"
    backbone_model_id: str = "unknown"
    backbone_revision: str = "unknown"
    embed_dim: int
    patch_size: int
    grid_size: int
    parameters_total: int
    parameters_trainable: int
    language_verifier: str
    language_verifier_status: str = "unknown"
    calibration_method: str
    supported_categories: List[str]
    safety_scope: str = "advisory_only_not_sil_or_pl_certified"


class VerifyResponse(BaseModel):
    verification_status: str
    advisory_only: bool = True
    metric_type: str = "cosine_similarity_not_probability"
    category: str
    top_label: Optional[str] = None
    top_similarity: Optional[float] = None
    similarity_margin: Optional[float] = None
    is_ambiguous: bool = True
    rankings: List[dict] = Field(default_factory=list)
    clip_weights_status: str = "unknown"
    safety_scope: str = "advisory_only_not_sil_or_pl_certified"

class FeedbackRequest(BaseModel):
    inspection_id: str
    category: str
    user_label: str # 'normal', 'defective', 'ambiguous'
    comments: Optional[str] = None
    correct_defect_type: Optional[str] = None

class FeedbackResponse(BaseModel):
    status: str
    message: str
    feedback_id: str
