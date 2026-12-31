import os
import time
import json
import uuid
import io
from PIL import Image
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from fastapi.responses import JSONResponse

import vista_vlm
from vista_vlm.api.schemas import (
    InspectionResponse,
    BatchInspectionRequest,
    BatchInspectionResponse,
    HealthResponse,
    ModelInfoResponse,
    VerifyResponse,
    FeedbackRequest,
    FeedbackResponse
)
import re
from vista_vlm.optimization.exporter import get_model_footprint
from vista_vlm.config.schema import VISTAConfig
from vista_vlm.utils.logger import setup_logger

logger = setup_logger("vista_vlm.api")

router = APIRouter()

# Global pipeline instance initialized lazily
pipeline_instance = None

MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20MB limit
CHUNK_SIZE = 64 * 1024  # 64KB chunks


def get_pipeline():
    global pipeline_instance
    if pipeline_instance is None:
        from vista_vlm.models.pipeline import VISTAInspectionPipeline
        cfg = VISTAConfig()
        ckpt = "checkpoints/vista_mvtec_bottle.pth" if os.path.exists("checkpoints/vista_mvtec_bottle.pth") else None
        calib = "checkpoints/calibration_mvtec.json" if os.path.exists("checkpoints/calibration_mvtec.json") else None
        ood = "checkpoints/ood_mvtec.json" if os.path.exists("checkpoints/ood_mvtec.json") else None
        pipeline_instance = VISTAInspectionPipeline(
            config=cfg,
            checkpoint_path=ckpt,
            calibration_path=calib,
            ood_path=ood,
        )
    return pipeline_instance


@router.get("/health", response_model=HealthResponse)
def health_check():
    """General health check."""
    pipeline = get_pipeline()
    calibrated_cats = list(pipeline.calibrator.category_thresholds.keys())
    model_st = getattr(pipeline.model, "state", "READY")
    if hasattr(model_st, "value"):
        model_st = model_st.value
    bb_prov = pipeline.model.get_backbone_provenance() if hasattr(pipeline.model, "get_backbone_provenance") else {}
    verifier = getattr(pipeline, "verifier", None)
    return HealthResponse(
        status="healthy",
        system_version=vista_vlm.__version__,
        device=str(pipeline.device),
        precision_mode="fp16" if str(pipeline.device).startswith("cuda") else "fp32",
        backbone=pipeline.config.model.backbone,
        backbone_weights_status=str(bb_prov.get("weights_status", "unknown")),
        clip_verification_status=str(getattr(verifier, "weights_status", "unknown")) if verifier is not None else "unavailable",
        models_loaded=True,
        model_state=str(model_st),
        calibrated_categories=calibrated_cats if calibrated_cats else ["bottle (default)"]
    )


@router.get("/health/live")
def liveness_check():
    """Kubernetes liveness probe: returns 200 immediately if process is alive."""
    return {"status": "alive", "timestamp": time.time(), "version": vista_vlm.__version__}


@router.get("/health/ready")
def readiness_check():
    """Kubernetes readiness probe: verifies pipeline, model, calibrator, and OOD modules are ready to serve."""
    try:
        pipeline = get_pipeline()
        # Verify model presence and readiness
        if pipeline.model is None or not getattr(pipeline.model, "is_ready", False):
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model pipeline is uninitialized or not ready")

        # Verify memory bank is fitted
        mem_bank = getattr(pipeline.model, "nominal_memory", None)
        mem_fitted = False
        if mem_bank is not None and getattr(mem_bank, "is_fitted", False):
            mem_fitted = True
        elif getattr(pipeline.model, "memory_bank", None) is not None:
            mem_fitted = True

        if not mem_fitted:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model memory bank is not fitted")

        # Verify calibrator has calibrated thresholds
        if pipeline.calibrator is None or not pipeline.calibrator.category_thresholds:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Conformal calibrator is not initialized with valid thresholds")

        # Verify OOD detector has fitted prototypes
        if pipeline.ood_detector is None or not getattr(pipeline.ood_detector, "prototypes", {}):
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="OOD detector is not fitted")

        model_st = getattr(pipeline.model, "state", "READY")
        if hasattr(model_st, "value"):
            model_st = model_st.value

        return {
            "status": "ready",
            "version": vista_vlm.__version__,
            "model_state": str(model_st),
            "device": str(pipeline.device),
            "calibrated_categories": list(pipeline.calibrator.category_thresholds.keys()),
            "timestamp": time.time()
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Readiness check failed: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Service not ready: components uninitialized")


@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info():
    pipeline = get_pipeline()
    footprint = get_model_footprint(pipeline.model)
    bb_prov = pipeline.model.get_backbone_provenance() if hasattr(pipeline.model, "get_backbone_provenance") else {}
    verifier = getattr(pipeline, "verifier", None)
    lv_prov = verifier.get_provenance() if (verifier is not None and hasattr(verifier, "get_provenance")) else {}
    ckpt_used = getattr(pipeline, "checkpoint_path", None)
    active_track = getattr(pipeline.model, "TRACK_ID", "VISTA-Full")
    return ModelInfoResponse(
        version=vista_vlm.__version__,
        architecture=f"VISTA-VLM v{vista_vlm.__version__} (Vision Intelligence through Spatial and Textual Alignment)",
        active_track=str(active_track),
        precision_mode="fp16" if str(pipeline.device).startswith("cuda") else "fp32",
        checkpoint_path=ckpt_used,
        backbone=pipeline.config.model.backbone,
        backbone_weights_status=str(bb_prov.get("weights_status", "unknown")),
        backbone_model_id=str(bb_prov.get("model_id", "unknown")),
        backbone_revision=str(bb_prov.get("revision", "unknown")),
        embed_dim=pipeline.config.model.embed_dim,
        patch_size=pipeline.config.data.patch_size,
        grid_size=pipeline.config.data.grid_size,
        parameters_total=footprint["parameters_total"],
        parameters_trainable=footprint["parameters_trainable"],
        language_verifier=str(lv_prov.get("model_id", "disabled")),
        language_verifier_status=str(lv_prov.get("weights_status", "unknown")),
        calibration_method=pipeline.config.calibration.method,
        supported_categories=["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum", "bottle", "cable", "leather", "capsule", "tile"]
    )


@router.get("/tracks")
def get_available_tracks():
    """Lists V8.2 model tracks and any locally available checkpoints (metadata only)."""
    ckpt_v82 = []
    ckpt_v81 = []
    for folder, target in (("checkpoints/v8_2", ckpt_v82), ("checkpoints/v8_1", ckpt_v81)):
        if os.path.isdir(folder):
            for root_d, _, files in os.walk(folder):
                for fn in sorted(files):
                    if fn.endswith((".ckpt", ".pt", ".pth")):
                        target.append(os.path.relpath(os.path.join(root_d, fn)).replace("\\", "/"))
    return JSONResponse(content={
        "version": vista_vlm.__version__,
        "tracks": [
            {"id": "VISTA-Memory", "type": "non_parametric_memory_bank", "supports_adaptive_roi_v2": True, "supports_guided_filter": True, "supports_stride7": True},
            {"id": "VISTA-Full", "type": "learned_model_checkpoint", "supports_fpn_highres_skip": True, "supports_category_conditioning": True, "supports_per_category_memory_banks": True, "supports_lora": True},
            {"id": "VISTA-Verify", "type": "optional_advisory_clip_verifier", "advisory_only": True},
            {"id": "VISTA-Edge", "type": "pretrained_compact_student", "backbones": ["mobilenet_v3_small", "resnet18"]},
        ],
        "local_v8_2_checkpoints": ckpt_v82,
        "local_v8_1_checkpoints": ckpt_v81,
    })


@router.get("/research/metrics")
def get_research_metrics_v8_2():
    """Serves live machine-readable V8.2 research artifacts directly to Studio (zero mocked data)."""
    payload = {"schema_version": vista_vlm.__version__, "available_artifacts": [], "artifacts": {}}
    mapping = {
        "environment": "experiments/v8_2/environment.json",
        "track_a_localization": "experiments/v8_2/track_a_v8_2_localization_and_baselines.json",
        "track_b_training": "experiments/v8_2/track_b_v8_2_unified_training.json",
        "track_d_edge": "experiments/v8_2/track_d_vista_edge_v8_2.json",
        "performance_cuda": "experiments/v8_2/inference_profile_cuda.json",
        "performance_cpu": "experiments/v8_2/inference_profile_cpu.json",
        "canonical_manifest_meta": "data/manifests/real/visa_v8_2_canonical_benchmark.json",
    }
    for key, fpath in mapping.items():
        if os.path.isfile(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if key == "canonical_manifest_meta" and "samples" in data:
                # Omit massive sample array for lightweight API payload
                data = {k: v for k, v in data.items() if k not in ("samples", "test_sample_ids")}
            payload["artifacts"][key] = data
            payload["available_artifacts"].append(key)
    return JSONResponse(content=payload)


@router.get("/datasets/status")
def get_datasets_status():
    """Returns real-time Gate B industrial dataset presence and license provenance audit."""
    from scripts.acquire_datasets import audit_all_datasets
    return JSONResponse(content=audit_all_datasets())


def validate_image_format(contents: bytes) -> bool:
    """Validates image magic bytes to ensure valid image payload."""
    if len(contents) < 4:
        return False
    # PNG: \x89PNG
    if contents.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    # JPEG: \xff\xd8\xff
    if contents.startswith(b"\xff\xd8\xff"):
        return True
    # BMP: BM
    if contents.startswith(b"BM"):
        return True
    # TIFF: II*\x00 or MM\x00*
    if contents.startswith(b"II*\x00") or contents.startswith(b"MM\x00*"):
        return True
    # WEBP: RIFF....WEBP
    if contents.startswith(b"RIFF") and len(contents) >= 12 and contents[8:12] == b"WEBP":
        return True
    return False


def read_upload_stream_safely(file: UploadFile, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """Reads uploaded file stream in bounded chunks to prevent heap memory exhaustion DoS."""
    chunks = []
    total_read = 0
    while True:
        chunk = file.file.read(CHUNK_SIZE)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded file payload exceeds maximum allowed cap of {max_bytes // (1024 * 1024)}MB"
            )
        chunks.append(chunk)

    if total_read == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image file uploaded"
        )
    return b"".join(chunks)


def validate_and_decode_image(contents: bytes) -> Image.Image:
    """
    Validates magic bytes, decodes via Pillow with decompression bomb protection,
    and enforces dimensional boundaries.
    """
    if not validate_image_format(contents):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image format. Allowed formats: PNG, JPEG, BMP, TIFF, WEBP."
        )

    # Set Pillow decompression bomb threshold (max 25 Megapixels)
    Image.MAX_IMAGE_PIXELS = 25_000_000
    try:
        pil_img = Image.open(io.BytesIO(contents))
        pil_img.verify()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Image dimensions exceed maximum allowed decompression limits (potential decompression bomb)."
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Malformed image binary could not be parsed: {str(e)}"
        )

    w, h = pil_img.size
    if w < 16 or h < 16 or w > 4096 or h > 4096:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Image dimensions ({w}x{h}) outside permissible operating boundaries [16x16 to 4096x4096]."
        )
    return pil_img


def validate_safe_path(path: str, allowed_root: str = "data") -> str:
    """
    Validates that a filesystem path is strictly confined within an authorized sandboxed root.
    Enforces canonical path resolution, realpath containment, symlink dereferencing checks,
    file-type validation, and file-size constraints.
    """
    real_allowed = os.path.realpath(allowed_root)
    real_path = os.path.realpath(path)

    try:
        common_real = os.path.commonpath([real_path, real_allowed])
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-drive or absolute root filesystem path access is strictly forbidden."
        )

    if common_real != real_allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Path traversal or symlink escape detected: Access outside {allowed_root}/ is forbidden."
        )

    if not os.path.exists(real_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Specified asset not found in sandboxed repository: {os.path.basename(path)}"
        )

    if not os.path.isfile(real_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Specified path is a directory, not a valid image file."
        )

    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
    if not real_path.lower().endswith(valid_exts):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image file extension. Allowed: PNG, JPEG, BMP, TIFF, WEBP."
        )

    sz = os.path.getsize(real_path)
    if sz > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Referenced image file exceeds maximum cap of {MAX_IMAGE_BYTES // (1024 * 1024)}MB."
        )

    return real_path


_CATEGORY_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,48}$")


def _sanitize_category(category: str) -> str:
    cat = (category or "").strip()
    if not _CATEGORY_RE.match(cat):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid category identifier. Only alphanumeric, underscore, and hyphen (1-48 chars) allowed.",
        )
    return cat


@router.post("/inspect", response_model=InspectionResponse)
def inspect_image(
    file: UploadFile = File(...),
    category: str = Form("bottle")
):
    try:
        cat = _sanitize_category(category)
        pipeline = get_pipeline()
        contents = read_upload_stream_safely(file)
        pil_img = validate_and_decode_image(contents)

        result = pipeline.inspect(pil_img, category=cat)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during inspection: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal inspection pipeline error")


@router.post("/verify", response_model=VerifyResponse)
def verify_image_clip(
    file: UploadFile = File(...),
    category: str = Form("candle")
):
    """Optional Track C (VISTA-Verify) advisory CLIP vision-language verification endpoint."""
    cat = _sanitize_category(category)
    pipeline = get_pipeline()
    contents = read_upload_stream_safely(file)
    pil_img = validate_and_decode_image(contents)
    verifier = getattr(pipeline, "verifier", None)
    if verifier is None or not getattr(verifier, "enabled", False):
        return VerifyResponse(
            verification_status="DISABLED",
            category=cat,
            clip_weights_status="disabled",
        )
    prompts = verifier.get_candidate_prompts(cat)
    res = verifier.match_image_text(pil_img, prompts, device=str(pipeline.device))
    return VerifyResponse(
        verification_status=str(res.get("verification_status", "UNAVAILABLE")),
        advisory_only=True,
        metric_type=str(res.get("metric_type", "cosine_similarity_not_probability")),
        category=cat,
        top_label=res.get("top_label"),
        top_similarity=res.get("top_similarity"),
        similarity_margin=res.get("similarity_margin"),
        is_ambiguous=bool(res.get("is_ambiguous", True)),
        rankings=list(res.get("rankings", []))[:5],
        clip_weights_status=str(getattr(verifier, "weights_status", "unknown")),
    )


@router.post("/inspect/batch", response_model=BatchInspectionResponse)
def inspect_batch(payload: BatchInspectionRequest):
    pipeline = get_pipeline()
    t0 = time.time()
    results = []

    # Limit batch size to 50
    if len(payload.image_paths) > 50:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Batch size exceeds maximum limit of 50 images")

    for path in payload.image_paths:
        try:
            safe_p = validate_safe_path(path)
            res = pipeline.inspect(safe_p, category=payload.category)
            results.append(res)
        except HTTPException:
            raise
        except Exception as e:
            logger.warning(f"Batch item failed for {path}: {e}")

    total_time = round((time.time() - t0) * 1000.0, 2)
    return BatchInspectionResponse(
        total_images=len(results),
        inspections=results,
        total_execution_time_ms=total_time
    )


@router.get("/benchmark/results")
def get_benchmark_results():
    results = {}
    base_file = "benchmarks/results/baselines_comparison.json"
    ablation_file = "benchmarks/results/ablation_study.json"
    vista_file = "benchmarks/results/vista_results_bottle.json"
    multi_track_file = "benchmarks/results/multi_track_benchmark.json"

    if os.path.exists(base_file):
        with open(base_file, "r") as f:
            results["baselines_comparison"] = json.load(f)
    if os.path.exists(ablation_file):
        with open(ablation_file, "r") as f:
            results["ablation_study"] = json.load(f)
    if os.path.exists(vista_file):
        with open(vista_file, "r") as f:
            results["vista_detailed_bottle"] = json.load(f)
    if os.path.exists(multi_track_file):
        with open(multi_track_file, "r") as f:
            results["multi_track_benchmark"] = json.load(f)
    for key, fpath in (
        ("v8_2_localization", "experiments/v8_2/track_a_v8_2_localization_and_baselines.json"),
        ("v8_2_unified_training", "experiments/v8_2/track_b_v8_2_unified_training.json"),
        ("v8_2_vista_edge", "experiments/v8_2/track_d_vista_edge_v8_2.json"),
        ("v8_2_perf_cuda", "experiments/v8_2/inference_profile_cuda.json"),
        ("v8_1_adaptive_roi", "experiments/v8_1/track_a_adaptive_roi_study.json"),
        ("v8_1_unified_training", "experiments/v8_1/track_b_unified_training.json"),
        ("v8_1_student_distillation", "experiments/v8_1/student_distillation.json"),
        ("v8_1_clip_roi_verify", "experiments/v8_1/clip_roi_verify.json"),
        ("v8_1_perf_cuda", "experiments/v8_1/inference_profile_cuda.json"),
        ("v8_1_perf_cpu", "experiments/v8_1/inference_profile_cpu.json"),
    ):
        if os.path.exists(fpath):
            with open(fpath, "r", encoding="utf-8") as f:
                results[key] = json.load(f)

    return JSONResponse(content=results)


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(payload: FeedbackRequest):
    feedback_id = f"fb_{uuid.uuid4().hex[:10]}"
    fb_record = {
        "feedback_id": feedback_id,
        "inspection_id": payload.inspection_id,
        "category": payload.category,
        "user_label": payload.user_label,
        "comments": payload.comments,
        "correct_defect_type": payload.correct_defect_type,
        "timestamp": time.time()
    }

    fb_dir = "benchmarks/feedback"
    os.makedirs(fb_dir, exist_ok=True)
    fb_file = os.path.join(fb_dir, f"{feedback_id}.json")
    with open(fb_file, "w") as f:
        json.dump(fb_record, f, indent=2)

    return FeedbackResponse(
        status="recorded",
        message="Human-review feedback stored separately from model predictions.",
        feedback_id=feedback_id
    )
