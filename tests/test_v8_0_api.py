"""
VISTA-VLM V8.0 API Endpoint & Security Tests.
"""

from __future__ import annotations

import io
from fastapi import HTTPException, UploadFile
from PIL import Image
import pytest

from vista_vlm.api.routes import get_model_info, inspect_image, verify_image_clip


def test_api_v8_model_info_lists_three_tracks(mock_ready_pipeline):
    import vista_vlm
    info = get_model_info()
    assert info.version == vista_vlm.__version__
    assert set(info.available_tracks) == {"VISTA-Memory", "VISTA-Full", "VISTA-Verify"}
    assert info.safety_scope == "advisory_only_not_sil_or_pl_certified"


def test_api_v8_category_sanitization_blocks_traversal(mock_ready_pipeline):
    img = Image.new("RGB", (64, 64), (100, 100, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    up = UploadFile(filename="ok.png", file=buf)
    with pytest.raises(HTTPException) as exc:
        inspect_image(file=up, category="../etc/passwd")
    assert exc.value.status_code == 400


def test_api_v8_verify_disabled_returns_clean_status(mock_ready_pipeline):
    mock_ready_pipeline.verifier = None
    img = Image.new("RGB", (64, 64), (100, 100, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    up = UploadFile(filename="ok.png", file=buf)
    res = verify_image_clip(file=up, category="candle")
    assert res.verification_status == "DISABLED"
    assert res.advisory_only is True
    assert res.metric_type == "cosine_similarity_not_probability"
