"""
Lightweight SAM2 + SAM3 proxy: no local models, all inference via Roboflow API.

Same REST API as the full server (sam2_server.py) so existing clients work unchanged.
Requires ROBOFLOW_API_KEY. No GPU, no PyTorch, no model loading — minimal memory/CPU.
"""

import base64
import io
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Request / Response Models (same as full server for API compatibility)
# ============================================================================

class PointPrompt(BaseModel):
    """Single point prompt with x, y coordinates and label (1=fg, 0=bg)."""
    x: int
    y: int
    label: int = 1


class BoxPrompt(BaseModel):
    """Bounding box prompt in XYXY pixel coordinates."""
    x1: int
    y1: int
    x2: int
    y2: int


class SegmentationRequest(BaseModel):
    """Request body for segmentation with base64 encoded image."""
    image_base64: str
    points: Optional[List[PointPrompt]] = None
    boxes: Optional[List[BoxPrompt]] = None
    model_size: str = "large"
    multimask_output: bool = False
    text_prompt: Optional[str] = None
    confidence_threshold: Optional[float] = None


class SegmentationResponse(BaseModel):
    """Response containing segmentation masks."""
    masks_base64: List[str]
    scores: List[float]
    mask_shape: List[int]
    boxes_xyxy: Optional[List[List[float]]] = None
    model_family: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    gpu_available: bool
    models_loaded: List[str]
    available_models: List[str]
    sam3_hf_token_configured: bool


# ============================================================================
# Roboflow config and model name mapping
# ============================================================================

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "").strip()
ROBOFLOW_API_URL = os.getenv("ROBOFLOW_API_URL", "https://serverless.roboflow.com").strip()

# Map our model_size to Roboflow SAM2 version ids
SAM2_VERSION_MAP = {
    "tiny": "hiera_tiny",
    "small": "hiera_small",
    "base_plus": "hiera_b_plus",
    "large": "hiera_large",
}
MODEL_ALIASES = {
    "sam2_tiny": "tiny", "sam2-small": "small", "sam2_small": "small",
    "sam2-base-plus": "base_plus", "sam2_base_plus": "base_plus",
    "sam2_large": "large",
    "sam3_interactive": "sam3", "sam3-text": "sam3", "sam3_text": "sam3",
}
SAM3_NAME = "sam3"
AVAILABLE_MODELS = list(SAM2_VERSION_MAP.keys()) + [SAM3_NAME]


def _normalize_model_size(model_size: str) -> str:
    key = (model_size or "").strip().lower().replace(" ", "_")
    key = MODEL_ALIASES.get(key, key)
    if key in SAM2_VERSION_MAP or key == SAM3_NAME:
        return key
    raise ValueError(
        f"Invalid model size: {model_size}. Choose from: {AVAILABLE_MODELS}"
    )


def decode_base64_image(image_base64: str) -> np.ndarray:
    """Decode base64 string to RGB numpy array."""
    try:
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != "RGB":
            image = image.convert("RGB")
        return np.array(image)
    except Exception as e:
        raise ValueError(f"Failed to decode image: {e}")


def encode_mask_to_base64(mask: np.ndarray) -> str:
    """Encode binary mask to base64 PNG."""
    mask_uint8 = (mask.astype(np.uint8) * 255)
    img = Image.fromarray(mask_uint8, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ============================================================================
# Roboflow API client (inference-sdk preferred, httpx fallback)
# ============================================================================

def _segment_via_roboflow(
    image_base64: str,
    model_size: str,
    point_coords: Optional[List[List[float]]] = None,
    point_labels: Optional[List[int]] = None,
    box: Optional[List[float]] = None,
    text_prompt: Optional[str] = None,
    confidence_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Call Roboflow SAM2 or SAM3. Tries inference-sdk first, then httpx REST.
    Returns dict with masks_base64, scores, mask_shape, model_family.
    """
    if not ROBOFLOW_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="ROBOFLOW_API_KEY is not set. Add it to .env or environment.",
        )

    norm = _normalize_model_size(model_size)
    is_sam3 = norm == SAM3_NAME
    image_np = decode_base64_image(image_base64)
    image_h, image_w = int(image_np.shape[0]), int(image_np.shape[1])

    # Try inference-sdk first (official client)
    try:
        from inference_sdk import InferenceHTTPClient
        client = InferenceHTTPClient(
            api_url=ROBOFLOW_API_URL,
            api_key=ROBOFLOW_API_KEY,
        )
        # SDK accepts image as path, PIL, numpy, or URL. Use temp file for bytes.
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(base64.b64decode(image_base64))
            image_path = f.name
        try:
            prompts = []
            if point_coords and point_labels:
                point_entries = []
                for (x, y), lbl in zip(point_coords, point_labels):
                    point_entries.append(
                        {"x": float(x), "y": float(y), "positive": bool(lbl == 1)}
                    )
                prompts.append({"points": point_entries})
            if box:
                prompts.append(
                    {
                        "box": {
                            "x": float(box[0]),
                            "y": float(box[1]),
                            "width": float(box[2] - box[0]),
                            "height": float(box[3] - box[1]),
                        }
                    }
                )

            if is_sam3:
                if text_prompt:
                    # SAM3 text (concept) segmentation – method name may vary by SDK version
                    if hasattr(client, "sam3_concept_segment"):
                        resp = client.sam3_concept_segment(
                            inference_input=image_path,
                            prompts=[{"type": "text", "text": text_prompt}],
                            output_prob_thresh=confidence_threshold or 0.45,
                        )
                    else:
                        return _segment_sam3_via_http(
                            image_base64, text_prompt=text_prompt,
                            confidence_threshold=confidence_threshold,
                        )
                else:
                    if not prompts:
                        raise ValueError("SAM3 interactive requires points or box")
                    if hasattr(client, "sam3_visual_segment"):
                        resp = client.sam3_visual_segment(
                            inference_input=image_path,
                            prompts=prompts,
                        )
                    else:
                        return _segment_sam3_via_http(
                            image_base64, point_coords=point_coords,
                            point_labels=point_labels, box=box,
                        )
            else:
                sam2_version = SAM2_VERSION_MAP.get(norm, "hiera_large")
                if hasattr(client, "sam2_segment_image"):
                    resp = client.sam2_segment_image(
                        inference_input=image_path,
                        prompts=prompts or None,
                        sam2_version_id=sam2_version,
                    )
                else:
                    return _segment_sam2_via_http(
                        image_base64,
                        sam2_version_id=sam2_version,
                        point_coords=point_coords,
                        point_labels=point_labels,
                        box=box,
                    )
            if isinstance(resp, dict) and "image" not in resp:
                resp["image"] = {"height": image_h, "width": image_w}
            return _normalize_roboflow_response(resp, "sam3" if is_sam3 else "sam2")
        finally:
            try:
                os.unlink(image_path)
            except OSError:
                pass
    except ImportError:
        # No inference-sdk: use direct HTTP
        logger.info("Using httpx for Roboflow API (inference-sdk not installed)")
        if is_sam3:
            return _segment_sam3_via_http(
                image_base64,
                text_prompt=text_prompt,
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                confidence_threshold=confidence_threshold,
            )
        return _segment_sam2_via_http(
            image_base64,
            sam2_version_id=SAM2_VERSION_MAP.get(norm, "hiera_large"),
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Roboflow API error: %s", e)
        raise HTTPException(status_code=502, detail=f"Roboflow API error: {e}")


def _segment_sam2_via_http(
    image_base64: str,
    sam2_version_id: str = "hiera_large",
    point_coords: Optional[List[List[float]]] = None,
    point_labels: Optional[List[int]] = None,
    box: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Call Roboflow SAM2 via REST API. Returns our response dict."""
    import httpx
    # Roboflow serverless foundation SAM2; path may vary by deployment (see Roboflow API docs)
    url = f"{ROBOFLOW_API_URL.rstrip('/')}/foundation/sam2/segment"
    payload = {
        "api_key": ROBOFLOW_API_KEY,
        "image": {"type": "base64", "value": image_base64},
        "sam2_version_id": sam2_version_id,
    }
    if point_coords:
        payload["point_coords"] = point_coords
    if point_labels is not None:
        payload["point_labels"] = point_labels
    if box is not None:
        payload["box"] = box
    with httpx.Client(timeout=60.0) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
    return _normalize_roboflow_response(data, "sam2")


def _segment_sam3_via_http(
    image_base64: str,
    text_prompt: Optional[str] = None,
    point_coords: Optional[List[List[float]]] = None,
    point_labels: Optional[List[int]] = None,
    box: Optional[List[float]] = None,
    confidence_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Call Roboflow SAM3 via REST API. Returns our response dict."""
    import httpx
    if text_prompt:
        url = f"{ROBOFLOW_API_URL.rstrip('/')}/foundation/sam3/concept_segment"
        payload = {
            "api_key": ROBOFLOW_API_KEY,
            "image": {"type": "base64", "value": image_base64},
            "prompts": [{"type": "text", "text": text_prompt}],
            "output_prob_thresh": confidence_threshold or 0.45,
        }
    else:
        url = f"{ROBOFLOW_API_URL.rstrip('/')}/foundation/sam3/segment"
        prompts = []
        if point_coords and point_labels:
            for (x, y), lbl in zip(point_coords, point_labels):
                prompts.append({"type": "point", "x": x, "y": y, "positive": bool(lbl == 1)})
        if box:
            prompts.append({"type": "box", "x_min": box[0], "y_min": box[1], "x_max": box[2], "y_max": box[3]})
        if not prompts:
            raise ValueError("SAM3 interactive requires points or box")
        payload = {
            "api_key": ROBOFLOW_API_KEY,
            "image": {"type": "base64", "value": image_base64},
            "prompts": prompts,
        }
    with httpx.Client(timeout=60.0) as client:
        r = client.post(url, json=payload)
        r.raise_for_status()
        data = r.json()
    return _normalize_roboflow_response(data, "sam3")


def _normalize_roboflow_response(resp: Any, model_family: str) -> Dict[str, Any]:
    """Convert SDK or HTTP response to our SegmentationResponse-like dict."""
    masks_b64: List[str] = []
    scores: List[float] = []
    mask_shape: List[int] = [0, 0]
    boxes_xyxy: Optional[List[List[float]]] = None

    def ensure_b64(m: Any) -> str:
        if isinstance(m, str):
            return m
        # Polygon masks from Roboflow SAM endpoints
        if isinstance(m, list) and m and isinstance(m[0], list) and m[0]:
            first_point = m[0][0] if isinstance(m[0][0], list) else None
            if first_point and len(first_point) == 2 and mask_shape != [0, 0]:
                h, w = mask_shape
                poly_mask = Image.new("L", (w, h), 0)
                draw = ImageDraw.Draw(poly_mask)
                for poly in m:
                    if not poly:
                        continue
                    draw.polygon([(float(x), float(y)) for x, y in poly], outline=1, fill=1)
                return encode_mask_to_base64(np.array(poly_mask, dtype=np.uint8))
        arr = np.array(m)
        if arr.ndim == 3:
            arr = arr.squeeze()
        return encode_mask_to_base64(arr.astype(np.uint8))

    def shape_from_first_mask():
        nonlocal mask_shape
        if masks_b64 and mask_shape == [0, 0]:
            dec = base64.b64decode(masks_b64[0])
            img = Image.open(io.BytesIO(dec))
            mask_shape = [img.height, img.width]

    # Response as object (SDK)
    if hasattr(resp, "predictions") and resp.predictions:
        for p in resp.predictions:
            if hasattr(p, "mask") and p.mask is not None:
                masks_b64.append(ensure_b64(p.mask))
            if hasattr(p, "score"):
                scores.append(float(p.score))
            elif hasattr(p, "confidence"):
                scores.append(float(p.confidence))
        if not scores and masks_b64:
            scores = [1.0] * len(masks_b64)
        shape_from_first_mask()
    # Response as dict (HTTP or SDK serialized)
    elif isinstance(resp, dict):
        preds = resp.get("predictions", resp.get("masks", resp.get("mask", [])))
        # If masks are polygons, we need target size before encoding.
        if mask_shape == [0, 0]:
            image_meta = resp.get("image")
            if isinstance(image_meta, dict):
                ih = image_meta.get("height")
                iw = image_meta.get("width")
                if isinstance(ih, int) and isinstance(iw, int) and ih > 0 and iw > 0:
                    mask_shape = [ih, iw]
        if isinstance(preds, list):
            for p in preds:
                if isinstance(p, dict):
                    m = p.get("mask", p.get("segmentation"))
                    if m is None and "masks" in p:
                        m = p.get("masks")
                    if m is not None:
                        masks_b64.append(ensure_b64(m))
                    scores.append(float(p.get("score", p.get("confidence", 1.0))))
                else:
                    masks_b64.append(ensure_b64(p))
                    scores.append(1.0)
        elif isinstance(preds, np.ndarray):
            if preds.ndim == 2:
                preds = preds[None, ...]
            for i in range(preds.shape[0]):
                masks_b64.append(encode_mask_to_base64(preds[i].astype(np.uint8)))
            scores = [1.0] * len(masks_b64)
        if resp.get("boxes_xyxy"):
            boxes_xyxy = resp["boxes_xyxy"]
        shape_from_first_mask()
    # Object with .masks
    elif hasattr(resp, "masks") and resp.masks is not None:
        masks = resp.masks
        if isinstance(masks, np.ndarray):
            if masks.ndim == 2:
                masks = masks[None, ...]
            for i in range(masks.shape[0]):
                masks_b64.append(encode_mask_to_base64(masks[i].astype(np.uint8)))
        else:
            for m in masks:
                masks_b64.append(ensure_b64(m))
        scores = [float(s) for s in resp.scores] if hasattr(resp, "scores") else [1.0] * len(masks_b64)
        shape_from_first_mask()

    if not masks_b64:
        raise ValueError("Roboflow response contained no masks")
    if not scores:
        scores = [1.0] * len(masks_b64)
    if mask_shape == [0, 0]:
        shape_from_first_mask()

    out: Dict[str, Any] = {
        "masks_base64": masks_b64,
        "scores": scores,
        "mask_shape": mask_shape,
        "model_family": model_family,
    }
    if boxes_xyxy is not None:
        out["boxes_xyxy"] = boxes_xyxy
    return out


# ============================================================================
# FastAPI app
# ============================================================================

app = FastAPI(
    title="SAM2 + SAM3 Proxy (Roboflow API)",
    description="Lightweight proxy: same API as full server, inference via Roboflow. No local models.",
    version="2.0.0-roboflow",
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check: no GPU, no loaded models; Roboflow is used remotely."""
    return HealthResponse(
        status="healthy",
        gpu_available=False,
        models_loaded=[],
        available_models=AVAILABLE_MODELS,
        sam3_hf_token_configured=bool(ROBOFLOW_API_KEY),
    )


@app.get("/models")
async def list_models():
    """List available model sizes (all served via Roboflow)."""
    return {
        "available_models": AVAILABLE_MODELS,
        "loaded_models": [],
        "default_model": "large",
        "recommended_for_cube_task": {
            "auto_model_size": "large",
            "refine_model_size": "sam3",
            "refine_mode": "safe",
        },
    }


@app.post("/segment", response_model=SegmentationResponse)
async def segment_image(request: SegmentationRequest):
    """
    Segment image using SAM2 or SAM3 via Roboflow API.
    Same request/response as full server; no local models loaded.
    """
    try:
        decode_base64_image(request.image_base64)  # validate
        model_size = _normalize_model_size(request.model_size)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    point_coords = None
    point_labels = None
    if request.points:
        point_coords = [[p.x, p.y] for p in request.points]
        point_labels = [p.label for p in request.points]

    box = None
    if request.boxes and len(request.boxes) > 0:
        b = request.boxes[0]
        box = [b.x1, b.y1, b.x2, b.y2]

    try:
        result = _segment_via_roboflow(
            image_base64=request.image_base64,
            model_size=model_size,
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            text_prompt=request.text_prompt,
            confidence_threshold=request.confidence_threshold,
        )
        return SegmentationResponse(**result)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Segment error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/segment/file")
async def segment_file(
    file: UploadFile = File(...),
    points: Optional[str] = Form(None),
    boxes: Optional[str] = Form(None),
    model_size: str = Form("large"),
    multimask_output: bool = Form(False),
    text_prompt: Optional[str] = Form(None),
    confidence_threshold: Optional[float] = Form(None),
):
    """Segment an uploaded image file; same API as full server."""
    import json
    try:
        contents = await file.read()
        request = SegmentationRequest(
            image_base64=base64.b64encode(contents).decode("utf-8"),
            points=None if not points else [PointPrompt(**p) for p in json.loads(points)],
            boxes=None if not boxes else [BoxPrompt(**b) for b in json.loads(boxes)],
            model_size=model_size,
            multimask_output=multimask_output,
            text_prompt=text_prompt,
            confidence_threshold=confidence_threshold,
        )
        response = await segment_image(request)
        return JSONResponse(content=response.model_dump())
    except Exception as e:
        logger.error("File segmentation error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/segment/auto")
async def auto_segment(
    file: UploadFile = File(...),
    model_size: str = "large",
):
    """
    Automatic mask generation. In lightweight mode we proxy to Roboflow if they
    expose SAM2 auto; otherwise return 501 with instructions.
    """
    # Roboflow serverless may not expose auto-mask endpoint; return clear error
    raise HTTPException(
        status_code=501,
        detail=(
            "Automatic mask generation is not available in Roboflow-only (lightweight) mode. "
            "Use the full Docker image (docker-compose up) for /segment/auto, or use "
            "/segment with points or boxes from your detector."
        ),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
