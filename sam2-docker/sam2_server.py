"""
SAM2 + SAM3 REST API Server

Provides:
- SAM 2.1 automatic mask generation for proposal-heavy pipelines
- SAM 2.1 prompted image segmentation
- SAM 3 prompted interactive segmentation
- SAM 3 text-prompted image grounding + segmentation
"""

import base64
import io
import inspect
import logging
import os
from contextlib import ExitStack, asynccontextmanager, contextmanager
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# Request / Response Models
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
    # Supported names:
    # - SAM2: tiny, small, base_plus, large
    # - SAM3: sam3
    model_size: str = "large"
    multimask_output: bool = False
    # Optional SAM3 grounding prompt. When set with model_size=sam3,
    # the request uses SAM3's open-vocabulary grounding path instead
    # of SAM-style interactive prompting.
    text_prompt: Optional[str] = None
    # Optional SAM3 grounding confidence threshold.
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
# Global configuration / caches
# ============================================================================

loaded_models: Dict[str, Any] = {}

SAM2_MODEL_CONFIGS: Dict[str, Dict[str, str]] = {
    "tiny": {
        "config": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "checkpoint": "checkpoints/sam2.1_hiera_tiny.pt",
    },
    "small": {
        "config": "configs/sam2.1/sam2.1_hiera_s.yaml",
        "checkpoint": "checkpoints/sam2.1_hiera_small.pt",
    },
    "base_plus": {
        "config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "checkpoint": "checkpoints/sam2.1_hiera_base_plus.pt",
    },
    "large": {
        "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
        "checkpoint": "checkpoints/sam2.1_hiera_large.pt",
    },
}

MODEL_ALIASES = {
    "sam2_tiny": "tiny",
    "sam2-small": "small",
    "sam2_small": "small",
    "sam2-base-plus": "base_plus",
    "sam2_base_plus": "base_plus",
    "sam2_large": "large",
    "sam3_interactive": "sam3",
    "sam3-text": "sam3",
    "sam3_text": "sam3",
}

SAM3_MODEL_NAME = "sam3"
SAM3_DEFAULT_CONFIDENCE_THRESHOLD = float(
    os.getenv("SAM3_CONFIDENCE_THRESHOLD", "0.45")
)
DEFAULT_PRELOAD_MODELS = [
    name.strip()
    for name in os.getenv("SAM_PRELOAD_MODELS", "large").split(",")
    if name.strip()
]


# ============================================================================
# Utility helpers
# ============================================================================

def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value)


def _normalize_model_size(model_size: str) -> str:
    key = (model_size or "").strip().lower().replace(" ", "_")
    key = MODEL_ALIASES.get(key, key)
    if key in SAM2_MODEL_CONFIGS or key == SAM3_MODEL_NAME:
        return key
    raise ValueError(
        f"Invalid model size: {model_size}. Choose from: "
        f"{list(SAM2_MODEL_CONFIGS.keys()) + [SAM3_MODEL_NAME]}"
    )


def _model_family(model_size: str) -> str:
    return "sam3" if _normalize_model_size(model_size) == SAM3_MODEL_NAME else "sam2"


@contextmanager
def _repo_workdir(path: str):
    original_dir = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original_dir)


def _inference_context() -> ExitStack:
    stack = ExitStack()
    stack.enter_context(torch.inference_mode())
    if torch.cuda.is_available():
        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
    return stack


def decode_base64_image(image_base64: str) -> np.ndarray:
    """Decode a base64 string into an RGB numpy array."""
    try:
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != "RGB":
            image = image.convert("RGB")
        return np.array(image)
    except Exception as exc:
        raise ValueError(f"Failed to decode image: {exc}")


def encode_mask_to_base64(mask: np.ndarray) -> str:
    """Encode a binary mask to a base64 PNG."""
    mask_uint8 = (mask.astype(np.uint8) * 255)
    image = Image.fromarray(mask_uint8, mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _boxes_to_xyxy_array(boxes: Optional[List[BoxPrompt]]) -> Optional[np.ndarray]:
    if not boxes:
        return None
    return np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes], dtype=np.float32)


def _points_to_arrays(
    points: Optional[List[PointPrompt]],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if not points:
        return None, None
    point_coords = np.array([[p.x, p.y] for p in points], dtype=np.float32)
    point_labels = np.array([p.label for p in points], dtype=np.int32)
    return point_coords, point_labels


def _xyxy_to_normalized_cxcywh(box: BoxPrompt, image_hw: Tuple[int, int]) -> List[float]:
    img_h, img_w = image_hw
    x1 = float(np.clip(box.x1, 0, img_w))
    y1 = float(np.clip(box.y1, 0, img_h))
    x2 = float(np.clip(box.x2, 0, img_w))
    y2 = float(np.clip(box.y2, 0, img_h))
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return [cx / img_w, cy / img_h, w / img_w, h / img_h]


def _sam2_auto_mask_kwargs() -> Dict[str, Any]:
    # Quality-first defaults for small tabletop objects such as cubes.
    kwargs = {
        "points_per_side": _env_int("SAM2_AUTO_POINTS_PER_SIDE", 64),
        "points_per_batch": _env_int("SAM2_AUTO_POINTS_PER_BATCH", 64),
        "pred_iou_thresh": _env_float("SAM2_AUTO_PRED_IOU_THRESH", 0.72),
        "stability_score_thresh": _env_float(
            "SAM2_AUTO_STABILITY_SCORE_THRESH", 0.88
        ),
        "crop_n_layers": _env_int("SAM2_AUTO_CROP_N_LAYERS", 1),
        "crop_n_points_downscale_factor": _env_int(
            "SAM2_AUTO_CROP_POINTS_DOWNSCALE", 2
        ),
        "box_nms_thresh": _env_float("SAM2_AUTO_BOX_NMS_THRESH", 0.65),
        "crop_nms_thresh": _env_float("SAM2_AUTO_CROP_NMS_THRESH", 0.65),
        "min_mask_region_area": _env_int("SAM2_AUTO_MIN_MASK_REGION_AREA", 40),
        "use_m2m": _env_bool("SAM2_AUTO_USE_M2M", True),
        "multimask_output": _env_bool("SAM2_AUTO_MULTIMASK_OUTPUT", True),
        "output_mode": "binary_mask",
    }
    logger.info("SAM2 auto-mask settings: %s", kwargs)
    return kwargs


# ============================================================================
# Model loading
# ============================================================================

def get_sam2_model(model_size: str):
    """Load and cache a SAM2 model."""
    model_key = _normalize_model_size(model_size)
    if model_key == SAM3_MODEL_NAME:
        raise ValueError("SAM3 cannot be used for /segment/auto")
    if model_key in loaded_models:
        return loaded_models[model_key]

    from sam2.build_sam import build_sam2

    config = SAM2_MODEL_CONFIGS[model_key]
    logger.info("Loading SAM2 model: %s", model_key)
    with _repo_workdir("/app/sam2_repo"):
        sam2_model = build_sam2(
            config_file=config["config"],
            ckpt_path=config["checkpoint"],
            device=_device(),
        )
    sam2_model.eval()
    loaded_models[model_key] = sam2_model
    logger.info("SAM2 model loaded: %s", model_key)
    return sam2_model


def get_sam3_model():
    """Load and cache the SAM3 image model."""
    if SAM3_MODEL_NAME in loaded_models:
        return loaded_models[SAM3_MODEL_NAME]

    from sam3.model_builder import build_sam3_image_model

    logger.info("Loading SAM3 image model")
    try:
        sam3_model = build_sam3_image_model(
            device=_device(),
            eval_mode=True,
            load_from_HF=True,
            enable_segmentation=True,
            enable_inst_interactivity=True,
            compile=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to load SAM3. Make sure you have access to "
            "https://huggingface.co/facebook/sam3 and provide HF_TOKEN "
            "to the container."
        ) from exc

    sam3_model.eval()
    loaded_models[SAM3_MODEL_NAME] = sam3_model
    logger.info("SAM3 model loaded")
    return sam3_model


def _make_sam2_predictor(model_size: str):
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    return SAM2ImagePredictor(get_sam2_model(model_size))


def _make_sam3_interactive_predictor():
    sam3_model = get_sam3_model()
    return sam3_model.inst_interactive_predictor


def _make_sam3_processor(confidence_threshold: Optional[float]):
    from sam3.model.sam3_image_processor import Sam3Processor

    sam3_model = get_sam3_model()
    threshold = (
        SAM3_DEFAULT_CONFIDENCE_THRESHOLD
        if confidence_threshold is None
        else float(confidence_threshold)
    )
    return Sam3Processor(
        sam3_model,
        device=_device(),
        confidence_threshold=threshold,
    )


# ============================================================================
# Lifespan
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload selected models on startup and clear caches on shutdown."""
    logger.info("Starting SAM server")
    logger.info("CUDA available: %s", torch.cuda.is_available())

    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info("GPU memory: %.2f GB", gpu_mem_gb)

    for model_name in DEFAULT_PRELOAD_MODELS:
        try:
            norm_name = _normalize_model_size(model_name)
            if norm_name == SAM3_MODEL_NAME:
                get_sam3_model()
            else:
                get_sam2_model(norm_name)
            logger.info("Preloaded model '%s'", norm_name)
        except Exception as exc:
            logger.warning("Could not preload model '%s': %s", model_name, exc)

    yield

    logger.info("Shutting down SAM server")
    loaded_models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="SAM2 + SAM3 Segmentation API",
    description="REST API for SAM 2.1 and SAM 3, designed for robot perception",
    version="2.0.0",
    lifespan=lifespan,
)


# ============================================================================
# Inference helpers
# ============================================================================

def _segment_with_sam2(
    image: np.ndarray, request: SegmentationRequest
) -> SegmentationResponse:
    predictor = _make_sam2_predictor(request.model_size)
    point_coords, point_labels = _points_to_arrays(request.points)
    boxes = _boxes_to_xyxy_array(request.boxes)

    with _inference_context():
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=boxes,
            multimask_output=request.multimask_output,
        )

    masks_np = np.asarray(masks)
    if masks_np.ndim == 2:
        masks_np = masks_np[None, ...]

    return SegmentationResponse(
        masks_base64=[encode_mask_to_base64(mask) for mask in masks_np],
        scores=np.asarray(scores).reshape(-1).astype(float).tolist(),
        mask_shape=list(masks_np[0].shape),
        model_family="sam2",
    )


def _segment_with_sam3_interactive(
    image: np.ndarray, request: SegmentationRequest
) -> SegmentationResponse:
    predictor = _make_sam3_interactive_predictor()
    point_coords, point_labels = _points_to_arrays(request.points)
    boxes = _boxes_to_xyxy_array(request.boxes)

    with _inference_context():
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=boxes,
            multimask_output=request.multimask_output,
            normalize_coords=False,
        )

    masks_np = np.asarray(masks)
    scores_np = np.asarray(scores)

    if masks_np.ndim == 2:
        masks_np = masks_np[None, ...]
    elif masks_np.ndim == 4:
        # Batched multi-box case: flatten to a simple list of masks.
        masks_np = masks_np.reshape(-1, masks_np.shape[-2], masks_np.shape[-1])

    scores_flat = scores_np.reshape(-1).astype(float).tolist()
    if len(scores_flat) != len(masks_np):
        scores_flat = scores_flat[: len(masks_np)]

    return SegmentationResponse(
        masks_base64=[encode_mask_to_base64(mask) for mask in masks_np],
        scores=scores_flat,
        mask_shape=list(masks_np[0].shape),
        model_family="sam3",
    )


def _segment_with_sam3_grounding(
    image: np.ndarray, request: SegmentationRequest
) -> SegmentationResponse:
    if request.points:
        raise ValueError("SAM3 text-prompted segmentation does not accept point prompts")

    processor = _make_sam3_processor(request.confidence_threshold)
    image_pil = Image.fromarray(image)

    with _inference_context():
        state = processor.set_image(image_pil)
        state = processor.set_text_prompt(request.text_prompt or "", state)
        if request.boxes:
            image_hw = image.shape[:2]
            for box in request.boxes:
                state = processor.add_geometric_prompt(
                    box=_xyxy_to_normalized_cxcywh(box, image_hw),
                    label=True,
                    state=state,
                )

    masks = state["masks"].detach().cpu().numpy()
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    elif masks.ndim == 2:
        masks = masks[None, ...]

    scores = state["scores"].detach().cpu().numpy().astype(float).tolist()
    boxes = state["boxes"].detach().cpu().numpy().astype(float).tolist()

    return SegmentationResponse(
        masks_base64=[encode_mask_to_base64(mask) for mask in masks],
        scores=scores,
        mask_shape=list(masks[0].shape),
        boxes_xyxy=boxes,
        model_family="sam3",
    )


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        gpu_available=torch.cuda.is_available(),
        models_loaded=list(loaded_models.keys()),
        available_models=list(SAM2_MODEL_CONFIGS.keys()) + [SAM3_MODEL_NAME],
        sam3_hf_token_configured=bool(os.getenv("HF_TOKEN")),
    )


@app.get("/models")
async def list_models():
    """List available model sizes and quality recommendations."""
    return {
        "available_models": list(SAM2_MODEL_CONFIGS.keys()) + [SAM3_MODEL_NAME],
        "loaded_models": list(loaded_models.keys()),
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
    Segment an image using SAM2 or SAM3.

    SAM2 supports interactive point / box prompting.
    SAM3 supports:
    - interactive point / box prompting (`model_size="sam3"`, no `text_prompt`)
    - text grounding + segmentation (`model_size="sam3"`, with `text_prompt`)
    """
    try:
        image = decode_base64_image(request.image_base64)
        model_size = _normalize_model_size(request.model_size)
        logger.info(
            "Received /segment request: image=%s model=%s text_prompt=%s",
            image.shape,
            model_size,
            bool(request.text_prompt),
        )

        if model_size == SAM3_MODEL_NAME:
            if request.text_prompt:
                return _segment_with_sam3_grounding(image, request)
            return _segment_with_sam3_interactive(image, request)

        return _segment_with_sam2(image, request)

    except Exception as exc:
        logger.exception("Segmentation error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/segment/auto")
async def auto_segment(
    file: UploadFile = File(...),
    model_size: str = "large",
):
    """
    Automatic mask generation over the whole image.

    Only SAM2 supports this endpoint because the current cube pipeline relies on
    SAM2's automatic mask generator.
    """
    try:
        model_key = _normalize_model_size(model_size)
        if model_key == SAM3_MODEL_NAME:
            raise ValueError("SAM3 does not support /segment/auto in this server")

        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        if image.mode != "RGB":
            image = image.convert("RGB")
        image_np = np.array(image)

        logger.info("Auto-segmenting image: shape=%s model=%s", image_np.shape, model_key)

        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        sam2_model = get_sam2_model(model_key)
        auto_kwargs = _sam2_auto_mask_kwargs()
        sig = inspect.signature(SAM2AutomaticMaskGenerator.__init__)
        valid = set(sig.parameters.keys()) - {"self"}
        filtered = {k: v for k, v in auto_kwargs.items() if k in valid}

        with _inference_context():
            if "model" in valid:
                mask_generator = SAM2AutomaticMaskGenerator(
                    model=sam2_model, **filtered
                )
            else:
                mask_generator = SAM2AutomaticMaskGenerator(sam2_model, **filtered)
            masks = mask_generator.generate(image_np)

        logger.info("Auto-generated %d masks", len(masks))
        result = []
        for mask_data in masks:
            result.append(
                {
                    "mask_base64": encode_mask_to_base64(mask_data["segmentation"]),
                    "area": int(mask_data["area"]),
                    "bbox": mask_data["bbox"],
                    "predicted_iou": float(mask_data["predicted_iou"]),
                    "stability_score": float(mask_data["stability_score"]),
                }
            )

        return JSONResponse(content={"masks": result, "count": len(result)})

    except Exception as exc:
        logger.error("Auto segmentation error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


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
    """Segment an uploaded image file."""
    import json

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        if image.mode != "RGB":
            image = image.convert("RGB")
        image_np = np.array(image)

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

    except Exception as exc:
        logger.error("File segmentation error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ============================================================================
# Main entry point
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
