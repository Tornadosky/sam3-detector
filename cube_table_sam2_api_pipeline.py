#!/usr/bin/env python3
from __future__ import annotations
"""
Cube + table segmentation from ROS bags using a SAM2 REST API server.

What it does:
- Reads synced RGB (+ optional depth + camera_info) from a ROS bag (ROS1 .bag or ROS2 bag folder) via `rosbags`.
- Uses SAM2 /segment/auto to generate masks:
    * Finds table_surface (largest + darkest)
    * Builds table_footprint (holes filled)
    * Builds keep_mask (table + all objects whose centroid lies on the table footprint)
    * Computes keep_bbox for fast ROI
- Uses SAM2 /segment/auto on cropped ROI for cube proposals, then:
    * unions proposals within keep region
    * watershed to split instances
    * refines each instance by calling SAM2 /segment with box+points prompts
- Saves:
    * calibration npz: table_surface, table_footprint, keep_mask, keep_bbox, image_hw
    * per-frame npz: cube_masks_full (N,H,W uint8 0/255), cube_bboxes_xyxy (N,4), timestamp_ns, keep_bbox

Requirements in the *client* container:
    pip install numpy opencv-python pillow requests rosbags rosbags-image

SAM2 server must implement:
- POST /segment/auto (multipart file upload) -> JSON with {"masks":[{mask_base64, area, bbox, stability_score...}], "count":...}
- POST /segment (json base64 image + prompts) -> JSON with {"masks_base64":[...], "scores":[...], "mask_shape":[H,W]}

Run example:
  python3 cube_table_sam2_api_pipeline.py \
    --bag /data/zed.bag \
    --rgb-topic /camera/color/image_rect_color \
    --depth-topic /camera/depth/depth_registered \
    --caminfo-topic /camera/depth/camera_info \
    --sam2-url http://localhost:8000 \
    --out-dir /data/out \
    --model-size tiny \
    --max-frames 1

Tip:
- If you already computed calibration once, keep the generated table_calib_sam2.npz and reuse it.
"""

import argparse
import base64
import io
import json
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2
import requests
from PIL import Image

# ---------------------------------------------------------------------------
# Optional imports: rosbags (pure-Python) and ROS1 (rospy + rosbag).
# At least one must be available.  When running as a ROS node only the
# ROS1 stack is needed; rosbags is only required for the argparse CLI mode.
# ---------------------------------------------------------------------------
try:
    from rosbags.highlevel import AnyReader
    from rosbags.image import message_to_cvimage
    _HAS_ROSBAGS = True
except ImportError:
    _HAS_ROSBAGS = False

try:
    import rospy
    import rosbag as rosbag_ros1
    from cv_bridge import CvBridge as CvBridgeROS
    from sensor_msgs.msg import Image as ROSImage, CameraInfo as ROSCameraInfo
    from std_msgs.msg import Empty, Int32
    from std_srvs.srv import Trigger, TriggerResponse
    import message_filters
    _HAS_ROS = True
except ImportError:
    _HAS_ROS = False


# =============================================================================
# SAM2 REST Client
# =============================================================================

ALLOWED_CALIBRATION_MODES = {"auto", "segment_auto", "text_prompt"}
DEFAULT_CALIBRATION_MODE = "auto"
DETECTOR_CACHE_VERSION = 3
TABLE_CALIBRATION_TEXT_PROMPTS = (
    "table surface",
    "table top",
    "table",
)
TABLE_CALIBRATION_TEXT_CONFIDENCE_THRESHOLD = 0.15

def _read_local_env_value(key: str) -> Optional[str]:
    """Best-effort .env lookup for offline runs outside Docker."""
    env_path = Path(__file__).resolve().parent / "sam2-docker" / ".env"
    if not env_path.exists():
        return None
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                value = v.strip().strip('"').strip("'")
                return value or None
    except Exception:
        return None
    return None

class SAM2Client:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._openapi_cache: Optional[Dict] = None
        self._server_info_cache: Optional[Dict[str, object]] = None
        self._auto_segment_caps_cache: Optional[Dict[str, object]] = None
        self.roboflow_api_key = (
            os.environ.get("ROBOFLOW_API_KEY", "").strip()
            or _read_local_env_value("ROBOFLOW_API_KEY")
            or None
        )
        self.roboflow_api_url = (
            os.environ.get("ROBOFLOW_API_URL", "").strip()
            or _read_local_env_value("ROBOFLOW_API_URL")
            or "https://serverless.roboflow.com"
        ).rstrip("/")
        self.roboflow_sam3_model_id = os.environ.get("ROBOFLOW_SAM3_MODEL_ID", "sam3/sam3_final").strip() or "sam3/sam3_final"

    def sam3_provider_name(self) -> str:
        return "roboflow" if self.roboflow_api_key else "local"

    def health_check(self) -> dict:
        r = requests.get(f"{self.base_url}/health", timeout=10)
        r.raise_for_status()
        return r.json()

    def openapi_spec(self, force_refresh: bool = False) -> Dict:
        if self._openapi_cache is not None and not force_refresh:
            return self._openapi_cache
        r = requests.get(f"{self.base_url}/openapi.json", timeout=10)
        r.raise_for_status()
        self._openapi_cache = r.json()
        if force_refresh:
            self._server_info_cache = None
            self._auto_segment_caps_cache = None
        return self._openapi_cache

    def server_info(self, force_refresh: bool = False) -> Dict[str, object]:
        if self._server_info_cache is not None and not force_refresh:
            return self._server_info_cache

        info: Dict[str, object] = {
            "mode": "local",
            "provider": "local",
            "title": None,
            "description": None,
        }
        try:
            spec = self.openapi_spec(force_refresh=force_refresh)
        except Exception:
            self._server_info_cache = info
            return info

        meta = spec.get("info", {}) or {}
        title = str(meta.get("title") or "").strip()
        description = str(meta.get("description") or "").strip()
        combined = "\n".join(part for part in (title, description) if part).lower()
        is_lightweight_proxy = (
            "lightweight proxy" in combined
            or "no local models" in combined
            or ("roboflow" in combined and "proxy" in combined)
        )

        if is_lightweight_proxy:
            info["mode"] = "proxy"
            info["provider"] = "proxy"

        info["title"] = title or None
        info["description"] = description or None
        self._server_info_cache = info
        return info

    def auto_segment_capabilities(self, force_refresh: bool = False) -> Dict[str, object]:
        if self._auto_segment_caps_cache is not None and not force_refresh:
            return self._auto_segment_caps_cache

        server_info = self.server_info(force_refresh=force_refresh)
        caps: Dict[str, object] = {
            "segment_auto_available": None,
            "supports_auto_segment": True,
            "provider": server_info.get("provider", "local"),
            "mode": server_info.get("mode", "local"),
            "reason": None,
        }
        try:
            spec = self.openapi_spec(force_refresh=force_refresh)
        except Exception:
            self._auto_segment_caps_cache = caps
            return caps

        post = spec.get("paths", {}).get("/segment/auto", {}).get("post", {})
        caps["segment_auto_available"] = bool(post)
        if not post:
            caps["supports_auto_segment"] = False
            caps["reason"] = "/segment/auto is not exposed by this SAM server."
            self._auto_segment_caps_cache = caps
            return caps

        description_bits = " ".join(str(post.get(key) or "") for key in ("summary", "description")).lower()
        if (
            server_info.get("mode") == "proxy"
            or ("501" in description_bits and ("lightweight" in description_bits or "not available" in description_bits))
        ):
            caps["supports_auto_segment"] = False
            caps["reason"] = "Automatic mask generation is disabled on the lightweight API-only SAM proxy."

        self._auto_segment_caps_cache = caps
        return caps

    def ensure_auto_segment_available(self, purpose: str) -> None:
        caps = self.auto_segment_capabilities()
        if caps.get("supports_auto_segment", True):
            return

        reason = str(caps.get("reason") or "Automatic mask generation is unavailable on this SAM server.")
        raise RuntimeError(
            f"{purpose} requires /segment/auto, but {reason} "
            "Use the full SAM2 server once, or reuse cached calibration and cached SAM2 frame results."
        )

    def segment_file_capabilities(self) -> Dict[str, object]:
        if self.roboflow_api_key:
            return {
                "segment_file_available": True,
                "query_params": ["api_key"],
                "form_fields": ["image", "prompts", "output_prob_thresh", "format", "model_id"],
                "supports_text_prompt": True,
                "supports_confidence_threshold": True,
                "provider": "roboflow",
            }
        caps = {
            "segment_file_available": False,
            "query_params": [],
            "form_fields": [],
            "supports_text_prompt": False,
            "supports_confidence_threshold": False,
            "provider": self.server_info().get("provider", "local"),
        }
        spec = self.openapi_spec()
        post = spec.get("paths", {}).get("/segment/file", {}).get("post", {})
        if not post:
            return caps

        caps["segment_file_available"] = True
        query_params = [item.get("name") for item in post.get("parameters", []) if item.get("name")]
        caps["query_params"] = query_params

        form_fields: List[str] = []
        body_schema = (
            post.get("requestBody", {})
            .get("content", {})
            .get("multipart/form-data", {})
            .get("schema", {})
        )
        if "$ref" in body_schema:
            ref = body_schema["$ref"].split("/")[-1]
            body_schema = spec.get("components", {}).get("schemas", {}).get(ref, {})
        form_fields = list((body_schema.get("properties") or {}).keys())
        caps["form_fields"] = form_fields

        all_fields = set(query_params) | set(form_fields)
        caps["supports_text_prompt"] = "text_prompt" in all_fields
        caps["supports_confidence_threshold"] = "confidence_threshold" in all_fields
        return caps

    def segment_image(
        self,
        image_rgb: np.ndarray,
        points: Optional[List[Tuple[int, int, int]]] = None,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        model_size: str = "tiny",
        multimask_output: bool = True,
        timeout_s: int = 180,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Call /segment (prompted). Returns list of boolean masks + scores."""
        if image_rgb.dtype != np.uint8:
            image_rgb = image_rgb.astype(np.uint8)

        pil_image = Image.fromarray(image_rgb)
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        image_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        req = {
            "image_base64": image_base64,
            "model_size": model_size,
            "multimask_output": multimask_output,
        }
        if points:
            req["points"] = [{"x": int(x), "y": int(y), "label": int(lbl)} for (x, y, lbl) in points]
        if boxes:
            req["boxes"] = [{"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)} for (x1, y1, x2, y2) in boxes]

        r = requests.post(f"{self.base_url}/segment", json=req, timeout=timeout_s)
        r.raise_for_status()
        out = r.json()

        masks: List[np.ndarray] = []
        for m64 in out["masks_base64"]:
            mbytes = base64.b64decode(m64)
            mimg = Image.open(io.BytesIO(mbytes))
            marr = (np.array(mimg) > 127)
            masks.append(marr)

        scores = [float(s) for s in out["scores"]]
        return masks, scores

    def auto_segment_image(
        self,
        image_rgb: np.ndarray,
        model_size: str = "tiny",
        timeout_s: int = 600,
    ) -> List[Dict]:
        """
        Call /segment/auto (automatic mask generation). Returns list of ann dicts:
          {
            "segmentation": bool mask (H,W),
            "area": int,
            "bbox": [x,y,w,h],
            "stability_score": float (if present),
            "predicted_iou": float (if present)
          }
        """
        if image_rgb.dtype != np.uint8:
            image_rgb = image_rgb.astype(np.uint8)

        pil_image = Image.fromarray(image_rgb)
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        files = {"file": ("image.png", png_bytes, "image/png")}
        params = {"model_size": model_size}

        self.ensure_auto_segment_available("Automatic mask generation")

        try:
            r = requests.post(f"{self.base_url}/segment/auto", params=params, files=files, timeout=timeout_s)
            r.raise_for_status()
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 501:
                detail = exc.response.text.strip()
                raise RuntimeError(
                    "Automatic mask generation is unavailable on this SAM server. "
                    f"{detail or 'Use the full SAM2 server, or reuse cached calibration and cached SAM2 frame results.'}"
                ) from exc
            raise
        out = r.json()

        anns: List[Dict] = []
        for item in out.get("masks", []):
            m64 = item["mask_base64"]
            mbytes = base64.b64decode(m64)
            mimg = Image.open(io.BytesIO(mbytes))
            mask = (np.array(mimg) > 127)

            area = int(item.get("area", int(mask.sum())))
            bbox = item.get("bbox", None)  # [x,y,w,h]
            if bbox is None:
                bbox = _bbox_xywh_from_mask(mask)

            ann = {
                "segmentation": mask,
                "area": area,
                "bbox": bbox,
                "stability_score": float(item.get("stability_score", 0.0)),
                "predicted_iou": float(item.get("predicted_iou", item.get("pred_iou", 0.0))),
            }
            anns.append(ann)

        return anns

    def segment_file(
        self,
        image_rgb: np.ndarray,
        points: Optional[List[Tuple[int, int, int]]] = None,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        model_size: str = "tiny",
        multimask_output: bool = False,
        timeout_s: int = 600,
        extra_params: Optional[Dict[str, object]] = None,
        extra_form_fields: Optional[Dict[str, object]] = None,
    ) -> Dict:
        """Call /segment/file and return the raw JSON response."""
        if image_rgb.dtype != np.uint8:
            image_rgb = image_rgb.astype(np.uint8)

        pil_image = Image.fromarray(image_rgb)
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        files = {"file": ("image.png", png_bytes, "image/png")}
        params: Dict[str, object] = {
            "model_size": model_size,
            "multimask_output": bool(multimask_output),
        }
        form_fields: Dict[str, str] = {
            "model_size": str(model_size),
            "multimask_output": "true" if multimask_output else "false",
        }
        if points:
            points_payload = json.dumps(
                [{"x": int(x), "y": int(y), "label": int(lbl)} for (x, y, lbl) in points]
            )
            params["points"] = points_payload
            form_fields["points"] = points_payload
        if boxes:
            boxes_payload = json.dumps(
                [{"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)} for (x1, y1, x2, y2) in boxes]
            )
            params["boxes"] = boxes_payload
            form_fields["boxes"] = boxes_payload
        if extra_params:
            params.update(extra_params)
            form_fields.update({str(k): str(v) for k, v in extra_params.items()})
        if extra_form_fields:
            form_fields.update({str(k): str(v) for k, v in extra_form_fields.items()})

        r = requests.post(
            f"{self.base_url}/segment/file",
            params=params,
            data=form_fields or None,
            files=files,
            timeout=timeout_s,
        )
        r.raise_for_status()
        return r.json()

    def _roboflow_prediction_to_mask(
        self,
        prediction: Dict[str, object],
        image_hw: Tuple[int, int],
    ) -> np.ndarray:
        h, w = image_hw
        mask = np.zeros((h, w), dtype=np.uint8)
        polygons = prediction.get("masks") or prediction.get("mask") or []
        for polygon in polygons:
            pts = np.asarray(polygon, dtype=np.float32)
            if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
                continue
            pts = np.round(pts).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, max(0, w - 1))
            pts[:, 1] = np.clip(pts[:, 1], 0, max(0, h - 1))
            cv2.fillPoly(mask, [pts], 255)
        return mask > 0

    def _roboflow_sam3_text_segment_image(
        self,
        image_rgb: np.ndarray,
        text_prompt: str,
        confidence_threshold: float,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        timeout_s: int = 600,
        return_debug: bool = False,
    ):
        if not self.roboflow_api_key:
            raise RuntimeError("ROBOFLOW_API_KEY is not configured.")

        h, w = image_rgb.shape[:2]
        query_boxes = boxes or [(0, 0, w, h)]
        url = f"{self.roboflow_api_url}/sam3/concept_segment"
        masks: List[np.ndarray] = []
        scores: List[float] = []
        boxes_xyxy: List[List[int]] = []
        debug_responses: List[Dict[str, Any]] = []
        raw_prediction_count = 0

        for x0, y0, x1, y1 in query_boxes:
            x0i = int(np.clip(x0, 0, w))
            y0i = int(np.clip(y0, 0, h))
            x1i = int(np.clip(x1, 0, w))
            y1i = int(np.clip(y1, 0, h))
            if x1i <= x0i or y1i <= y0i:
                continue

            crop = image_rgb[y0i:y1i, x0i:x1i]
            crop_b64 = base64.b64encode(cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))[1].tobytes()).decode("utf-8")
            payload = {
                "image": {"type": "base64", "value": crop_b64},
                "prompts": [{"type": "text", "text": text_prompt}],
                "output_prob_thresh": float(confidence_threshold),
                "format": "polygon",
                "model_id": self.roboflow_sam3_model_id,
            }
            response = requests.post(
                url,
                params={"api_key": self.roboflow_api_key},
                json=payload,
                timeout=timeout_s,
            )
            response.raise_for_status()
            result = response.json()
            prompt_results = result.get("prompt_results", [])
            raw_prediction_count += sum(len(item.get("predictions", [])) for item in prompt_results)
            debug_responses.append({
                "query_box_xyxy": [x0i, y0i, x1i, y1i],
                "crop_shape_hw": [int(crop.shape[0]), int(crop.shape[1])],
                "request": {
                    "prompts": payload.get("prompts", []),
                    "output_prob_thresh": float(payload.get("output_prob_thresh", confidence_threshold)),
                    "format": payload.get("format"),
                    "model_id": payload.get("model_id"),
                },
                "response": result,
                "response_preview": make_json_preview(result),
            })

            for prompt_result in prompt_results:
                for prediction in prompt_result.get("predictions", []):
                    score = float(prediction.get("confidence", 0.0))
                    if score < float(confidence_threshold):
                        continue
                    crop_mask = self._roboflow_prediction_to_mask(prediction, crop.shape[:2])
                    if not np.any(crop_mask):
                        continue
                    full_mask = np.zeros((h, w), dtype=bool)
                    full_mask[y0i:y1i, x0i:x1i] = crop_mask
                    masks.append(full_mask)
                    scores.append(score)
                    boxes_xyxy.append(list(map(int, bbox_xyxy_from_bool(full_mask))))

        debug_info = {
            "provider": "roboflow",
            "api_method": "sam3/concept_segment",
            "model_id": self.roboflow_sam3_model_id,
            "text_prompt": text_prompt,
            "confidence_threshold": float(confidence_threshold),
            "query_boxes": [[int(v) for v in box] for box in query_boxes],
            "raw_prediction_count": int(raw_prediction_count),
            "returned_mask_count": int(len(masks)),
            "responses": [
                {
                    "query_box_xyxy": item["query_box_xyxy"],
                    "crop_shape_hw": item["crop_shape_hw"],
                    "request": item["request"],
                    "response_preview": item["response_preview"],
                }
                for item in debug_responses
            ],
            "response_preview": make_json_preview({
                "provider": "roboflow",
                "api_method": "sam3/concept_segment",
                "text_prompt": text_prompt,
                "confidence_threshold": confidence_threshold,
                "responses": [item["response_preview"] for item in debug_responses],
            }),
            "raw_responses": debug_responses,
        }
        if return_debug:
            return masks, scores, boxes_xyxy, debug_info
        return masks, scores, boxes_xyxy

    def text_prompt_segment_image(
        self,
        image_rgb: np.ndarray,
        text_prompt: str,
        confidence_threshold: float,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        timeout_s: int = 600,
        model_size: str = "sam3",
        request_label: str = "Text-prompt segmentation",
        return_debug: bool = False,
    ):
        if self.roboflow_api_key:
            try:
                return self._roboflow_sam3_text_segment_image(
                    image_rgb=image_rgb,
                    text_prompt=text_prompt,
                    confidence_threshold=confidence_threshold,
                    boxes=boxes,
                    timeout_s=timeout_s,
                    return_debug=return_debug,
                )
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "unknown"
                detail = exc.response.text.strip() if exc.response is not None else ""
                raise RuntimeError(
                    f"{request_label} failed with HTTP {status}. {detail or 'No response body returned.'}"
                ) from exc
        try:
            out = self.segment_file(
                image_rgb=image_rgb,
                boxes=boxes,
                model_size=model_size,
                multimask_output=False,
                timeout_s=timeout_s,
                extra_params={
                    "text_prompt": text_prompt,
                    "confidence_threshold": confidence_threshold,
                },
                extra_form_fields={
                    "text_prompt": text_prompt,
                    "confidence_threshold": confidence_threshold,
                },
            )
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            detail = ""
            if exc.response is not None:
                try:
                    payload = exc.response.json()
                    detail = str(payload.get("detail") or "")
                except Exception:
                    detail = exc.response.text.strip()
            raise RuntimeError(
                f"{request_label} failed with HTTP {status}. "
                f"{detail or 'The server may not support /segment/file text prompts yet.'}"
            ) from exc
        masks, scores, parsed_boxes = parse_segment_file_response(out)
        debug_info = {
            "provider": "local",
            "api_method": "/segment/file",
            "model_id": model_size,
            "text_prompt": text_prompt,
            "confidence_threshold": float(confidence_threshold),
            "query_boxes": [[int(v) for v in box] for box in (boxes or [(0, 0, image_rgb.shape[1], image_rgb.shape[0])])],
            "raw_prediction_count": int(len(out.get("masks_base64") or out.get("masks") or [])),
            "returned_mask_count": int(len(masks)),
            "responses": [
                {
                    "query_box_xyxy": [int(v) for v in box],
                    "request": {
                        "text_prompt": text_prompt,
                        "confidence_threshold": float(confidence_threshold),
                        "model_size": model_size,
                    },
                    "response_preview": make_json_preview(out),
                }
                for box in (boxes or [(0, 0, image_rgb.shape[1], image_rgb.shape[0])])
            ],
            "response_preview": make_json_preview(out),
            "raw_responses": [
                {
                    "query_box_xyxy": [int(v) for v in box],
                    "request": {
                        "text_prompt": text_prompt,
                        "confidence_threshold": float(confidence_threshold),
                        "model_size": model_size,
                    },
                    "response": out,
                    "response_preview": make_json_preview(out),
                }
                for box in (boxes or [(0, 0, image_rgb.shape[1], image_rgb.shape[0])])
            ],
        }
        if return_debug:
            return masks, scores, parsed_boxes, debug_info
        return masks, scores, parsed_boxes

    def sam3_text_segment_image(
        self,
        image_rgb: np.ndarray,
        text_prompt: str,
        confidence_threshold: float,
        boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        timeout_s: int = 600,
        return_debug: bool = False,
    ):
        return self.text_prompt_segment_image(
            image_rgb=image_rgb,
            text_prompt=text_prompt,
            confidence_threshold=confidence_threshold,
            boxes=boxes,
            timeout_s=timeout_s,
            model_size="sam3",
            request_label="SAM3 text-prompt request",
            return_debug=return_debug,
        )


def decode_mask_item(mask_item) -> Optional[np.ndarray]:
    if mask_item is None:
        return None
    if isinstance(mask_item, np.ndarray):
        arr = mask_item
    elif isinstance(mask_item, list):
        arr = np.array(mask_item)
    elif isinstance(mask_item, dict):
        for key in ("mask_base64", "mask", "mask_b64"):
            if key in mask_item:
                return decode_mask_item(mask_item[key])
        return None
    elif isinstance(mask_item, str):
        try:
            data = base64.b64decode(mask_item)
            mimg = Image.open(io.BytesIO(data))
            arr = np.array(mimg)
        except Exception:
            return None
    else:
        return None

    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.ndim != 2:
        return None
    return arr > 0


def parse_segment_file_response(out: Dict) -> Tuple[List[np.ndarray], List[float], List[List[int]]]:
    raw_masks = out.get("masks_base64")
    if raw_masks is None:
        raw_masks = out.get("masks", [])
    if raw_masks is None:
        raw_masks = []

    masks: List[np.ndarray] = []
    for item in raw_masks:
        decoded = decode_mask_item(item)
        if decoded is not None:
            masks.append(decoded)

    scores_raw = out.get("scores", [1.0] * len(masks))
    scores = [float(s) for s in scores_raw]

    boxes_xyxy = out.get("boxes_xyxy", out.get("boxes", []))
    parsed_boxes: List[List[int]] = []
    for box in boxes_xyxy or []:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        parsed_boxes.append([int(v) for v in box])

    return masks, scores, parsed_boxes


def detector_names_from_mode(detector_mode: str) -> List[str]:
    mode = str(detector_mode or "sam2").strip().lower()
    if mode == "both":
        return ["sam2", "sam3"]
    if mode in {"sam2", "sam3"}:
        return [mode]
    raise ValueError(f"Unsupported detector_mode={detector_mode!r}. Expected sam2, sam3, or both.")


# =============================================================================
# ROS bag reading utilities (pure-Python rosbags — only usable when rosbags is installed)
# =============================================================================

def safe_to_bgr(msg) -> Optional[np.ndarray]:
    """Try common encodings. Returns BGR uint8 image or None.  Requires rosbags."""
    if not _HAS_ROSBAGS:
        raise RuntimeError("safe_to_bgr requires the 'rosbags' package.")
    for enc in ("bgr8", "bgra8", "rgb8"):
        try:
            img = message_to_cvimage(msg, enc)
            if enc == "rgb8":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif enc == "bgra8":
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)
            return img
        except Exception:
            pass
    return None


def camera_info_to_intrinsics(msg) -> Optional[Dict[str, float]]:
    K = getattr(msg, "K", None)
    if K is None:
        K = getattr(msg, "k", None)
    if K is None:
        return None

    K = np.asarray(K).reshape(-1)
    if K.size < 9:
        return None

    fx = float(K[0]); fy = float(K[4]); cx = float(K[2]); cy = float(K[5])
    width = int(getattr(msg, "width", 0) or 0)
    height = int(getattr(msg, "height", 0) or 0)
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": width, "height": height}


def resize_with_intrinsics(img: np.ndarray, intr: Optional[Dict], max_side: Optional[int]) -> Tuple[np.ndarray, Optional[Dict], float]:
    if max_side is None:
        return img, intr, 1.0
    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale >= 0.999:
        return img, intr, 1.0

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    img2 = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    intr2 = None
    if intr is not None:
        intr2 = dict(intr)
        intr2["fx"] *= scale
        intr2["fy"] *= scale
        intr2["cx"] *= scale
        intr2["cy"] *= scale
        intr2["width"] = new_w
        intr2["height"] = new_h

    return img2, intr2, scale


def read_synced_frames(
    bag_path: Path,
    rgb_topic: str,
    depth_topic: Optional[str],
    caminfo_topic: Optional[str],
    max_frames: int = 1,
    rgb_stride: int = 10,
    sync_slop_sec: float = 0.15,
    min_interval_sec: float = 0.0,
) -> List[Tuple[np.ndarray, Optional[np.ndarray], int, Optional[Dict]]]:
    """
    Returns list of (bgr, depth, t_ns, intr).
    When min_interval_sec > 0, keeps one frame every min_interval_sec of bag time.
    """
    if not _HAS_ROSBAGS:
        raise RuntimeError("read_synced_frames requires the 'rosbags' package. "
                           "Install it (pip install rosbags rosbags-image) or use --use-rosbag / ROS node mode.")
    frames: List[Tuple[np.ndarray, Optional[np.ndarray], int, Optional[Dict]]] = []

    with AnyReader([bag_path]) as reader:
        wanted = {rgb_topic}
        if depth_topic:
            wanted.add(depth_topic)
        if caminfo_topic:
            wanted.add(caminfo_topic)

        conns = [c for c in reader.connections if c.topic in wanted]
        if not conns:
            raise RuntimeError("No connections matched your topic names. Check --rgb-topic/--depth-topic/--caminfo-topic.")

        last_depth = None
        last_depth_t = None
        intr = None
        last_t_sec: Optional[float] = None
        rgb_seen = 0

        for conn, t, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)

            if caminfo_topic and conn.topic == caminfo_topic and intr is None:
                intr = camera_info_to_intrinsics(msg)

            if depth_topic and conn.topic == depth_topic:
                try:
                    last_depth = message_to_cvimage(msg)  # often float32
                    last_depth_t = t
                except Exception:
                    continue

            if conn.topic == rgb_topic:
                rgb_seen += 1
                t_sec = t / 1e9
                if min_interval_sec > 0:
                    if last_t_sec is not None and (t_sec - last_t_sec) < min_interval_sec:
                        continue
                    last_t_sec = t_sec
                else:
                    if (rgb_seen - 1) % max(1, rgb_stride) != 0:
                        continue

                bgr = safe_to_bgr(msg)
                if bgr is None:
                    continue

                if depth_topic:
                    if last_depth is None:
                        continue
                    if last_depth_t is None:
                        continue
                    if abs(t - last_depth_t) / 1e9 > sync_slop_sec:
                        continue
                    frames.append((bgr, last_depth, int(t), intr))
                else:
                    frames.append((bgr, None, int(t), intr))

                if len(frames) >= max_frames:
                    break

    return frames


# =============================================================================
# ROS1 rosbag reading utilities (mirrors cube_detector_offline_bag_once.py)
# =============================================================================

def read_synced_frames_rosbag(
    bag_path: Path,
    rgb_topic: str,
    depth_topic: Optional[str],
    caminfo_topic: Optional[str],
    max_frames: int = 1,
    rgb_stride: int = 10,
    sync_slop_sec: float = 0.15,
    min_interval_sec: float = 0.0,
) -> List[Tuple[np.ndarray, Optional[np.ndarray], int, Optional[Dict]]]:
    """
    Read synced (bgr, depth, t_ns, intrinsics) frames using native ROS1
    rosbag + CvBridge.

    When min_interval_sec > 0, keeps one frame every min_interval_sec of bag time
    (so we step through the bag in wall-clock time, not same frames). Otherwise
    uses rgb_stride (every Nth frame).
    """
    if not _HAS_ROS:
        raise RuntimeError("ROS1 rosbag reader requires rospy + rosbag + cv_bridge. "
                           "Install them or use --use-rosbags for the pure-Python reader.")

    bridge = CvBridgeROS()
    bag = rosbag_ros1.Bag(str(bag_path), "r")

    # --- Collect all messages by topic (same pattern as offline detector) ---
    rgb_msgs = [(t, msg) for _, msg, t in bag.read_messages(topics=[rgb_topic])]

    depth_msgs = []
    if depth_topic:
        depth_msgs = [(t, msg) for _, msg, t in bag.read_messages(topics=[depth_topic])]

    # Camera intrinsics — grab the first CameraInfo we see
    intr: Optional[Dict[str, float]] = None
    if caminfo_topic:
        for _, msg, _ in bag.read_messages(topics=[caminfo_topic]):
            K = msg.K  # 3x3 row-major
            intr = {
                "fx": float(K[0]), "fy": float(K[4]),
                "cx": float(K[2]), "cy": float(K[5]),
                "width": int(msg.width), "height": int(msg.height),
            }
            break  # only need one

    if not rgb_msgs:
        bag.close()
        raise RuntimeError(f"No RGB messages found on topic '{rgb_topic}' in bag.")

    # --- Build synced frames list ---
    frames: List[Tuple[np.ndarray, Optional[np.ndarray], int, Optional[Dict]]] = []

    # Pre-compute depth timestamps for fast nearest-neighbour lookup
    depth_times = np.array([t.to_sec() for (t, _) in depth_msgs], dtype=np.float64) \
        if depth_msgs else np.array([], dtype=np.float64)

    last_t_sec: Optional[float] = None
    rgb_seen = 0
    for t_rgb, rgb_msg in rgb_msgs:
        rgb_seen += 1
        t_sec = t_rgb.to_sec()
        # Time-based: keep one frame every min_interval_sec through the bag
        if min_interval_sec > 0:
            if last_t_sec is not None and (t_sec - last_t_sec) < min_interval_sec:
                continue
            last_t_sec = t_sec
        else:
            # Stride-based: every Nth frame
            if (rgb_seen - 1) % max(1, rgb_stride) != 0:
                continue

        # Decode RGB → BGR (CvBridge handles encoding automatically)
        try:
            bgr = bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        except Exception:
            try:
                bgr = bridge.imgmsg_to_cv2(rgb_msg, "passthrough")
                if len(bgr.shape) == 2:
                    continue  # grayscale, skip
                if bgr.shape[2] == 4:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
            except Exception:
                continue

        # Find nearest depth within sync slop (same logic as offline detector)
        depth = None
        if depth_topic and depth_times.size > 0:
            idx = int(np.argmin(np.abs(depth_times - t_rgb.to_sec())))
            if abs(depth_times[idx] - t_rgb.to_sec()) <= sync_slop_sec:
                try:
                    depth = bridge.imgmsg_to_cv2(depth_msgs[idx][1], "passthrough")
                except Exception:
                    depth = None

        t_ns = int(t_rgb.to_nsec())
        frames.append((bgr, depth, t_ns, intr))

        if len(frames) >= max_frames:
            break

    bag.close()
    return frames


# =============================================================================
# Mask utilities (same spirit as your notebook)
# =============================================================================

def _bbox_xywh_from_mask(mask_bool: np.ndarray) -> List[int]:
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    x0, x1 = int(xs.min()), int(xs.max() + 1)
    y0, y1 = int(ys.min()), int(ys.max() + 1)
    return [x0, y0, x1 - x0, y1 - y0]


def ann_bbox_xyxy(ann: Dict, H: int, W: int) -> Tuple[int, int, int, int]:
    bb = ann.get("bbox", None)
    if bb is not None and len(bb) == 4:
        x, y, w, h = bb
        x0 = int(max(0, x)); y0 = int(max(0, y))
        x1 = int(min(W, x + w)); y1 = int(min(H, y + h))
        return x0, y0, x1, y1

    m = ann["segmentation"]
    ys, xs = np.where(m)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def bbox_from_mask(mask_u8: np.ndarray, pad: int = 25) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return (0, 0, mask_u8.shape[1], mask_u8.shape[0])

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    H, W = mask_u8.shape

    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(W, x1 + 1 + pad)
    y1 = min(H, y1 + 1 + pad)
    return (x0, y0, x1, y1)


def keep_component_containing(mask_u8: np.ndarray, seed_xy: Tuple[int, int]) -> np.ndarray:
    H, W = mask_u8.shape
    sx, sy = seed_xy
    sx = int(np.clip(sx, 0, W - 1))
    sy = int(np.clip(sy, 0, H - 1))

    num, labels = cv2.connectedComponents((mask_u8 > 0).astype(np.uint8), connectivity=8)
    lab = labels[sy, sx]
    if lab != 0:
        return (labels == lab).astype(np.uint8) * 255

    num, labels, stats, _ = cv2.connectedComponentsWithStats((mask_u8 > 0).astype(np.uint8), 8)
    if num <= 1:
        return mask_u8
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best).astype(np.uint8) * 255


def fill_holes_external(mask_u8: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask_u8)
    if cnts:
        cv2.drawContours(out, cnts, -1, 255, thickness=-1)
    return out


def fill_internal_holes(mask_u8: np.ndarray) -> np.ndarray:
    """
    True hole filling: fills only internal holes, not the whole external contour.

    IMPORTANT:
    - Keep your existing fill_holes_external() for table footprint creation.
    - Use THIS function for cube-instance cleanup.
    """
    m = ((mask_u8 > 0).astype(np.uint8) * 255)
    if m.max() == 0:
        return m

    h, w = m.shape
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)

    flood = flood[1:-1, 1:-1]
    holes = cv2.bitwise_not(flood)
    return cv2.bitwise_or(m, holes)


def mask_shape_stats(mask_bool: np.ndarray) -> Dict[str, float]:
    m = (mask_bool.astype(np.uint8) * 255)
    area = int((m > 0).sum())
    if area == 0:
        return {
            "area": 0.0,
            "bbox_area": 0.0,
            "extent": 0.0,
            "spiky_ratio": 0.0,
            "aspect": 0.0,
        }

    ys, xs = np.where(m > 0)
    x0, x1 = int(xs.min()), int(xs.max() + 1)
    y0, y1 = int(ys.min()), int(ys.max() + 1)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    bbox_area = float(bw * bh)
    extent = float(area) / float(max(1.0, bbox_area))
    aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))

    cnts, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perim = float(sum(cv2.arcLength(c, True) for c in cnts))
    spiky_ratio = (perim * perim) / float(max(1, area))

    return {
        "area": float(area),
        "bbox_area": float(bbox_area),
        "extent": float(extent),
        "spiky_ratio": float(spiky_ratio),
        "aspect": float(aspect),
    }


def largest_component_bool(mask_bool: np.ndarray) -> np.ndarray:
    m = (mask_bool.astype(np.uint8) > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if num <= 1:
        return mask_bool.astype(bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best)


def split_component_by_erosion(
    mask_bool: np.ndarray,
    min_instance_area: int,
    erode_iters: int = 1,
) -> List[np.ndarray]:
    """
    Break thin bridges without throwing away all but the largest object.
    This is safer than the old strip_thin_protrusions() when two cubes are
    connected by a thin tape/noise bridge.
    """
    m = (mask_bool.astype(np.uint8) * 255)
    if m.max() == 0:
        return []

    k3 = np.ones((3, 3), np.uint8)
    er = cv2.erode(m, k3, iterations=erode_iters)

    num, labels, stats, _ = cv2.connectedComponentsWithStats((er > 0).astype(np.uint8), 8)
    if num <= 1:
        return [mask_bool.astype(bool)]

    out: List[np.ndarray] = []
    tiny_cut = max(4, int(min_instance_area // 4))

    for lab in range(1, num):
        if int(stats[lab, cv2.CC_STAT_AREA]) < tiny_cut:
            continue
        part = (labels == lab).astype(np.uint8) * 255
        part = cv2.dilate(part, k3, iterations=erode_iters)
        part = cv2.bitwise_and(part, m)
        part_bool = (part > 0)
        if int(part_bool.sum()) >= int(min_instance_area):
            out.append(part_bool)

    return out if out else [mask_bool.astype(bool)]


def oriented_mask_metrics(mask_bool: np.ndarray) -> Dict[str, float]:
    ys, xs = np.where(mask_bool)
    area = int(len(xs))
    if area == 0:
        return {
            "area": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "axis_ratio": 0.0,
        }

    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    if pts.shape[0] >= 5:
        _, (rw, rh), _ = cv2.minAreaRect(pts)
        major = float(max(rw, rh))
        minor = float(max(1e-6, min(rw, rh)))
    else:
        x0, y0, x1, y1 = bbox_xyxy_from_bool(mask_bool)
        major = float(max(x1 - x0, y1 - y0))
        minor = float(max(1, min(x1 - x0, y1 - y0)))

    return {
        "area": float(area),
        "major_axis": major,
        "minor_axis": minor,
        "axis_ratio": float(major / max(1e-6, minor)),
    }


def single_cube_reference_metrics(
    instances: List[np.ndarray],
    min_instance_area: int,
) -> Dict[str, float]:
    metrics = [
        oriented_mask_metrics(inst)
        for inst in instances
        if int(inst.sum()) >= int(min_instance_area)
    ]
    if not metrics:
        anchor = float(max(1, min_instance_area))
        return {
            "area": anchor,
            "major_axis": anchor,
        }

    compact = [item for item in metrics if item["axis_ratio"] <= 1.25]
    ref = compact if len(compact) >= 2 else metrics
    return {
        "area": float(np.median([item["area"] for item in ref])),
        "major_axis": float(np.median([item["major_axis"] for item in ref])),
    }


def should_split_oversized_mask(
    mask_bool: np.ndarray,
    ref_area: float,
    ref_major_axis: float,
    min_instance_area: int,
) -> bool:
    metrics = oriented_mask_metrics(mask_bool)
    if metrics["area"] < float(max(2 * min_instance_area, 1)):
        return False
    if metrics["axis_ratio"] < 1.30:
        return False
    if metrics["area"] < 1.25 * float(max(1.0, ref_area)):
        return False
    if metrics["major_axis"] < 1.18 * float(max(1.0, ref_major_axis)):
        return False
    return True


def split_component_by_principal_axis(
    mask_bool: np.ndarray,
    min_instance_area: int,
) -> List[np.ndarray]:
    m = (mask_bool.astype(np.uint8) * 255)
    if m.max() == 0 or int(mask_bool.sum()) < int(2 * min_instance_area):
        return [mask_bool.astype(bool)]

    ys, xs = np.where(mask_bool)
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    if pts.shape[0] < int(2 * min_instance_area):
        return [mask_bool.astype(bool)]

    mu = np.mean(pts, axis=0)
    X = pts - mu
    cov = (X.T @ X) / max(1, X.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    s = (pts - mu) @ axis

    min_side_area = max(int(min_instance_area), int(0.35 * mask_bool.sum()))
    quantiles = np.linspace(0.35, 0.65, 13)
    thresholds = np.unique(np.quantile(s, quantiles))
    k3 = np.ones((3, 3), np.uint8)
    best_parts: Optional[List[np.ndarray]] = None
    best_score = -1.0

    for thr in thresholds:
        splits = [s <= thr, s > thr]
        parts: List[np.ndarray] = []
        areas: List[int] = []

        valid = True
        for keep in splits:
            if int(np.count_nonzero(keep)) < min_side_area:
                valid = False
                break

            part = np.zeros_like(m)
            part[ys[keep], xs[keep]] = 255
            part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, k3, iterations=1)
            part = cv2.bitwise_and(part, m)
            part_bool = largest_component_bool(part > 0)
            part_u8 = fill_internal_holes((part_bool.astype(np.uint8) * 255))
            part_bool = (part_u8 > 0)
            area = int(part_bool.sum())
            if area < int(min_instance_area):
                valid = False
                break

            parts.append(part_bool)
            areas.append(area)

        if not valid or len(parts) != 2:
            continue

        union_area = int(np.logical_or(parts[0], parts[1]).sum())
        coverage = float(union_area) / float(max(1, mask_bool.sum()))
        if coverage < 0.96:
            continue

        balance = float(min(areas)) / float(max(1, max(areas)))
        compactness = float(np.mean([
            1.0 / max(1.0, oriented_mask_metrics(part)["axis_ratio"])
            for part in parts
        ]))
        score = balance + 0.15 * compactness
        if score > best_score:
            best_score = score
            best_parts = parts

    return best_parts if best_parts is not None else [mask_bool.astype(bool)]


def split_oversized_mask(
    mask_bool: np.ndarray,
    ref_area: float,
    ref_major_axis: float,
    min_instance_area: int,
    max_depth: int = 2,
) -> List[np.ndarray]:
    queue: List[Tuple[np.ndarray, int]] = [(mask_bool.astype(bool), 0)]
    out: List[np.ndarray] = []

    while queue:
        current, depth = queue.pop(0)
        if depth >= max_depth or not should_split_oversized_mask(
            current,
            ref_area=ref_area,
            ref_major_axis=ref_major_axis,
            min_instance_area=min_instance_area,
        ):
            out.append(current)
            continue

        parts = split_component_by_principal_axis(
            current,
            min_instance_area=min_instance_area,
        )
        if len(parts) <= 1:
            out.append(current)
            continue

        for part in parts:
            queue.append((part, depth + 1))

    return out


def depth_trim_and_filter_proposal(
    mask_bool: np.ndarray,
    region_bool: np.ndarray,
    height_m: Optional[np.ndarray],
    valid_depth: Optional[np.ndarray],
    pixel_keep_m: float = 0.003,
    accept_q70_m: float = 0.006,
    accept_frac_above: float = 0.18,
    min_valid_depth_px: int = 25,
    min_area_after_trim: int = 40,
) -> Tuple[np.ndarray, bool, Dict[str, float]]:
    """
    IMPORTANT FIX:
    Use depth as a PROPOSAL FILTER first, and only then as a pixel trimmer.

    Why your previous version became bad:
    - it directly intersected every proposal with above_mask;
    - a huge bad SAM proposal over the table then turned into random noisy fragments;
    - those fragments were added to union.

    Here we first ask:
      'Does this proposal actually look like something above the table?'
    Only if yes, we trim low-height pixels.
    """
    m = (mask_bool & region_bool)
    stats = {
        "valid_px": 0.0,
        "q50": 0.0,
        "q70": 0.0,
        "q85": 0.0,
        "frac_above": 0.0,
    }

    if height_m is None or valid_depth is None:
        return m, True, stats

    vd = m & valid_depth & np.isfinite(height_m)
    n_valid = int(vd.sum())
    stats["valid_px"] = float(n_valid)

    if n_valid < int(min_valid_depth_px):
        # Sparse depth: keep the mask, but do NOT create random fragments from depth noise.
        return m, True, stats

    h = height_m[vd]
    q50 = float(np.percentile(h, 50))
    q70 = float(np.percentile(h, 70))
    q85 = float(np.percentile(h, 85))
    frac_above = float(np.mean(h > float(pixel_keep_m)))

    stats.update({
        "q50": q50,
        "q70": q70,
        "q85": q85,
        "frac_above": frac_above,
    })

    # Proposal-level acceptance:
    # - whole-table / tape masks usually fail because most pixels lie at table height.
    # - real cube proposals pass because a meaningful fraction sits above the table.
    if q70 < float(accept_q70_m) or frac_above < float(accept_frac_above):
        return np.zeros_like(m, dtype=bool), False, stats

    # Only after proposal acceptance do a gentle pixel trim.
    trimmed = m & (~valid_depth | (height_m > float(pixel_keep_m)))
    trimmed = largest_component_bool(trimmed)

    if int(trimmed.sum()) < int(min_area_after_trim):
        return np.zeros_like(m, dtype=bool), False, stats

    return trimmed, True, stats


def extract_instances_from_union(
    union_u8: np.ndarray,
    min_instance_area: int,
) -> List[np.ndarray]:
    """
    Get instance masks from union via connected components. No watershed;
    preserves full union blobs so combined masks match union.
    Returns list of boolean masks (one per component above min_instance_area).
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats((union_u8 > 0).astype(np.uint8), 8)
    instances: List[np.ndarray] = []
    for label in range(1, num):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_instance_area:
            continue
        inst = (labels == label).astype(bool)
        instances.append(inst)
    return instances


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    uni = np.logical_or(a, b).sum()
    return float(inter) / float(uni) if uni > 0 else 0.0


def _pick_darkest_negatives(
    ys: np.ndarray,
    xs: np.ndarray,
    L_channel: np.ndarray,
    n_neg: int,
) -> List[Tuple[int, int, int]]:
    """
    From candidate (y,x) indices, pick up to n_neg darkest pixels by LAB L (tape is dark).
    Deterministic: ties broken by (y, x) lexicographic.
    """
    if len(xs) == 0 or n_neg <= 0:
        return []
    L_vals = L_channel[ys, xs]
    # argsort: darkest first (low L), then y, then x
    order = np.lexsort((xs, ys, L_vals))
    k = min(int(n_neg), len(order))
    sel = order[:k]
    return [(int(xs[j]), int(ys[j]), 0) for j in sel]


def strip_thin_protrusions(mask_bool: np.ndarray, iters: int = 2) -> np.ndarray:
    """
    Remove thin appendages (e.g. tape) from a mask by keeping only the largest
    connected component after erosion, then dilating back and intersecting with original.
    Deterministic; helps prevent tape from being merged into cube masks.
    """
    m = (mask_bool.astype(np.uint8) * 255)
    k = np.ones((3, 3), np.uint8)

    er = cv2.erode(m, k, iterations=iters)
    num, labels, stats, _ = cv2.connectedComponentsWithStats((er > 0).astype(np.uint8), 8)
    if num <= 1:
        return mask_bool

    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    core = (labels == best).astype(np.uint8) * 255

    di = cv2.dilate(core, k, iterations=iters)
    cleaned = (di > 0) & (m.astype(bool))
    return cleaned


def fit_inv_depth_plane(
    depth_roi: np.ndarray,
    table_mask_roi: np.ndarray,
    outlier_frac: float = 0.10,
) -> Optional[Tuple[float, float, float]]:
    """
    Fit plane model inv_z = a*x + b*y + c from table pixels with valid depth.
    Returns (a, b, c) or None. Depth in meters (if median > 10, assumes mm and scales).
    """
    if depth_roi.ndim > 2:
        depth_roi = np.squeeze(depth_roi)
    table_flat = (table_mask_roi > 0) if table_mask_roi.dtype != bool else table_mask_roi
    valid = np.isfinite(depth_roi) & (depth_roi > 0) & table_flat
    ys, xs = np.where(valid)
    if len(xs) < 10:
        return None
    z = np.asarray(depth_roi[valid], dtype=np.float64)
    if np.median(z) > 10:
        z = z / 1000.0  # mm -> m
    inv_z = 1.0 / z
    X = np.column_stack([xs, ys, np.ones_like(xs)])
    coeffs, res, rk, _ = np.linalg.lstsq(X, inv_z, rcond=None)
    if len(res) == 0 or rk < 3:
        return None
    a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    # Robustify: drop top outlier_frac residuals, refit
    pred_inv = X @ coeffs
    resid = np.abs(pred_inv - inv_z)
    keep = resid <= np.percentile(resid, 100.0 - outlier_frac * 100)
    if keep.sum() < 10:
        return (a, b, c)
    X2, inv_z2 = X[keep], inv_z[keep]
    coeffs2, _, rk2, _ = np.linalg.lstsq(X2, inv_z2, rcond=None)
    if len(coeffs2) >= 3 and rk2 >= 3:
        return (float(coeffs2[0]), float(coeffs2[1]), float(coeffs2[2]))
    return (a, b, c)


def cleanup_instance(
    inst_bool: np.ndarray,
    rgb_roi: np.ndarray,
    region_bool: np.ndarray,
    depth_roi: Optional[np.ndarray] = None,
    above_mask: Optional[np.ndarray] = None,
    L_dark_thresh: float = 55.0,
) -> np.ndarray:
    """
    Safer cleanup than the old version.

    Key changes:
    1) DO NOT use fill_holes_external() here. That function fills the whole
       external contour and can turn a squiggle into a giant blob.
    2) DO NOT use strip_thin_protrusions() here. It keeps only the largest
       eroded core, which can throw away one of two close cubes.
    3) Apply only light cleanup; use second-pass splitting afterwards.
    """
    k3 = np.ones((3, 3), np.uint8)

    inst = (inst_bool.astype(bool) & region_bool)
    if int(inst.sum()) == 0:
        return inst

    # A) Trim pixels that have valid depth and are definitely not above the table.
    if above_mask is not None and depth_roi is not None and above_mask.shape == inst.shape:
        valid = np.isfinite(depth_roi) & (depth_roi > 0)
        inst = inst & (~valid | above_mask)

    if int(inst.sum()) == 0:
        return inst

    # B) Remove very-dark border pixels only.
    lab = cv2.cvtColor(rgb_roi, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0].astype(np.float32)
    inst_u8 = (inst.astype(np.uint8) * 255)
    core = (cv2.erode(inst_u8, k3, iterations=1) > 0)
    border = inst & (~core)
    inst = inst & (~border | (L >= L_dark_thresh))

    # C) Break 1-pixel bridges gently.
    inst_u8 = (inst.astype(np.uint8) * 255)
    inst_u8 = cv2.morphologyEx(inst_u8, cv2.MORPH_OPEN, k3, iterations=1)

    # D) Fill only true internal holes, then a light close.
    inst_u8 = fill_internal_holes(inst_u8)
    inst_u8 = cv2.morphologyEx(inst_u8, cv2.MORPH_CLOSE, k3, iterations=1)

    return (inst_u8 > 0) & region_bool


def bbox_xyxy_from_bool(mask_bool: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def _save_neg_points_vis(
    path: Path,
    rgb_roi: np.ndarray,
    pos: Tuple[int, int, int],
    neg_pts: List[Tuple[int, int, int]],
) -> None:
    """Draw positive (green) and negative (red) points on ROI for debug."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vis = rgb_roi.copy()
    r = 4
    px, py, _ = pos
    if 0 <= py < vis.shape[0] and 0 <= px < vis.shape[1]:
        cv2.circle(vis, (px, py), r, (0, 255, 0), 2)  # green = positive
    for (nx, ny, _) in neg_pts:
        if 0 <= ny < vis.shape[0] and 0 <= nx < vis.shape[1]:
            cv2.circle(vis, (nx, ny), r, (255, 0, 0), 2)  # red = negative (BGR)
    cv2.imwrite(str(path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def save_mask_png(path: Path, mask_bool_or_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask_bool_or_u8.dtype == bool:
        out = (mask_bool_or_u8.astype(np.uint8) * 255)
    else:
        out = mask_bool_or_u8
        if out.max() <= 1:
            out = (out.astype(np.uint8) * 255)
        else:
            out = out.astype(np.uint8)
    cv2.imwrite(str(path), out)


def _get_cube_colors(n: int, seed: int = 123) -> List[Tuple[int, int, int]]:
    """Deterministic distinct RGB colors for up to n cubes (for overlay and combined mask)."""
    rng = np.random.default_rng(seed)
    colors = []
    for _ in range(n):
        # Avoid too dark or too similar to gray
        r, g, b = rng.integers(60, 255, size=(3,), dtype=np.uint8)
        colors.append((int(r), int(g), int(b)))
    return colors


def save_overlay_png(path: Path, image_rgb: np.ndarray, masks_bool: List[np.ndarray], alpha: float = 0.35) -> None:
    """Simple overlay (deterministic colors per cube)."""
    colors = _get_cube_colors(len(masks_bool))
    overlay = image_rgb.copy()
    for m, col_rgb in zip(masks_bool, colors):
        if m is None:
            continue
        overlay[m] = col_rgb
    out = cv2.addWeighted(image_rgb, 1.0 - alpha, overlay, alpha, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))


def save_combined_mask_png(path: Path, masks_bool: List[np.ndarray], background_bgr: Tuple[int, int, int] = (40, 40, 40)) -> None:
    """
    Save a single image with all cube masks colored by instance (one color per cube).
    No RGB underneath — just the combined mask for quick visual check of segmentation.
    """
    if not masks_bool:
        return
    H, W = masks_bool[0].shape[:2]
    out_bgr = np.full((H, W, 3), background_bgr, dtype=np.uint8)
    colors_rgb = _get_cube_colors(len(masks_bool))
    for m, col_rgb in zip(masks_bool, colors_rgb):
        if m is None:
            continue
        out_bgr[m] = (col_rgb[2], col_rgb[1], col_rgb[0])  # RGB -> BGR for cv2.imwrite
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out_bgr)


def save_face_methods_debug_panel(path: Path, image_rgb: np.ndarray, masks_bool: List[np.ndarray]) -> None:
    if image_rgb is None or not masks_bool:
        return

    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    canny_vis = image_rgb.copy()
    sobel_vis = image_rgb.copy()
    hough_vis = image_rgb.copy()
    lsd_vis = image_rgb.copy()
    corners_vis = image_rgb.copy()
    quad_vis = image_rgb.copy()
    lsd = cv2.createLineSegmentDetector(0) if hasattr(cv2, "createLineSegmentDetector") else None

    for mask in masks_bool:
        if mask is None or int(mask.sum()) < 40:
            continue
        ys, xs = np.where(mask)
        if xs.size == 0 or ys.size == 0:
            continue
        pad = 4
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + 1 + pad)
        y1 = min(h, int(ys.max()) + 1 + pad)

        roi_gray = gray[y0:y1, x0:x1]
        roi_blur = cv2.GaussianBlur(roi_gray, (3, 3), 0)
        mask_roi = mask[y0:y1, x0:x1].astype(np.uint8) * 255

        canny = cv2.Canny(roi_blur, 50, 130)
        canny = cv2.bitwise_and(canny, mask_roi)
        canny_vis[y0:y1, x0:x1][canny > 0] = (255, 90, 90)

        sobel_x = cv2.Sobel(roi_blur, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(roi_blur, cv2.CV_32F, 0, 1, ksize=3)
        sobel_mag = cv2.magnitude(sobel_x, sobel_y)
        sobel_mag = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        sobel_edges = (sobel_mag > 60) & (mask_roi > 0)
        sobel_vis[y0:y1, x0:x1][sobel_edges] = (90, 255, 90)

        min_line_length = max(12, int(0.12 * max(roi_gray.shape[:2])))
        hough_lines = cv2.HoughLinesP(canny, 1, np.pi / 180.0, threshold=18, minLineLength=min_line_length, maxLineGap=6)
        if hough_lines is not None:
            for line in hough_lines[:40]:
                x_a, y_a, x_b, y_b = [int(v) for v in line[0]]
                cv2.line(hough_vis, (x0 + x_a, y0 + y_a), (x0 + x_b, y0 + y_b), (255, 220, 80), 2, cv2.LINE_AA)

        if lsd is not None:
            detected = lsd.detect(roi_blur)[0]
            if detected is not None:
                for line in detected[:60]:
                    x_a, y_a, x_b, y_b = [int(round(v)) for v in line[0]]
                    mx = int(round((x_a + x_b) * 0.5))
                    my = int(round((y_a + y_b) * 0.5))
                    if 0 <= my < mask_roi.shape[0] and 0 <= mx < mask_roi.shape[1] and mask_roi[my, mx] > 0:
                        cv2.line(lsd_vis, (x0 + x_a, y0 + y_a), (x0 + x_b, y0 + y_b), (255, 150, 40), 2, cv2.LINE_AA)

        corners = cv2.goodFeaturesToTrack(
            roi_blur,
            maxCorners=24,
            qualityLevel=0.04,
            minDistance=6,
            mask=mask_roi,
        )
        if corners is not None:
            for corner in corners:
                cx, cy = [int(round(v)) for v in corner[0]]
                cv2.circle(corners_vis, (x0 + cx, y0 + cy), 3, (255, 90, 255), -1, cv2.LINE_AA)

        contours, _ = cv2.findContours(canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        quad_count = 0
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            area = float(cv2.contourArea(contour))
            if area < 50.0:
                continue
            peri = float(cv2.arcLength(contour, True))
            if peri < 20.0:
                continue
            approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            pts = approx.reshape(-1, 2) + np.array([x0, y0], dtype=np.int32)
            cv2.polylines(quad_vis, [pts.astype(np.int32)], True, (80, 220, 255), 2, cv2.LINE_AA)
            quad_count += 1
            if quad_count >= 3:
                break
        if quad_count == 0:
            contours_mask, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours_mask:
                rect = cv2.boxPoints(cv2.minAreaRect(max(contours_mask, key=cv2.contourArea)))
                rect = rect.astype(np.int32) + np.array([x0, y0], dtype=np.int32)
                cv2.polylines(quad_vis, [rect], True, (80, 220, 255), 2, cv2.LINE_AA)

        contours_mask, _ = cv2.findContours(mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for canvas in (canny_vis, sobel_vis, hough_vis, lsd_vis, corners_vis, quad_vis):
            cv2.drawContours(canvas, [cnt + np.array([[[x0, y0]]], dtype=np.int32) for cnt in contours_mask], -1, (30, 200, 255), 1, cv2.LINE_AA)

    tiles = [
        ("Canny edges", canny_vis),
        ("Sobel edges", sobel_vis),
        ("Hough lines", hough_vis),
        ("LSD lines", lsd_vis),
        ("Corners", corners_vis),
        ("Quadrilateral fit", quad_vis),
    ]
    panel = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
    for idx, (title, tile_rgb) in enumerate(tiles):
        row = idx // 3
        col = idx % 3
        y0 = row * h
        x0 = col * w
        panel[y0:y0 + h, x0:x0 + w] = tile_rgb
        cv2.putText(panel, title, (x0 + 14, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 245, 230), 2, cv2.LINE_AA)
        cv2.putText(panel, title, (x0 + 14, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 1, cv2.LINE_AA)

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def save_json_artifact(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def make_json_preview(value: Any, max_depth: int = 4, max_items: int = 6, max_string: int = 180) -> Any:
    if max_depth <= 0:
        return "<truncated>"
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        items = list(value.items())
        for idx, (key, item) in enumerate(items):
            if idx >= max_items:
                out["..."] = f"{len(items) - max_items} more key(s)"
                break
            out[str(key)] = make_json_preview(item, max_depth=max_depth - 1, max_items=max_items, max_string=max_string)
        return out
    if isinstance(value, (list, tuple)):
        out_list = [
            make_json_preview(item, max_depth=max_depth - 1, max_items=max_items, max_string=max_string)
            for item in list(value)[:max_items]
        ]
        if len(value) > max_items:
            out_list.append(f"... {len(value) - max_items} more item(s)")
        return out_list
    if isinstance(value, str):
        if len(value) > max_string:
            return value[:max_string] + f"... <{len(value) - max_string} more chars>"
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)


def slugify_token(value: str, max_len: int = 24) -> str:
    raw = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value))
    while "__" in raw:
        raw = raw.replace("__", "_")
    raw = raw.strip("_")
    if not raw:
        raw = "probe"
    return raw[:max_len]


def normalize_sam3_debug_modes(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = [item.strip().lower() for item in value.replace("\n", ",").split(",")]
    elif isinstance(value, (list, tuple, set)):
        raw_items = [str(item).strip().lower() for item in value]
    else:
        raw_items = [str(value).strip().lower()]

    modes: List[str] = []
    for item in raw_items:
        if not item or item in {"off", "none"}:
            continue
        if item == "both":
            for mode in ("roi", "full_image"):
                if mode not in modes:
                    modes.append(mode)
            continue
        if item in {"roi", "full_image"} and item not in modes:
            modes.append(item)
    return modes


def _build_detector_context(
    image_rgb: np.ndarray,
    calib: "TableCalib",
    depth_roi: Optional[np.ndarray] = None,
    use_depth_gating: bool = False,
    debug_prefix: Optional[Path] = None,
) -> Optional[Dict[str, object]]:
    H, W = image_rgb.shape[:2]
    if (H, W) != calib.image_hw:
        raise RuntimeError(
            f"Calibration image size {calib.image_hw} != current frame {(H, W)}. "
            "Keep resize settings / camera resolution consistent."
        )

    x0, y0, x1, y1 = calib.keep_bbox
    x0 = int(np.clip(x0, 0, W))
    x1 = int(np.clip(x1, 0, W))
    y0 = int(np.clip(y0, 0, H))
    y1 = int(np.clip(y1, 0, H))
    if x1 <= x0 or y1 <= y0:
        return None

    rgb_roi = image_rgb[y0:y1, x0:x1].copy()
    table_footprint_roi = calib.table_footprint[y0:y1, x0:x1]
    region = (table_footprint_roi > 0)

    rgb_roi_focus = rgb_roi.copy()
    rgb_roi_focus[~region] = (255, 255, 255)
    Hr, Wr = rgb_roi_focus.shape[:2]

    above_mask: Optional[np.ndarray] = None
    height_m: Optional[np.ndarray] = None
    valid_depth: Optional[np.ndarray] = None

    if use_depth_gating and depth_roi is not None and depth_roi.shape[:2] == (Hr, Wr):
        table_roi = (calib.table_surface[y0:y1, x0:x1] > 0)
        above_mask, height_m, valid_depth = compute_above_table_mask(
            depth_roi=depth_roi,
            table_mask_roi=table_roi,
            pixel_height_m=0.004,
            erode_table_iters=1,
            open_iters=0,
        )
        if debug_prefix is not None and above_mask is not None:
            save_mask_png(
                debug_prefix.with_name(debug_prefix.name + "_above_mask.png"),
                (above_mask.astype(np.uint8) * 255),
            )

    return {
        "H": H,
        "W": W,
        "Hr": Hr,
        "Wr": Wr,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "rgb_roi_focus": rgb_roi_focus,
        "region": region,
        "above_mask": above_mask,
        "height_m": height_m,
        "valid_depth": valid_depth,
    }


def _save_box_debug_png(path: Path, image_rgb: np.ndarray, boxes_xyxy: List[List[int]]) -> None:
    if not boxes_xyxy:
        return
    vis = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    for idx, box in enumerate(boxes_xyxy):
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = [int(v) for v in box]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)
        cv2.putText(
            vis,
            str(idx),
            (x0, max(12, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), vis)


def _finalize_cube_masks_from_union(
    client: "SAM2Client",
    union: np.ndarray,
    rgb_roi_focus: np.ndarray,
    region: np.ndarray,
    calib: "TableCalib",
    x0: int,
    y0: int,
    H: int,
    W: int,
    refine_model_size: str,
    ws_fg_fraction: float = 0.38,
    min_instance_area: int = 60,
    box_pad: int = 8,
    n_neg: int = 8,
    refine_mode: str = "off",
    depth_roi: Optional[np.ndarray] = None,
    above_mask: Optional[np.ndarray] = None,
    debug_prefix: Optional[Path] = None,
    save_per_cube_images: bool = False,
) -> List[np.ndarray]:
    union = union.astype(np.uint8, copy=False)
    union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    union[~region] = 0

    if debug_prefix is not None:
        save_mask_png(debug_prefix.with_name(debug_prefix.name + "_union.png"), union)

    fg = (union > 0).astype(np.uint8)
    if int(fg.sum()) < 50:
        return []

    instances = extract_instances_from_union(union, min_instance_area)

    if debug_prefix is not None:
        dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
        dmax = float(dist.max())
        if dmax > 1e-6:
            _, sure_fg = cv2.threshold(dist, ws_fg_fraction * dmax, 255, 0)
            save_mask_png(
                debug_prefix.with_name(debug_prefix.name + "_sure_fg.png"),
                sure_fg.astype(np.uint8),
            )

        cc_label = np.zeros(union.shape[:2], dtype=np.uint16)
        for idx, inst in enumerate(instances):
            cc_label[inst] = idx + 1
        path_cc = debug_prefix.with_name(debug_prefix.name + "_cc_instances.png")
        path_cc.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path_cc), cc_label)

    if not instances:
        return []

    cube_masks_roi: List[np.ndarray] = []
    k3 = np.ones((3, 3), np.uint8)
    ref_metrics = single_cube_reference_metrics(instances, min_instance_area=min_instance_area)

    for i, inst in enumerate(instances):
        if int(inst.sum()) < int(min_instance_area):
            continue

        inst_before = inst.astype(bool)

        inst_after = cleanup_instance(
            inst_before,
            rgb_roi_focus,
            region,
            depth_roi=depth_roi,
            above_mask=above_mask,
        )

        if debug_prefix is not None:
            save_mask_png(debug_prefix.with_name(debug_prefix.name + f"_inst{i}_before.png"), inst_before)
            save_mask_png(debug_prefix.with_name(debug_prefix.name + f"_inst{i}_after.png"), inst_after)

        if int(inst_after.sum()) < int(min_instance_area):
            continue

        sub_instances = extract_instances_from_union(
            (inst_after.astype(np.uint8) * 255),
            min_instance_area=min_instance_area,
        )

        if len(sub_instances) == 1:
            sh = mask_shape_stats(sub_instances[0])
            if sh["spiky_ratio"] > 45.0 and sh["extent"] < 0.45:
                sub_instances = split_component_by_erosion(
                    sub_instances[0],
                    min_instance_area=min_instance_area,
                    erode_iters=1,
                )

        if len(sub_instances) == 1:
            sub_instances = split_oversized_mask(
                sub_instances[0],
                ref_area=ref_metrics["area"],
                ref_major_axis=ref_metrics["major_axis"],
                min_instance_area=min_instance_area,
            )

        for sub_inst in sub_instances:
            if int(sub_inst.sum()) < int(min_instance_area):
                continue

            if refine_mode != "safe":
                final_m = sub_inst
            else:
                x0i, y0i, x1i, y1i = bbox_xyxy_from_bool(sub_inst)
                if x1i <= x0i or y1i <= y0i:
                    final_m = sub_inst
                else:
                    w, h = x1i - x0i, y1i - y0i
                    pad = max(box_pad, int(0.35 * max(w, h)))
                    x0p = max(0, x0i - pad)
                    y0p = max(0, y0i - pad)
                    x1p = min(region.shape[1], x1i + pad)
                    y1p = min(region.shape[0], y1i + pad)
                    box = (x0p, y0p, x1p, y1p)

                    inst_u8 = (sub_inst.astype(np.uint8) * 255)
                    dtt = cv2.distanceTransform((inst_u8 > 0).astype(np.uint8), cv2.DIST_L2, 5)
                    py, px = np.unravel_index(int(np.argmax(dtt)), dtt.shape)
                    pos = (int(px), int(py), 1)

                    L_channel = cv2.cvtColor(rgb_roi_focus, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
                    off_union = (union == 0)
                    band = (cv2.dilate(inst_u8, k3, 1) > 0) & (~sub_inst) & region & off_union
                    neg_cand = band if band.sum() >= 10 else (region & (~sub_inst) & off_union)
                    ys, xs = np.where(neg_cand)
                    neg_pts = _pick_darkest_negatives(ys, xs, L_channel, n_neg)
                    pts = [pos] + neg_pts

                    masks, scores = client.segment_image(
                        image_rgb=rgb_roi_focus,
                        points=pts,
                        boxes=[box],
                        model_size=refine_model_size,
                        multimask_output=True,
                        timeout_s=300,
                    )

                    ref = (cv2.erode(inst_u8, k3, iterations=2) > 0)
                    ref_sum = float(ref.sum())
                    inst_sum = float(max(1, sub_inst.sum()))
                    SAFE_IOU_MIN = 0.85
                    SAFE_CORE_RECALL_MIN = 0.95
                    SAFE_AREA_RATIO_MIN, SAFE_AREA_RATIO_MAX = 0.85, 1.15

                    best_m = None
                    best_obj = -1.0
                    if masks and ref_sum > 0:
                        for j, m in enumerate(masks):
                            m2 = (m.astype(bool) & region)
                            iou_inst = mask_iou(m2, sub_inst)
                            if iou_inst < SAFE_IOU_MIN:
                                continue
                            cr = float((m2 & ref).sum()) / ref_sum
                            if cr < SAFE_CORE_RECALL_MIN:
                                continue
                            ar = float(m2.sum()) / inst_sum
                            if not (SAFE_AREA_RATIO_MIN <= ar <= SAFE_AREA_RATIO_MAX):
                                continue
                            sam_score = float(scores[j]) if j < len(scores) else 0.0
                            obj = 0.6 * sam_score + 0.4 * iou_inst
                            if obj > best_obj:
                                best_obj = obj
                                best_m = m2

                    final_m = best_m if best_m is not None else sub_inst

            if int(final_m.sum()) >= int(min_instance_area):
                if debug_prefix is not None and save_per_cube_images:
                    cube_idx = len(cube_masks_roi)
                    save_mask_png(debug_prefix.with_name(debug_prefix.name + f"_cube{cube_idx}_raw.png"), sub_inst)
                    save_mask_png(debug_prefix.with_name(debug_prefix.name + f"_cube{cube_idx}_final.png"), final_m)
                cube_masks_roi.append(final_m)

    cube_masks_full: List[np.ndarray] = []
    table_footprint_bool = (calib.table_footprint > 0)
    y1 = y0 + region.shape[0]
    x1 = x0 + region.shape[1]
    for mroi in cube_masks_roi:
        mfull = np.zeros((H, W), dtype=bool)
        mfull[y0:y1, x0:x1] = mroi
        mfull = mfull & table_footprint_bool
        cube_masks_full.append(mfull)

    return cube_masks_full


# =============================================================================
# Table calibration step (SAM2 auto masks)
# =============================================================================

@dataclass
class TableCalib:
    table_surface: np.ndarray   # uint8 0/255
    table_footprint: np.ndarray # uint8 0/255
    keep_mask: np.ndarray       # uint8 0/255
    keep_bbox: Tuple[int, int, int, int]
    image_hw: Tuple[int, int]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            table_surface=self.table_surface,
            table_footprint=self.table_footprint,
            keep_mask=self.keep_mask,
            keep_bbox=np.array(self.keep_bbox, dtype=np.int32),
            image_hw=np.array(self.image_hw, dtype=np.int32),
        )

    @staticmethod
    def load(path: Path) -> "TableCalib":
        cal = np.load(str(path))
        table_surface = cal["table_surface"]
        table_footprint = cal["table_footprint"]
        keep_mask = cal["keep_mask"]
        keep_bbox = tuple(cal["keep_bbox"].tolist())
        H0, W0 = cal["image_hw"].tolist()
        return TableCalib(
            table_surface=table_surface,
            table_footprint=table_footprint,
            keep_mask=keep_mask,
            keep_bbox=keep_bbox,
            image_hw=(int(H0), int(W0)),
        )


def normalize_calibration_mode(value: Optional[str]) -> str:
    mode = str(value or DEFAULT_CALIBRATION_MODE).strip().lower() or DEFAULT_CALIBRATION_MODE
    if mode not in ALLOWED_CALIBRATION_MODES:
        allowed = ", ".join(sorted(ALLOWED_CALIBRATION_MODES))
        raise ValueError(f"Unsupported calibration_mode={value!r}. Expected one of: {allowed}.")
    return mode


def _table_calibration_candidates_from_text_prompts(
    client: SAM2Client,
    image_rgb: np.ndarray,
    confidence_threshold: float = TABLE_CALIBRATION_TEXT_CONFIDENCE_THRESHOLD,
) -> List[Dict]:
    anns: List[Dict] = []
    for prompt in TABLE_CALIBRATION_TEXT_PROMPTS:
        try:
            masks, scores, boxes_xyxy = client.text_prompt_segment_image(
                image_rgb=image_rgb,
                text_prompt=prompt,
                confidence_threshold=confidence_threshold,
                boxes=None,
                timeout_s=600,
                model_size="sam3",
                request_label=f"Table calibration text-prompt request ({prompt})",
            )
        except RuntimeError as exc:
            print(f"[WARN] Table calibration prompt {prompt!r} failed: {exc}", file=sys.stderr)
            continue
        for idx, mask in enumerate(masks):
            mask_bool = mask.astype(bool)
            if not np.any(mask_bool):
                continue
            area = int(mask_bool.sum())
            if idx < len(boxes_xyxy) and len(boxes_xyxy[idx]) == 4:
                x0, y0, x1, y1 = [int(v) for v in boxes_xyxy[idx]]
                bbox = [x0, y0, max(0, x1 - x0), max(0, y1 - y0)]
            else:
                bbox = _bbox_xywh_from_mask(mask_bool)
            score = float(scores[idx]) if idx < len(scores) else 0.0
            anns.append({
                "segmentation": mask_bool,
                "area": area,
                "bbox": bbox,
                "stability_score": score,
                "predicted_iou": score,
                "source_prompt": prompt,
            })
    return anns


def compute_table_calibration(
    client: SAM2Client,
    image_rgb: np.ndarray,
    model_size: str,
    calibration_mode: str = DEFAULT_CALIBRATION_MODE,
    min_table_area_frac: float = 0.08,
    seed_x_frac: float = 0.55,
    seed_y_frac: float = 0.70,
    min_obj_area: int = 150,
    max_obj_area_frac: float = 0.25,
) -> TableCalib:
    H, W = image_rgb.shape[:2]
    calibration_mode = normalize_calibration_mode(calibration_mode)

    use_auto_masks = calibration_mode == "segment_auto"
    if calibration_mode == "auto":
        use_auto_masks = client.auto_segment_capabilities().get("supports_auto_segment", True)

    if use_auto_masks:
        client.ensure_auto_segment_available("Table calibration")
        anns = client.auto_segment_image(image_rgb, model_size=model_size)
    else:
        anns = _table_calibration_candidates_from_text_prompts(client=client, image_rgb=image_rgb)
    if not anns:
        if use_auto_masks:
            raise RuntimeError("SAM2 /segment/auto returned 0 masks. Check SAM2 server logs, model checkpoints, and URL.")
        # Roboflow text prompts can occasionally return zero table masks on hard frames.
        # Fall back to full-frame keep region so downstream SAM3 can still run.
        print(
            "[WARN] Table calibration text-prompt returned 0 masks; falling back to full-frame keep mask.",
            file=sys.stderr,
        )
        full = np.ones((H, W), dtype=np.uint8) * 255
        return TableCalib(
            table_surface=full.copy(),
            table_footprint=full.copy(),
            keep_mask=full.copy(),
            keep_bbox=(0, 0, int(W), int(H)),
            image_hw=(int(H), int(W)),
        )

    # LAB luminance for "darkest" heuristic
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)

    min_table_area = float(min_table_area_frac) * H * W

    best_idx = None
    best_score = -1e18

    for i, ann in enumerate(anns):
        area = float(ann.get("area", 0.0))
        if area < min_table_area:
            continue

        m = ann["segmentation"].astype(bool)
        if m.sum() < 50:
            continue

        mean_L = float(L[m].mean())
        darkness = 1.0 - (mean_L / 255.0)
        stab = float(ann.get("stability_score", 0.0))
        score = area * (0.80 * darkness + 0.20 * stab)

        if score > best_score:
            best_score = score
            best_idx = i

    # Fallback: pick the largest mask containing the seed point if heuristic fails
    if best_idx is None:
        sx = int(W * seed_x_frac)
        sy = int(H * seed_y_frac)
        best_idx = 0
        best_area = -1.0
        for i, ann in enumerate(anns):
            m = ann["segmentation"].astype(bool)
            if 0 <= sy < H and 0 <= sx < W and m[sy, sx]:
                area = float(ann.get("area", m.sum()))
                if area > best_area:
                    best_area = area
                    best_idx = i

    # Build table surface mask
    table_surface = (anns[best_idx]["segmentation"].astype(np.uint8) * 255)

    seed_xy = (int(W * seed_x_frac), int(H * seed_y_frac))
    table_surface = keep_component_containing(table_surface, seed_xy)
    table_surface = cv2.morphologyEx(table_surface, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    # Table footprint: fill holes so objects don't "punch holes"
    table_footprint = fill_holes_external(table_surface)
    table_footprint = cv2.morphologyEx(table_footprint, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))

    # Keep all objects on table: centroid-in-footprint rule when /segment/auto is available.
    objects_union = np.zeros((H, W), dtype=np.uint8)
    max_obj_area = float(max_obj_area_frac) * H * W

    kept_obj = 0
    if use_auto_masks:
        for i, ann in enumerate(anns):
            if i == best_idx:
                continue
            area = float(ann.get("area", 0.0))
            if not (float(min_obj_area) <= area <= max_obj_area):
                continue

            x0, y0, x1, y1 = ann_bbox_xyxy(ann, H, W)
            if x1 <= x0 or y1 <= y0:
                continue

            cx = int((x0 + x1) / 2)
            cy = int((y0 + y1) / 2)
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            if table_footprint[cy, cx] == 0:
                continue

            m = ann["segmentation"].astype(bool)
            objects_union[m] = 255
            kept_obj += 1

        keep_mask = cv2.bitwise_or(table_footprint, objects_union)
        keep_mask = cv2.morphologyEx(keep_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    else:
        keep_mask = table_footprint.copy()

    keep_bbox = bbox_from_mask(keep_mask, pad=35)

    return TableCalib(
        table_surface=table_surface,
        table_footprint=table_footprint,
        keep_mask=keep_mask,
        keep_bbox=keep_bbox,
        image_hw=(H, W),
    )


# =============================================================================
# Cube detection step (ROI auto masks + watershed + prompted refine)
# =============================================================================

@dataclass
class CubeDetResult:
    cube_masks_full: np.ndarray  # uint8 (N,H,W) 0/255
    cube_bboxes_xyxy: np.ndarray # int32 (N,4)
    keep_bbox: Tuple[int,int,int,int]
    timestamp_ns: int


def compute_above_table_mask(
    depth_roi: np.ndarray,
    table_mask_roi: np.ndarray,
    pixel_height_m: float = 0.004,
    erode_table_iters: int = 1,
    open_iters: int = 0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Estimate which pixels are above the fitted table plane.

    Returns:
      above_mask_bool, height_m, valid_depth_bool

    Notes:
    - pixel_height_m is deliberately LOWER than the proposal acceptance threshold.
      We use this mask to trim accepted proposals, not to accept proposals.
    - No dilation here: dilating a noisy height mask is what caused spaghetti.
    """
    if depth_roi is None:
        return None, None, None

    depth_2d = np.squeeze(np.asarray(depth_roi))
    if depth_2d.ndim != 2:
        return None, None, None

    table_bool = (table_mask_roi > 0)
    if erode_table_iters > 0:
        table_bool = (
            cv2.erode(
                (table_bool.astype(np.uint8) * 255),
                np.ones((5, 5), np.uint8),
                iterations=erode_table_iters,
            ) > 0
        )

    coeffs = fit_inv_depth_plane(depth_2d, table_bool)
    if coeffs is None:
        return None, None, None

    a, b, c = coeffs

    depth_m = depth_2d.astype(np.float64, copy=True)
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if int(valid.sum()) < 10:
        return None, None, None

    # mm -> m if needed
    if np.nanmedian(depth_m[valid]) > 10.0:
        depth_m[valid] /= 1000.0

    yy, xx = np.mgrid[:depth_m.shape[0], :depth_m.shape[1]].astype(np.float64)
    inv_z_hat = a * xx + b * yy + c
    z_hat = np.where(inv_z_hat > 1e-6, 1.0 / inv_z_hat, np.nan)

    # Positive height means closer to the camera than the table plane
    height_m = z_hat - depth_m

    above = valid & np.isfinite(height_m) & (height_m > float(pixel_height_m))
    above_u8 = (above.astype(np.uint8) * 255)

    if open_iters > 0:
        above_u8 = cv2.morphologyEx(
            above_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=open_iters
        )

    return (above_u8 > 0), height_m, valid


def gate_mask_with_depth(
    mask_bool: np.ndarray,
    region_bool: np.ndarray,
    above_mask: Optional[np.ndarray],
    valid_depth: Optional[np.ndarray],
    min_valid_depth_px: int = 25,
) -> np.ndarray:
    """
    Intersect a SAM mask with pixels that are actually above the table plane.

    If depth is missing inside the mask, fall back to the RGB/SAM mask instead of
    deleting a potentially real cube.
    """
    m = mask_bool & region_bool
    if above_mask is None or valid_depth is None:
        return m

    valid_inside = m & valid_depth
    if int(valid_inside.sum()) < int(min_valid_depth_px):
        return m

    return m & above_mask


def detect_cubes_in_frame(
    client: "SAM2Client",
    image_rgb: np.ndarray,
    calib: "TableCalib",
    auto_model_size: str,
    refine_model_size: str,
    # proposal filtering
    min_rel_area: float = 0.00005,
    max_rel_area: float = 0.05,   # tightened from 0.18
    min_overlap: float = 0.45,
    # watershed / splitting
    ws_fg_fraction: float = 0.38,
    min_instance_area: int = 60,
    # refine prompts
    box_pad: int = 8,
    n_neg: int = 8,
    refine_mode: str = "off",
    depth_roi: Optional[np.ndarray] = None,
    debug_prefix: Optional[Path] = None,
    save_per_cube_images: bool = False,
) -> List[np.ndarray]:
    """
    Revised detector:
    - depth is used as proposal acceptance, not direct fragment generator;
    - cleanup no longer inflates squiggles into blobs;
    - merged weird components are split again after cleanup.
    """
    ctx = _build_detector_context(image_rgb, calib, depth_roi=depth_roi, debug_prefix=debug_prefix)
    if ctx is None:
        return []

    client.ensure_auto_segment_available("SAM2 cube detection")

    H = int(ctx["H"])
    W = int(ctx["W"])
    Hr = int(ctx["Hr"])
    Wr = int(ctx["Wr"])
    x0 = int(ctx["x0"])
    y0 = int(ctx["y0"])
    rgb_roi_focus = ctx["rgb_roi_focus"]
    region = ctx["region"]
    above_mask = ctx["above_mask"]
    height_m = ctx["height_m"]
    valid_depth = ctx["valid_depth"]

    anns = client.auto_segment_image(rgb_roi_focus, model_size=auto_model_size)
    if not anns:
        return []

    union = np.zeros((Hr, Wr), dtype=np.uint8)

    for ann in anns:
        m_raw = ann["segmentation"].astype(bool)
        raw_area = float(m_raw.sum())
        if raw_area < min_rel_area * Hr * Wr or raw_area > max_rel_area * Hr * Wr:
            continue

        overlap = float((m_raw & region).sum()) / float(max(1, m_raw.sum()))
        if overlap < min_overlap:
            continue

        m = (m_raw & region)

        # Proposal-level depth gating + gentle trimming
        m, keep, _dstats = depth_trim_and_filter_proposal(
            mask_bool=m,
            region_bool=region,
            height_m=height_m,
            valid_depth=valid_depth,
            pixel_keep_m=0.003,
            accept_q70_m=0.006,
            accept_frac_above=0.18,
            min_valid_depth_px=max(20, min_instance_area // 2),
            min_area_after_trim=max(30, min_instance_area // 2),
        )
        if not keep:
            continue

        # Shape sanity check: reject only truly nasty spaghetti proposals.
        sh = mask_shape_stats(m)
        if sh["area"] < float(min_instance_area):
            continue
        if sh["spiky_ratio"] > 95.0 and sh["extent"] < 0.32:
            continue

        union[m] = 255

    return _finalize_cube_masks_from_union(
        client=client,
        union=union,
        rgb_roi_focus=rgb_roi_focus,
        region=region,
        calib=calib,
        x0=x0,
        y0=y0,
        H=H,
        W=W,
        refine_model_size=refine_model_size,
        ws_fg_fraction=ws_fg_fraction,
        min_instance_area=min_instance_area,
        box_pad=box_pad,
        n_neg=n_neg,
        refine_mode=refine_mode,
        depth_roi=depth_roi,
        above_mask=above_mask,
        debug_prefix=debug_prefix,
        save_per_cube_images=save_per_cube_images,
    )


def detect_cubes_in_frame_sam3(
    client: "SAM2Client",
    image_rgb: np.ndarray,
    calib: "TableCalib",
    text_prompt: str,
    confidence_threshold: float,
    refine_model_size: str,
    min_rel_area: float = 0.00005,
    max_rel_area: float = 0.05,
    min_overlap: float = 0.45,
    ws_fg_fraction: float = 0.38,
    min_instance_area: int = 60,
    box_pad: int = 8,
    n_neg: int = 8,
    refine_mode: str = "off",
    depth_roi: Optional[np.ndarray] = None,
    use_depth_gating: bool = False,
    min_table_contact_overlap: float = 0.08,
    sam3_query_box_pad_px: int = 0,
    sam3_query_grid_size: int = 1,
    enforce_table_constraints: bool = True,
    debug_prefix: Optional[Path] = None,
    save_per_cube_images: bool = False,
    return_debug_info: bool = False,
):
    ctx = _build_detector_context(
        image_rgb,
        calib,
        depth_roi=depth_roi,
        use_depth_gating=use_depth_gating,
        debug_prefix=debug_prefix,
    )
    if ctx is None:
        return ([], None) if return_debug_info else []

    H = int(ctx["H"])
    W = int(ctx["W"])
    Hr = int(ctx["Hr"])
    Wr = int(ctx["Wr"])
    x0 = int(ctx["x0"])
    y0 = int(ctx["y0"])
    x1 = int(ctx["x1"])
    y1 = int(ctx["y1"])
    rgb_roi_focus = ctx["rgb_roi_focus"]
    region = ctx["region"]
    above_mask = ctx["above_mask"]
    height_m = ctx["height_m"]
    valid_depth = ctx["valid_depth"]
    table_footprint_bool = (calib.table_footprint > 0)
    query_boxes: List[Tuple[int, int, int, int]] = [(int(x0), int(y0), int(x1), int(y1))]

    masks, scores, boxes_xyxy, api_debug = client.sam3_text_segment_image(
        image_rgb=image_rgb,
        text_prompt=text_prompt,
        confidence_threshold=confidence_threshold,
        boxes=query_boxes,
        timeout_s=600,
        return_debug=True,
    )
    sam3_debug: Dict[str, Any] = {
        "label": "Primary detection",
        "prompt": text_prompt,
        "confidence_threshold": float(confidence_threshold),
        "query_mode": "roi",
        "provider": client.sam3_provider_name(),
        "api_method": str((api_debug or {}).get("api_method") or "sam3_text_prompt"),
        "query_boxes": [[int(bx0), int(by0), int(bx1), int(by1)] for (bx0, by0, bx1, by1) in query_boxes],
        "raw_prediction_count": int((api_debug or {}).get("raw_prediction_count", len(masks))),
        "returned_mask_count": int(len(masks)),
        "artifacts": [],
        "response_preview": (api_debug or {}).get("response_preview"),
        "depth_gating_enabled": bool(use_depth_gating),
    }

    if debug_prefix is not None:
        raw_json_path = debug_prefix.with_name(debug_prefix.name + "_raw_api.json")
        save_json_artifact(
            raw_json_path,
            {
                "prompt": text_prompt,
                "confidence_threshold": float(confidence_threshold),
                "query_mode": "roi",
                "query_boxes": [[int(bx0), int(by0), int(bx1), int(by1)] for (bx0, by0, bx1, by1) in query_boxes],
                "pipeline_debug": {
                    "depth_gating_enabled": bool(use_depth_gating),
                    "geometry_region_clipping_enabled": False,
                },
                "api_debug": api_debug,
            },
        )
        sam3_debug["artifacts"].append({"label": "Raw API JSON", "kind": "json", "path": raw_json_path})
        if boxes_xyxy:
            boxes_path = debug_prefix.with_name(debug_prefix.name + "_boxes.png")
            _save_box_debug_png(boxes_path, image_rgb, boxes_xyxy)
            sam3_debug["artifacts"].append({"label": "Raw boxes", "kind": "image", "path": boxes_path})
        if masks:
            raw_overlay_path = debug_prefix.with_name(debug_prefix.name + "_raw_api_overlay.png")
            raw_instances_path = debug_prefix.with_name(debug_prefix.name + "_raw_api_instances.png")
            save_overlay_png(raw_overlay_path, image_rgb, masks)
            save_combined_mask_png(raw_instances_path, masks)
            sam3_debug["artifacts"].append({"label": "Raw API overlay", "kind": "image", "path": raw_overlay_path})
            sam3_debug["artifacts"].append({"label": "Raw API instances", "kind": "image", "path": raw_instances_path})

    accepted: List[Tuple[float, np.ndarray]] = []
    prediction_debug: List[Dict[str, Any]] = []
    for idx, mask in enumerate(masks):
        if mask is None:
            continue
        score = float(scores[idx]) if idx < len(scores) else 1.0
        debug_item: Dict[str, Any] = {
            "index": int(idx),
            "score": float(score),
            "bbox_xyxy": [int(v) for v in (boxes_xyxy[idx] if idx < len(boxes_xyxy) else bbox_xyxy_from_bool(mask))],
        }
        if mask.shape != (H, W):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (W, H),
                interpolation=cv2.INTER_NEAREST,
            ) > 0

        mask_roi = mask[y0:y1, x0:x1]
        raw_area = float(mask_roi.sum())
        debug_item["raw_area_px"] = int(raw_area)
        if raw_area < min_rel_area * Hr * Wr or raw_area > max_rel_area * Hr * Wr:
            debug_item["accepted"] = False
            debug_item["reject_reason"] = "raw_area"
            prediction_debug.append(debug_item)
            continue

        overlap = float((mask_roi & region).sum()) / float(max(1, mask_roi.sum()))
        debug_item["overlap_with_region"] = float(overlap)
        if overlap < min_overlap:
            debug_item["accepted"] = False
            debug_item["reject_reason"] = "region_overlap"
            prediction_debug.append(debug_item)
            continue

        m = (mask_roi & region)

        if use_depth_gating:
            # Preserve SAM3 instance boundaries: use depth only to ACCEPT/REJECT a proposal,
            # not to rewrite the mask geometry before pose estimation.
            m, keep, dstats = depth_trim_and_filter_proposal(
                mask_bool=m,
                region_bool=region,
                height_m=height_m,
                valid_depth=valid_depth,
                pixel_keep_m=0.003,
                accept_q70_m=0.006,
                accept_frac_above=0.18,
                min_valid_depth_px=max(20, min_instance_area // 2),
                min_area_after_trim=max(30, min_instance_area // 2),
            )
            debug_item["depth_stats"] = {
                "valid_px": float(dstats.get("valid_px", 0.0)),
                "q50": float(dstats.get("q50", 0.0)),
                "q70": float(dstats.get("q70", 0.0)),
                "q85": float(dstats.get("q85", 0.0)),
                "frac_above": float(dstats.get("frac_above", 0.0)),
            }
            if not keep:
                debug_item["accepted"] = False
                debug_item["reject_reason"] = "depth_trim"
                prediction_debug.append(debug_item)
                continue
        else:
            debug_item["depth_stats"] = None

        debug_item["post_clip_area_px"] = int(m.sum())
        sh = mask_shape_stats(m)
        debug_item["shape"] = {
            "area": float(sh["area"]),
            "extent": float(sh["extent"]),
            "spiky_ratio": float(sh["spiky_ratio"]),
        }
        if sh["area"] < float(min_instance_area):
            debug_item["accepted"] = False
            debug_item["reject_reason"] = "instance_area"
            prediction_debug.append(debug_item)
            continue
        touches_border = bool(
            m[0, :].any()
            or m[-1, :].any()
            or m[:, 0].any()
            or m[:, -1].any()
        )
        if touches_border and sh["area"] < 220.0:
            debug_item["accepted"] = False
            debug_item["reject_reason"] = "border_artifact"
            prediction_debug.append(debug_item)
            continue

        duplicate = False
        mfull = np.zeros((H, W), dtype=bool)
        mfull[y0:y1, x0:x1] = m
        mfull = mfull & table_footprint_bool
        table_contact = float(np.logical_and(mfull, table_footprint_bool).sum()) / float(max(1, mfull.sum()))
        debug_item["table_contact_overlap"] = float(table_contact)
        for _prev_score, prev in accepted:
            inter = int(np.logical_and(mfull, prev).sum())
            if inter <= 0:
                continue
            denom = max(1, min(int(mfull.sum()), int(prev.sum())))
            if (inter / float(denom)) > 0.75:
                duplicate = True
                break
        if duplicate:
            debug_item["accepted"] = False
            debug_item["reject_reason"] = "duplicate"
            prediction_debug.append(debug_item)
            continue
        if table_contact < float(min_table_contact_overlap):
            debug_item["accepted"] = False
            debug_item["reject_reason"] = "table_contact"
            prediction_debug.append(debug_item)
            continue

        debug_item["accepted"] = True
        debug_item["reject_reason"] = None
        prediction_debug.append(debug_item)
        accepted.append((score, mfull))

    accepted.sort(key=lambda item: item[0], reverse=True)
    final_masks: List[np.ndarray] = []
    for _score, mfull in accepted:
        if int(mfull.sum()) < int(min_instance_area):
            continue
        final_masks.append(mfull)
    if debug_prefix is not None and final_masks:
        filtered_overlay_path = debug_prefix.with_name(debug_prefix.name + "_table_filtered_overlay.png")
        filtered_instances_path = debug_prefix.with_name(debug_prefix.name + "_table_filtered_instances.png")
        save_overlay_png(filtered_overlay_path, image_rgb, final_masks)
        save_combined_mask_png(filtered_instances_path, final_masks)
        sam3_debug["artifacts"].append({"label": "Table-filtered overlay", "kind": "image", "path": filtered_overlay_path})
        sam3_debug["artifacts"].append({"label": "Table-filtered instances", "kind": "image", "path": filtered_instances_path})
    rejection_counts: Dict[str, int] = {}
    for item in prediction_debug:
        reason = str(item.get("reject_reason") or "accepted")
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    sam3_debug["accepted_proposal_count"] = int(len(accepted))
    sam3_debug["final_instance_count"] = int(len(final_masks))
    sam3_debug["split_added_instances"] = int(max(0, len(final_masks) - len(accepted)))
    sam3_debug["postprocess_mode"] = "raw_instance_preserving"
    sam3_debug["rejection_counts"] = rejection_counts
    sam3_debug["prediction_preview"] = make_json_preview(prediction_debug)

    if debug_prefix is not None:
        raw_json_path = debug_prefix.with_name(debug_prefix.name + "_raw_api.json")
        save_json_artifact(
            raw_json_path,
            {
                "prompt": text_prompt,
                "confidence_threshold": float(confidence_threshold),
                "query_mode": "roi",
                "query_boxes": [[int(bx0), int(by0), int(bx1), int(by1)] for (bx0, by0, bx1, by1) in query_boxes],
                "pipeline_debug": {
                    "depth_gating_enabled": bool(use_depth_gating),
                    "geometry_region_clipping_enabled": False,
                    "enforce_table_constraints": bool(enforce_table_constraints),
                },
                "api_debug": api_debug,
                "prediction_debug": prediction_debug,
                "accepted_proposal_count": int(len(accepted)),
                "final_instance_count": int(len(final_masks)),
            },
        )

    if return_debug_info:
        return final_masks, sam3_debug
    return final_masks


def run_sam3_debug_probes(
    client: "SAM2Client",
    image_rgb: np.ndarray,
    calib: "TableCalib",
    main_prompt: str,
    confidence_threshold: float,
    prompts: List[str],
    modes: List[str],
    debug_prefix: Optional[Path],
    log_fn=None,
) -> List[Dict[str, Any]]:
    if debug_prefix is None:
        return []
    ctx = _build_detector_context(image_rgb, calib, depth_roi=None, debug_prefix=None)
    if ctx is None:
        return []

    H = int(ctx["H"])
    W = int(ctx["W"])
    x0 = int(ctx["x0"])
    y0 = int(ctx["y0"])
    x1 = int(ctx["x1"])
    y1 = int(ctx["y1"])
    query_boxes_by_mode = {
        "roi": [(x0, y0, x1, y1)],
        "full_image": [(0, 0, W, H)],
    }

    seen = set()
    probe_summaries: List[Dict[str, Any]] = []
    for prompt in prompts:
        clean_prompt = str(prompt).strip()
        if not clean_prompt:
            continue
        for mode in modes:
            if mode not in query_boxes_by_mode:
                continue
            if clean_prompt == main_prompt and mode == "roi":
                continue
            key = (clean_prompt, mode)
            if key in seen:
                continue
            seen.add(key)

            probe_slug = slugify_token(clean_prompt)
            probe_prefix = debug_prefix.with_name(debug_prefix.name + f"_probe_{mode}_{probe_slug}")
            try:
                masks, scores, boxes_xyxy, api_debug = client.sam3_text_segment_image(
                    image_rgb=image_rgb,
                    text_prompt=clean_prompt,
                    confidence_threshold=confidence_threshold,
                    boxes=query_boxes_by_mode[mode],
                    timeout_s=600,
                    return_debug=True,
                )
                summary = {
                    "label": f"{clean_prompt} ({mode})",
                    "prompt": clean_prompt,
                    "confidence_threshold": float(confidence_threshold),
                    "query_mode": mode,
                    "provider": client.sam3_provider_name(),
                    "api_method": str((api_debug or {}).get("api_method") or "sam3_text_prompt"),
                    "query_boxes": [[int(v) for v in box] for box in query_boxes_by_mode[mode]],
                    "raw_prediction_count": int((api_debug or {}).get("raw_prediction_count", len(masks))),
                    "returned_mask_count": int(len(masks)),
                    "response_preview": (api_debug or {}).get("response_preview"),
                    "artifacts": [],
                }
                raw_json_path = probe_prefix.with_name(probe_prefix.name + "_raw_api.json")
                save_json_artifact(
                    raw_json_path,
                    {
                        "prompt": clean_prompt,
                        "confidence_threshold": float(confidence_threshold),
                        "query_mode": mode,
                        "query_boxes": [[int(v) for v in box] for box in query_boxes_by_mode[mode]],
                        "api_debug": api_debug,
                        "scores": [float(score) for score in scores],
                    },
                )
                summary["artifacts"].append({"label": "Raw API JSON", "kind": "json", "path": raw_json_path})
                if boxes_xyxy:
                    boxes_path = probe_prefix.with_name(probe_prefix.name + "_boxes.png")
                    _save_box_debug_png(boxes_path, image_rgb, boxes_xyxy)
                    summary["artifacts"].append({"label": "Raw boxes", "kind": "image", "path": boxes_path})
                if masks:
                    raw_overlay_path = probe_prefix.with_name(probe_prefix.name + "_raw_api_overlay.png")
                    raw_instances_path = probe_prefix.with_name(probe_prefix.name + "_raw_api_instances.png")
                    save_overlay_png(raw_overlay_path, image_rgb, masks)
                    save_combined_mask_png(raw_instances_path, masks)
                    summary["artifacts"].append({"label": "Raw API overlay", "kind": "image", "path": raw_overlay_path})
                    summary["artifacts"].append({"label": "Raw API instances", "kind": "image", "path": raw_instances_path})
                if log_fn is not None:
                    log_fn(
                        f"[SAM3][PROBE] prompt={clean_prompt!r} mode={mode} raw_predictions={summary['raw_prediction_count']} masks={summary['returned_mask_count']}"
                    )
            except Exception as exc:
                summary = {
                    "label": f"{clean_prompt} ({mode})",
                    "prompt": clean_prompt,
                    "confidence_threshold": float(confidence_threshold),
                    "query_mode": mode,
                    "provider": client.sam3_provider_name(),
                    "api_method": "sam3_text_prompt",
                    "raw_prediction_count": 0,
                    "returned_mask_count": 0,
                    "response_preview": None,
                    "artifacts": [],
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
                if log_fn is not None:
                    log_fn(f"[SAM3][PROBE][WARN] prompt={clean_prompt!r} mode={mode}: {summary['error']}")
            probe_summaries.append(summary)

    return probe_summaries


def _detector_artifact_prefix(frame_tag: str, detector_name: str, multi_detector: bool) -> str:
    return f"{frame_tag}_{detector_name}" if multi_detector else frame_tag


def _detector_preview_paths(
    frames_dir: Path,
    frame_tag: str,
    detector_name: str,
    multi_detector: bool,
) -> Dict[str, Path]:
    prefix = _detector_artifact_prefix(frame_tag, detector_name, multi_detector)
    return {
        "artifact_prefix": frames_dir / prefix,
        "overlay": frames_dir / f"{prefix}_overlay.png",
        "combined_mask": frames_dir / f"{prefix}_combined_mask.png",
    }


def run_detectors_for_frame(
    client: "SAM2Client",
    image_rgb: np.ndarray,
    calib: "TableCalib",
    detector_mode: str,
    auto_model_size: str,
    refine_model_size: str,
    sam3_text_prompt: str,
    sam3_confidence_threshold: float,
    sam3_debug_prompts: Optional[List[str]],
    sam3_debug_modes: object,
    frames_dir: Path,
    frame_tag: str,
    save_previews: bool,
    save_per_cube_images: bool,
    min_rel_area: float = 0.00005,
    max_rel_area: float = 0.05,
    min_overlap: float = 0.45,
    ws_fg_fraction: float = 0.38,
    min_instance_area: int = 60,
    box_pad: int = 8,
    n_neg: int = 8,
    refine_mode: str = "off",
    depth_roi: Optional[np.ndarray] = None,
    sam3_use_depth_gating: bool = False,
    log_fn=None,
) -> Tuple[str, Dict[str, Dict[str, object]]]:
    detector_names = detector_names_from_mode(detector_mode)
    multi_detector = len(detector_names) > 1
    detector_results: Dict[str, Dict[str, object]] = {}
    probe_modes = normalize_sam3_debug_modes(sam3_debug_modes)
    probe_prompts = [str(item).strip() for item in (sam3_debug_prompts or []) if str(item).strip()]

    for detector_name in detector_names:
        paths = _detector_preview_paths(frames_dir, frame_tag, detector_name, multi_detector)
        debug_prefix = paths["artifact_prefix"] if save_previews else None
        error: Optional[str] = None
        sam3_debug: Optional[Dict[str, Any]] = None

        try:
            if detector_name == "sam2":
                cube_masks_full_bool = detect_cubes_in_frame(
                    client=client,
                    image_rgb=image_rgb,
                    calib=calib,
                    auto_model_size=auto_model_size,
                    refine_model_size=refine_model_size,
                    min_rel_area=min_rel_area,
                    max_rel_area=max_rel_area,
                    min_overlap=min_overlap,
                    ws_fg_fraction=ws_fg_fraction,
                    min_instance_area=min_instance_area,
                    box_pad=box_pad,
                    n_neg=n_neg,
                    refine_mode=refine_mode,
                    depth_roi=depth_roi,
                    debug_prefix=debug_prefix,
                    save_per_cube_images=save_per_cube_images,
                )
            else:
                cube_masks_full_bool, sam3_debug = detect_cubes_in_frame_sam3(
                    client=client,
                    image_rgb=image_rgb,
                    calib=calib,
                    text_prompt=sam3_text_prompt,
                    confidence_threshold=sam3_confidence_threshold,
                    refine_model_size=refine_model_size,
                    min_rel_area=min_rel_area,
                    max_rel_area=max_rel_area,
                    min_overlap=min_overlap,
                    ws_fg_fraction=ws_fg_fraction,
                    min_instance_area=min_instance_area,
                    box_pad=box_pad,
                    n_neg=n_neg,
                    refine_mode=refine_mode,
                    depth_roi=depth_roi,
                    use_depth_gating=sam3_use_depth_gating,
                    debug_prefix=debug_prefix,
                    save_per_cube_images=save_per_cube_images,
                    return_debug_info=True,
                )
                if probe_modes:
                    probe_prompt_list = probe_prompts or [sam3_text_prompt]
                    sam3_probe_summaries = run_sam3_debug_probes(
                        client=client,
                        image_rgb=image_rgb,
                        calib=calib,
                        main_prompt=sam3_text_prompt,
                        confidence_threshold=sam3_confidence_threshold,
                        prompts=probe_prompt_list,
                        modes=probe_modes,
                        debug_prefix=debug_prefix,
                        log_fn=log_fn,
                    )
                    if sam3_debug is None:
                        sam3_debug = {}
                    sam3_debug["probe_runs"] = sam3_probe_summaries
        except Exception as exc:
            cube_masks_full_bool = []
            error = f"{exc.__class__.__name__}: {exc}"
            if log_fn is not None:
                log_fn(f"[{detector_name.upper()}][WARN] {frame_tag}: {error}")

        H, W = image_rgb.shape[:2]
        n_cubes = len(cube_masks_full_bool)
        cube_masks_u8 = np.zeros((n_cubes, H, W), dtype=np.uint8)
        cube_bboxes = np.zeros((n_cubes, 4), dtype=np.int32)
        for idx, mask in enumerate(cube_masks_full_bool):
            cube_masks_u8[idx] = (mask.astype(np.uint8) * 255)
            cube_bboxes[idx] = np.array(bbox_xyxy_from_bool(mask), dtype=np.int32)

        overlay_path: Optional[Path] = None
        combined_path: Optional[Path] = None
        if save_previews and error is None:
            overlay_path = paths["overlay"]
            combined_path = paths["combined_mask"]
            save_overlay_png(overlay_path, image_rgb, cube_masks_full_bool)
            save_combined_mask_png(combined_path, cube_masks_full_bool)
            if cube_masks_full_bool:
                save_face_methods_debug_panel(
                    paths["artifact_prefix"].with_name(paths["artifact_prefix"].name + "_face_methods_panel.png"),
                    image_rgb=image_rgb,
                    masks_bool=cube_masks_full_bool,
                )
            if multi_detector and detector_name == detector_names[0]:
                save_overlay_png(frames_dir / f"{frame_tag}_overlay.png", image_rgb, cube_masks_full_bool)
                save_combined_mask_png(frames_dir / f"{frame_tag}_combined_mask.png", cube_masks_full_bool)

        if log_fn is not None and error is None:
            log_fn(f"[{detector_name.upper()}][OK] {frame_tag}: cubes={n_cubes}")
            if detector_name == "sam3" and sam3_debug is not None:
                log_fn(
                    f"[SAM3][RAW] {frame_tag}: prompt={sam3_debug.get('prompt')!r} mode={sam3_debug.get('query_mode')} "
                    f"raw_predictions={sam3_debug.get('raw_prediction_count', 0)} returned_masks={sam3_debug.get('returned_mask_count', 0)} "
                    f"accepted={sam3_debug.get('accepted_proposal_count', 0)} final={sam3_debug.get('final_instance_count', 0)}"
                )

        detector_results[detector_name] = {
            "detector_name": detector_name,
            "artifact_prefix": paths["artifact_prefix"].name,
            "overlay_path": overlay_path,
            "combined_mask_path": combined_path if (combined_path is not None and combined_path.exists()) else None,
            "n_cubes": n_cubes,
            "cube_masks_u8": cube_masks_u8,
            "cube_bboxes": cube_bboxes,
            "sam3_debug": sam3_debug,
            "error": error,
        }

    primary_detector = detector_names[0]
    if detector_results.get(primary_detector, {}).get("error"):
        for detector_name in detector_names[1:]:
            if not detector_results.get(detector_name, {}).get("error"):
                primary_detector = detector_name
                break
    return primary_detector, detector_results



# =============================================================================
# Shared processing core (used by both argparse CLI and ROS node)
# =============================================================================

def process_frames(
    client: SAM2Client,
    frames: List[Tuple[np.ndarray, Optional[np.ndarray], int, Optional[Dict]]],
    out_dir: Path,
    calib_path: Path,
    auto_model_size: str,
    refine_model_size: str,
    resize_max_side: Optional[int],
    calibration_mode: str = DEFAULT_CALIBRATION_MODE,
    detector_mode: str = "sam2",
    sam3_text_prompt: str = "cube",
    sam3_confidence_threshold: float = 0.55,
    sam3_use_depth_gating: bool = False,
    sam3_debug_prompts: Optional[List[str]] = None,
    sam3_debug_modes: object = None,
    force_recalib: bool = False,
    save_previews: bool = False,
    save_per_cube_images: bool = False,
    # table tuning
    min_table_area_frac: float = 0.08,
    seed_x_frac: float = 0.55,
    seed_y_frac: float = 0.70,
    # cube tuning
    min_rel_area: float = 0.00005,
    max_rel_area: float = 0.05,
    min_overlap: float = 0.45,
    ws_fg_fraction: float = 0.38,
    min_instance_area: int = 60,
    box_pad: int = 8,
    n_neg: int = 8,
    refine_mode: str = "off",
    # optional: log function (print or rospy.loginfo)
    log_fn=None,
    # optional: ROS publishers dict (debug_pub, bridge)
    ros_pubs: Optional[Dict] = None,
) -> List[Dict]:
    """
    Core pipeline: calibrate table, detect cubes, save outputs.
    Shared by the argparse CLI and the ROS node so there is no duplicated logic.

    Returns a list of per-frame result dicts for downstream use.
    """
    if log_fn is None:
        log_fn = print
    calibration_mode = normalize_calibration_mode(calibration_mode)

    # Subdirs so calibration and per-frame debug files don't overwrite each other
    calib_dir = calib_path.parent
    frames_dir = out_dir / "frames"
    calib_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Load or compute calibration
    calib: Optional[TableCalib] = None
    if calib_path.exists() and not force_recalib:
        calib = TableCalib.load(calib_path)
        log_fn(f"[CALIB] Loaded: {calib_path}")
        # Publish table mask right away when loaded from cache
        _publish_table_mask(ros_pubs, calib)
    else:
        log_fn(f"[CALIB] Will compute calibration from first frame using mode={calibration_mode}.")

    all_results: List[Dict] = []

    for fi, (bgr, depth, t_ns, intr) in enumerate(frames):
        # Convert to RGB for SAM2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Optional resize
        rgb_r, intr_r, scale = resize_with_intrinsics(rgb, intr, resize_max_side)

        # (depth is not used for masks here; kept as hook for future pose work)
        if calib is None:
            calib = compute_table_calibration(
                client=client,
                image_rgb=rgb_r,
                model_size=auto_model_size,
                calibration_mode=calibration_mode,
                min_table_area_frac=min_table_area_frac,
                seed_x_frac=seed_x_frac,
                seed_y_frac=seed_y_frac,
            )
            calib.save(calib_path)
            log_fn(f"[CALIB] Saved: {calib_path}")

            if save_previews:
                save_mask_png(calib_dir / "table_surface.png", calib.table_surface)
                save_mask_png(calib_dir / "table_footprint.png", calib.table_footprint)
                save_mask_png(calib_dir / "keep_mask.png", calib.keep_mask)
                keep_vis = rgb_r.copy()
                keep_vis[calib.keep_mask == 0] = (255, 255, 255)
                cv2.imwrite(str(calib_dir / "keep_preview.png"),
                            cv2.cvtColor(keep_vis, cv2.COLOR_RGB2BGR))

            # Publish table mask to ROS if publishers are available
            _publish_table_mask(ros_pubs, calib)

        # Frame tag for debug outputs (union, sure_fg, inst_* saved when save_previews; per-cube images only when save_per_cube_images)
        frame_tag = f"frame_{fi:05d}_t{t_ns}"

        # Optional depth ROI for depth gating in cleanup (same crop/resize as RGB ROI)
        depth_roi = None
        if depth is not None and calib is not None:
            depth = np.asarray(depth)
            x0, y0, x1, y1 = calib.keep_bbox
            x0 = int(np.clip(x0, 0, rgb_r.shape[1]))
            x1 = int(np.clip(x1, 0, rgb_r.shape[1]))
            y0 = int(np.clip(y0, 0, rgb_r.shape[0]))
            y1 = int(np.clip(y1, 0, rgb_r.shape[0]))
            if x1 > x0 and y1 > y0:
                if depth.shape[:2] != rgb_r.shape[:2]:
                    depth_r = cv2.resize(depth, (rgb_r.shape[1], rgb_r.shape[0]), interpolation=cv2.INTER_NEAREST)
                else:
                    depth_r = depth
                depth_roi = np.squeeze(depth_r[y0:y1, x0:x1])
                if depth_roi.ndim != 2:
                    depth_roi = None

        primary_detector, detector_results = run_detectors_for_frame(
            client=client,
            image_rgb=rgb_r,
            calib=calib,
            detector_mode=detector_mode,
            auto_model_size=auto_model_size,
            refine_model_size=refine_model_size,
            sam3_text_prompt=sam3_text_prompt,
            sam3_confidence_threshold=sam3_confidence_threshold,
            sam3_debug_prompts=sam3_debug_prompts,
            sam3_debug_modes=sam3_debug_modes,
            frames_dir=frames_dir,
            frame_tag=frame_tag,
            save_previews=save_previews,
            save_per_cube_images=save_per_cube_images,
            min_rel_area=min_rel_area,
            max_rel_area=max_rel_area,
            min_overlap=min_overlap,
            ws_fg_fraction=ws_fg_fraction,
            min_instance_area=min_instance_area,
            box_pad=box_pad,
            n_neg=n_neg,
            refine_mode=refine_mode,
            depth_roi=depth_roi,
            sam3_use_depth_gating=sam3_use_depth_gating,
            log_fn=log_fn,
        )

        primary_result = detector_results[primary_detector]
        cube_masks_u8 = primary_result["cube_masks_u8"]
        cube_bboxes = primary_result["cube_bboxes"]
        N = int(primary_result["n_cubes"])

        if ros_pubs is not None:
            primary_masks_bool = [(m > 0) for m in cube_masks_u8]
            _publish_ros_debug(ros_pubs, rgb_r, primary_masks_bool, cube_bboxes, N, detector_label=primary_detector.upper())

        all_results.append({
            "frame_idx": fi,
            "t_ns": t_ns,
            "primary_detector": primary_detector,
            "n_cubes": N,
            "cube_masks_u8": cube_masks_u8,
            "cube_bboxes": cube_bboxes,
            "detector_results": detector_results,
        })

    log_fn("[DONE]")
    return all_results


def _publish_table_mask(ros_pubs: Optional[Dict], calib: "TableCalib") -> None:
    """Publish the table surface mask to ROS (mono8, 0/255)."""
    if not _HAS_ROS or ros_pubs is None:
        return

    bridge = ros_pubs.get("bridge")
    table_mask_pub = ros_pubs.get("table_mask_pub")
    if bridge is None or table_mask_pub is None:
        return

    try:
        # table_surface is uint8 0/255 — publish as mono8
        table_mask_pub.publish(bridge.cv2_to_imgmsg(calib.table_surface, "mono8"))
        rospy.loginfo(f"Published table mask ({calib.table_surface.shape[1]}x{calib.table_surface.shape[0]})")
    except Exception:
        pass


def _publish_ros_debug(ros_pubs: Dict, rgb_r: np.ndarray,
                       cube_masks_full_bool: List[np.ndarray],
                       cube_bboxes: np.ndarray, n_cubes: int,
                       detector_label: str = "SAM") -> None:
    """
    Publish detector results to ROS topics so other nodes can consume them.

    Published topics:
      sam2_debug_image  (sensor_msgs/Image, bgr8)   — overlay visualization
      sam2_cube_labels  (sensor_msgs/Image, mono16)  — label image (px=cube ID, 0=bg)
      sam2_rgb          (sensor_msgs/Image, bgr8)    — original RGB from bag
      sam2_cube_count   (std_msgs/Int32)             — number of cubes detected
    """
    if not _HAS_ROS:
        return

    bridge = ros_pubs.get("bridge")
    if bridge is None:
        return

    debug_pub = ros_pubs.get("debug_pub")
    label_pub = ros_pubs.get("label_pub")
    rgb_pub = ros_pubs.get("rgb_pub")
    count_pub = ros_pubs.get("count_pub")

    H, W = rgb_r.shape[:2]

    # --- 1) Cube count (simplest output, always useful) ---
    if count_pub is not None:
        try:
            count_pub.publish(Int32(data=n_cubes))
        except Exception:
            pass

    # --- 2) Original RGB image (so downstream nodes have the source frame) ---
    if rgb_pub is not None:
        try:
            bgr_orig = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)
            rgb_pub.publish(bridge.cv2_to_imgmsg(bgr_orig, "bgr8"))
        except Exception:
            pass

    # --- 3) Label image: pixel value = cube instance ID (1..N), 0 = background ---
    #     Other scripts subscribe to this to know *which* pixel belongs to *which* cube.
    #     Use mono16 encoding so we support up to 65535 instances.
    if label_pub is not None:
        try:
            label_img = np.zeros((H, W), dtype=np.uint16)
            for i, m in enumerate(cube_masks_full_bool):
                label_img[m.astype(bool)] = i + 1  # 1-indexed (0 = background)
            label_pub.publish(bridge.cv2_to_imgmsg(label_img, "mono16"))
        except Exception:
            pass

    # --- 4) Debug overlay: RGB with colored cube masks + bboxes ---
    if debug_pub is not None:
        try:
            dbg = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)
            rng = np.random.default_rng(42)
            for i, m in enumerate(cube_masks_full_bool):
                col = rng.integers(60, 255, size=(3,)).tolist()
                mask_u8 = m.astype(np.uint8)
                # Semi-transparent fill
                overlay = dbg.copy()
                overlay[mask_u8 > 0] = col
                dbg = cv2.addWeighted(dbg, 0.65, overlay, 0.35, 0)
                # Draw bbox rectangle
                if i < cube_bboxes.shape[0]:
                    x0, y0, x1, y1 = cube_bboxes[i]
                    cv2.rectangle(dbg, (int(x0), int(y0)), (int(x1), int(y1)), col, 2)
                    cv2.putText(dbg, f"cube_{i}", (int(x0), max(int(y0) - 6, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)

            # Stamp cube count on image
            cv2.putText(dbg, f"{detector_label} cubes: {n_cubes}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

            debug_pub.publish(bridge.cv2_to_imgmsg(dbg, "bgr8"))
        except Exception:
            pass


# =============================================================================
# ROS1 Node (mirrors OfflineCubeDetectorOnce from cube_detector_offline_bag_once.py)
# =============================================================================

class SAM2PipelineROSNode:
    """
    ROS1 node that runs the SAM2 cube-detection pipeline on either:
    - Live robot topics (default if bag_path is empty)
    - Pre-recorded rosbag file

    Usage (live topics):
      rosrun cube_perception cube_table_sam2_api_pipeline.py \
        _rgb_topic:=/camera/color/image_rect_color \
        _sam2_url:=http://localhost:8000 \
        _use_live:=true

    Usage (bag file):
      rosrun cube_perception cube_table_sam2_api_pipeline.py \
        _bag_path:=/path/to/bag.bag \
        _rgb_topic:=/camera/color/image_rect_color \
        _sam2_url:=http://localhost:8000

    All parameters are loaded from the ROS parameter server (~private params).
    """

    def __init__(self):
        rospy.init_node("cube_table_sam2_pipeline")

        # ---- Bag + topic params (same convention as offline detector) ----
        self.bag_path = rospy.get_param("~bag_path", "")
        self.use_live = rospy.get_param("~use_live", False)
        self.rgb_topic = rospy.get_param(
            "~rgb_topic",
            "/group2/Camera_Left/zed_node_B_L/left/image_rect_color")
        self.depth_topic = rospy.get_param("~depth_topic", "")
        self.caminfo_topic = rospy.get_param(
            "~caminfo_topic",
            "/group2/Camera_Left/zed_node_B_L/left/camera_info")

        # ---- SAM server ----
        self.sam2_url = rospy.get_param("~sam2_url", "http://localhost:8000")
        self.model_size = rospy.get_param("~model_size", "tiny")
        self.auto_model_size = rospy.get_param("~auto_model_size", "") or self.model_size
        self.refine_model_size = rospy.get_param("~refine_model_size", "") or self.model_size
        self.calibration_mode = normalize_calibration_mode(rospy.get_param("~calibration_mode", DEFAULT_CALIBRATION_MODE))
        self.detector_mode = str(rospy.get_param("~detector_mode", "sam2"))
        self.sam3_text_prompt = str(rospy.get_param("~sam3_text_prompt", "cube")).strip() or "cube"
        self.sam3_confidence_threshold = float(rospy.get_param("~sam3_confidence_threshold", 0.55))
        self.continuous_mode = bool(rospy.get_param("~continuous_mode", True))

        # ---- Output ----
        self.out_dir = Path(rospy.get_param("~out_dir", "./out"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        calib_str = rospy.get_param("~calib_path", "")
        self.calib_path = Path(calib_str) if calib_str else (self.out_dir / "calib" / "table_calib_sam2.npz")
        self.force_recalib = bool(rospy.get_param("~force_recalib", False))
        self.save_previews = bool(rospy.get_param("~save_previews", False))
        self.save_per_cube_images = bool(rospy.get_param("~save_per_cube_images", False))

        # ---- Frame selection ----
        self.max_frames = int(rospy.get_param("~max_frames", 1))
        self.rgb_stride = int(rospy.get_param("~rgb_stride", 10))
        self.sync_slop_sec = float(rospy.get_param("~sync_slop_sec", 0.15))
        self.min_interval_sec = float(rospy.get_param("~min_interval_sec", 0.0))
        rsm = int(rospy.get_param("~resize_max_side", 0))
        self.resize_max_side = None if rsm <= 0 else rsm

        # ---- Table calibration tuning ----
        self.min_table_area_frac = float(rospy.get_param("~min_table_area_frac", 0.08))
        self.seed_x_frac = float(rospy.get_param("~seed_x_frac", 0.55))
        self.seed_y_frac = float(rospy.get_param("~seed_y_frac", 0.70))

        # ---- Cube detection tuning ----
        self.min_rel_area = float(rospy.get_param("~min_rel_area", 0.00005))
        self.max_rel_area = float(rospy.get_param("~max_rel_area", 0.05))
        self.min_overlap = float(rospy.get_param("~min_overlap", 0.45))
        self.ws_fg_fraction = float(rospy.get_param("~ws_fg_fraction", 0.38))
        self.min_instance_area = int(rospy.get_param("~min_instance_area", 60))
        self.box_pad = int(rospy.get_param("~box_pad", 8))
        self.n_neg = int(rospy.get_param("~n_neg", 8))
        self.refine_mode = str(rospy.get_param("~refine_mode", "off"))

        # ---- ROS Publishers (latched, same style as offline detector) ----
        # Debug overlay: RGB with colored cube masks + bboxes drawn on top
        self.debug_pub = rospy.Publisher(
            "sam2_debug_image", ROSImage, queue_size=1, latch=True)
        # Label image: pixel value = cube instance ID (1..N), 0 = background.
        # Encoding mono16 so up to 65535 instances are supported.
        # Other nodes can subscribe and use this for per-pixel cube identity.
        self.label_pub = rospy.Publisher(
            "sam2_cube_labels", ROSImage, queue_size=1, latch=True)
        # Original RGB image from the bag (so downstream nodes have it)
        self.rgb_pub = rospy.Publisher(
            "sam2_rgb", ROSImage, queue_size=1, latch=True)
        # Simple integer: how many cubes were detected
        self.count_pub = rospy.Publisher(
            "sam2_cube_count", Int32, queue_size=1, latch=True)
        # Table surface mask: binary (0/255) mono8 image of the detected table plane.
        # Downstream nodes can use this to know where the table is in the image.
        self.table_mask_pub = rospy.Publisher(
            "sam2_table_mask", ROSImage, queue_size=1, latch=True)
        self.bridge = CvBridgeROS()

        # ---- SAM2 client + state ----
        self.client = SAM2Client(self.sam2_url)
        self.calib = None
        self.frame_count = 0
        self.last_intr = None
        self.latest_frame_lock = threading.Lock()
        self.latest_live_frame: Optional[Dict[str, Any]] = None

        # ---- Trigger interfaces ----
        self.trigger_topic_sub = rospy.Subscriber("trigger_prediction", Empty, self._cb_trigger_prediction, queue_size=1)
        self.trigger_service = rospy.Service("run_prediction", Trigger, self._srv_run_prediction)

        # ---- Run pipeline ----
        # Auto-detect mode: use live topics if bag_path is empty or use_live is True
        if self.use_live or not self.bag_path:
            rospy.loginfo("[MODE] Live topics - subscribing to real-time camera streams")
            self.run_live()
        else:
            rospy.loginfo("[MODE] Bag file - processing pre-recorded data")
            self.run_once()
            rospy.loginfo("SAM2 pipeline results published. Ctrl+C to exit.")
        
        rospy.spin()

    def _store_latest_live_frame(self, bgr, depth, t_ns: int, intr: Optional[Dict[str, Any]]) -> None:
        with self.latest_frame_lock:
            self.latest_live_frame = {
                "bgr": None if bgr is None else np.array(bgr, copy=True),
                "depth": None if depth is None else np.array(depth, copy=True),
                "t_ns": int(t_ns),
                "intr": None if intr is None else dict(intr),
            }

    def _get_latest_live_frame(self) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], int, Optional[Dict[str, Any]]]]:
        with self.latest_frame_lock:
            if self.latest_live_frame is None:
                return None
            frame = self.latest_live_frame
            return (
                np.array(frame["bgr"], copy=True),
                None if frame["depth"] is None else np.array(frame["depth"], copy=True),
                int(frame["t_ns"]),
                None if frame["intr"] is None else dict(frame["intr"]),
            )

    def _run_prediction(self, reason: str) -> Tuple[bool, str]:
        if self.use_live or not self.bag_path:
            latest = self._get_latest_live_frame()
            if latest is None:
                return False, "No live frame available yet."
            bgr, depth, t_ns, intr = latest
            rospy.loginfo(f"[TRIGGER] Running detector on latest live frame ({reason}) t={t_ns}")
            success = bool(self.process_single_frame(bgr, depth, t_ns, intr))
            if not success:
                return False, f"Detector failed on live frame {t_ns}."
            return True, f"Processed live frame {t_ns}."

        rospy.loginfo(f"[TRIGGER] Re-running bag detector ({reason}) on {self.bag_path}")
        success = bool(self.run_once())
        if not success:
            return False, f"Detector failed for bag {self.bag_path}."
        return True, f"Processed bag {self.bag_path}."

    def _cb_trigger_prediction(self, _msg: Empty) -> None:
        success, message = self._run_prediction(reason="topic")
        if success:
            rospy.loginfo(f"[TRIGGER] {message}")
        else:
            rospy.logwarn(f"[TRIGGER] {message}")

    def _srv_run_prediction(self, _req: Trigger) -> TriggerResponse:
        success, message = self._run_prediction(reason="service")
        return TriggerResponse(success=bool(success), message=str(message))

    def run_once(self):
        """Read bag, run SAM2, publish + save results."""
        if not self.bag_path:
            rospy.logerr("~bag_path is empty. Set it via rosrun _bag_path:=/path/to/file.bag")
            return False

        bag_path = Path(self.bag_path)
        if not bag_path.exists():
            rospy.logerr(f"Bag file not found: {bag_path}")
            return False

        # --- SAM2 client + health check ---
        client = SAM2Client(self.sam2_url)
        try:
            health = client.health_check()
            rospy.loginfo(f"[SAM2] health: {health}")
        except Exception as e:
            rospy.logwarn(f"SAM2 health check failed: {e}")
        try:
            auto_caps = client.auto_segment_capabilities()
            rospy.loginfo(f"[SAM] /segment/auto capabilities: {auto_caps}")
            if not auto_caps.get("supports_auto_segment", True):
                if self.calibration_mode == "segment_auto":
                    rospy.logwarn("This SAM server cannot create new table calibration via /segment/auto; choose calibration_mode:=auto or calibration_mode:=text_prompt, or point sam2_url at the full SAM2 server.")
                else:
                    rospy.logwarn("This SAM server cannot create new SAM2 detections via /segment/auto. Calibration can still use text-prompt mode, but uncached SAM2 detections still require the full SAM2 server.")
        except Exception as e:
            rospy.logwarn(f"SAM auto capability probe failed: {e}")
        if str(self.detector_mode).strip().lower() in {"sam3", "both"} or self.calibration_mode in {"auto", "text_prompt"}:
            try:
                caps = client.segment_file_capabilities()
                rospy.loginfo(f"[SAM] /segment/file capabilities: {caps}")
                if not caps.get("supports_text_prompt"):
                    rospy.logwarn("Server openapi does not advertise text_prompt on /segment/file; SAM3 and text-prompt table calibration may fail until the server is updated.")
            except Exception as e:
                rospy.logwarn(f"SAM capability probe failed: {e}")

        # --- Read frames from bag using native ROS1 rosbag ---
        rospy.loginfo(f"Opening bag: {bag_path}")
        depth_topic = self.depth_topic.strip() or None
        caminfo_topic = self.caminfo_topic.strip() or None

        frames = read_synced_frames_rosbag(
            bag_path=bag_path,
            rgb_topic=self.rgb_topic,
            depth_topic=depth_topic,
            caminfo_topic=caminfo_topic,
            max_frames=self.max_frames,
            rgb_stride=self.rgb_stride,
            sync_slop_sec=self.sync_slop_sec,
            min_interval_sec=self.min_interval_sec,
        )

        if not frames:
            rospy.logerr("No frames read from bag. Check topics, stride, and sync slop.")
            return False

        rospy.loginfo(f"Read {len(frames)} frame(s) from bag.")

        # --- Run shared processing core ---
        ros_pubs = {
            "debug_pub": self.debug_pub,
            "label_pub": self.label_pub,
            "rgb_pub": self.rgb_pub,
            "count_pub": self.count_pub,
            "table_mask_pub": self.table_mask_pub,
            "bridge": self.bridge,
        }

        process_frames(
            client=client,
            frames=frames,
            out_dir=self.out_dir,
            calib_path=self.calib_path,
            auto_model_size=self.auto_model_size,
            refine_model_size=self.refine_model_size,
            resize_max_side=self.resize_max_side,
            calibration_mode=self.calibration_mode,
            detector_mode=self.detector_mode,
            sam3_text_prompt=self.sam3_text_prompt,
            sam3_confidence_threshold=self.sam3_confidence_threshold,
            force_recalib=self.force_recalib,
            save_previews=self.save_previews,
            save_per_cube_images=self.save_per_cube_images,
            min_table_area_frac=self.min_table_area_frac,
            seed_x_frac=self.seed_x_frac,
            seed_y_frac=self.seed_y_frac,
            min_rel_area=self.min_rel_area,
            max_rel_area=self.max_rel_area,
            min_overlap=self.min_overlap,
            ws_fg_fraction=self.ws_fg_fraction,
            min_instance_area=self.min_instance_area,
            box_pad=self.box_pad,
            n_neg=self.n_neg,
            refine_mode=self.refine_mode,
            log_fn=rospy.loginfo,
            ros_pubs=ros_pubs,
        )
        return True

    def run_live(self):
        """Subscribe to live robot topics and process frames in real-time."""
        # --- SAM2 health check ---
        try:
            health = self.client.health_check()
            rospy.loginfo(f"[SAM2] health: {health}")
        except Exception as e:
            rospy.logwarn(f"SAM2 health check failed: {e}")
        try:
            auto_caps = self.client.auto_segment_capabilities()
            rospy.loginfo(f"[SAM] /segment/auto capabilities: {auto_caps}")
            if not auto_caps.get("supports_auto_segment", True):
                if self.calibration_mode == "segment_auto":
                    rospy.logwarn("This SAM server cannot create new table calibration via /segment/auto; choose calibration_mode:=auto or calibration_mode:=text_prompt, or point sam2_url at the full SAM2 server.")
                else:
                    rospy.logwarn("This SAM server cannot create new SAM2 detections via /segment/auto. Calibration can still use text-prompt mode, but uncached SAM2 detections still require the full SAM2 server.")
        except Exception as e:
            rospy.logwarn(f"SAM auto capability probe failed: {e}")
        if str(self.detector_mode).strip().lower() in {"sam3", "both"} or self.calibration_mode in {"auto", "text_prompt"}:
            try:
                caps = self.client.segment_file_capabilities()
                rospy.loginfo(f"[SAM] /segment/file capabilities: {caps}")
                if not caps.get("supports_text_prompt"):
                    rospy.logwarn("Server openapi does not advertise text_prompt on /segment/file; SAM3 and text-prompt table calibration may fail until the server is updated.")
            except Exception as e:
                rospy.logwarn(f"SAM capability probe failed: {e}")

        # --- Load or wait for calibration ---
        if self.calib_path.exists() and not self.force_recalib:
            self.calib = TableCalib.load(self.calib_path)
            rospy.loginfo(f"[CALIB] Loaded: {self.calib_path}")
            # Publish table mask immediately
            ros_pubs = {"bridge": self.bridge, "table_mask_pub": self.table_mask_pub}
            _publish_table_mask(ros_pubs, self.calib)
        else:
            rospy.loginfo("[CALIB] Will compute from first frame")

        # --- Set up synchronized subscribers ---
        depth_topic = self.depth_topic.strip() or None
        caminfo_topic = self.caminfo_topic.strip() or None

        if depth_topic and caminfo_topic:
            # Synchronize RGB + Depth + CameraInfo
            rospy.loginfo(f"Subscribing (synced): RGB={self.rgb_topic}, Depth={depth_topic}, Info={caminfo_topic}")
            rgb_sub = message_filters.Subscriber(self.rgb_topic, ROSImage)
            depth_sub = message_filters.Subscriber(depth_topic, ROSImage)
            info_sub = message_filters.Subscriber(caminfo_topic, ROSCameraInfo)
            
            ts = message_filters.ApproximateTimeSynchronizer(
                [rgb_sub, depth_sub, info_sub],
                queue_size=10,
                slop=self.sync_slop_sec
            )
            ts.registerCallback(self.synced_callback_with_depth)
        elif caminfo_topic:
            # Synchronize RGB + CameraInfo (no depth)
            rospy.loginfo(f"Subscribing (synced): RGB={self.rgb_topic}, Info={caminfo_topic}")
            rgb_sub = message_filters.Subscriber(self.rgb_topic, ROSImage)
            info_sub = message_filters.Subscriber(caminfo_topic, ROSCameraInfo)
            
            ts = message_filters.ApproximateTimeSynchronizer(
                [rgb_sub, info_sub],
                queue_size=10,
                slop=self.sync_slop_sec
            )
            ts.registerCallback(self.synced_callback_no_depth)
        else:
            # RGB only (no sync needed)
            rospy.loginfo(f"Subscribing: RGB={self.rgb_topic} (no depth/caminfo)")
            rospy.Subscriber(self.rgb_topic, ROSImage, self.rgb_only_callback, queue_size=1)

        rospy.loginfo("[LIVE] Listening for incoming images...")

    def synced_callback_with_depth(self, rgb_msg, depth_msg, info_msg):
        """Callback for synchronized RGB + Depth + CameraInfo."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        except Exception:
            try:
                bgr = self.bridge.imgmsg_to_cv2(rgb_msg, "passthrough")
                if len(bgr.shape) == 2 or bgr.shape[2] == 1:
                    return
                if bgr.shape[2] == 4:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
            except Exception:
                return

        try:
            depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough")
        except Exception:
            depth = None

        # Extract intrinsics
        K = info_msg.K
        intr = {
            "fx": float(K[0]), "fy": float(K[4]),
            "cx": float(K[2]), "cy": float(K[5]),
            "width": int(info_msg.width), "height": int(info_msg.height),
        }
        self.last_intr = intr

        t_ns = rgb_msg.header.stamp.to_nsec()
        self._store_latest_live_frame(bgr, depth, t_ns, intr)
        if self.continuous_mode:
            self.process_single_frame(bgr, depth, t_ns, intr)

    def synced_callback_no_depth(self, rgb_msg, info_msg):
        """Callback for synchronized RGB + CameraInfo (no depth)."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        except Exception:
            try:
                bgr = self.bridge.imgmsg_to_cv2(rgb_msg, "passthrough")
                if len(bgr.shape) == 2 or bgr.shape[2] == 1:
                    return
                if bgr.shape[2] == 4:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
            except Exception:
                return

        K = info_msg.K
        intr = {
            "fx": float(K[0]), "fy": float(K[4]),
            "cx": float(K[2]), "cy": float(K[5]),
            "width": int(info_msg.width), "height": int(info_msg.height),
        }
        self.last_intr = intr

        t_ns = rgb_msg.header.stamp.to_nsec()
        self._store_latest_live_frame(bgr, None, t_ns, intr)
        if self.continuous_mode:
            self.process_single_frame(bgr, None, t_ns, intr)

    def rgb_only_callback(self, rgb_msg):
        """Callback for RGB only (no depth or camera info)."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        except Exception:
            try:
                bgr = self.bridge.imgmsg_to_cv2(rgb_msg, "passthrough")
                if len(bgr.shape) == 2 or bgr.shape[2] == 1:
                    return
                if bgr.shape[2] == 4:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
            except Exception:
                return

        t_ns = rgb_msg.header.stamp.to_nsec()
        self._store_latest_live_frame(bgr, None, t_ns, self.last_intr)
        if self.continuous_mode:
            self.process_single_frame(bgr, None, t_ns, self.last_intr)

    def process_single_frame(self, bgr, depth, t_ns, intr):
        """Process a single frame from live topics."""
        self.frame_count += 1
        
        # Convert to RGB for SAM2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        
        # Optional resize
        rgb_r, intr_r, scale = resize_with_intrinsics(rgb, intr, self.resize_max_side)
        
        # --- Calibration (once) ---
        if self.calib is None:
            rospy.loginfo(f"[CALIB] Computing from current frame using mode={self.calibration_mode}...")
            try:
                self.calib = compute_table_calibration(
                    client=self.client,
                    image_rgb=rgb_r,
                    model_size=self.auto_model_size,
                    calibration_mode=self.calibration_mode,
                    min_table_area_frac=self.min_table_area_frac,
                    seed_x_frac=self.seed_x_frac,
                    seed_y_frac=self.seed_y_frac,
                )
                self.calib.save(self.calib_path)
                rospy.loginfo(f"[CALIB] Saved: {self.calib_path}")
                calib_dir = self.calib_path.parent
                calib_dir.mkdir(parents=True, exist_ok=True)
                if self.save_previews:
                    save_mask_png(calib_dir / "table_surface.png", self.calib.table_surface)
                    save_mask_png(calib_dir / "table_footprint.png", self.calib.table_footprint)
                    save_mask_png(calib_dir / "keep_mask.png", self.calib.keep_mask)
                    keep_vis = rgb_r.copy()
                    keep_vis[self.calib.keep_mask == 0] = (255, 255, 255)
                    cv2.imwrite(str(calib_dir / "keep_preview.png"),
                                cv2.cvtColor(keep_vis, cv2.COLOR_RGB2BGR))

                # Publish table mask
                ros_pubs = {"bridge": self.bridge, "table_mask_pub": self.table_mask_pub}
                _publish_table_mask(ros_pubs, self.calib)
            except Exception as e:
                rospy.logerr(f"[CALIB] Failed: {e}")
                return False
        
        # --- Detect cubes ---
        frames_dir = self.out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_tag = f"frame_{self.frame_count:05d}_t{t_ns}"

        depth_roi = None
        if depth is not None and self.calib is not None:
            depth = np.asarray(depth)
            x0, y0, x1, y1 = self.calib.keep_bbox
            x0 = int(np.clip(x0, 0, rgb_r.shape[1]))
            x1 = int(np.clip(x1, 0, rgb_r.shape[1]))
            y0 = int(np.clip(y0, 0, rgb_r.shape[0]))
            y1 = int(np.clip(y1, 0, rgb_r.shape[0]))
            if depth.shape[:2] != rgb_r.shape[:2]:
                depth_r = cv2.resize(depth, (rgb_r.shape[1], rgb_r.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                depth_r = depth
            if x1 > x0 and y1 > y0:
                depth_roi = np.squeeze(depth_r[y0:y1, x0:x1])
                if depth_roi.ndim != 2:
                    depth_roi = None

        primary_detector, detector_results = run_detectors_for_frame(
            client=self.client,
            image_rgb=rgb_r,
            calib=self.calib,
            detector_mode=self.detector_mode,
            auto_model_size=self.auto_model_size,
            refine_model_size=self.refine_model_size,
            sam3_text_prompt=self.sam3_text_prompt,
            sam3_confidence_threshold=self.sam3_confidence_threshold,
            sam3_debug_prompts=None,
            sam3_debug_modes=None,
            frames_dir=frames_dir,
            frame_tag=frame_tag,
            save_previews=self.save_previews,
            save_per_cube_images=self.save_per_cube_images,
            min_rel_area=self.min_rel_area,
            max_rel_area=self.max_rel_area,
            min_overlap=self.min_overlap,
            ws_fg_fraction=self.ws_fg_fraction,
            min_instance_area=self.min_instance_area,
            box_pad=self.box_pad,
            n_neg=self.n_neg,
            refine_mode=self.refine_mode,
            depth_roi=depth_roi,
            log_fn=rospy.loginfo,
        )
        primary_result = detector_results[primary_detector]
        if primary_result.get("error"):
            rospy.logerr(f"[DETECT] {primary_detector} failed: {primary_result['error']}")
            if len(detector_results) == 1:
                return False

        cube_masks_u8 = primary_result["cube_masks_u8"]
        cube_bboxes = primary_result["cube_bboxes"]
        N = int(primary_result["n_cubes"])
        cube_masks_full_bool = [(m > 0) for m in cube_masks_u8]
        rospy.loginfo(f"[OK] {frame_tag}: detector={primary_detector} cubes={N}")

        # --- Publish to ROS topics ---
        ros_pubs = {
            "debug_pub": self.debug_pub,
            "label_pub": self.label_pub,
            "rgb_pub": self.rgb_pub,
            "count_pub": self.count_pub,
            "table_mask_pub": self.table_mask_pub,
            "bridge": self.bridge,
        }
        _publish_ros_debug(ros_pubs, rgb_r, cube_masks_full_bool, cube_bboxes, N, detector_label=primary_detector.upper())
        return True


# =============================================================================
# Argparse CLI main (pure-Python mode, no ROS dependency required)
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description="SAM2/SAM3 cube+table segmentation from ROS bags. "
                    "Supports both pure-Python (rosbags) and native ROS1 (rosbag) readers.")

    ap.add_argument("--bag", required=True, type=str, help="ROS1 .bag file OR ROS2 bag folder")
    ap.add_argument("--rgb-topic", required=True, type=str)
    ap.add_argument("--depth-topic", default="", type=str)
    ap.add_argument("--caminfo-topic", default="", type=str)

    ap.add_argument("--sam2-url", default="http://localhost:8000", type=str)
    ap.add_argument("--model-size", default="tiny", type=str,
                    help="Model size for /segment/auto + /segment (e.g. tiny/small/base_plus/large)")
    ap.add_argument("--auto-model-size", default="", type=str,
                    help="Override model size for /segment/auto")
    ap.add_argument("--refine-model-size", default="", type=str,
                    help="Override model size for /segment refinement")
    ap.add_argument("--calibration-mode", default=DEFAULT_CALIBRATION_MODE, choices=sorted(ALLOWED_CALIBRATION_MODES), type=str,
                    help="Table calibration mode: auto uses /segment/auto when available and falls back to text-prompt table segmentation; segment_auto forces /segment/auto; text_prompt forces the lightweight /segment/file path.")
    ap.add_argument("--detector-mode", default="sam2", choices=["sam2", "sam3", "both"], type=str,
                    help="Cube detector to run. Uncached SAM2 detection still requires /segment/auto.")
    ap.add_argument("--sam3-text-prompt", default="cube", type=str,
                    help="Text prompt sent to SAM3 when --detector-mode uses sam3.")
    ap.add_argument("--sam3-confidence-threshold", default=0.55, type=float,
                    help="Confidence threshold sent to SAM3 text-prompt inference.")

    ap.add_argument("--out-dir", default="./out", type=str)
    ap.add_argument("--calib-path", default="", type=str)
    ap.add_argument("--force-recalib", action="store_true")
    ap.add_argument("--max-frames", default=1, type=int)
    ap.add_argument("--rgb-stride", default=10, type=int,
                    help="Used only when --min-interval-sec is 0 (every Nth frame)")
    ap.add_argument("--min-interval-sec", default=0.0, type=float,
                    help="When > 0, take one frame every N seconds of bag time (e.g. 5.0 = every 5s through the bag)")
    ap.add_argument("--sync-slop-sec", default=0.15, type=float)
    ap.add_argument("--resize-max-side", default=0, type=int,
                    help="Resize max side for processing (0 disables)")

    # table tuning
    ap.add_argument("--min-table-area-frac", default=0.08, type=float)
    ap.add_argument("--seed-x-frac", default=0.55, type=float)
    ap.add_argument("--seed-y-frac", default=0.70, type=float)

    # cube tuning
    ap.add_argument("--min-rel-area", default=0.00005, type=float)
    ap.add_argument("--max-rel-area", default=0.05, type=float)
    ap.add_argument("--min-overlap", default=0.45, type=float)
    ap.add_argument("--ws-fg-fraction", default=0.38, type=float)
    ap.add_argument("--min-instance-area", default=60, type=int)
    ap.add_argument("--box-pad", default=8, type=int)
    ap.add_argument("--n-neg", default=8, type=int)
    ap.add_argument("--refine-mode", default="off", choices=["off", "safe"], type=str,
                    help="off=union+cleanup only; safe=SAM refinement with strict gates")

    ap.add_argument("--no-health-check", action="store_true")
    ap.add_argument("--save-previews", action="store_true",
                    help="Write PNG previews (overlay, combined_mask per frame)")
    ap.add_argument("--save-per-cube-images", action="store_true",
                    help="Also save per-cube debug images (cube*_raw, cube*_final). Frame-level debug (union, sure_fg, inst_*) is saved when --save-previews is set.")

    # --- Reader selection ---
    ap.add_argument("--use-rosbags", action="store_true",
                    help="Force pure-Python rosbags reader (default when ROS1 is unavailable)")
    ap.add_argument("--use-rosbag", action="store_true",
                    help="Force native ROS1 rosbag reader (requires rospy + cv_bridge)")

    args = ap.parse_args()

    bag_path = Path(args.bag)
    if not bag_path.exists():
        raise SystemExit(f"Bag path does not exist: {bag_path}")

    rgb_topic = args.rgb_topic.strip()
    depth_topic = args.depth_topic.strip() or None
    caminfo_topic = args.caminfo_topic.strip() or None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calib_path = Path(args.calib_path) if args.calib_path else (out_dir / "calib" / "table_calib_sam2.npz")
    resize_max_side = None if args.resize_max_side <= 0 else int(args.resize_max_side)

    auto_model_size = args.auto_model_size.strip() or args.model_size
    refine_model_size = args.refine_model_size.strip() or args.model_size

    client = SAM2Client(args.sam2_url)
    calibration_mode = normalize_calibration_mode(args.calibration_mode)

    if not args.no_health_check:
        try:
            health = client.health_check()
            print("[SAM2] health:", health)
        except Exception as e:
            print(f"[WARN] SAM2 health check failed: {e}", file=sys.stderr)
    try:
        auto_caps = client.auto_segment_capabilities()
        print("[SAM] /segment/auto capabilities:", auto_caps)
        if not auto_caps.get("supports_auto_segment", True):
            if calibration_mode == "segment_auto":
                print("[WARN] This SAM server cannot create new table calibration via /segment/auto; choose --calibration-mode auto or text_prompt, or point --sam2-url at the full SAM2 server.", file=sys.stderr)
            else:
                print("[WARN] This SAM server cannot create new SAM2 detections via /segment/auto. Calibration can still use text-prompt mode, but uncached SAM2 detections still require the full SAM2 server.", file=sys.stderr)
    except Exception as e:
        print(f"[WARN] SAM auto capability probe failed: {e}", file=sys.stderr)
    if args.detector_mode in {"sam3", "both"} or calibration_mode in {"auto", "text_prompt"}:
        try:
            caps = client.segment_file_capabilities()
            print("[SAM] /segment/file capabilities:", caps)
            if not caps.get("supports_text_prompt"):
                print("[WARN] Server openapi does not advertise text_prompt on /segment/file; SAM3 and text-prompt table calibration may fail until the server is updated.", file=sys.stderr)
        except Exception as e:
            print(f"[WARN] SAM capability probe failed: {e}", file=sys.stderr)

    # --- Choose bag reader: native ROS1 rosbag vs pure-Python rosbags ---
    use_native_rosbag = False
    if args.use_rosbag:
        # User explicitly requested native rosbag
        if not _HAS_ROS:
            raise SystemExit("--use-rosbag requires rospy + rosbag + cv_bridge (not found).")
        use_native_rosbag = True
    elif args.use_rosbags:
        # User explicitly requested pure-Python rosbags
        if not _HAS_ROSBAGS:
            raise SystemExit("--use-rosbags requires 'rosbags' package (pip install rosbags rosbags-image).")
        use_native_rosbag = False
    else:
        # Auto-detect: prefer native rosbag when available (for .bag files),
        # fall back to rosbags, error if neither is installed.
        if _HAS_ROS and str(bag_path).endswith(".bag"):
            use_native_rosbag = True
            print("[INFO] Using native ROS1 rosbag reader (rospy available).")
        elif _HAS_ROSBAGS:
            print("[INFO] Using pure-Python rosbags reader.")
        elif _HAS_ROS:
            use_native_rosbag = True
            print("[INFO] Using native ROS1 rosbag reader (rosbags not installed).")
        else:
            raise SystemExit("Neither rosbags nor rospy+rosbag are available. Install one of them.")

    min_interval_sec = float(args.min_interval_sec)
    if use_native_rosbag:
        frames = read_synced_frames_rosbag(
            bag_path=bag_path,
            rgb_topic=rgb_topic,
            depth_topic=depth_topic,
            caminfo_topic=caminfo_topic,
            max_frames=int(args.max_frames),
            rgb_stride=int(args.rgb_stride),
            sync_slop_sec=float(args.sync_slop_sec),
            min_interval_sec=min_interval_sec,
        )
    else:
        frames = read_synced_frames(
            bag_path=bag_path,
            rgb_topic=rgb_topic,
            depth_topic=depth_topic,
            caminfo_topic=caminfo_topic,
            max_frames=int(args.max_frames),
            rgb_stride=int(args.rgb_stride),
            sync_slop_sec=float(args.sync_slop_sec),
            min_interval_sec=min_interval_sec,
        )

    if not frames:
        raise SystemExit("No frames read from bag. Check topics, stride, and sync slop.")

    # --- Run shared processing core ---
    process_frames(
        client=client,
        frames=frames,
        out_dir=out_dir,
        calib_path=calib_path,
        auto_model_size=auto_model_size,
        refine_model_size=refine_model_size,
        resize_max_side=resize_max_side,
        calibration_mode=calibration_mode,
        detector_mode=args.detector_mode,
        sam3_text_prompt=args.sam3_text_prompt,
        sam3_confidence_threshold=float(args.sam3_confidence_threshold),
        force_recalib=args.force_recalib,
        save_previews=args.save_previews,
        save_per_cube_images=args.save_per_cube_images,
        min_table_area_frac=float(args.min_table_area_frac),
        seed_x_frac=float(args.seed_x_frac),
        seed_y_frac=float(args.seed_y_frac),
        min_rel_area=float(args.min_rel_area),
        max_rel_area=float(args.max_rel_area),
        min_overlap=float(args.min_overlap),
        ws_fg_fraction=float(args.ws_fg_fraction),
        min_instance_area=int(args.min_instance_area),
        box_pad=int(args.box_pad),
        n_neg=int(args.n_neg),
        refine_mode=args.refine_mode,
    )


# =============================================================================
# Entry point: auto-detect ROS node vs standalone CLI
# =============================================================================

if __name__ == "__main__":
    # Detect ROS launch: rosrun / roslaunch pass args with ':=' syntax
    # (e.g. _bag_path:=/path  or  __name:=node_name).
    # Plain CLI uses '--' style args, so ':=' is a reliable indicator.
    _has_ros_args = any(":=" in a for a in sys.argv[1:])

    if _has_ros_args and _HAS_ROS:
        # Launched as a ROS node (rosrun / roslaunch)
        SAM2PipelineROSNode()
    else:
        # Launched as a plain CLI script
        main()
