# SAM2 + SAM3 Docker for Cube Perception

Docker container exposing:

- `SAM 2.1` for high-recall automatic mask generation
- `SAM 3` for best-available prompted refinement and optional text grounding

The service keeps the existing REST API shape so the cube perception pipeline can keep using `http://localhost:8000` or `http://sam2-server:8000`.

## What Changed

- The image now installs both upstream repos:
  - `facebookresearch/sam2` pinned to `2b90b9f5ceec907a1c18123530e92e794ad901a4`
  - `facebookresearch/sam3` pinned to `f6e51f59500a87c576c2df2323ce56b9fd7a12de`
- `/segment/auto` stays on SAM2 because the cube pipeline depends on SAM2 automatic mask generation.
- `/segment` now accepts `model_size="sam3"` for higher-quality point/box refinement.
- `/segment` also supports SAM3 text prompting via `text_prompt`.
- Compose defaults are tuned for recall on small tabletop cubes instead of speed.

## SAM3 Access

SAM3 checkpoints are gated on Hugging Face. Before using `model_size="sam3"`:

1. Request access to `facebook/sam3` on Hugging Face.
2. Export a token on the host:

```bash
export HF_TOKEN=hf_xxx
```

3. Build and run:

```bash
docker compose up --build -d
```

The Hugging Face cache is persisted under `./model_cache/huggingface`.

## Quality-Focused Defaults

`docker-compose.yml` is set up for better cube recall:

- `SAM2_AUTO_POINTS_PER_SIDE=64`
- `SAM2_AUTO_CROP_N_LAYERS=1`
- `SAM2_AUTO_USE_M2M=true`
- lower `min_mask_region_area`
- `SAM3_CONFIDENCE_THRESHOLD=0.45`

These are slower than the old setup, but materially better for small object proposals.

## Recommended Cube Pipeline Settings

For highest-quality results, run the perception pipeline with:

```bash
python3 cube_table_sam2_api_pipeline.py \
  --bag /data/zed.bag \
  --rgb-topic /camera/color/image_rect_color \
  --depth-topic /camera/depth/depth_registered \
  --caminfo-topic /camera/depth/camera_info \
  --sam2-url http://localhost:8000 \
  --auto-model-size large \
  --refine-model-size sam3 \
  --refine-mode safe \
  --min-overlap 0.45 \
  --min-instance-area 40 \
  --box-pad 12 \
  --n-neg 12 \
  --out-dir /data/out
```

Recommended model split:

- `auto_model_size=large`: best SAM2 proposal quality
- `refine_model_size=sam3`: best prompted refinement quality

## API

- `GET /health`
- `GET /models`
- `POST /segment`
- `POST /segment/file`
- `POST /segment/auto`

### `POST /segment`

Supported `model_size` values:

- `tiny`
- `small`
- `base_plus`
- `large`
- `sam3`

Examples:

- SAM2 prompted segmentation:

```json
{
  "image_base64": "<base64>",
  "points": [{"x": 320, "y": 240, "label": 1}],
  "boxes": [{"x1": 100, "y1": 100, "x2": 400, "y2": 400}],
  "model_size": "large",
  "multimask_output": true
}
```

- SAM3 prompted refinement:

```json
{
  "image_base64": "<base64>",
  "points": [{"x": 320, "y": 240, "label": 1}],
  "boxes": [{"x1": 100, "y1": 100, "x2": 400, "y2": 400}],
  "model_size": "sam3",
  "multimask_output": true
}
```

- SAM3 text grounding:

```json
{
  "image_base64": "<base64>",
  "model_size": "sam3",
  "text_prompt": "cube",
  "confidence_threshold": 0.45
}
```

## Lightweight mode (Roboflow API only)

If you use the **Roboflow API** for SAM2/SAM3 (no local models), you can run a minimal proxy that keeps the same REST API but forwards all inference to Roboflow. No GPU, no PyTorch, no model loading — typically **&lt;200 MB RAM** and minimal CPU.

1. Set your Roboflow API key in `.env`:

```bash
ROBOFLOW_API_KEY=your_roboflow_api_key
```

2. Build and run the lightweight stack:

```bash
docker compose -f docker-compose.roboflow.yml up -d
```

- Same endpoints: `/health`, `/segment`, `/segment/file`. Your existing clients (e.g. `client_example.py`, Franka pipeline) work unchanged.
- `/segment/auto` is **not** available in this mode (returns 501). Use the full image above if you need automatic mask generation, or call `/segment` with points/boxes from your detector.

Optional: `ROBOFLOW_API_URL` (default `https://serverless.roboflow.com`) if you use a different inference host.

## Notes

- Container name and URL stay `sam2-server` for compatibility with the existing client code.
- If `HF_TOKEN` is missing, SAM2 endpoints still work; only SAM3 requests will fail.
