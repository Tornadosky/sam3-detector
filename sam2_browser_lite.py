#!/usr/bin/env python3
"""
Lightweight SAM2/SAM3 browser for focused ROS bag debugging.

This script reuses the main processing backend from `sam2_browser.py`,
but keeps the UI minimal so you can quickly:
- pick specific bags
- run SAM2, SAM3, or both
- compare debug artifacts per frame to identify detector failures
"""

import argparse
import json
import mimetypes
import threading
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

import sam2_browser as core


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SAM2 Browser Lite</title>
  <link rel="stylesheet" href="/styles.css" />
</head>
<body>
  <main class="shell">
    <h1>SAM2 Browser Lite</h1>
    <p class="subtitle">Pick specific bags, run SAM2/SAM3, and inspect debug images fast.</p>

    <section class="panel">
      <h2>Run Setup</h2>
      <div class="row">
        <label>Detector
          <select id="detector-mode">
            <option value="sam2">SAM2</option>
            <option value="sam3" selected>SAM3</option>
            <option value="both">Both</option>
          </select>
        </label>
        <label>Max frames
          <input id="max-frames" type="number" min="1" value="20" />
        </label>
        <label>SAM server URL
          <input id="sam2-url" type="text" value="http://localhost:8000" />
        </label>
      </div>
      <div class="row">
        <label class="wide">Selected bags (Ctrl/Cmd click for multiple)
          <select id="bag-list" multiple size="10"></select>
        </label>
      </div>
      <div class="row">
        <button id="refresh-btn">Refresh bags</button>
        <button id="run-btn" class="primary">Run selected bags</button>
      </div>
      <pre id="job-log" class="log">Idle.</pre>
    </section>

    <section class="panel">
      <h2>Results</h2>
      <div class="row">
        <label>Run
          <select id="run-select"></select>
        </label>
        <label>Camera
          <select id="camera-select"></select>
        </label>
        <label>Frame
          <select id="frame-select"></select>
        </label>
      </div>
      <div id="frame-meta" class="meta"></div>
      <div id="grid" class="grid"></div>
      <div id="extras" class="extras"></div>
    </section>
  </main>
  <script src="/app.js"></script>
</body>
</html>
"""


INDEX_CSS = """
body { font-family: Arial, sans-serif; margin: 0; background: #f7f7f7; color: #222; }
.shell { max-width: 1200px; margin: 20px auto; padding: 0 16px 28px; }
h1 { margin: 0 0 8px; }
.subtitle { margin: 0 0 16px; color: #555; }
.panel { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 14px; margin-bottom: 14px; }
.row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
label { display: flex; flex-direction: column; gap: 4px; font-size: 14px; min-width: 200px; }
label.wide { min-width: 600px; flex: 1; }
input, select, button { font-size: 14px; padding: 6px 8px; }
button { cursor: pointer; }
button.primary { background: #0f766e; border: 1px solid #0f766e; color: white; }
.log { background: #111; color: #c8facc; min-height: 120px; max-height: 220px; overflow: auto; padding: 8px; margin: 0; }
.meta { margin: 8px 0; font-size: 13px; color: #444; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
.card { border: 1px solid #ddd; border-radius: 6px; padding: 8px; background: #fff; }
.card h3 { margin: 0 0 8px; font-size: 14px; }
.card img { width: 100%; border-radius: 4px; border: 1px solid #e7e7e7; background: #fafafa; }
.badge { display: inline-block; padding: 2px 6px; border-radius: 4px; background: #eee; margin-right: 6px; font-size: 12px; }
.err { color: #9f1239; font-weight: 600; }
.extras { margin-top: 10px; display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
"""


INDEX_JS = """
const state = {
  bags: [],
  runs: [],
  selectedRun: null,
  selectedPayload: null,
};

const el = (id) => document.getElementById(id);

function artifactUrl(runId, relPath) {
  if (!runId || !relPath) return "";
  return `/artifacts/${encodeURIComponent(runId)}/${relPath.split("/").map(encodeURIComponent).join("/")}`;
}

async function getJson(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function selectedBagRelpaths() {
  return [...el("bag-list").selectedOptions].map((o) => o.value);
}

function renderBags() {
  const list = el("bag-list");
  list.innerHTML = state.bags.map((b) => `<option value="${b.relpath}">${b.relpath}</option>`).join("");
}

function renderRuns() {
  const runSelect = el("run-select");
  runSelect.innerHTML = state.runs.map((r) =>
    `<option value="${r.id}">${r.id} | ${r.bag_relpath} | ${r.detector_mode || "?"}</option>`
  ).join("");
  if (state.runs.length > 0 && !state.selectedRun) {
    state.selectedRun = state.runs[0].id;
    runSelect.value = state.selectedRun;
  }
}

function imageCard(title, src, extra = "") {
  if (!src) return "";
  return `<div class="card"><h3>${title}</h3><img src="${src}" />${extra}</div>`;
}

function renderFrame() {
  const payload = state.selectedPayload;
  if (!payload?.manifest?.cameras?.length) {
    el("camera-select").innerHTML = "";
    el("frame-select").innerHTML = "";
    el("frame-meta").textContent = "No manifest loaded.";
    el("grid").innerHTML = "";
    el("extras").innerHTML = "";
    return;
  }

  const cameras = payload.manifest.cameras;
  const camSelect = el("camera-select");
  if (!camSelect.value || !cameras.find((c) => c.key === camSelect.value))
    camSelect.value = cameras[0].key;
  camSelect.innerHTML = cameras.map((c) => `<option value="${c.key}">${c.label}</option>`).join("");
  if (!camSelect.value) camSelect.value = cameras[0].key;

  const camera = cameras.find((c) => c.key === camSelect.value) || cameras[0];
  const frames = camera.frames || [];
  const frameSelect = el("frame-select");
  frameSelect.innerHTML = frames.map((f) => `<option value="${f.frame_idx}">#${f.frame_idx} t=${f.timestamp_ns}</option>`).join("");
  if (!frameSelect.value || !frames.find((f) => String(f.frame_idx) === frameSelect.value))
    frameSelect.value = frames.length ? String(frames[0].frame_idx) : "";
  const frame = frames.find((f) => String(f.frame_idx) === frameSelect.value);
  if (!frame) return;

  const det = frame.detector_results || {};
  const sam2 = det.sam2 || null;
  const sam3 = det.sam3 || null;

  const runId = payload.id;
  el("frame-meta").innerHTML = [
    `<span class="badge">Bag: ${payload.bag_relpath}</span>`,
    `<span class="badge">Camera: ${camera.label}</span>`,
    `<span class="badge">Frame: ${frame.frame_idx}</span>`,
    `<span class="badge">Primary: ${frame.primary_detector}</span>`,
  ].join(" ");

  const cards = [];
  cards.push(imageCard("Raw RGB", artifactUrl(runId, frame.raw_rgb)));
  cards.push(imageCard("Table Mask", artifactUrl(runId, frame.table_mask)));
  if (sam2) {
    cards.push(imageCard("SAM2 Overlay", artifactUrl(runId, sam2.overlay), sam2.error ? `<p class="err">${sam2.error}</p>` : ""));
    cards.push(imageCard("SAM2 Combined Mask", artifactUrl(runId, sam2.combined_mask)));
  }
  if (sam3) {
    cards.push(imageCard("SAM3 Overlay", artifactUrl(runId, sam3.overlay), sam3.error ? `<p class="err">${sam3.error}</p>` : ""));
    cards.push(imageCard("SAM3 Combined Mask", artifactUrl(runId, sam3.combined_mask)));
  }
  el("grid").innerHTML = cards.filter(Boolean).join("");

  const extras = [];
  for (const [name, entry] of Object.entries(det)) {
    for (const item of (entry.extra_debug || [])) {
      extras.push(imageCard(`${name.toUpperCase()}: ${item.label}`, artifactUrl(runId, item.path)));
    }
  }
  el("extras").innerHTML = extras.join("");
}

async function refreshState() {
  const data = await getJson("/api/state");
  state.bags = data.bags || [];
  state.runs = data.run_history || [];
  renderBags();
  renderRuns();
  const job = data.active_job;
  el("job-log").textContent = job ? (job.logs || []).join("\\n") : "Idle.";
}

async function loadRun() {
  const runId = el("run-select").value;
  if (!runId) return;
  state.selectedRun = runId;
  state.selectedPayload = await getJson(`/api/runs/${encodeURIComponent(runId)}`);
  renderFrame();
}

async function runSelectedBags() {
  const bags = selectedBagRelpaths();
  if (!bags.length) {
    alert("Select at least one bag.");
    return;
  }
  await getJson("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      bags,
      settings: {
        detector_mode: el("detector-mode").value,
        max_frames: Number(el("max-frames").value || 20),
        sam2_url: el("sam2-url").value.trim() || "http://localhost:8000",
      },
    }),
  });
  await refreshState();
}

el("refresh-btn").addEventListener("click", async () => {
  await refreshState();
});
el("run-btn").addEventListener("click", async () => {
  try {
    await runSelectedBags();
  } catch (err) {
    alert(err.message || String(err));
  }
});
el("run-select").addEventListener("change", async () => {
  await loadRun();
});
el("camera-select").addEventListener("change", renderFrame);
el("frame-select").addEventListener("change", renderFrame);

setInterval(refreshState, 3000);
refreshState().then(loadRun).catch((err) => {
  el("job-log").textContent = err.message || String(err);
});
"""


class LiteJobState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = False
        self.job_id: Optional[str] = None
        self.logs: List[str] = []
        self.started_at: Optional[str] = None
        self.finished_at: Optional[str] = None
        self.bags_total = 0
        self.bags_done = 0

    def add_log(self, message: str) -> None:
        stamp = datetime.utcnow().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        with self.lock:
            self.logs.append(line)
            self.logs = self.logs[-400:]
        print(line, flush=True)

    def snapshot(self) -> Optional[Dict]:
        with self.lock:
            if not self.job_id:
                return None
            return {
                "id": self.job_id,
                "active": self.active,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "bags_total": self.bags_total,
                "bags_done": self.bags_done,
                "logs": list(self.logs),
            }

    def start(self, bags_total: int) -> None:
        with self.lock:
            if self.active:
                raise RuntimeError("A lite job is already active.")
            self.active = True
            self.job_id = datetime.utcnow().strftime("lite-%Y%m%d-%H%M%S-%f")
            self.logs = []
            self.started_at = datetime.utcnow().isoformat() + "Z"
            self.finished_at = None
            self.bags_total = bags_total
            self.bags_done = 0

    def finish(self) -> None:
        with self.lock:
            self.active = False
            self.finished_at = datetime.utcnow().isoformat() + "Z"

    def advance(self) -> None:
        with self.lock:
            self.bags_done += 1


JOB = LiteJobState()


def json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, indent=2).encode("utf-8")


def run_lite_job(bags: List[str], settings: Dict) -> None:
    try:
        JOB.add_log(f"Starting job with {len(bags)} bag(s)")
        normalized = core.normalize_run_settings(settings)
        for idx, bag_relpath in enumerate(bags, start=1):
            JOB.add_log(f"[{idx}/{len(bags)}] Inspecting {bag_relpath}")
            bag_path = core.resolve_bag_path(bag_relpath)
            bag_info = core.inspect_bag(bag_relpath)
            stream_keys = [s["key"] for s in bag_info.get("processable_streams", [])]
            if not stream_keys:
                JOB.add_log(f"[{idx}/{len(bags)}] Skipped: no runnable camera stream")
                JOB.advance()
                continue

            # Keep this lightweight by defaulting to the first detected stream.
            selected_stream = [stream_keys[0]]
            JOB.add_log(f"[{idx}/{len(bags)}] Running stream key={selected_stream[0]}")
            run = core.RUN_MANAGER.create_run(bag_relpath)
            core.RUN_MANAGER.log(run.id, f"[Lite] Created run for {bag_relpath}")
            core.execute_run(run, bag_path, bag_info, selected_stream, normalized)
            run_state = core.RUN_MANAGER.get_run(run.id)
            if run_state and run_state.status == "completed":
                JOB.add_log(f"[{idx}/{len(bags)}] Completed run={run.id}")
            else:
                reason = run_state.error if run_state else "unknown error"
                JOB.add_log(f"[{idx}/{len(bags)}] Failed run={run.id} reason={reason}")
            JOB.advance()
        JOB.add_log("Job completed.")
    except Exception as exc:
        JOB.add_log(f"Job error: {exc.__class__.__name__}: {exc}")
    finally:
        JOB.finish()


class AppHandler(BaseHTTPRequestHandler):
    server_version = "SAMBrowserLite/1.0"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, status: int, content: bytes, content_type: str = "text/plain; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, status: int, payload: Dict) -> None:
        self._send(status, json_bytes(payload), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(HTTPStatus.OK, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/styles.css":
            self._send(HTTPStatus.OK, INDEX_CSS.encode("utf-8"), "text/css; charset=utf-8")
            return
        if parsed.path == "/app.js":
            self._send(HTTPStatus.OK, INDEX_JS.encode("utf-8"), "application/javascript; charset=utf-8")
            return
        if parsed.path == "/api/state":
            active = core.RUN_MANAGER.active_run()
            payload = {
                "bags": core.list_bags(),
                "active_run": active.to_dict() if active else None,
                "run_history": core.persisted_run_summaries(),
                "active_job": JOB.snapshot(),
            }
            self._send_json(HTTPStatus.OK, payload)
            return
        if parsed.path.startswith("/api/runs/"):
            run_id = unquote(parsed.path.split("/", 3)[3])
            run = core.RUN_MANAGER.get_run(run_id)
            if run is not None:
                self._send_json(HTTPStatus.OK, run.to_dict())
                return
            payload = core.persisted_run_payload(run_id)
            if payload is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                return
            self._send_json(HTTPStatus.OK, payload)
            return
        if parsed.path.startswith("/artifacts/"):
            self._serve_artifact(parsed.path)
            return
        if parsed.path == "/api/bag":
            query = parse_qs(parsed.query)
            relpath = query.get("path", [""])[0]
            if not relpath:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing path query parameter"})
                return
            try:
                self._send_json(HTTPStatus.OK, core.inspect_bag(relpath))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/jobs":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            bags = payload.get("bags") or []
            if not isinstance(bags, list) or not bags:
                raise ValueError("Provide non-empty 'bags' list.")
            settings = core.normalize_run_settings(payload.get("settings", {}))
            JOB.start(len(bags))
            worker = threading.Thread(target=run_lite_job, args=(bags, settings), daemon=True)
            worker.start()
            self._send_json(HTTPStatus.OK, {"job": JOB.snapshot()})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _serve_artifact(self, request_path: str) -> None:
        parts = request_path.split("/")
        if len(parts) < 4:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid artifact path"})
            return
        run_id = unquote(parts[2])
        rel_parts = [unquote(part) for part in parts[3:]]
        run_dir = (core.RUNS_ROOT / run_id).resolve()
        try:
            target = (run_dir.joinpath(*rel_parts)).resolve()
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid artifact path"})
            return
        if run_dir not in target.parents and target != run_dir:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Artifact path escapes run dir"})
            return
        if not target.exists() or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Artifact not found"})
            return
        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, target.read_bytes(), content_type)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lightweight browser for SAM2/SAM3 ROS bag debugging")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", default=8766, type=int, help="HTTP port")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class ReuseAddrServer(ThreadingHTTPServer):
        allow_reuse_address = True
    server = ReuseAddrServer((args.host, args.port), AppHandler)
    print(f"SAM2 Browser Lite listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
