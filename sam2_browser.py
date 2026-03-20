#!/usr/bin/env python3
"""
Browser UI for offline SAM2/SAM3 cube perception runs.

This server:
- lists ROS bag files under /opt/ros_ws/rosbags
- inspects camera-related topics in a selected bag
- auto-detects runnable camera streams (RGB + depth + camera_info)
- runs the shared SAM segmentation pipeline per selected camera
- computes per-frame cube-pose debug overlays offline
- serves one browser page with bag info, frame selectors, and image grids

No external web framework is required.
"""

import argparse
import json
import mimetypes
import os
import shutil
import sys
import threading
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse, unquote

import cv2
import numpy as np
import rosbag
import rospy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import Quaternion as GeoQuaternion
from geometry_msgs.msg import TransformStamped, Vector3

import multi_view_cube_instance_pose_from_sam_topics_v2 as multiview_pose
import cube_table_sam2_api_pipeline as sam2_pipe

if not rospy.rostime.is_rostime_initialized():
    rospy.rostime.set_rostime_initialized(True)


SCRIPT_PATH = Path(__file__).resolve()
PACKAGE_DIR = SCRIPT_PATH.parent.parent
ROS_WS_DIR = PACKAGE_DIR.parent.parent
BAGS_ROOT = ROS_WS_DIR / "rosbags"
RUNS_ROOT = ROS_WS_DIR / "browser_runs"
DEFAULT_SAM2_URL = "http://localhost:8000"
DEFAULT_TARGET_FRAME = "fr3_link0"
DEFAULT_CUBE_SIZE = 0.045
DEFAULT_MAX_FRAMES = 30
DEFAULT_MIN_INTERVAL_SEC = 10.0
DEFAULT_SYNC_SLOP_SEC = 0.15
DEFAULT_MULTIVIEW_MATCH_SLOP_SEC = 0.5
DEFAULT_MULTIVIEW_SOLVER = "multi_view_cube_instance_pose_from_sam_topics_v2"
DEFAULT_MULTIVIEW_METHOD = "multiview_cube_instance_pose"
DEFAULT_MODEL_SIZE = os.environ.get("SAM_BROWSER_MODEL_SIZE", "small").strip() or "small"
_resize_max_side_env = int(os.environ.get("SAM_BROWSER_RESIZE_MAX_SIDE", "1024") or "1024")
DEFAULT_RESIZE_MAX_SIDE = None if _resize_max_side_env <= 0 else _resize_max_side_env
DEFAULT_CALIBRATION_MODE = "text_prompt"
ALLOWED_DETECTOR_MODES = {"sam2", "sam3", "both"}
ALLOWED_CALIBRATION_MODES = {"auto", "segment_auto", "text_prompt"}

RUNS_ROOT.mkdir(parents=True, exist_ok=True)

BRIDGE = CvBridge()


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SAM Browser</title>
  <link rel="stylesheet" href="/styles.css" />
</head>
<body>
  <div class="page-shell">
    <header class="hero">
      <div>
        <p class="eyebrow">Cube Perception Browser</p>
        <h1>SAM2 and SAM3 bag inspection in one page</h1>
        <p class="hero-copy">
          Select a ROS bag, inspect camera topics, run the shared SAM pipeline with SAM2, SAM3,
          or both detectors, and compare segmentation plus pose debug outputs side by side.
        </p>
      </div>
      <div class="hero-status" id="hero-status">
        <div class="status-pill idle">Idle</div>
        <div class="status-meta">No run active</div>
      </div>
    </header>

    <section class="panel controls">
      <div class="control-grid">
        <label>
          <span>ROS bag</span>
          <select id="bag-select"></select>
        </label>
        <label>
          <span>Max frames</span>
          <input id="max-frames" type="number" min="1" step="1" value="30" />
        </label>
        <label>
          <span>Min interval (s)</span>
          <input id="min-interval" type="number" min="0" step="0.5" value="10" />
        </label>
        <label>
          <span>Target frame</span>
          <input id="target-frame" type="text" value="fr3_link0" />
        </label>
        <label>
          <span>Cube size (m)</span>
          <input id="cube-size" type="number" min="0.001" step="0.001" value="0.045" />
        </label>
        <label>
          <span>SAM Server URL</span>
          <input id="sam2-url" type="text" value="http://localhost:8000" />
        </label>
        <label>
          <span>SAM3 prompt</span>
          <input id="sam3-text-prompt" type="text" value="cube" />
        </label>
        <label>
          <span>SAM3 confidence</span>
          <input id="sam3-confidence" type="number" min="0" max="1" step="0.01" value="0.55" />
        </label>
        <label>
          <span>SAM3 debug prompts</span>
          <input id="sam3-debug-prompts" type="text" value="" placeholder="cube, cubes, block cube" />
        </label>
        <label>
          <span>SAM3 probe modes</span>
          <select id="sam3-debug-modes">
            <option value="off" selected>Off</option>
            <option value="roi">ROI only</option>
            <option value="full_image">Full image</option>
            <option value="both">ROI + full image</option>
          </select>
        </label>
        <label class="checkbox-label">
          <span>SAM3 depth gating</span>
          <input id="sam3-depth-gating" type="checkbox" />
        </label>
        <label>
          <span>Calibration mode</span>
          <select id="calibration-mode">
            <option value="auto">Auto</option>
            <option value="segment_auto">segment/auto</option>
            <option value="text_prompt" selected>Text prompt</option>
          </select>
        </label>
        <label>
          <span>Detector</span>
          <select id="detector-mode">
            <option value="sam2">SAM2</option>
            <option value="sam3" selected>SAM3</option>
            <option value="both">Both</option>
          </select>
        </label>
      </div>
      <div class="camera-picker">
        <div>
          <h2>Runnable cameras</h2>
          <p id="bag-meta">No bag selected.</p>
          <p id="camera-summary">Choose one or more camera streams.</p>
        </div>
        <div id="camera-streams" class="camera-streams"></div>
      </div>
      <div class="action-row">
        <button id="run-button" class="primary">Run selected bag</button>
        <button id="run-all-button" class="primary secondary">Run all bags sequentially</button>
        <button id="refresh-button" class="ghost">Refresh bags</button>
      </div>
      <div class="saved-runs">
        <div>
          <h2>Saved Results</h2>
          <p id="saved-run-summary">Select a bag to browse saved runs.</p>
        </div>
        <label class="saved-run-picker">
          <span>Saved run</span>
          <select id="saved-run-select"></select>
        </label>
      </div>
    </section>

    <section class="panel">
      <div class="panel-header">
        <h2>Run log</h2>
        <p>Background execution and pipeline status.</p>
      </div>
      <pre id="run-log" class="run-log">No run started.</pre>
    </section>

    <section id="results-root" class="results-root"></section>
  </div>
  <script src="/app.js"></script>
</body>
</html>
"""


INDEX_CSS = r"""
:root {
  --bg: #f4efe7;
  --panel: rgba(255, 250, 243, 0.9);
  --panel-border: rgba(70, 52, 32, 0.14);
  --ink: #1f1b16;
  --muted: #6b5e4d;
  --accent: #0e7c66;
  --accent-strong: #095d4d;
  --warn: #b05f28;
  --error: #8f2832;
  --shadow: 0 18px 40px rgba(38, 28, 16, 0.12);
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  color: var(--ink);
  background:
    radial-gradient(circle at top left, rgba(14, 124, 102, 0.18), transparent 28%),
    radial-gradient(circle at top right, rgba(176, 95, 40, 0.16), transparent 22%),
    linear-gradient(180deg, #f8f2e9 0%, var(--bg) 100%);
  font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", sans-serif;
}

.page-shell {
  width: min(1480px, calc(100vw - 32px));
  margin: 24px auto 48px;
}

.hero,
.panel {
  background: var(--panel);
  backdrop-filter: blur(8px);
  border: 1px solid var(--panel-border);
  border-radius: 24px;
  box-shadow: var(--shadow);
}

.hero {
  display: grid;
  grid-template-columns: 1.8fr 0.8fr;
  gap: 24px;
  padding: 28px;
  margin-bottom: 18px;
}

.eyebrow {
  margin: 0 0 10px;
  color: var(--accent-strong);
  text-transform: uppercase;
  letter-spacing: 0.14em;
  font-size: 12px;
  font-weight: 700;
}

h1,
h2,
h3 {
  margin: 0;
  font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif;
  font-weight: 700;
}

h1 {
  font-size: clamp(2rem, 4vw, 3.4rem);
  line-height: 1.05;
}

.hero-copy,
.panel-header p,
.status-meta,
.topic-meta,
.camera-card p,
.pose-meta,
.empty {
  color: var(--muted);
}

.hero-status {
  display: flex;
  flex-direction: column;
  gap: 10px;
  justify-content: center;
  align-items: flex-start;
  padding: 20px;
  border-radius: 18px;
  background: linear-gradient(160deg, rgba(14, 124, 102, 0.12), rgba(176, 95, 40, 0.08));
}

.status-pill {
  display: inline-flex;
  padding: 8px 14px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.status-pill.idle { background: rgba(107, 94, 77, 0.15); color: var(--muted); }
.status-pill.running { background: rgba(14, 124, 102, 0.14); color: var(--accent-strong); }
.status-pill.completed { background: rgba(14, 124, 102, 0.22); color: var(--accent-strong); }
.status-pill.error { background: rgba(143, 40, 50, 0.16); color: var(--error); }

.panel {
  margin-bottom: 18px;
  padding: 22px;
}

.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: end;
  gap: 16px;
  margin-bottom: 16px;
}

.controls {
  padding-bottom: 26px;
}

.control-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 14px;
}

label {
  display: flex;
  flex-direction: column;
  gap: 8px;
  font-size: 13px;
  font-weight: 700;
  color: var(--muted);
}

.checkbox-label input[type="checkbox"] {
  width: 20px;
  height: 20px;
  padding: 0;
  align-self: flex-start;
}

select,
input,
button {
  border-radius: 14px;
  border: 1px solid rgba(70, 52, 32, 0.14);
  background: rgba(255, 255, 255, 0.92);
  color: var(--ink);
  font: inherit;
}

select,
input {
  padding: 12px 14px;
}

button {
  cursor: pointer;
  padding: 13px 18px;
  font-weight: 700;
}

button.primary {
  background: linear-gradient(135deg, var(--accent), #0a5f50);
  color: #fff;
}

button.ghost {
  background: rgba(255, 255, 255, 0.6);
}

button:disabled {
  cursor: not-allowed;
  opacity: 0.6;
}

.camera-picker {
  margin-top: 18px;
  display: grid;
  gap: 14px;
}

.camera-streams {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 12px;
}

.camera-option {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 14px;
  align-items: start;
  padding: 14px;
  border: 1px solid rgba(70, 52, 32, 0.12);
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.74);
}

.camera-option input[type="checkbox"] {
  width: 18px;
  height: 18px;
  margin-top: 4px;
}

.camera-card h3 {
  font-size: 1.15rem;
  margin-bottom: 6px;
}

.camera-card p {
  margin: 0 0 8px;
  font-size: 13px;
}

.camera-card code,
.pose-table code,
.run-log {
  font-family: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
}

.action-row {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 18px;
}

.saved-runs {
  margin-top: 18px;
  display: grid;
  grid-template-columns: minmax(0, 1.2fr) minmax(280px, 0.8fr);
  gap: 16px;
  align-items: end;
  padding: 16px 18px;
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.62);
  border: 1px solid rgba(70, 52, 32, 0.08);
}

.saved-runs h2 {
  margin-bottom: 6px;
  font-size: 1.08rem;
}

.saved-run-picker {
  min-width: 280px;
}

.secondary {
  background: linear-gradient(135deg, #b4692a, #8a4a16);
  color: #fff;
}

.run-log {
  margin: 0;
  padding: 16px;
  min-height: 120px;
  max-height: 280px;
  overflow: auto;
  border-radius: 18px;
  background: #1d231f;
  color: #d5e7df;
  font-size: 12px;
  line-height: 1.5;
}

.results-root {
  display: grid;
  gap: 18px;
}

.run-summary {
  padding: 20px 22px;
  border-radius: 24px;
  background: rgba(255, 249, 240, 0.92);
  border: 1px solid var(--panel-border);
  box-shadow: var(--shadow);
}

.summary-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: 12px;
  margin-top: 14px;
}

.summary-chip {
  padding: 14px 16px;
  border-radius: 16px;
  background: rgba(255, 255, 255, 0.74);
  border: 1px solid rgba(70, 52, 32, 0.08);
}

.summary-chip span {
  display: block;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin-bottom: 6px;
}

.camera-result {
  padding: 22px;
  border-radius: 24px;
  background: rgba(255, 249, 240, 0.94);
  border: 1px solid var(--panel-border);
  box-shadow: var(--shadow);
}

.camera-header {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  align-items: end;
  margin-bottom: 16px;
}

.camera-header-meta {
  display: grid;
  gap: 5px;
  color: var(--muted);
  font-size: 13px;
}

.frame-picker {
  min-width: 220px;
}

.detector-list {
  display: grid;
  gap: 14px;
  margin-top: 14px;
}

.comparison-section {
  display: grid;
  gap: 14px;
  padding: 16px;
  border-radius: 20px;
  background: linear-gradient(150deg, rgba(14, 124, 102, 0.08), rgba(255, 255, 255, 0.7));
  border: 1px solid rgba(14, 124, 102, 0.14);
}

.comparison-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.comparison-summary {
  margin-top: 0;
}

.detector-section {
  display: grid;
  gap: 14px;
  padding: 14px;
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.62);
  border: 1px solid rgba(70, 52, 32, 0.08);
}

.detector-heading {
  display: flex;
  justify-content: space-between;
  align-items: end;
  gap: 12px;
}

.image-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.image-card,
.pose-block,
.debug-strip {
  padding: 14px;
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.78);
  border: 1px solid rgba(70, 52, 32, 0.08);
}

.image-card h3,
.pose-block h3,
.debug-strip h3 {
  margin-bottom: 10px;
  font-size: 1.08rem;
}

.image-card img,
.debug-thumbs img {
  width: 100%;
  min-height: 340px;
  object-fit: contain;
  border-radius: 14px;
  display: block;
  background: #ddd;
}

.image-card .caption {
  margin-top: 9px;
  font-size: 12px;
  color: var(--muted);
}

.pose-layout {
  display: grid;
  grid-template-columns: 1.1fr 1fr;
  gap: 14px;
  margin-top: 14px;
}

.pose-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}

.pose-table th,
.pose-table td {
  text-align: left;
  padding: 8px 10px;
  border-bottom: 1px solid rgba(70, 52, 32, 0.08);
}

.pose-table th {
  color: var(--muted);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 11px;
}

.debug-thumbs {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}

.debug-thumb h4 {
  font-size: 13px;
  margin: 0 0 8px;
}

.sam3-debug-panel,
.sam3-probe-card {
  display: grid;
  gap: 14px;
  padding: 14px;
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.78);
  border: 1px solid rgba(70, 52, 32, 0.08);
}

.sam3-probe-grid {
  display: grid;
  gap: 14px;
}

.artifact-links {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.artifact-links a {
  padding: 10px 12px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid rgba(70, 52, 32, 0.12);
  color: var(--ink);
  text-decoration: none;
  font-weight: 700;
}

.json-preview summary {
  cursor: pointer;
  font-weight: 700;
  color: var(--muted);
}

.json-preview pre {
  margin-top: 10px;
  padding: 14px;
  max-height: 320px;
  overflow: auto;
  border-radius: 14px;
  background: #1d231f;
  color: #d5e7df;
  font-size: 12px;
  line-height: 1.5;
}

.mono {
  font-family: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
}

.error-banner {
  padding: 16px 18px;
  border-radius: 18px;
  background: rgba(143, 40, 50, 0.08);
  border: 1px solid rgba(143, 40, 50, 0.18);
  color: var(--error);
}

@media (max-width: 960px) {
  .hero,
  .pose-layout,
  .saved-runs {
    grid-template-columns: 1fr;
  }

  .detector-heading {
    align-items: start;
    flex-direction: column;
  }
}

@media (max-width: 1100px) {
  .image-grid,
  .comparison-grid {
    grid-template-columns: 1fr;
  }
}
"""


INDEX_JS = r"""
const state = {
  bags: [],
  selectedBag: null,
  selectedBagInfo: null,
  currentRun: null,
  viewedRun: null,
  viewedRunId: null,
  runHistory: [],
  activeBatch: null,
  pollingTimer: null,
};

function el(id) {
  return document.getElementById(id);
}

function fmtDate(value) {
  if (!value) return "-";
  try {
    return new Date(value).toLocaleString();
  } catch (_err) {
    return value;
  }
}

function fmtNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
  return Number(value).toFixed(digits);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function relativeArtifact(runId, relPath) {
  if (!relPath) return "";
  const safe = relPath.split("/").map(encodeURIComponent).join("/");
  return `/artifacts/${encodeURIComponent(runId)}/${safe}`;
}

function setHeroStatus(status, meta) {
  const root = el("hero-status");
  const cls = status || "idle";
  root.innerHTML = `
    <div class="status-pill ${cls}">${(status || "idle").toUpperCase()}</div>
    <div class="status-meta">${meta || "No run active"}</div>
  `;
}

function savedRunsForSelectedBag() {
  return (state.runHistory || []).filter((run) => run.bag_relpath === state.selectedBag);
}

function selectableRunsForSelectedBag() {
  const savedRuns = savedRunsForSelectedBag();
  const out = [...savedRuns];
  if (state.currentRun && state.currentRun.bag_relpath === state.selectedBag && !out.some((run) => run.id === state.currentRun.id)) {
    out.unshift({
      id: state.currentRun.id,
      bag_relpath: state.currentRun.bag_relpath,
      status: state.currentRun.status,
      finished_at: state.currentRun.finished_at,
      started_at: state.currentRun.started_at,
      detector_mode: state.currentRun.manifest?.settings?.detector_mode || null,
      sam3_provider: state.currentRun.manifest?.settings?.sam3_provider || null,
    });
  }
  return out;
}

function savedRunLabel(run) {
  const pieces = [];
  pieces.push(fmtDate(run.finished_at || run.started_at));
  if (run.status === "running") {
    pieces.push("running");
  }
  if (run.detector_mode) {
    pieces.push(run.detector_mode);
  }
  if (run.sam3_provider && (run.detector_mode === "sam3" || run.detector_mode === "both")) {
    pieces.push(run.sam3_provider);
  }
  pieces.push(run.id);
  return pieces.join(" · ");
}

function renderSavedRunSelector() {
  const summary = el("saved-run-summary");
  const select = el("saved-run-select");
  const runs = selectableRunsForSelectedBag();
  select.innerHTML = "";

  if (!state.selectedBag) {
    summary.textContent = "Select a bag to browse saved runs.";
    select.disabled = true;
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No bag selected";
    select.appendChild(option);
    return;
  }

  if (!runs.length) {
    summary.textContent = `No saved runs for ${state.selectedBag} yet. Run it once and it will stay available here.`;
    select.disabled = true;
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No saved runs";
    select.appendChild(option);
    return;
  }

  const savedCount = savedRunsForSelectedBag().length;
  summary.textContent = `${savedCount} saved run(s) for ${state.selectedBag}. Choose one to inspect.`;
  runs.forEach((run) => {
    const option = document.createElement("option");
    option.value = run.id;
    option.textContent = savedRunLabel(run);
    select.appendChild(option);
  });
  select.disabled = false;
  if (state.viewedRunId && runs.some((run) => run.id === state.viewedRunId)) {
    select.value = state.viewedRunId;
  } else {
    state.viewedRunId = runs[0].id;
    select.value = state.viewedRunId;
  }
}

function renderBagOptions() {
  const select = el("bag-select");
  select.innerHTML = "";
  if (!state.bags.length) {
    const option = document.createElement("option");
    option.textContent = "No bags found";
    option.value = "";
    select.appendChild(option);
    return;
  }
  state.bags.forEach((bag) => {
    const option = document.createElement("option");
    option.value = bag.relpath;
    option.textContent = `${bag.relpath} (${bag.size_mb.toFixed(1)} MB)`;
    select.appendChild(option);
  });
  if (state.selectedBag) {
    select.value = state.selectedBag;
  } else {
    state.selectedBag = state.bags[0].relpath;
    select.value = state.selectedBag;
  }
}

function renderTopicList(info) {
  const meta = el("bag-meta");
  const summary = el("camera-summary");
  const streamRoot = el("camera-streams");

  if (!info) {
    meta.textContent = "No bag selected.";
    streamRoot.innerHTML = "";
    summary.textContent = "Choose one or more camera streams.";
    return;
  }

  meta.textContent = `${info.relpath} · ${info.camera_topics.length} camera topics · ${info.processable_streams.length} runnable camera stream(s)`;
  if (!info.processable_streams.length) {
    summary.textContent = "No runnable RGB + depth + camera_info stream was detected in this bag.";
    streamRoot.innerHTML = `<div class="error-banner">This bag has camera topics, but none matched the expected RGB/depth/camera_info grouping used by the shared SAM pipeline.</div>`;
    return;
  }

  summary.textContent = `${info.processable_streams.length} runnable camera stream(s) detected. All are selected by default.`;
  streamRoot.innerHTML = info.processable_streams.map((stream, idx) => `
    <label class="camera-option">
      <input type="checkbox" class="camera-checkbox" value="${stream.key}" ${idx < 2 ? "checked" : ""} />
      <div class="camera-card">
        <h3>${stream.label}</h3>
        <p>${stream.description}</p>
        <div class="mono">RGB: ${stream.rgb_topic}</div>
        <div class="mono">Depth: ${stream.depth_topic}</div>
        <div class="mono">Info: ${stream.caminfo_topic}</div>
      </div>
    </label>
  `).join("");
}

function renderRunLog(run) {
  const batch = state.activeBatch;
  if (!run && !batch) {
    el("run-log").textContent = "No run started.";
    return;
  }
  const lines = [batch ? (batch.logs || []).join("\n") : "", run ? (run.logs || []).join("\n") : ""]
    .filter(Boolean)
    .join("\n");
  el("run-log").textContent = lines || "Run created.";
}

function humanDetectorName(detectorName) {
  return (detectorName || "sam").toUpperCase();
}

function orderedDetectorEntries(detectorResults) {
  const preferredOrder = ["sam2", "sam3"];
  return Object.entries(detectorResults || {}).sort(([leftName], [rightName]) => {
    const leftIndex = preferredOrder.indexOf(leftName);
    const rightIndex = preferredOrder.indexOf(rightName);
    if (leftIndex === -1 && rightIndex === -1) return leftName.localeCompare(rightName);
    if (leftIndex === -1) return 1;
    if (rightIndex === -1) return -1;
    return leftIndex - rightIndex;
  });
}

function frameDetectorResults(frame, detectorMode) {
  if (frame.detector_results && Object.keys(frame.detector_results).length) {
    return frame.detector_results;
  }
  const detectorName = frame.primary_detector || detectorMode || "sam2";
  return {
    [detectorName]: {
      detector_name: detectorName,
      n_cubes: frame.n_cubes,
      overlay: frame.overlay,
      combined_mask: frame.combined_mask,
      pose_result: frame.pose_result,
      pose_json: frame.pose_json,
      extra_debug: frame.extra_debug || [],
      sam3_debug: frame.sam3_debug || null,
      error: frame.error || null,
    },
  };
}

function formatDetectorCounts(frame, detectorMode) {
  const results = frameDetectorResults(frame, detectorMode);
  return orderedDetectorEntries(results)
    .map(([detectorName, detectorResult]) => `${detectorName}=${detectorResult.n_cubes ?? 0}`)
    .join(" · ");
}

function renderPoses(detectorResult) {
  const poses = detectorResult.pose_result?.poses || [];
  if (!poses.length) {
    return `<div class="error-banner">No cube pose was produced for this frame.</div>`;
  }
  const rows = poses.map((pose) => `
    <tr>
      <td>${pose.id}</td>
      <td>${pose.method}</td>
      <td>${fmtNumber(pose.position.x)}</td>
      <td>${fmtNumber(pose.position.y)}</td>
      <td>${fmtNumber(pose.position.z)}</td>
      <td><code>${pose.output_frame || "-"}</code></td>
    </tr>
  `).join("");
  return `
    <table class="pose-table">
      <thead>
        <tr>
          <th>ID</th>
          <th>Method</th>
          <th>X</th>
          <th>Y</th>
          <th>Z</th>
          <th>Frame</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function normalizeDebugLabel(label) {
  return String(label || "").trim().toLowerCase();
}

function splitDebugImages(detectorName, detectorResult) {
  const hiddenLabels = new Set(["cc instances", "above mask"]);
  const extras = (detectorResult.extra_debug || []).filter((item) => !hiddenLabels.has(normalizeDebugLabel(item.label)));
  let promotedImage = null;
  if (normalizeDebugLabel(detectorName) === "sam3") {
    promotedImage = extras.find((item) => normalizeDebugLabel(item.label) === "boxes") || null;
  }
  return {
    promotedImage,
    extras: extras.filter((item) => item !== promotedImage),
  };
}

function renderDebugThumbs(runId, extras) {
  if (!extras.length) {
    return "";
  }
  return `
    <div class="debug-thumbs">
      ${extras.map((item) => `
        <div class="debug-thumb">
          <h4>${item.label}</h4>
          <img src="${relativeArtifact(runId, item.path)}" alt="${item.label}" />
        </div>
      `).join("")}
    </div>
  `;
}

function buildImageCard(runId, title, path, caption) {
  if (!path) {
    return `
      <article class="image-card">
        <h3>${title}</h3>
        <div class="error-banner">Missing artifact</div>
      </article>
    `;
  }
  return `
    <article class="image-card">
      <h3>${title}</h3>
      <img src="${relativeArtifact(runId, path)}" alt="${title}" />
      <div class="caption">${caption || ""}</div>
    </article>
  `;
}

function artifactPathByLabel(payload, label) {
  const items = payload?.artifacts || [];
  const match = items.find((item) => normalizeDebugLabel(item.label) === normalizeDebugLabel(label));
  return match?.path || "";
}

function buildSummaryChip(label, value) {
  return `
    <div class="summary-chip">
      <span>${label}</span>
      ${value ?? "-"}
    </div>
  `;
}

function renderArtifactLinks(runId, artifacts) {
  const links = (artifacts || []).filter((item) => (item.kind || "image") !== "image" && item.path);
  if (!links.length) return "";
  return `
    <div class="artifact-links">
      ${links.map((item) => `<a href="${relativeArtifact(runId, item.path)}" target="_blank" rel="noopener">${item.label || "Artifact"}</a>`).join("")}
    </div>
  `;
}

function renderSam3DebugCard(runId, title, item) {
  if (!item) return "";
  const artifacts = item.artifacts || [];
  const imageCards = artifacts
    .filter((artifact) => (artifact.kind || "image") === "image" && artifact.path)
    .map((artifact) => buildImageCard(runId, artifact.label || title, artifact.path, `${title} artifact`))
    .join("");
  const jsonPreview = item.response_preview
    ? `
      <details class="json-preview">
        <summary>Raw API Preview</summary>
        <pre>${escapeHtml(JSON.stringify(item.response_preview, null, 2))}</pre>
      </details>
    `
    : "";
  const predictionPreview = item.prediction_preview
    ? `
      <details class="json-preview">
        <summary>Filter Preview</summary>
        <pre>${escapeHtml(JSON.stringify(item.prediction_preview, null, 2))}</pre>
      </details>
    `
    : "";
  const errorBanner = item.error ? `<div class="error-banner">Error: ${item.error}</div>` : "";
  return `
    <article class="sam3-probe-card">
      <div class="detector-heading">
        <h3>${title}</h3>
        <p class="pose-meta">prompt=<code>${item.prompt || "-"}</code> · mode=<code>${item.query_mode || "-"}</code></p>
      </div>
      ${errorBanner}
      <div class="summary-grid">
        ${buildSummaryChip("Provider", item.provider || "-")}
        ${buildSummaryChip("API method", item.api_method || "-")}
        ${buildSummaryChip("Raw preds", item.raw_prediction_count ?? 0)}
        ${buildSummaryChip("Returned masks", item.returned_mask_count ?? 0)}
        ${item.depth_gating_enabled !== undefined ? buildSummaryChip("Depth gating", item.depth_gating_enabled ? "On" : "Off") : ""}
        ${item.accepted_proposal_count !== undefined ? buildSummaryChip("Accepted", item.accepted_proposal_count) : ""}
        ${item.final_instance_count !== undefined ? buildSummaryChip("Final instances", item.final_instance_count) : ""}
      </div>
      ${item.rejection_counts ? `<div class="summary-grid">${Object.entries(item.rejection_counts).map(([label, value]) => buildSummaryChip(label, value)).join("")}</div>` : ""}
      ${renderArtifactLinks(runId, artifacts)}
      ${jsonPreview}
      ${predictionPreview}
      ${imageCards ? `<div class="image-grid">${imageCards}</div>` : ""}
    </article>
  `;
}

function renderSam3DebugSection(runId, detectorName, detectorResult) {
  if (normalizeDebugLabel(detectorName) !== "sam3" || !detectorResult.sam3_debug) {
    return "";
  }
  const debug = detectorResult.sam3_debug;
  const probes = (debug.probe_runs || []).map((item) => renderSam3DebugCard(runId, `Probe: ${item.label || item.prompt || "SAM3"}`, item)).join("");
  return `
    <section class="sam3-debug-panel">
      <div class="detector-heading">
        <h3>SAM3 Raw Output</h3>
        <p class="pose-meta">Raw API payload summary plus optional browser probes.</p>
      </div>
      ${renderSam3DebugCard(runId, "Primary detector call", debug)}
      ${probes ? `<div class="sam3-probe-grid">${probes}</div>` : ""}
    </section>
  `;
}

function renderDetectorSection(runId, frame, detectorName, detectorResult) {
  const poses = detectorResult.pose_result?.poses?.length || 0;
  const detectorError = detectorResult.error || detectorResult.pose_result?.error || "";
  const errorBanner = detectorError ? `<div class="error-banner">Error: ${detectorError}</div>` : "";
  const debugImages = splitDebugImages(detectorName, detectorResult);
  const debugStrip = renderDebugThumbs(runId, debugImages.extras);
  const sam3Debug = renderSam3DebugSection(runId, detectorName, detectorResult);
  const isSam3 = normalizeDebugLabel(detectorName) === "sam3";
  const secondaryImagePath = isSam3
    ? (artifactPathByLabel(detectorResult.sam3_debug, "Raw API instances") || detectorResult.overlay)
    : detectorResult.overlay;
  const secondaryImageTitle = isSam3
    ? `${humanDetectorName(detectorName)} Raw API Instances`
    : `${humanDetectorName(detectorName)} Overlay`;
  const secondaryImageCaption = isSam3
    ? "Unmodified instance-colored masks returned by the SAM3 API before our table filtering."
    : "RGB image with detector-specific cube overlays.";
  return `
    <section class="detector-section">
      <div class="detector-heading">
        <h3>${humanDetectorName(detectorName)}</h3>
        <p class="pose-meta">
          Frame timestamp: <code>${frame.timestamp_ns}</code> · cubes=${detectorResult.n_cubes || 0} · poses=${poses}
        </p>
      </div>
      ${errorBanner}
      <div class="image-grid">
        ${buildImageCard(runId, `${humanDetectorName(detectorName)} Cube Instances`, detectorResult.combined_mask, "Instance-colored cube mask for this detector.")}
        ${buildImageCard(runId, secondaryImageTitle, secondaryImagePath, secondaryImageCaption)}
        ${buildImageCard(runId, `${humanDetectorName(detectorName)} Pose Debug`, detectorResult.pose_result?.debug_image, "Pose wireframes and table contour projected back into the camera image.")}
        ${debugImages.promotedImage ? buildImageCard(runId, `${humanDetectorName(detectorName)} Boxes`, debugImages.promotedImage.path, "Detector boxes used for this frame.") : ""}
      </div>
      ${sam3Debug}
      <div class="pose-layout">
        <article class="pose-block">
          <h3>${humanDetectorName(detectorName)} Poses</h3>
          ${renderPoses(detectorResult)}
        </article>
        ${debugStrip ? `
        <article class="debug-strip">
          <h3>${humanDetectorName(detectorName)} Debug Images</h3>
          ${debugStrip}
        </article>
        ` : ""}
      </div>
    </section>
  `;
}

function renderDetectorComparison(runId, frame, detectorEntries) {
  if (detectorEntries.length < 2) return "";
  const detectorSummary = detectorEntries.map(([detectorName, detectorResult]) => `
    <div class="summary-chip">
      <span>${humanDetectorName(detectorName)}</span>
      ${detectorResult.error ? `error: ${detectorResult.error}` : `${detectorResult.n_cubes ?? 0} cube instance(s)`}
    </div>
  `).join("");
  return `
    <section class="comparison-section">
      <div class="detector-heading">
        <h3>Label Instance Comparison</h3>
        <p class="pose-meta">
          Same frame, same table calibration, both detector outputs shown together so SAM label instances can be compared directly.
        </p>
      </div>
      <div class="summary-grid comparison-summary">${detectorSummary}</div>
      <div class="comparison-grid">
        ${detectorEntries.map(([detectorName, detectorResult]) => (
          buildImageCard(
            runId,
            `${humanDetectorName(detectorName)} Cube Instances`,
            detectorResult.combined_mask,
            `Instance-colored label image for ${humanDetectorName(detectorName)} on frame ${frame.frame_tag}.`
          )
        )).join("")}
      </div>
    </section>
  `;
}

function renderCameraResult(runId, camera, cameraIndex, detectorMode) {
  const frames = camera.frames || [];
  if (!frames.length) {
    return `
      <section class="camera-result">
        <div class="camera-header">
          <div>
            <h2>${camera.label}</h2>
            <div class="camera-header-meta"><div>No frames were processed.</div></div>
          </div>
        </div>
      </section>
    `;
  }

  const frameSelectId = `frame-select-${cameraIndex}`;
  const defaultIndex = Math.max(0, frames.length - 1);
  const selected = frames[defaultIndex];
  const options = frames.map((frame, idx) => `
    <option value="${idx}" ${idx === defaultIndex ? "selected" : ""}>
      ${frame.frame_tag} · ${formatDetectorCounts(frame, detectorMode)}
    </option>
  `).join("");

  return `
    <section class="camera-result" data-camera-index="${cameraIndex}">
      <div class="camera-header">
        <div>
          <h2>${camera.label}</h2>
          <div class="camera-header-meta">
            <div class="mono">RGB: ${camera.rgb_topic}</div>
            <div class="mono">Depth: ${camera.depth_topic}</div>
            <div class="mono">Camera info: ${camera.caminfo_topic}</div>
            ${camera.calibration ? `<div class="mono">TF: ${camera.calibration.target_frame} ← ${camera.calibration.camera_frame}${camera.calibration.translation ? ` · t=[${camera.calibration.translation.map((v) => fmtNumber(v)).join(", ")}]` : ""}</div>` : ""}
          </div>
        </div>
        <label class="frame-picker">
          <span>Frame</span>
          <select id="${frameSelectId}" data-camera-index="${cameraIndex}">
            ${options}
          </select>
        </label>
      </div>
      <div class="camera-frame-content" id="camera-frame-${cameraIndex}">
        ${renderCameraFrame(runId, selected, detectorMode)}
      </div>
    </section>
  `;
}

function renderCameraFrame(runId, frame, detectorMode) {
  const detectorResults = frameDetectorResults(frame, detectorMode);
  const detectorEntries = orderedDetectorEntries(detectorResults);
  return `
    <div class="image-grid camera-basics">
      ${buildImageCard(runId, "Raw RGB", frame.raw_rgb, "Source image from the selected camera stream.")}
      ${buildImageCard(runId, "Table Mask", frame.table_mask, "The calibrated table surface mask reused across frames.")}
    </div>
    ${renderDetectorComparison(runId, frame, detectorEntries)}
    <div class="detector-list">
      ${detectorEntries.map(([detectorName, detectorResult]) => renderDetectorSection(runId, frame, detectorName, detectorResult)).join("")}
    </div>
  `;
}

function attachFramePickers(run) {
  const manifest = run.manifest;
  const detectorMode = manifest?.settings?.detector_mode || "sam3";
  if (!manifest || !manifest.cameras) return;
  manifest.cameras.forEach((camera, index) => {
    const select = document.getElementById(`frame-select-${index}`);
    const content = document.getElementById(`camera-frame-${index}`);
    if (!select || !content) return;
    select.addEventListener("change", (event) => {
      const frame = camera.frames[Number(event.target.value)] || camera.frames[camera.frames.length - 1];
      content.innerHTML = renderCameraFrame(run.id, frame, detectorMode);
    });
  });
}

function renderResults(run) {
  const root = el("results-root");
  if (!run) {
    root.innerHTML = `
      <section class="run-summary">
        <h2>No Saved Result Selected</h2>
        <p class="hero-copy">Choose a bag above, then select one of its saved runs to inspect the outputs.</p>
      </section>
    `;
    return;
  }

  if (run.status === "error" && !run.manifest) {
    root.innerHTML = `<div class="error-banner">Run failed: ${run.error || "Unknown error"}</div>`;
    return;
  }

  const manifest = run.manifest;
  if (!manifest) {
    root.innerHTML = `
      <section class="run-summary">
        <h2>Run in progress</h2>
        <p class="hero-copy">Waiting for manifest generation.</p>
      </section>
    `;
    return;
  }

  const detectorMode = manifest.settings?.detector_mode || "sam3";
  const calibrationMode = manifest.settings?.calibration_mode || "text_prompt";
  const serverMode = manifest.server_info?.mode || "local";
  const needsTextPrompt = detectorMode === "sam3" || detectorMode === "both" || calibrationMode === "auto" || calibrationMode === "text_prompt";
  const textPromptWarning = needsTextPrompt && manifest.server_capabilities && !manifest.server_capabilities.supports_text_prompt
    ? `<div class="error-banner">Server capability probe did not find <code>text_prompt</code> on <code>/segment/file</code>. SAM3 or text-prompt table calibration may fail until the server is updated.</div>`
    : "";
  const autoSegmentWarning = manifest.auto_segment_capabilities && !manifest.auto_segment_capabilities.supports_auto_segment
    ? `<div class="error-banner">This run used the lightweight API-only SAM proxy. <code>/segment/auto</code> is unavailable there, so uncached SAM2 detections still need the full SAM2 server. Table calibration can use text-prompt mode instead.</div>`
    : "";

  root.innerHTML = `
    <section class="run-summary">
      <h2>${manifest.bag.relpath}</h2>
      <p class="hero-copy">Saved result for the selected bag. Use the saved-run selector above to switch between runs.</p>
      <div class="summary-grid">
        <div class="summary-chip"><span>Status</span>${run.status}</div>
        <div class="summary-chip"><span>Started</span>${fmtDate(run.started_at)}</div>
        <div class="summary-chip"><span>Finished</span>${fmtDate(run.finished_at)}</div>
        <div class="summary-chip"><span>Cameras</span>${manifest.cameras.length}</div>
        <div class="summary-chip"><span>Detector</span>${detectorMode}</div>
        <div class="summary-chip"><span>Calibration</span>${calibrationMode}</div>
        <div class="summary-chip"><span>Server mode</span>${serverMode}</div>
        <div class="summary-chip"><span>Max frames</span>${manifest.settings.max_frames}</div>
        <div class="summary-chip"><span>Interval</span>${manifest.settings.min_interval_sec}s</div>
        <div class="summary-chip"><span>Model size</span>${manifest.settings.model_size || "small"}</div>
        <div class="summary-chip"><span>Resize</span>${manifest.settings.resize_max_side || "full"}</div>
        ${manifest.settings.pose_solver ? `<div class="summary-chip"><span>Pose solver</span>${manifest.settings.pose_solver}</div>` : ""}
        ${(detectorMode === "sam3" || detectorMode === "both") ? `<div class="summary-chip"><span>SAM3 provider</span>${manifest.settings.sam3_provider || "local"}</div>` : ""}
        ${(detectorMode === "sam3" || detectorMode === "both") ? `<div class="summary-chip"><span>SAM3 prompt</span>${manifest.settings.sam3_text_prompt || "cube"}</div>` : ""}
        ${(detectorMode === "sam3" || detectorMode === "both") ? `<div class="summary-chip"><span>SAM3 conf</span>${manifest.settings.sam3_confidence_threshold ?? 0.55}</div>` : ""}
        ${(detectorMode === "sam3" || detectorMode === "both") ? `<div class="summary-chip"><span>SAM3 depth gating</span>${manifest.settings.sam3_depth_gating ? "On" : "Off"}</div>` : ""}
        ${(detectorMode === "sam3" || detectorMode === "both") && (manifest.settings.sam3_debug_modes || []).length ? `<div class="summary-chip"><span>SAM3 probes</span>${(manifest.settings.sam3_debug_modes || []).join(", ")}</div>` : ""}
        ${(detectorMode === "sam3" || detectorMode === "both") && (manifest.settings.sam3_debug_prompts || []).length ? `<div class="summary-chip"><span>Probe prompts</span>${(manifest.settings.sam3_debug_prompts || []).join(", ")}</div>` : ""}
      </div>
      ${textPromptWarning}
      ${autoSegmentWarning}
    </section>
    ${manifest.cameras.map((camera, index) => renderCameraResult(run.id, camera, index, detectorMode)).join("")}
  `;
  attachFramePickers(run);
}

async function loadState() {
  const response = await fetch("/api/state");
  const payload = await response.json();
  state.bags = payload.bags || [];
  state.runHistory = payload.run_history || [];
  state.activeBatch = payload.active_batch || null;
  renderBagOptions();
  state.currentRun = payload.active_run || null;
  renderSavedRunSelector();
  if (payload.active_run) {
    if (state.activeBatch) {
      const done = Number(state.activeBatch.completed_bags || 0);
      const total = Number(state.activeBatch.total_bags || 0);
      const meta = `${state.activeBatch.scope_label || "Batch"} · ${done}/${total} completed${state.activeBatch.current_bag ? ` · ${state.activeBatch.current_bag}` : ""}`;
      setHeroStatus(state.activeBatch.status, meta);
    } else {
      setHeroStatus(payload.active_run.status, payload.active_run.error || payload.active_run.bag_relpath || "Run active");
    }
    renderRunLog(payload.active_run);
  } else {
    if (state.activeBatch) {
      const done = Number(state.activeBatch.completed_bags || 0);
      const total = Number(state.activeBatch.total_bags || 0);
      setHeroStatus(state.activeBatch.status, `${state.activeBatch.scope_label || "Batch"} · ${done}/${total} completed`);
    } else {
      setHeroStatus("idle", "No run active");
    }
    renderRunLog(null);
  }
  await syncViewedRun();
  updateActionButtons();
}

async function loadRunById(runId) {
  const response = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Failed to load run");
  }
  return payload;
}

async function selectViewedRun(runId) {
  state.viewedRunId = runId || null;
  renderSavedRunSelector();
  if (!runId) {
    state.viewedRun = null;
    renderResults(null);
    return;
  }
  if (state.currentRun && state.currentRun.id === runId) {
    state.viewedRun = state.currentRun;
    renderResults(state.viewedRun);
    return;
  }
  state.viewedRun = await loadRunById(runId);
  renderResults(state.viewedRun);
}

async function syncViewedRun() {
  const runs = selectableRunsForSelectedBag();
  const hasCurrentSelection = state.viewedRunId && runs.some((run) => run.id === state.viewedRunId);

  if (!hasCurrentSelection) {
    state.viewedRunId = runs.length ? runs[0].id : null;
  }

  renderSavedRunSelector();

  if (!state.viewedRunId) {
    state.viewedRun = null;
    renderResults(null);
    return;
  }

  if (state.currentRun && state.currentRun.id === state.viewedRunId) {
    state.viewedRun = state.currentRun;
    renderResults(state.viewedRun);
    return;
  }

  if (state.viewedRun && state.viewedRun.id === state.viewedRunId) {
    renderResults(state.viewedRun);
    return;
  }

  state.viewedRun = await loadRunById(state.viewedRunId);
  renderResults(state.viewedRun);
}

async function loadBagInfo(relpath) {
  if (!relpath) return;
  const response = await fetch(`/api/bag?path=${encodeURIComponent(relpath)}`);
  const payload = await response.json();
  state.selectedBag = relpath;
  state.selectedBagInfo = payload;
  renderTopicList(payload);
}

function selectedCameraKeys() {
  return Array.from(document.querySelectorAll(".camera-checkbox"))
    .filter((input) => input.checked)
    .map((input) => input.value);
}

async function startRun() {
  if (!state.selectedBag) return;
  const cameraKeys = selectedCameraKeys();
  const body = {
    bag: state.selectedBag,
    camera_keys: cameraKeys,
    settings: {
      max_frames: Number(el("max-frames").value || 30),
      min_interval_sec: Number(el("min-interval").value || 10),
      sam2_url: el("sam2-url").value || "http://localhost:8000",
      calibration_mode: el("calibration-mode").value || "text_prompt",
      sam3_text_prompt: el("sam3-text-prompt").value || "cube",
      sam3_confidence_threshold: Number(el("sam3-confidence").value || 0.55),
      sam3_debug_prompts: el("sam3-debug-prompts").value || "",
      sam3_debug_modes: el("sam3-debug-modes").value || "off",
      sam3_depth_gating: el("sam3-depth-gating").checked,
      target_frame: el("target-frame").value || "fr3_link0",
      cube_size: Number(el("cube-size").value || 0.045),
      detector_mode: el("detector-mode").value || "sam3",
    },
  };
  const response = await fetch("/api/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Run start failed");
  }
  state.currentRun = payload;
  state.viewedRun = payload;
  state.viewedRunId = payload.id;
  setHeroStatus(payload.status, payload.bag_relpath || "Run created");
  renderSavedRunSelector();
  renderRunLog(payload);
  renderResults(state.viewedRun);
  beginStatePolling();
}

async function startBatchRun() {
  if (!state.selectedBag) return;
  const body = {
    bag: state.selectedBag,
    settings: {
      max_frames: Number(el("max-frames").value || 30),
      min_interval_sec: Number(el("min-interval").value || 10),
      sam2_url: el("sam2-url").value || "http://localhost:8000",
      calibration_mode: el("calibration-mode").value || "text_prompt",
      sam3_text_prompt: el("sam3-text-prompt").value || "cube",
      sam3_confidence_threshold: Number(el("sam3-confidence").value || 0.55),
      sam3_debug_prompts: el("sam3-debug-prompts").value || "",
      sam3_debug_modes: el("sam3-debug-modes").value || "off",
      sam3_depth_gating: el("sam3-depth-gating").checked,
      target_frame: el("target-frame").value || "fr3_link0",
      cube_size: Number(el("cube-size").value || 0.045),
      detector_mode: el("detector-mode").value || "sam3",
    },
  };
  const response = await fetch("/api/batches", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Batch start failed");
  }
  state.activeBatch = payload;
  setHeroStatus(payload.status, payload.scope_label || "Batch created");
  renderRunLog(state.currentRun);
  updateActionButtons();
  beginStatePolling();
}

function updateActionButtons() {
  const busy = (state.currentRun && state.currentRun.status === "running") || (state.activeBatch && state.activeBatch.status === "running");
  el("run-button").disabled = Boolean(busy);
  el("run-all-button").disabled = Boolean(busy);
}

async function pollState() {
  await loadState();
  const runBusy = state.currentRun && state.currentRun.status === "running";
  const batchBusy = state.activeBatch && state.activeBatch.status === "running";
  if (runBusy || batchBusy) return;
  if (state.pollingTimer) {
    clearInterval(state.pollingTimer);
    state.pollingTimer = null;
  }
}

function beginStatePolling() {
  if (state.pollingTimer) {
    clearInterval(state.pollingTimer);
  }
  updateActionButtons();
  state.pollingTimer = setInterval(() => pollState().catch(console.error), 2000);
  pollState().catch(console.error);
}

async function init() {
  await loadState();
  renderTopicList(null);
  if (state.bags.length) {
    await loadBagInfo(state.selectedBag);
    await syncViewedRun();
  }
  el("bag-select").addEventListener("change", async (event) => {
    try {
      await loadBagInfo(event.target.value);
      state.viewedRunId = null;
      await syncViewedRun();
    } catch (err) {
      console.error(err);
    }
  });
  el("saved-run-select").addEventListener("change", (event) => {
    selectViewedRun(event.target.value).catch(console.error);
  });
  el("refresh-button").addEventListener("click", async () => {
    await loadState();
    await loadBagInfo(el("bag-select").value);
    await syncViewedRun();
  });
  el("run-button").addEventListener("click", async () => {
    try {
      await startRun();
    } catch (err) {
      alert(err.message || String(err));
    }
  });
  el("run-all-button").addEventListener("click", async () => {
    try {
      await startBatchRun();
    } catch (err) {
      alert(err.message || String(err));
    }
  });
}

init().catch((err) => {
  console.error(err);
  setHeroStatus("error", err.message || "Failed to initialize");
});
"""


@dataclass
class CameraStream:
    key: str
    label: str
    description: str
    rgb_topic: str
    depth_topic: str
    caminfo_topic: str
    side: str


@dataclass
class RunState:
    id: str
    bag_relpath: str
    status: str = "queued"
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    finished_at: Optional[str] = None
    error: Optional[str] = None
    logs: List[str] = field(default_factory=list)
    manifest_path: Optional[str] = None

    def to_dict(self) -> Dict:
        out = asdict(self)
        manifest = None
        if self.manifest_path:
            path = Path(self.manifest_path)
            if path.exists():
                manifest = json.loads(path.read_text())
        out["manifest"] = manifest
        return out


@dataclass
class BatchState:
    id: str
    scope_label: str
    bag_relpaths: List[str]
    status: str = "queued"
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    finished_at: Optional[str] = None
    error: Optional[str] = None
    logs: List[str] = field(default_factory=list)
    current_bag: Optional[str] = None
    completed_bags: int = 0

    def to_dict(self) -> Dict:
        out = asdict(self)
        out["total_bags"] = len(self.bag_relpaths)
        return out


class RunManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: Dict[str, RunState] = {}
        self._active_run_id: Optional[str] = None
        self._batches: Dict[str, BatchState] = {}
        self._active_batch_id: Optional[str] = None

    def active_run(self) -> Optional[RunState]:
        with self._lock:
            if not self._active_run_id:
                return None
            return self._runs.get(self._active_run_id)

    def active_batch(self) -> Optional[BatchState]:
        with self._lock:
            if not self._active_batch_id:
                return None
            return self._batches.get(self._active_batch_id)

    def get_run(self, run_id: str) -> Optional[RunState]:
        with self._lock:
            return self._runs.get(run_id)

    def list_runs(self) -> List[RunState]:
        with self._lock:
            return list(self._runs.values())

    def create_run(self, bag_relpath: str, from_batch: bool = False) -> RunState:
        with self._lock:
            if self._active_run_id:
                active = self._runs.get(self._active_run_id)
                if active and active.status == "running":
                    raise RuntimeError(f"Run already active: {active.id}")
            if not from_batch and self._active_batch_id:
                active_batch = self._batches.get(self._active_batch_id)
                if active_batch and active_batch.status == "running":
                    raise RuntimeError(f"Batch already active: {active_batch.id}")
            run_id = datetime.utcnow().strftime("%Y%m%d-%H%M%S-%f")
            run = RunState(id=run_id, bag_relpath=bag_relpath, status="running")
            self._runs[run_id] = run
            self._active_run_id = run_id
            return run

    def finish_run(self, run_id: str, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            run = self._runs[run_id]
            run.status = status
            run.error = error
            run.finished_at = datetime.utcnow().isoformat() + "Z"
            if self._active_run_id == run_id:
                self._active_run_id = run_id

    def set_manifest(self, run_id: str, manifest_path: Path) -> None:
        with self._lock:
            self._runs[run_id].manifest_path = str(manifest_path)

    def log(self, run_id: str, message: str) -> None:
        timestamp = datetime.utcnow().strftime("%H:%M:%S")
        line = f"[{timestamp}] {message}"
        with self._lock:
            run = self._runs[run_id]
            run.logs.append(line)
            run.logs = run.logs[-500:]
        print(line, flush=True)

    def create_batch(self, scope_label: str, bag_relpaths: List[str]) -> BatchState:
        with self._lock:
            if self._active_batch_id:
                active = self._batches.get(self._active_batch_id)
                if active and active.status == "running":
                    raise RuntimeError(f"Batch already active: {active.id}")
            if self._active_run_id:
                active_run = self._runs.get(self._active_run_id)
                if active_run and active_run.status == "running":
                    raise RuntimeError(f"Run already active: {active_run.id}")
            batch_id = datetime.utcnow().strftime("%Y%m%d-%H%M%S-%f")
            batch = BatchState(id=batch_id, scope_label=scope_label, bag_relpaths=bag_relpaths, status="running")
            self._batches[batch_id] = batch
            self._active_batch_id = batch_id
            return batch

    def set_batch_current(self, batch_id: str, bag_relpath: Optional[str]) -> None:
        with self._lock:
            batch = self._batches[batch_id]
            batch.current_bag = bag_relpath

    def advance_batch(self, batch_id: str) -> None:
        with self._lock:
            batch = self._batches[batch_id]
            batch.completed_bags += 1

    def finish_batch(self, batch_id: str, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            batch = self._batches[batch_id]
            batch.status = status
            batch.error = error
            batch.finished_at = datetime.utcnow().isoformat() + "Z"
            batch.current_bag = None
            if self._active_batch_id == batch_id:
                self._active_batch_id = batch_id

    def log_batch(self, batch_id: str, message: str) -> None:
        timestamp = datetime.utcnow().strftime("%H:%M:%S")
        line = f"[{timestamp}] {message}"
        with self._lock:
            batch = self._batches[batch_id]
            batch.logs.append(line)
            batch.logs = batch.logs[-500:]
        print(line, flush=True)


RUN_MANAGER = RunManager()


def _manifest_generated_at(manifest: Dict, manifest_path: Path) -> str:
    value = manifest.get("generated_at")
    if value:
        return str(value)
    return datetime.utcfromtimestamp(manifest_path.stat().st_mtime).isoformat() + "Z"


def persisted_run_payload(run_id: str) -> Optional[Dict]:
    manifest_path = RUNS_ROOT / run_id / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
    except Exception:
        return None

    generated_at = _manifest_generated_at(manifest, manifest_path)
    return {
        "id": run_id,
        "bag_relpath": manifest.get("bag", {}).get("relpath", ""),
        "status": "completed",
        "started_at": generated_at,
        "finished_at": generated_at,
        "error": None,
        "logs": [],
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }


def persisted_run_summaries() -> List[Dict]:
    out: List[Dict] = []
    for manifest_path in sorted(RUNS_ROOT.glob("*/manifest.json"), key=lambda path: path.parent.name, reverse=True):
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            continue
        settings = manifest.get("settings", {}) or {}
        generated_at = _manifest_generated_at(manifest, manifest_path)
        out.append({
            "id": manifest_path.parent.name,
            "bag_relpath": manifest.get("bag", {}).get("relpath", ""),
            "status": "completed",
            "started_at": generated_at,
            "finished_at": generated_at,
            "detector_mode": settings.get("detector_mode", "sam3"),
            "sam3_provider": settings.get("sam3_provider", "local"),
            "camera_count": len(manifest.get("cameras") or []),
        })
    return out


def json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, indent=2).encode("utf-8")


def utc_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


def sanitize_key(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in value)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "camera"


def resolve_bag_path(relpath: str) -> Path:
    candidate = (BAGS_ROOT / relpath).resolve()
    if BAGS_ROOT.resolve() not in candidate.parents and candidate != BAGS_ROOT.resolve():
        raise ValueError("Bag path escapes rosbags root")
    if not candidate.exists():
        raise FileNotFoundError(f"Bag not found: {candidate}")
    if candidate.suffix != ".bag":
        raise ValueError("Only ROS1 .bag files are supported by this browser")
    return candidate


def list_bags() -> List[Dict]:
    bags = []
    for path in sorted(BAGS_ROOT.rglob("*.bag")):
        try:
            stat = path.stat()
        except OSError:
            continue
        bags.append({
            "relpath": str(path.relative_to(BAGS_ROOT)),
            "size_mb": stat.st_size / (1024.0 * 1024.0),
            "mtime": datetime.utcfromtimestamp(stat.st_mtime).isoformat() + "Z",
        })
    return bags


def _camera_topic_rows(topic_info: Dict) -> List[Dict]:
    rows = []
    for topic, meta in sorted(topic_info.items()):
        if meta.msg_type not in {"sensor_msgs/Image", "sensor_msgs/CameraInfo"}:
            continue
        lower = topic.lower()
        if "camera" not in lower and "image" not in lower and "depth" not in lower:
            continue
        rows.append({
            "topic": topic,
            "msg_type": meta.msg_type,
            "message_count": int(meta.message_count),
        })
    return rows


def _match_first(existing_topics: set, candidates: List[Optional[str]]) -> Optional[str]:
    for topic in candidates:
        if topic and topic in existing_topics:
            return topic
    return None


def detect_camera_streams(topic_info: Dict) -> List[CameraStream]:
    topics = set(topic_info.keys())
    streams: List[CameraStream] = []
    seen = set()

    for topic, meta in sorted(topic_info.items()):
        if meta.msg_type != "sensor_msgs/Image":
            continue
        lower = topic.lower()
        if "depth" in lower or "label" in lower or "mask" in lower:
            continue
        if not (lower.endswith("/left/image_rect_color") or lower.endswith("/rgb/image_rect_color")):
            continue

        side = "center"
        base = topic
        if "/left/" in topic:
            base = topic.split("/left/")[0]
            side = "left"
        elif "/rgb/" in topic:
            base = topic.split("/rgb/")[0]

        depth_topic = _match_first(topics, [
            f"{base}/depth/depth_registered",
            f"{base}/depth/image_rect",
            f"{base}/depth/image_rect_raw",
        ])
        caminfo_topic = _match_first(topics, [
            f"{base}/depth/camera_info",
            f"{base}/{side}/camera_info" if side in {"left", "right"} else None,
            f"{base}/camera_info",
        ])

        if not depth_topic or not caminfo_topic:
            continue

        raw_label = base.split("/")[-1] or base
        base_lower = base.lower()
        if "camera_left" in base_lower:
            camera_name = "Camera Left"
        elif "camera_right" in base_lower:
            camera_name = "Camera Right"
        else:
            camera_name = raw_label.replace("_", " ")

        label = camera_name

        key = sanitize_key(f"{camera_name}_{base}")
        if key in seen:
            continue
        seen.add(key)
        streams.append(CameraStream(
            key=key,
            label=label,
            description=f"Detected from {raw_label} using RGB aligned with depth",
            rgb_topic=topic,
            depth_topic=depth_topic,
            caminfo_topic=caminfo_topic,
            side=side,
        ))

    streams.sort(key=lambda s: (0 if s.side == "left" else 1 if s.side == "right" else 2, s.label))
    return streams


def inspect_bag(relpath: str) -> Dict:
    bag_path = resolve_bag_path(relpath)
    with rosbag.Bag(str(bag_path), "r") as bag:
        topic_info = bag.get_type_and_topic_info()[1]
    camera_topics = _camera_topic_rows(topic_info)
    streams = detect_camera_streams(topic_info)
    return {
        "relpath": relpath,
        "bag_path": str(bag_path),
        "camera_topics": camera_topics,
        "processable_streams": [asdict(stream) for stream in streams],
    }


def load_camera_meta(bag_path: Path, caminfo_topic: str) -> Optional[Dict]:
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, msg, _ in bag.read_messages(topics=[caminfo_topic]):
            k = msg.K
            return {
                "fx": float(k[0]),
                "fy": float(k[4]),
                "cx": float(k[2]),
                "cy": float(k[5]),
                "width": int(msg.width),
                "height": int(msg.height),
                "frame_id": msg.header.frame_id.lstrip("/"),
            }
    return None


def build_tf_buffer(bag_path: Path) -> tf2_ros.Buffer:
    # debug=False avoids trying to advertise the tf2_frames ROS service, so the
    # browser can run without a live ROS master.
    buf = tf2_ros.Buffer(cache_time=rospy.Duration(60.0), debug=False)

    def _coerce_transform(tr) -> TransformStamped:
        out = TransformStamped()
        out.header = tr.header
        out.header.frame_id = out.header.frame_id.lstrip("/")
        out.child_frame_id = tr.child_frame_id.lstrip("/")
        out.transform.translation = Vector3(
            x=float(tr.transform.translation.x),
            y=float(tr.transform.translation.y),
            z=float(tr.transform.translation.z),
        )
        out.transform.rotation = GeoQuaternion(
            x=float(tr.transform.rotation.x),
            y=float(tr.transform.rotation.y),
            z=float(tr.transform.rotation.z),
            w=float(tr.transform.rotation.w),
        )
        return out

    def _insert(tr, is_static: bool) -> None:
        if is_static and hasattr(buf, "set_transform_static"):
            buf.set_transform_static(tr, "bag")
        else:
            buf.set_transform(tr, "bag")

    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, msg, _ in bag.read_messages(topics=["/tf_static", "tf_static"]):
            if hasattr(msg, "transforms"):
                for tr in msg.transforms:
                    _insert(_coerce_transform(tr), True)
        for _, msg, _ in bag.read_messages(topics=["/tf", "tf"]):
            if hasattr(msg, "transforms"):
                for tr in msg.transforms:
                    _insert(_coerce_transform(tr), False)
    return buf


def describe_calibration(tfbuf: Optional[tf2_ros.Buffer], target_frame: str, camera_frame: str) -> Dict:
    info = {
        "target_frame": target_frame.lstrip("/"),
        "camera_frame": camera_frame.lstrip("/"),
        "tf_ok": False,
    }
    if tfbuf is None:
        info["error"] = "TF buffer unavailable"
        return info
    try:
        tr = tfbuf.lookup_transform(
            target_frame.lstrip("/"),
            camera_frame.lstrip("/"),
            rospy.Time(0),
            rospy.Duration(0.25),
        )
        info["tf_ok"] = True
        info["translation"] = [
            float(tr.transform.translation.x),
            float(tr.transform.translation.y),
            float(tr.transform.translation.z),
        ]
        info["rotation"] = [
            float(tr.transform.rotation.x),
            float(tr.transform.rotation.y),
            float(tr.transform.rotation.z),
            float(tr.transform.rotation.w),
        ]
    except Exception as exc:
        info["error"] = str(exc)
    return info

def depth_to_meters(depth: np.ndarray) -> Optional[np.ndarray]:
    if depth is None:
        return None
    depth = np.asarray(depth)
    if depth.ndim != 2:
        return None
    if depth.dtype == np.uint16:
        out = depth.astype(np.float32) / 1000.0
    else:
        out = depth.astype(np.float32)
    out[~np.isfinite(out)] = np.nan
    out[(out <= 0.05) | (out > 5.0)] = np.nan
    return out


def _pose_array_to_json(poses: List[Dict]) -> List[Dict]:
    return poses


class _CapturePublisher:
    def __init__(self) -> None:
        self.last_msg = None

    def publish(self, msg) -> None:
        self.last_msg = msg


class _BrowserMultiViewSolver(multiview_pose.MultiViewCubeInstancePoseFromSAMTopics):
    def __init__(self, target_frame: str, cube_size: float) -> None:
        # Mirror the node defaults here because the browser bypasses the ROS
        # parameter-driven solver __init__ and calls the solver internals directly.
        self.bridge = BRIDGE
        self.target_frame = target_frame.lstrip("/")
        self.use_stamp_tf = False
        self.up_axis = multiview_pose.normalize(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        self.preferred_table_x = multiview_pose.normalize(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        self.min_interval_s = 0.0
        self.num_depth_frames = 7
        self.depth_buffer_len = 1
        self.require_both_views = False
        self.cube_size = float(cube_size)
        self.max_layers = 6
        self.max_structure_height = 0.35
        self.min_cube_height = 0.006
        self.plane_stride = 4
        self.plane_ransac_thresh = 0.006
        self.plane_ransac_iters = 600
        self.plane_weight_power = 8
        self.min_table_points = 1200
        self.min_mask_pixels = 40
        self.min_instance_points = 18
        self.max_points_per_instance = 900
        self.top_band_margin_frac = 0.22
        self.min_top_points = 10
        self.top_visible_area_frac = 0.06
        self.side_center_correction_frac = 0.18
        self.use_reference_view_count_prior = True
        self.mask_score_weight = 0.70
        self.point_score_weight = 0.80
        self.border_full_score_margin_frac = 0.10
        self.anchor_use_best_member = True
        self.cross_view_match_dist_frac = 0.75
        self.max_layer_diff_for_match = 1
        self.refine_enable = True
        self.refine_coarse_center_frac = 0.18
        self.refine_fine_center_frac = 0.05
        self.refine_coarse_step_frac = 0.09
        self.refine_fine_step_frac = 0.02
        self.refine_yaw_search_deg = 30.0
        self.refine_yaw_coarse_deg = 5.0
        self.refine_yaw_fine_deg = 1.0
        self.publish_debug = True
        self.debug_scale = 10
        self.draw_projected_overlays = True
        self.pose_pub = _CapturePublisher()
        self.marker_pub = _CapturePublisher()
        self.count_pub = _CapturePublisher()
        self.debug_topdown_pub = _CapturePublisher()
        self.views = []
        self.tfbuf = None
        self.tflis = None
        self.pending = True
        self.last_compute_wall = 0.0
        self.timer = None
        self.view_publishers: Dict[str, _CapturePublisher] = {}


def _capture_published_bgr(publisher: Optional[_CapturePublisher]) -> Optional[np.ndarray]:
    if publisher is None or publisher.last_msg is None:
        return None
    try:
        return BRIDGE.imgmsg_to_cv2(publisher.last_msg, desired_encoding="bgr8")
    except Exception:
        return None


def _resize_binary_mask(mask: Optional[np.ndarray], shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    if mask is None:
        return np.zeros((h, w), dtype=np.uint8)
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = (arr > 0).astype(np.uint8)
    arr = multiview_pose.resize_mask(arr, (h, w))
    return (arr > 0).astype(np.uint8)


def _dominant_color(mask_img: np.ndarray) -> np.ndarray:
    flat = np.ascontiguousarray(mask_img.reshape(-1, mask_img.shape[-1]))
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    return colors[int(np.argmax(counts))]


def _union_mask_from_combined_artifact(path: Path, shape_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        union = img > int(np.min(img))
    else:
        bg = _dominant_color(img)
        union = np.any(img != bg[None, None, :], axis=2)
    union = _resize_binary_mask(union.astype(np.uint8), shape_hw)
    return union.astype(np.uint8) * 255


def _empty_union_mask(frame_ctx: Dict) -> np.ndarray:
    h, w = frame_ctx["bgr"].shape[:2]
    return np.zeros((h, w), dtype=np.uint8)


def _detector_union_mask(frame_ctx: Dict, detector_name: str, run_dir: Path) -> Optional[np.ndarray]:
    cache = frame_ctx.setdefault("union_mask_cache", {})
    if detector_name in cache:
        return cache[detector_name]

    runtime_entry = (frame_ctx.get("detector_entries") or {}).get(detector_name) or {}
    manifest_entry = ((frame_ctx.get("frame_manifest") or {}).get("detector_results") or {}).get(detector_name) or {}

    cube_masks = runtime_entry.get("cube_masks_u8")
    if isinstance(cube_masks, np.ndarray):
        if cube_masks.ndim == 3:
            if cube_masks.shape[0] == 0:
                cache[detector_name] = _empty_union_mask(frame_ctx)
                return cache[detector_name]
            cache[detector_name] = (np.any(cube_masks > 0, axis=0).astype(np.uint8) * 255)
            return cache[detector_name]
        if cube_masks.ndim == 2:
            cache[detector_name] = (cube_masks > 0).astype(np.uint8) * 255
            return cache[detector_name]

    combined_rel = manifest_entry.get("combined_mask") or runtime_entry.get("combined_mask")
    if combined_rel:
        combined_path = run_dir / str(combined_rel)
        union = _union_mask_from_combined_artifact(combined_path, frame_ctx["bgr"].shape[:2])
        if union is not None:
            cache[detector_name] = union
            return cache[detector_name]

    if int(manifest_entry.get("n_cubes", runtime_entry.get("n_cubes", 0)) or 0) <= 0:
        cache[detector_name] = _empty_union_mask(frame_ctx)
        return cache[detector_name]
    return None


def _fallback_union_mask(frame_ctx: Dict, preferred_detector: str, run_dir: Path) -> Optional[np.ndarray]:
    detector_results = (frame_ctx.get("frame_manifest") or {}).get("detector_results") or {}
    ordered_names = [preferred_detector] + [name for name in detector_results.keys() if name != preferred_detector]
    for detector_name in ordered_names:
        union = _detector_union_mask(frame_ctx, detector_name, run_dir)
        if union is not None and np.any(union > 0):
            return union
    return None


def _labels_from_combined_artifact(path: Path, shape_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    h, w = shape_hw
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)

    if img.ndim == 2:
        return (img > int(np.min(img))).astype(np.uint16)

    bg = _dominant_color(img)
    flat = np.ascontiguousarray(img.reshape(-1, img.shape[-1]))
    colors, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    labels = np.zeros((h, w), dtype=np.uint16)
    next_label = 1
    for idx in order.tolist():
        color = colors[idx]
        if np.array_equal(color, bg):
            continue
        mask = np.all(img == color[None, None, :], axis=2)
        if not np.any(mask):
            continue
        labels[mask] = next_label
        next_label += 1
    return labels


def _detector_labels_image(frame_ctx: Dict, detector_name: str, run_dir: Path) -> Optional[np.ndarray]:
    cache = frame_ctx.setdefault("labels_image_cache", {})
    if detector_name in cache:
        return cache[detector_name]

    runtime_entry = (frame_ctx.get("detector_entries") or {}).get(detector_name) or {}
    manifest_entry = ((frame_ctx.get("frame_manifest") or {}).get("detector_results") or {}).get(detector_name) or {}
    shape_hw = frame_ctx["bgr"].shape[:2]

    cube_masks = runtime_entry.get("cube_masks_u8")
    if isinstance(cube_masks, np.ndarray):
        if cube_masks.ndim == 3:
            labels = np.zeros(shape_hw, dtype=np.uint16)
            for idx, mask in enumerate(cube_masks, start=1):
                labels[_resize_binary_mask(mask, shape_hw) > 0] = idx
            cache[detector_name] = labels
            return labels
        if cube_masks.ndim == 2:
            labels = (_resize_binary_mask(cube_masks, shape_hw) > 0).astype(np.uint16)
            cache[detector_name] = labels
            return labels

    combined_rel = manifest_entry.get("combined_mask") or runtime_entry.get("combined_mask")
    if combined_rel:
        combined_path = run_dir / str(combined_rel)
        labels = _labels_from_combined_artifact(combined_path, shape_hw)
        if labels is not None:
            cache[detector_name] = labels
            return labels

    union = _detector_union_mask(frame_ctx, detector_name, run_dir)
    if union is not None:
        labels = (union > 0).astype(np.uint16)
        cache[detector_name] = labels
        return labels

    return None


def _build_multiview_observation(
    view_name: str,
    timestamp_ns: int,
    bgr: np.ndarray,
    depth: Optional[np.ndarray],
    intr: Optional[Dict],
    camera_meta: Optional[Dict],
    cube_labels_u16: Optional[np.ndarray],
    table_exclusion_u8: Optional[np.ndarray],
    table_surface_u8: np.ndarray,
    tfbuf: Optional[tf2_ros.Buffer],
    target_frame: str,
) -> Tuple[Optional[multiview_pose.ViewObservation], Optional[str]]:
    if depth is None or intr is None:
        return None, "Depth or intrinsics missing"
    if tfbuf is None:
        return None, "TF buffer missing"

    depth_m = depth_to_meters(depth)
    if depth_m is None:
        return None, "Depth conversion failed"

    h, w = depth_m.shape
    fx0 = float(intr["fx"])
    fy0 = float(intr["fy"])
    cx0 = float(intr["cx"])
    cy0 = float(intr["cy"])
    iw = int(intr.get("width", w) or w)
    ih = int(intr.get("height", h) or h)
    fx, fy, cx, cy = multiview_pose.scale_intrinsics(fx0, fy0, cx0, cy0, (iw, ih), (w, h))

    rgb_bgr = bgr
    if rgb_bgr.shape[:2] != (h, w):
        rgb_bgr = cv2.resize(rgb_bgr, (w, h), interpolation=cv2.INTER_LINEAR)

    labels_img = cube_labels_u16
    if labels_img is None:
        labels_img = np.zeros((h, w), dtype=np.uint16)
    else:
        labels_img = np.asarray(labels_img)
        if labels_img.ndim == 3:
            labels_img = labels_img[..., 0]
        if labels_img.shape != (h, w):
            labels_img = cv2.resize(labels_img.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        labels_img = labels_img.astype(np.uint16)

    cube_union = (labels_img > 0).astype(np.uint8)
    table_exclusion = _resize_binary_mask(table_exclusion_u8 if table_exclusion_u8 is not None else cube_union, (h, w))
    table_surface = _resize_binary_mask(table_surface_u8, (h, w))
    table_mask = (table_surface > 0) & (table_exclusion == 0)
    edge_img = None
    if rgb_bgr is not None:
        gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edge_img = cv2.Canny(gray, 60, 140)

    cam_frame = ((camera_meta or {}).get("frame_id") or "").lstrip("/")
    if not cam_frame:
        return None, "Camera frame_id missing"

    try:
        tf_target_cam = tfbuf.lookup_transform(
            target_frame.lstrip("/"),
            cam_frame,
            rospy.Time(0),
            rospy.Duration(0.25),
        )
    except Exception as exc:
        return None, f"TF lookup failed for {cam_frame} -> {target_frame}: {exc}"

    obs = multiview_pose.ViewObservation(
        name=view_name,
        stamp=rospy.Time.from_sec(float(timestamp_ns) * 1e-9),
        depth_m=depth_m,
        labels_img=labels_img,
        cube_mask=(cube_union > 0),
        table_mask=table_mask,
        rgb_bgr=rgb_bgr,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        cam_frame=cam_frame,
        H=h,
        W=w,
        R_target_cam=multiview_pose.quat_to_rotmat(tf_target_cam.transform.rotation),
        t_target_cam=np.array([
            tf_target_cam.transform.translation.x,
            tf_target_cam.transform.translation.y,
            tf_target_cam.transform.translation.z,
        ], dtype=np.float32),
        edge_img=edge_img,
    )
    return obs, None


def _nearest_frame_index(context: Dict, timestamp_ns: int, slop_ns: int) -> Optional[int]:
    timestamps = context.get("timestamps_ns")
    if timestamps is None or timestamps.size == 0:
        return None
    idx = int(np.argmin(np.abs(timestamps - int(timestamp_ns))))
    if abs(int(timestamps[idx]) - int(timestamp_ns)) > int(slop_ns):
        return None
    return idx


def _solve_multiview_pose_for_frame(
    run_dir: Path,
    anchor_context: Dict,
    anchor_frame: Dict,
    camera_contexts: List[Dict],
    detector_name: str,
    tfbuf: Optional[tf2_ros.Buffer],
    target_frame: str,
    cube_size: float,
) -> Dict:
    match_slop_ns = int(DEFAULT_MULTIVIEW_MATCH_SLOP_SEC * 1e9)
    matched_views = []
    observations: List[multiview_pose.ViewObservation] = []
    observation_errors: List[str] = []

    for context in camera_contexts:
        if context["stream"].key == anchor_context["stream"].key:
            frame_ctx = anchor_frame
        else:
            match_idx = _nearest_frame_index(context, anchor_frame["timestamp_ns"], match_slop_ns)
            if match_idx is None:
                continue
            frame_ctx = context["frames"][match_idx]

        cube_labels = _detector_labels_image(frame_ctx, detector_name, run_dir)
        cube_union = _detector_union_mask(frame_ctx, detector_name, run_dir)
        table_exclusion = cube_union if cube_union is not None else _fallback_union_mask(frame_ctx, detector_name, run_dir)
        obs, obs_error = _build_multiview_observation(
            view_name=context["stream"].key,
            timestamp_ns=frame_ctx["timestamp_ns"],
            bgr=frame_ctx["bgr"],
            depth=frame_ctx["depth"],
            intr=frame_ctx["intr"],
            camera_meta=context["camera_meta"],
            cube_labels_u16=cube_labels,
            table_exclusion_u8=table_exclusion,
            table_surface_u8=context["calib"].table_surface,
            tfbuf=tfbuf,
            target_frame=target_frame,
        )
        if obs is None:
            if obs_error:
                observation_errors.append(f"{context['stream'].label}: {obs_error}")
            continue

        observations.append(obs)
        matched_views.append({
            "stream_key": context["stream"].key,
            "label": context["stream"].label,
            "frame_idx": int(frame_ctx["frame_idx"]),
            "frame_tag": frame_ctx["frame_tag"],
            "timestamp_ns": int(frame_ctx["timestamp_ns"]),
            "has_cube_mask": bool(np.any(obs.cube_mask)),
        })

    output_frame = target_frame.lstrip("/")
    if not observations:
        error = "; ".join(observation_errors) or "No usable multiview observations"
        return {
            "output_frame": output_frame,
            "poses": [],
            "metrics": [],
            "matched_views": matched_views,
            "solver": DEFAULT_MULTIVIEW_SOLVER,
            "error": error,
        }

    solver = _BrowserMultiViewSolver(target_frame=target_frame, cube_size=cube_size)
    solver.view_publishers = {obs.name: _CapturePublisher() for obs in observations}

    plane_fit = solver._fit_table_plane(observations)
    if plane_fit is None:
        error = "Table plane fit failed"
        if observation_errors:
            error = f"{error}: {'; '.join(observation_errors)}"
        return {
            "output_frame": output_frame,
            "poses": [],
            "metrics": [],
            "matched_views": matched_views,
            "solver": DEFAULT_MULTIVIEW_SOLVER,
            "error": error,
        }

    plane, plane_origin, table_x, table_y, table_n, table_inlier_pts = plane_fit
    obs_by_name = {obs.name: obs for obs in observations}
    per_view_instances: Dict[str, List[multiview_pose.InstanceObservation]] = {}
    all_instance_xy = []
    for obs in observations:
        instances = solver._extract_instance_observations(obs, plane_origin, table_x, table_y, table_n)
        per_view_instances[obs.name] = instances
        for inst in instances:
            all_instance_xy.append([float(inst.center_u), float(inst.center_v)])

    all_points_xy = (
        np.asarray(all_instance_xy, dtype=np.float32)
        if all_instance_xy
        else np.zeros((0, 2), dtype=np.float32)
    )
    available = [(name, arr) for name, arr in per_view_instances.items() if arr]

    if not available:
        solver._publish_debug_topdown([], all_points_xy)
        solver._publish_debug_overlays(observations, [], plane_origin, table_x, table_y, table_n)
        debug_images = {obs.name: _capture_published_bgr(solver.view_publishers.get(obs.name)) for obs in observations}
        return {
            "output_frame": output_frame,
            "poses": [],
            "metrics": [],
            "matched_views": matched_views,
            "solver": DEFAULT_MULTIVIEW_SOLVER,
            "error": "No cube instances produced usable multiview candidates",
            "_debug_current_bgr": debug_images.get(anchor_context["stream"].key),
            "_debug_other_bgr": {name: img for name, img in debug_images.items() if name != anchor_context["stream"].key and img is not None},
            "_debug_topdown_bgr": _capture_published_bgr(solver.debug_topdown_pub),
        }

    ref_view_name = solver._select_reference_view(per_view_instances)
    ref_instances = list(per_view_instances.get(ref_view_name, []))
    if not ref_instances:
        solver._publish_debug_topdown([], all_points_xy)
        solver._publish_debug_overlays(observations, [], plane_origin, table_x, table_y, table_n)
        debug_images = {obs.name: _capture_published_bgr(solver.view_publishers.get(obs.name)) for obs in observations}
        return {
            "output_frame": output_frame,
            "poses": [],
            "metrics": [],
            "matched_views": matched_views,
            "solver": DEFAULT_MULTIVIEW_SOLVER,
            "error": "Reference view had no usable instances",
            "_debug_current_bgr": debug_images.get(anchor_context["stream"].key),
            "_debug_other_bgr": {name: img for name, img in debug_images.items() if name != anchor_context["stream"].key and img is not None},
            "_debug_topdown_bgr": _capture_published_bgr(solver.debug_topdown_pub),
        }

    fused = [
        multiview_pose.FusedCube(
            layer=int(inst.layer),
            center_u=float(inst.center_u),
            center_v=float(inst.center_v),
            yaw=float(inst.yaw),
            yaw_confidence=float(inst.yaw_confidence),
            support_points=int(inst.support_points),
            quality=float(inst.quality),
            members=[inst],
        )
        for inst in ref_instances
    ]

    for view_name, instances in per_view_instances.items():
        if view_name == ref_view_name or not instances:
            continue
        solver._attach_view_instances_to_groups(fused, instances)

    if solver.refine_enable:
        fused = [solver._joint_refine_group_pose(cube, obs_by_name, plane_origin, table_x, table_y, table_n) for cube in fused]
    fused = sorted(fused, key=lambda cube: (cube.center_v, cube.center_u, cube.layer))

    solver._publish_debug_topdown(
        fused,
        all_points_xy,
    )
    solver._publish_debug_overlays(observations, fused, plane_origin, table_x, table_y, table_n)

    debug_images = {obs.name: _capture_published_bgr(solver.view_publishers.get(obs.name)) for obs in observations}
    topdown_bgr = _capture_published_bgr(solver.debug_topdown_pub)

    poses = []
    metrics = []
    if fused:
        pose_array, _ = solver._build_outputs(
            cubes=fused,
            plane_origin=plane_origin,
            table_x=table_x,
            table_y=table_y,
            table_n=table_n,
            stamp=max((obs.stamp for obs in observations), default=rospy.Time.now()),
        )
        for idx, (pose_msg, cube) in enumerate(zip(pose_array.poses, fused), start=1):
            poses.append({
                "id": idx,
                "method": DEFAULT_MULTIVIEW_METHOD,
                "position": {
                    "x": float(pose_msg.position.x),
                    "y": float(pose_msg.position.y),
                    "z": float(pose_msg.position.z),
                },
                "orientation": {
                    "x": float(pose_msg.orientation.x),
                    "y": float(pose_msg.orientation.y),
                    "z": float(pose_msg.orientation.z),
                    "w": float(pose_msg.orientation.w),
                },
                "output_frame": output_frame,
                "layer": int(cube.layer),
                "support_points": int(cube.support_points),
                "member_views": [str(member.view_name) for member in cube.members],
                "member_labels": [int(member.label_id) for member in cube.members],
                "top_visible_views": [str(member.view_name) for member in cube.members if member.top_visible],
                "reference_view": str(ref_view_name),
            })
            metrics.append({
                "id": idx,
                "method": DEFAULT_MULTIVIEW_METHOD,
                "x": float(pose_msg.position.x),
                "y": float(pose_msg.position.y),
                "z": float(pose_msg.position.z),
                "layer": int(cube.layer),
                "support_points": int(cube.support_points),
                "quality": float(cube.quality),
                "member_count": int(len(cube.members)),
            })

    error = None
    if not poses:
        error = "No cube poses found after multiview instance fusion"
        if observation_errors:
            error = f"{error}: {'; '.join(observation_errors)}"

    return {
        "output_frame": output_frame,
        "poses": _pose_array_to_json(poses),
        "metrics": metrics,
        "matched_views": matched_views,
        "solver": DEFAULT_MULTIVIEW_SOLVER,
        "error": error,
        "_debug_current_bgr": debug_images.get(anchor_context["stream"].key),
        "_debug_other_bgr": {name: img for name, img in debug_images.items() if name != anchor_context["stream"].key and img is not None},
        "_debug_topdown_bgr": topdown_bgr,
    }


def _refresh_primary_detector_fields(frame_manifest: Dict) -> None:
    detector_results = frame_manifest.get("detector_results") or {}
    if not detector_results:
        return
    primary_detector = frame_manifest.get("primary_detector")
    primary_manifest = detector_results.get(primary_detector)
    if primary_manifest is None:
        primary_manifest = next(iter(detector_results.values()))
    frame_manifest["n_cubes"] = int(primary_manifest.get("n_cubes", frame_manifest.get("n_cubes", 0)))
    frame_manifest["combined_mask"] = primary_manifest.get("combined_mask")
    frame_manifest["overlay"] = primary_manifest.get("overlay")
    frame_manifest["pose_result"] = primary_manifest.get("pose_result")
    frame_manifest["pose_json"] = primary_manifest.get("pose_json")
    frame_manifest["extra_debug"] = primary_manifest.get("extra_debug", [])
    frame_manifest["sam3_debug"] = primary_manifest.get("sam3_debug")


def _apply_multiview_pose_results(
    run_dir: Path,
    camera_contexts: List[Dict],
    requested_detectors: List[str],
    target_frame: str,
    cube_size: float,
    tfbuf: Optional[tf2_ros.Buffer],
    log_fn,
) -> None:
    for context in camera_contexts:
        context["timestamps_ns"] = np.array([frame["timestamp_ns"] for frame in context["frames"]], dtype=np.int64)

    for context in camera_contexts:
        stream = context["stream"]
        log_fn(f"{stream.label}: solving cube poses with {DEFAULT_MULTIVIEW_SOLVER}.py")
        for frame_ctx in context["frames"]:
            detector_results = (frame_ctx["frame_manifest"].get("detector_results") or {})
            multi_detector = len(detector_results) > 1
            for detector_name in requested_detectors:
                manifest_entry = detector_results.get(detector_name)
                if manifest_entry is None:
                    continue
                if manifest_entry.get("error"):
                    continue

                pose_result = _solve_multiview_pose_for_frame(
                    run_dir=run_dir,
                    anchor_context=context,
                    anchor_frame=frame_ctx,
                    camera_contexts=camera_contexts,
                    detector_name=detector_name,
                    tfbuf=tfbuf,
                    target_frame=target_frame,
                    cube_size=cube_size,
                )

                detector_suffix = f"_{detector_name}" if multi_detector else ""
                pose_debug_bgr = pose_result.pop("_debug_current_bgr", None)
                pose_topdown_bgr = pose_result.pop("_debug_topdown_bgr", None)
                other_debug_bgr = pose_result.pop("_debug_other_bgr", {})

                if pose_debug_bgr is not None:
                    pose_debug_path = frame_ctx["frames_dir"] / f"{frame_ctx['frame_tag']}{detector_suffix}_pose_debug.png"
                    cv2.imwrite(str(pose_debug_path), pose_debug_bgr)
                    pose_result["debug_image"] = rel_to_run(run_dir, pose_debug_path)

                extra_debug = list(manifest_entry.get("extra_debug") or [])
                if pose_topdown_bgr is not None:
                    topdown_path = frame_ctx["frames_dir"] / f"{frame_ctx['frame_tag']}{detector_suffix}_multiview_topdown.png"
                    cv2.imwrite(str(topdown_path), pose_topdown_bgr)
                    extra_debug.append({
                        "label": "multiview topdown",
                        "path": rel_to_run(run_dir, topdown_path),
                    })

                matched_labels = {item["stream_key"]: item["label"] for item in pose_result.get("matched_views", [])}
                for stream_key, debug_bgr in other_debug_bgr.items():
                    other_path = frame_ctx["frames_dir"] / f"{frame_ctx['frame_tag']}{detector_suffix}_multiview_{stream_key}.png"
                    cv2.imwrite(str(other_path), debug_bgr)
                    other_label = matched_labels.get(stream_key, stream_key)
                    extra_debug.append({
                        "label": f"{other_label} multiview pose",
                        "path": rel_to_run(run_dir, other_path),
                    })

                pose_json_path = frame_ctx["frames_dir"] / f"{frame_ctx['frame_tag']}{detector_suffix}_poses.json"
                save_json(pose_json_path, pose_result)
                manifest_entry["pose_result"] = pose_result
                manifest_entry["pose_json"] = rel_to_run(run_dir, pose_json_path)
                manifest_entry["extra_debug"] = extra_debug

            _refresh_primary_detector_fields(frame_ctx["frame_manifest"])


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def rel_to_run(run_dir: Path, path: Path) -> str:
    return str(path.relative_to(run_dir))


def maybe_copy_cached_calibration(
    current_run_id: str,
    bag_relpath: str,
    stream_key: str,
    calib_dir: Path,
) -> Optional[str]:
    calib_path = calib_dir / "table_calib_sam2.npz"
    if calib_path.exists():
        return None

    manifests = sorted(RUNS_ROOT.glob("*/manifest.json"), key=lambda path: path.parent.name, reverse=True)
    for manifest_path in manifests:
        run_dir = manifest_path.parent
        if run_dir.name == current_run_id:
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            continue
        if manifest.get("bag", {}).get("relpath") != bag_relpath:
            continue
        if not any(camera.get("key") == stream_key for camera in manifest.get("cameras", [])):
            continue

        source_calib_dir = run_dir / stream_key / "calib"
        source_calib = source_calib_dir / "table_calib_sam2.npz"
        if not source_calib.exists():
            continue

        calib_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "table_calib_sam2.npz",
            "table_surface.png",
            "table_footprint.png",
            "keep_mask.png",
            "keep_preview.png",
        ):
            src = source_calib_dir / name
            dst = calib_dir / name
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
        return run_dir.name
    return None


def cached_detector_entry_from_frame(frame: Dict, detector_name: str) -> Optional[Dict]:
    detector_results = frame.get("detector_results") or {}
    if detector_name in detector_results:
        entry = json.loads(json.dumps(detector_results[detector_name]))
        if not bool(entry.get("cacheable", True)):
            return None
        return entry

    legacy_primary = str(frame.get("primary_detector") or "sam2").strip().lower() or "sam2"
    if detector_name != "sam2" or legacy_primary != "sam2":
        return None

    return {
        "detector_name": "sam2",
        "n_cubes": int(frame.get("n_cubes", 0)),
        "overlay": frame.get("overlay"),
        "combined_mask": frame.get("combined_mask"),
        "pose_result": json.loads(json.dumps(frame.get("pose_result"))),
        "pose_json": frame.get("pose_json"),
        "extra_debug": json.loads(json.dumps(frame.get("extra_debug") or [])),
        "sam3_debug": json.loads(json.dumps(frame.get("sam3_debug"))) if frame.get("sam3_debug") is not None else None,
        "error": frame.get("error"),
    }


def find_cached_detector_result(
    current_run_id: str,
    bag_relpath: str,
    stream_key: str,
    timestamp_ns: int,
    detector_name: str,
    current_settings: Optional[Dict] = None,
) -> Tuple[Optional[Path], Optional[Dict]]:
    expected_cache_version = int(getattr(sam2_pipe, "DETECTOR_CACHE_VERSION", 1))
    manifests = sorted(RUNS_ROOT.glob("*/manifest.json"), key=lambda path: path.parent.name, reverse=True)
    for manifest_path in manifests:
        run_dir = manifest_path.parent
        if run_dir.name == current_run_id:
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            continue
        settings = manifest.get("settings") or {}
        if int(settings.get("detector_cache_version", 0)) != expected_cache_version:
            continue
        if manifest.get("bag", {}).get("relpath") != bag_relpath:
            continue

        camera = next((item for item in manifest.get("cameras", []) if item.get("key") == stream_key), None)
        if camera is None:
            continue

        frame = next((item for item in camera.get("frames", []) if int(item.get("timestamp_ns", -1)) == int(timestamp_ns)), None)
        if frame is None:
            continue

        entry = cached_detector_entry_from_frame(frame, detector_name)
        if entry is None:
            continue
        if detector_name == "sam3" and current_settings is not None and not sam3_cache_matches(settings, current_settings, entry):
            continue
        return run_dir, entry

    return None, None


def materialize_cached_detector_entry(
    source_run_dir: Path,
    dest_run_dir: Path,
    frame_tag: str,
    detector_name: str,
    detector_entry: Dict,
) -> Dict:
    materialized = json.loads(json.dumps(detector_entry))

    def copy_relpath(relpath: Optional[str], suffix: str) -> Optional[str]:
        if not relpath:
            return None
        src = source_run_dir / relpath
        if not src.exists():
            return None
        dest_rel = Path(relpath).parent / f"{frame_tag}_{detector_name}_cached_{suffix}{src.suffix}"
        dest = dest_run_dir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return str(dest_rel)

    materialized["overlay"] = copy_relpath(materialized.get("overlay"), "overlay")
    materialized["combined_mask"] = copy_relpath(materialized.get("combined_mask"), "combined_mask")
    materialized["pose_json"] = copy_relpath(materialized.get("pose_json"), "poses")

    pose_result = materialized.get("pose_result") or {}
    if isinstance(pose_result, dict):
        pose_result["debug_image"] = copy_relpath(pose_result.get("debug_image"), "pose_debug")
        materialized["pose_result"] = pose_result

    extra_debug = []
    for idx, item in enumerate(materialized.get("extra_debug") or []):
        copied = copy_relpath(item.get("path"), f"extra_{idx:02d}")
        if copied:
            extra_debug.append({
                "label": item.get("label", f"debug {idx + 1}"),
                "path": copied,
            })
    materialized["extra_debug"] = extra_debug
    if materialized.get("sam3_debug") is not None:
        materialized["sam3_debug"] = _copy_sam3_debug_payload(
            source_run_dir=source_run_dir,
            dest_run_dir=dest_run_dir,
            frame_tag=frame_tag,
            detector_name=detector_name,
            payload=materialized.get("sam3_debug"),
            prefix="sam3_debug",
        )
    return materialized


def normalize_sam3_debug_prompts(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.replace("\n", ",").split(",")
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        raw_items = [value]

    prompts: List[str] = []
    for item in raw_items:
        prompt = str(item or "").strip()
        if prompt and prompt not in prompts:
            prompts.append(prompt)
    return prompts


def normalize_sam3_debug_modes(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.replace("\n", ",").split(",")
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        raw_items = [value]

    modes: List[str] = []
    for raw in raw_items:
        item = str(raw or "").strip().lower()
        if not item or item in {"off", "none"}:
            continue
        if item == "both":
            for mode in ("roi", "full_image"):
                if mode not in modes:
                    modes.append(mode)
            continue
        if item in {"roi", "full_image"} and item not in modes:
            modes.append(item)
            continue
        raise ValueError("sam3_debug_modes must be one of: off, roi, full_image, both.")
    return modes


def sam3_cache_signature_from_settings(settings: Dict) -> Dict:
    return {
        "sam3_provider": str(settings.get("sam3_provider", "local")),
        "sam3_text_prompt": str(settings.get("sam3_text_prompt", "cube")).strip() or "cube",
        "sam3_confidence_threshold": round(float(settings.get("sam3_confidence_threshold", 0.55)), 6),
        "sam3_depth_gating": normalize_bool_setting(settings.get("sam3_depth_gating", False), default=False),
        "sam3_debug_prompts": normalize_sam3_debug_prompts(settings.get("sam3_debug_prompts")),
        "sam3_debug_modes": normalize_sam3_debug_modes(settings.get("sam3_debug_modes")),
    }


def sam3_cache_matches(manifest_settings: Dict, current_settings: Dict, entry: Dict) -> bool:
    if not entry.get("sam3_debug"):
        return False
    if not any("face_methods_panel" in str(item.get("path", "")) for item in (entry.get("extra_debug") or [])):
        return False
    return sam3_cache_signature_from_settings(manifest_settings) == sam3_cache_signature_from_settings(current_settings)


def _copy_artifact_list(
    source_run_dir: Path,
    dest_run_dir: Path,
    frame_tag: str,
    detector_name: str,
    artifacts: List[Dict],
    prefix: str,
) -> List[Dict]:
    copied_items = []
    for idx, item in enumerate(artifacts or []):
        relpath = item.get("path")
        if not relpath:
            continue
        src = source_run_dir / str(relpath)
        if not src.exists():
            continue
        dest_rel = Path(relpath).parent / f"{frame_tag}_{detector_name}_cached_{prefix}_{idx:02d}{src.suffix}"
        dest = dest_run_dir / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        copied_items.append({
            "label": item.get("label", f"{prefix} {idx + 1}"),
            "kind": item.get("kind", "image"),
            "path": str(dest_rel),
        })
    return copied_items


def _copy_sam3_debug_payload(
    source_run_dir: Path,
    dest_run_dir: Path,
    frame_tag: str,
    detector_name: str,
    payload,
    prefix: str,
):
    if isinstance(payload, list):
        return [
            _copy_sam3_debug_payload(source_run_dir, dest_run_dir, frame_tag, detector_name, item, f"{prefix}_{idx:02d}")
            for idx, item in enumerate(payload)
        ]
    if not isinstance(payload, dict):
        return payload

    copied = {}
    for key, value in payload.items():
        if key == "artifacts":
            copied[key] = _copy_artifact_list(
                source_run_dir=source_run_dir,
                dest_run_dir=dest_run_dir,
                frame_tag=frame_tag,
                detector_name=detector_name,
                artifacts=value or [],
                prefix=prefix,
            )
        elif isinstance(value, (dict, list)):
            copied[key] = _copy_sam3_debug_payload(
                source_run_dir,
                dest_run_dir,
                frame_tag,
                detector_name,
                value,
                f"{prefix}_{key}",
            )
        else:
            copied[key] = value
    return copied


def _relativize_sam3_debug_payload(run_dir: Path, payload):
    if isinstance(payload, list):
        return [_relativize_sam3_debug_payload(run_dir, item) for item in payload]
    if not isinstance(payload, dict):
        return payload

    out = {}
    for key, value in payload.items():
        if key == "artifacts":
            artifacts = []
            for item in value or []:
                path_value = item.get("path")
                relpath = None
                if isinstance(path_value, Path):
                    if path_value.exists():
                        relpath = rel_to_run(run_dir, path_value)
                elif isinstance(path_value, str):
                    relpath = path_value
                if relpath:
                    artifacts.append({
                        "label": item.get("label", "artifact"),
                        "kind": item.get("kind", "image"),
                        "path": relpath,
                    })
            out[key] = artifacts
        elif isinstance(value, (dict, list)):
            out[key] = _relativize_sam3_debug_payload(run_dir, value)
        else:
            out[key] = value
    return out


def normalize_detector_mode(value: object) -> str:
    mode = str(value or "sam2").strip().lower() or "sam2"
    if mode not in ALLOWED_DETECTOR_MODES:
        raise ValueError(f"Unsupported detector_mode={value!r}. Expected one of: sam2, sam3, both.")
    return mode


def normalize_calibration_mode(value: object) -> str:
    mode = str(value or DEFAULT_CALIBRATION_MODE).strip().lower() or DEFAULT_CALIBRATION_MODE
    if mode not in ALLOWED_CALIBRATION_MODES:
        raise ValueError(f"Unsupported calibration_mode={value!r}. Expected one of: auto, segment_auto, text_prompt.")
    return mode


def normalize_bool_setting(value: object, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Expected a boolean setting, got {value!r}.")


def normalize_run_settings(settings: Optional[Dict]) -> Dict:
    normalized = dict(settings or {})
    normalized["sam2_url"] = str(normalized.get("sam2_url", DEFAULT_SAM2_URL)).strip() or DEFAULT_SAM2_URL
    normalized["max_frames"] = int(normalized.get("max_frames", DEFAULT_MAX_FRAMES))
    normalized["min_interval_sec"] = float(normalized.get("min_interval_sec", DEFAULT_MIN_INTERVAL_SEC))
    normalized["target_frame"] = str(normalized.get("target_frame", DEFAULT_TARGET_FRAME)).strip() or DEFAULT_TARGET_FRAME
    normalized["cube_size"] = float(normalized.get("cube_size", DEFAULT_CUBE_SIZE))
    normalized["calibration_mode"] = normalize_calibration_mode(normalized.get("calibration_mode", DEFAULT_CALIBRATION_MODE))
    normalized["detector_mode"] = normalize_detector_mode(normalized.get("detector_mode", "sam3"))
    normalized["detector_cache_version"] = int(getattr(sam2_pipe, "DETECTOR_CACHE_VERSION", 1))
    normalized["sam3_text_prompt"] = str(normalized.get("sam3_text_prompt", "cube")).strip() or "cube"
    normalized["sam3_confidence_threshold"] = float(normalized.get("sam3_confidence_threshold", 0.55))
    normalized["sam3_depth_gating"] = normalize_bool_setting(normalized.get("sam3_depth_gating", False), default=False)
    normalized["sam3_debug_prompts"] = normalize_sam3_debug_prompts(normalized.get("sam3_debug_prompts"))
    normalized["sam3_debug_modes"] = normalize_sam3_debug_modes(normalized.get("sam3_debug_modes"))
    if not 0.0 <= normalized["sam3_confidence_threshold"] <= 1.0:
        raise ValueError("sam3_confidence_threshold must be between 0.0 and 1.0.")
    if normalized["max_frames"] < 1:
        raise ValueError("max_frames must be at least 1.")
    if normalized["min_interval_sec"] < 0.0:
        raise ValueError("min_interval_sec must be non-negative.")
    if normalized["cube_size"] <= 0.0:
        raise ValueError("cube_size must be greater than 0.")
    return normalized


def collect_extra_debug(frame_dir: Path, artifact_prefix: str) -> List[Dict]:
    extras = []
    preferred_suffixes = [
        "cc_instances.png",
        "above_mask.png",
        "sure_fg.png",
        "union.png",
    ]
    found = set()
    for suffix in preferred_suffixes:
        path = frame_dir / f"{artifact_prefix}_{suffix}"
        if path.exists():
            extras.append({"label": suffix.replace(".png", "").replace("_", " "), "path": path})
            found.add(path.name)

    for path in sorted(frame_dir.glob(f"{artifact_prefix}_*.png")):
        if path.name in found:
            continue
        if "_probe_" in path.stem or "_raw_api_" in path.stem:
            continue
        if "_inst" in path.stem:
            continue
        if path.name.endswith("_overlay.png") or path.name.endswith("_combined_mask.png") or path.name.endswith("_rgb.png") or path.name.endswith("_pose_debug.png"):
            continue
        extras.append({"label": path.stem.replace(artifact_prefix + "_", "").replace("_", " "), "path": path})
    return extras


def batch_scope_for_bag(selected_relpath: str) -> Tuple[str, List[str]]:
    selected_path = Path(selected_relpath)
    folder = selected_path.parent
    all_relpaths = [bag["relpath"] for bag in list_bags()]
    if str(folder) == ".":
        return ("All root bags", [rel for rel in all_relpaths if "/" not in rel])
    prefix = f"{folder.as_posix()}/"
    folder_bags = [rel for rel in all_relpaths if rel.startswith(prefix)]
    return (f"{folder.as_posix()} bags", folder_bags)


def execute_run(run: RunState, bag_path: Path, bag_info: Dict, selected_keys: List[str], settings: Dict) -> None:
    run_dir = RUNS_ROOT / run.id
    run_dir.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        RUN_MANAGER.log(run.id, message)

    try:
        settings = normalize_run_settings(settings)
        sam2_url = settings["sam2_url"]
        max_frames = settings["max_frames"]
        min_interval_sec = settings["min_interval_sec"]
        target_frame = settings["target_frame"]
        cube_size = settings["cube_size"]
        calibration_mode = settings["calibration_mode"]
        detector_mode = settings["detector_mode"]
        sam3_text_prompt = settings["sam3_text_prompt"]
        sam3_confidence_threshold = settings["sam3_confidence_threshold"]
        sam3_depth_gating = settings["sam3_depth_gating"]
        sam3_debug_prompts = settings["sam3_debug_prompts"]
        sam3_debug_modes = settings["sam3_debug_modes"]

        client = sam2_pipe.SAM2Client(sam2_url)
        sam3_provider = client.sam3_provider_name()
        server_info = None
        auto_segment_capabilities = None
        try:
            health = client.health_check()
            log(f"SAM2 health ok: {health}")
        except Exception as exc:
            log(f"[WARN] SAM2 health check failed: {exc}")
        try:
            server_info = client.server_info()
            log(f"SAM server info: {server_info}")
        except Exception as exc:
            log(f"[WARN] SAM server info probe failed: {exc}")
        try:
            auto_segment_capabilities = client.auto_segment_capabilities()
            log(f"SAM /segment/auto capabilities: {auto_segment_capabilities}")
            if not auto_segment_capabilities.get("supports_auto_segment", True):
                if calibration_mode == "segment_auto":
                    log("[WARN] This SAM server cannot create new table calibration via /segment/auto; choose calibration mode auto or text_prompt, or point SAM Server URL at the full SAM2 server.")
                else:
                    log("[WARN] This SAM server cannot create new SAM2 detections via /segment/auto. Calibration can still use text-prompt mode, but uncached SAM2 detections still require the full SAM2 server.")
        except Exception as exc:
            log(f"[WARN] SAM auto capability probe failed: {exc}")
        server_capabilities = None
        if detector_mode in {"sam3", "both"} or calibration_mode in {"auto", "text_prompt"}:
            try:
                server_capabilities = client.segment_file_capabilities()
                log(f"SAM /segment/file capabilities: {server_capabilities}")
                if not server_capabilities.get("supports_text_prompt"):
                    log("[WARN] Server openapi does not advertise text_prompt on /segment/file; SAM3 and text-prompt table calibration may still require a server update.")
            except Exception as exc:
                log(f"[WARN] SAM capability probe failed: {exc}")

        all_streams = [CameraStream(**stream) for stream in bag_info["processable_streams"]]
        selected_streams = [stream for stream in all_streams if not selected_keys or stream.key in selected_keys]
        if not selected_streams:
            raise RuntimeError("No runnable camera stream selected")

        manifest = {
            "id": run.id,
            "generated_at": utc_now(),
            "bag": {
                "relpath": run.bag_relpath,
                "path": str(bag_path),
            },
            "settings": {
                "sam2_url": sam2_url,
                "max_frames": max_frames,
                "min_interval_sec": min_interval_sec,
                "target_frame": target_frame,
                "cube_size": cube_size,
                "pose_solver": DEFAULT_MULTIVIEW_SOLVER,
                "calibration_mode": calibration_mode,
                "detector_mode": detector_mode,
                "sam3_text_prompt": sam3_text_prompt,
                "sam3_confidence_threshold": sam3_confidence_threshold,
                "sam3_depth_gating": sam3_depth_gating,
                "sam3_debug_prompts": sam3_debug_prompts,
                "sam3_debug_modes": sam3_debug_modes,
                "sam3_provider": sam3_provider,
                "model_size": DEFAULT_MODEL_SIZE,
                "resize_max_side": DEFAULT_RESIZE_MAX_SIDE,
            },
            "server_info": server_info,
            "auto_segment_capabilities": auto_segment_capabilities,
            "server_capabilities": server_capabilities,
            "camera_topics": bag_info["camera_topics"],
            "cameras": [],
        }

        tfbuf = build_tf_buffer(bag_path)
        log("Loaded TF data from bag")
        camera_contexts: List[Dict] = []
        requested_detectors = sam2_pipe.detector_names_from_mode(detector_mode)

        for stream in selected_streams:
            log(f"Processing {stream.label}: {stream.rgb_topic}")
            camera_dir = run_dir / stream.key
            camera_dir.mkdir(parents=True, exist_ok=True)
            calib_dir = camera_dir / "calib"
            calib_path = calib_dir / "table_calib_sam2.npz"
            reused_calib_run = maybe_copy_cached_calibration(
                current_run_id=run.id,
                bag_relpath=run.bag_relpath,
                stream_key=stream.key,
                calib_dir=calib_dir,
            )
            if reused_calib_run:
                log(f"{stream.label}: reused cached calibration from run {reused_calib_run}")
            camera_meta = load_camera_meta(bag_path, stream.caminfo_topic)
            if camera_meta is None:
                raise RuntimeError(f"Missing camera info for topic {stream.caminfo_topic}")
            calibration = describe_calibration(tfbuf, target_frame, camera_meta["frame_id"])
            if calibration.get("tf_ok"):
                t = calibration.get("translation", [])
                log(
                    f"{stream.label}: calibration ok {calibration['target_frame']} <- {calibration['camera_frame']}"
                    f" t={[round(v, 4) for v in t]}"
                )
            else:
                log(
                    f"{stream.label}: calibration missing for {calibration['target_frame']} <- {calibration['camera_frame']}:"
                    f" {calibration.get('error', 'unknown error')}"
                )

            frames = sam2_pipe.read_synced_frames_rosbag(
                bag_path=bag_path,
                rgb_topic=stream.rgb_topic,
                depth_topic=stream.depth_topic,
                caminfo_topic=stream.caminfo_topic,
                max_frames=max_frames,
                rgb_stride=10,
                sync_slop_sec=DEFAULT_SYNC_SLOP_SEC,
                min_interval_sec=min_interval_sec,
            )
            if not frames:
                log(f"No frames read for {stream.label}")
                continue

            log(f"Read {len(frames)} frame(s) for {stream.label}")
            needs_text_prompt_calibration = (
                not calib_path.exists()
                and (
                    calibration_mode == "text_prompt"
                    or (
                        calibration_mode == "auto"
                        and auto_segment_capabilities
                        and not auto_segment_capabilities.get("supports_auto_segment", True)
                    )
                )
            )
            if needs_text_prompt_calibration:
                if not server_capabilities or not server_capabilities.get("supports_text_prompt"):
                    raise RuntimeError(
                        f"{stream.label}: text-prompt table calibration is required for this run, but /segment/file text prompts are unavailable. "
                        "Configure the lightweight server for text prompts or provide ROBOFLOW_API_KEY to the browser runtime."
                    )
            if (
                calibration_mode == "segment_auto"
                and auto_segment_capabilities
                and not auto_segment_capabilities.get("supports_auto_segment", True)
                and not calib_path.exists()
            ):
                reason = str(auto_segment_capabilities.get("reason") or "Automatic mask generation is unavailable on this SAM server.")
                raise RuntimeError(
                    f"{stream.label}: {reason} "
                    "This bag/camera has no cached table calibration yet and calibration mode is set to segment_auto. "
                    "Use calibration mode auto or text_prompt, or use the full SAM2 server once for this bag/camera."
                )

            cached_detector_sources: Dict[str, str] = {}
            missing_detectors: List[str] = []
            missing_detector_counts: Dict[str, int] = {}
            unavailable_detector_errors: Dict[str, str] = {}
            for detector_name in requested_detectors:
                detector_cached_for_all_frames = True
                source_run_name = None
                missing_count = 0
                for _bgr, _depth, timestamp_ns, _intr in frames:
                    source_run_dir, _entry = find_cached_detector_result(
                        current_run_id=run.id,
                        bag_relpath=run.bag_relpath,
                        stream_key=stream.key,
                        timestamp_ns=timestamp_ns,
                        detector_name=detector_name,
                        current_settings=settings,
                    )
                    if source_run_dir is None:
                        detector_cached_for_all_frames = False
                        missing_count += 1
                        continue
                    source_run_name = source_run_dir.name
                if detector_cached_for_all_frames:
                    cached_detector_sources[detector_name] = source_run_name or "unknown"
                    log(f"{stream.label}: reused cached {detector_name.upper()} detector results from run {cached_detector_sources[detector_name]}")
                else:
                    missing_detectors.append(detector_name)
                    missing_detector_counts[detector_name] = missing_count or len(frames)

            if auto_segment_capabilities and not auto_segment_capabilities.get("supports_auto_segment", True) and "sam2" in missing_detectors:
                reason = str(auto_segment_capabilities.get("reason") or "Automatic mask generation is unavailable on this SAM server.")
                error_message = (
                    f"{stream.label}: {reason} "
                    f"Cached SAM2 results are missing for {missing_detector_counts.get('sam2', len(frames))}/{len(frames)} requested frame(s). "
                    "The API-only proxy can reuse existing SAM2 artifacts, but it cannot generate new SAM2 detections. "
                    "Use the full SAM2 server once for this bag/frame selection, or switch the detector mode to SAM3."
                )
                unavailable_detector_errors["sam2"] = error_message
                missing_detectors = [name for name in missing_detectors if name != "sam2"]
                log(f"[WARN] {error_message}")
                if detector_mode == "sam2":
                    log(f"{stream.label}: continuing without runnable detectors so the browser can show the SAM2 error state.")
                else:
                    log(f"{stream.label}: continuing with remaining runnable detectors.")

            results: List[Dict]
            if missing_detectors:
                effective_detector_mode = missing_detectors[0] if len(missing_detectors) == 1 else "both"
                results = sam2_pipe.process_frames(
                    client=client,
                    frames=frames,
                    out_dir=camera_dir,
                    calib_path=calib_path,
                    auto_model_size=DEFAULT_MODEL_SIZE,
                    refine_model_size=DEFAULT_MODEL_SIZE,
                    resize_max_side=DEFAULT_RESIZE_MAX_SIDE,
                    calibration_mode=calibration_mode,
                    detector_mode=effective_detector_mode,
                    sam3_text_prompt=sam3_text_prompt,
                    sam3_confidence_threshold=sam3_confidence_threshold,
                    sam3_use_depth_gating=sam3_depth_gating,
                    sam3_debug_prompts=sam3_debug_prompts,
                    sam3_debug_modes=sam3_debug_modes,
                    force_recalib=False,
                    save_previews=True,
                    save_per_cube_images=False,
                    min_table_area_frac=0.08,
                    seed_x_frac=0.55,
                    seed_y_frac=0.70,
                    min_rel_area=0.00005,
                    max_rel_area=0.05,
                    min_overlap=0.55,
                    ws_fg_fraction=0.38,
                    min_instance_area=60,
                    box_pad=8,
                    n_neg=8,
                    refine_mode="off",
                    log_fn=lambda msg, prefix=stream.label: log(f"{prefix}: {msg}"),
                    ros_pubs=None,
                )
            else:
                results = [
                    {
                        "frame_idx": idx,
                        "t_ns": int(timestamp_ns),
                        "primary_detector": requested_detectors[0],
                        "n_cubes": 0,
                        "detector_results": {},
                    }
                    for idx, (_bgr, _depth, timestamp_ns, _intr) in enumerate(frames)
                ]

            calib = sam2_pipe.TableCalib.load(camera_dir / "calib" / "table_calib_sam2.npz")
            frames_dir = camera_dir / "frames"

            camera_manifest = {
                "key": stream.key,
                "label": stream.label,
                "description": stream.description,
                "rgb_topic": stream.rgb_topic,
                "depth_topic": stream.depth_topic,
                "caminfo_topic": stream.caminfo_topic,
                "calibration": calibration,
                "frames": [],
            }
            camera_frames_runtime: List[Dict] = []

            for frame_idx, ((bgr, depth, timestamp_ns, intr), result) in enumerate(zip(frames, results)):
                frame_tag = f"frame_{frame_idx:05d}_t{timestamp_ns}"
                raw_path = frames_dir / f"{frame_tag}_rgb.png"
                cv2.imwrite(str(raw_path), bgr)

                detector_entries = result.get("detector_results") or {}
                for detector_name in requested_detectors:
                    if detector_name in detector_entries:
                        continue
                    source_run_dir, cached_entry = find_cached_detector_result(
                        current_run_id=run.id,
                        bag_relpath=run.bag_relpath,
                        stream_key=stream.key,
                        timestamp_ns=timestamp_ns,
                        detector_name=detector_name,
                        current_settings=settings,
                    )
                    if source_run_dir is None or cached_entry is None:
                        continue
                    detector_entries[detector_name] = materialize_cached_detector_entry(
                        source_run_dir=source_run_dir,
                        dest_run_dir=run_dir,
                        frame_tag=frame_tag,
                        detector_name=detector_name,
                        detector_entry=cached_entry,
                    )
                for detector_name, detector_error in unavailable_detector_errors.items():
                    if detector_name in detector_entries:
                        continue
                    detector_entries[detector_name] = {
                        "detector_name": detector_name,
                        "n_cubes": 0,
                        "overlay": None,
                        "combined_mask": None,
                        "pose_result": {
                            "output_frame": target_frame,
                            "poses": [],
                            "metrics": [],
                            "error": detector_error,
                        },
                        "pose_json": None,
                        "extra_debug": [],
                        "sam3_debug": None,
                        "error": detector_error,
                        "cacheable": False,
                    }

                primary_detector = result.get("primary_detector", detector_mode if detector_mode != "both" else "sam2")
                detector_manifest = {}

                for detector_name, detector_result in detector_entries.items():
                    detector_error = detector_result.get("error")
                    if "cube_masks_u8" not in detector_result:
                        detector_manifest[detector_name] = {
                            "detector_name": detector_name,
                            "n_cubes": int(detector_result.get("n_cubes", 0)),
                            "overlay": detector_result.get("overlay"),
                            "combined_mask": detector_result.get("combined_mask"),
                            "pose_result": detector_result.get("pose_result"),
                            "pose_json": detector_result.get("pose_json"),
                            "extra_debug": detector_result.get("extra_debug", []),
                            "sam3_debug": detector_result.get("sam3_debug"),
                            "error": detector_error,
                            "cacheable": bool(detector_result.get("cacheable", True)),
                        }
                        continue

                    artifact_prefix = detector_result.get("artifact_prefix", frame_tag)
                    extra_debug = [
                        {"label": item["label"], "path": rel_to_run(run_dir, item["path"])}
                        for item in collect_extra_debug(frames_dir, artifact_prefix)
                    ]

                    overlay_path = detector_result.get("overlay_path")
                    combined_path = detector_result.get("combined_mask_path")

                    detector_manifest[detector_name] = {
                        "detector_name": detector_name,
                        "n_cubes": int(detector_result["n_cubes"]),
                        "overlay": rel_to_run(run_dir, overlay_path) if overlay_path is not None and overlay_path.exists() else None,
                        "combined_mask": rel_to_run(run_dir, combined_path) if combined_path is not None and combined_path.exists() else None,
                        "pose_result": {
                            "output_frame": target_frame,
                            "poses": [],
                            "metrics": [],
                            "error": detector_error,
                        } if detector_error else None,
                        "pose_json": None,
                        "extra_debug": extra_debug,
                        "sam3_debug": _relativize_sam3_debug_payload(run_dir, detector_result.get("sam3_debug")),
                        "error": detector_error,
                        "cacheable": detector_error is None,
                    }

                if detector_manifest.get(primary_detector, {}).get("error"):
                    for detector_name in requested_detectors:
                        if detector_name in detector_manifest and not detector_manifest[detector_name].get("error"):
                            primary_detector = detector_name
                            break

                primary_manifest = detector_manifest.get(primary_detector, next(iter(detector_manifest.values()), {}))

                frame_manifest = {
                    "frame_idx": frame_idx,
                    "frame_tag": frame_tag,
                    "timestamp_ns": int(timestamp_ns),
                    "primary_detector": primary_detector,
                    "n_cubes": int(primary_manifest.get("n_cubes", result["n_cubes"])),
                    "raw_rgb": rel_to_run(run_dir, raw_path),
                    "table_mask": rel_to_run(run_dir, camera_dir / "calib" / "table_surface.png"),
                    "combined_mask": primary_manifest.get("combined_mask"),
                    "overlay": primary_manifest.get("overlay"),
                    "pose_result": primary_manifest.get("pose_result"),
                    "pose_json": primary_manifest.get("pose_json"),
                    "extra_debug": primary_manifest.get("extra_debug", []),
                    "sam3_debug": primary_manifest.get("sam3_debug"),
                    "detector_results": detector_manifest,
                }
                camera_manifest["frames"].append(frame_manifest)
                camera_frames_runtime.append({
                    "frame_idx": frame_idx,
                    "frame_tag": frame_tag,
                    "timestamp_ns": int(timestamp_ns),
                    "bgr": bgr,
                    "depth": depth,
                    "intr": intr,
                    "frame_manifest": frame_manifest,
                    "detector_entries": detector_entries,
                    "frames_dir": frames_dir,
                })

            manifest["cameras"].append(camera_manifest)
            camera_contexts.append({
                "stream": stream,
                "camera_dir": camera_dir,
                "camera_meta": camera_meta,
                "calib": calib,
                "camera_manifest": camera_manifest,
                "frames": camera_frames_runtime,
            })

        _apply_multiview_pose_results(
            run_dir=run_dir,
            camera_contexts=camera_contexts,
            requested_detectors=requested_detectors,
            target_frame=target_frame,
            cube_size=cube_size,
            tfbuf=tfbuf,
            log_fn=log,
        )

        manifest["generated_at"] = utc_now()
        manifest_path = run_dir / "manifest.json"
        save_json(manifest_path, manifest)
        RUN_MANAGER.set_manifest(run.id, manifest_path)
        RUN_MANAGER.finish_run(run.id, "completed")
        log("Run completed")
    except Exception as exc:
        error = f"{exc.__class__.__name__}: {exc}"
        RUN_MANAGER.log(run.id, error)
        RUN_MANAGER.log(run.id, traceback.format_exc())
        RUN_MANAGER.finish_run(run.id, "error", error=error)


def execute_batch(batch: BatchState, settings: Dict) -> None:
    def blog(message: str) -> None:
        RUN_MANAGER.log_batch(batch.id, message)

    try:
        total = len(batch.bag_relpaths)
        blog(f"Batch started for {total} bag(s)")
        for index, bag_relpath in enumerate(batch.bag_relpaths, start=1):
            RUN_MANAGER.set_batch_current(batch.id, bag_relpath)
            blog(f"[{index}/{total}] Starting {bag_relpath}")
            bag_path = resolve_bag_path(bag_relpath)
            bag_info = inspect_bag(bag_relpath)
            if not bag_info["processable_streams"]:
                blog(f"[{index}/{total}] Skipped {bag_relpath}: no runnable camera streams")
                RUN_MANAGER.advance_batch(batch.id)
                continue

            run = RUN_MANAGER.create_run(bag_relpath, from_batch=True)
            execute_run(run, bag_path, bag_info, [], settings)
            run_state = RUN_MANAGER.get_run(run.id)
            if run_state and run_state.status == "completed":
                blog(f"[{index}/{total}] Finished {bag_relpath} as {run.id}")
            else:
                blog(f"[{index}/{total}] Failed {bag_relpath} as {run.id}: {run_state.error if run_state else 'unknown error'}")
            RUN_MANAGER.advance_batch(batch.id)

        RUN_MANAGER.finish_batch(batch.id, "completed")
        blog("Batch completed")
    except Exception as exc:
        error = f"{exc.__class__.__name__}: {exc}"
        RUN_MANAGER.log_batch(batch.id, error)
        RUN_MANAGER.log_batch(batch.id, traceback.format_exc())
        RUN_MANAGER.finish_batch(batch.id, "error", error=error)


class AppHandler(BaseHTTPRequestHandler):
    server_version = "SAMBrowser/1.1"

    def log_message(self, format: str, *args) -> None:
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
            active = RUN_MANAGER.active_run()
            active_batch = RUN_MANAGER.active_batch()
            payload = {
                "bags": list_bags(),
                "active_run": active.to_dict() if active else None,
                "active_batch": active_batch.to_dict() if active_batch else None,
                "run_history": persisted_run_summaries(),
            }
            self._send_json(HTTPStatus.OK, payload)
            return
        if parsed.path == "/api/bag":
            query = parse_qs(parsed.query)
            relpath = query.get("path", [""])[0]
            if not relpath:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing path query parameter"})
                return
            try:
                payload = inspect_bag(relpath)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, payload)
            return
        if parsed.path.startswith("/api/runs/"):
            run_id = unquote(parsed.path.split("/", 3)[3])
            run = RUN_MANAGER.get_run(run_id)
            if run is not None:
                self._send_json(HTTPStatus.OK, run.to_dict())
                return
            payload = persisted_run_payload(run_id)
            if payload is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found"})
                return
            self._send_json(HTTPStatus.OK, payload)
            return
        if parsed.path.startswith("/artifacts/"):
            self._serve_artifact(parsed.path)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in {"/api/runs", "/api/batches"}:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            bag_relpath = payload.get("bag")
            if not bag_relpath:
                raise ValueError("Missing bag")
            settings = normalize_run_settings(payload.get("settings", {}))
            if parsed.path == "/api/runs":
                bag_path = resolve_bag_path(bag_relpath)
                bag_info = inspect_bag(bag_relpath)
                selected_keys = payload.get("camera_keys", []) or []

                run = RUN_MANAGER.create_run(bag_relpath)
                RUN_MANAGER.log(run.id, f"Created run for {bag_relpath}")
                worker = threading.Thread(
                    target=execute_run,
                    args=(run, bag_path, bag_info, selected_keys, settings),
                    daemon=True,
                )
                worker.start()
                self._send_json(HTTPStatus.OK, run.to_dict())
                return

            scope_label, bag_relpaths = batch_scope_for_bag(bag_relpath)
            if not bag_relpaths:
                raise RuntimeError("No bags found for sequential run")
            batch = RUN_MANAGER.create_batch(scope_label, bag_relpaths)
            RUN_MANAGER.log_batch(batch.id, f"Created batch from {bag_relpath}")
            worker = threading.Thread(
                target=execute_batch,
                args=(batch, settings),
                daemon=True,
            )
            worker.start()
            self._send_json(HTTPStatus.OK, batch.to_dict())
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _serve_artifact(self, request_path: str) -> None:
        parts = request_path.split("/")
        if len(parts) < 4:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid artifact path"})
            return
        run_id = unquote(parts[2])
        rel_parts = [unquote(part) for part in parts[3:]]
        run_dir = (RUNS_ROOT / run_id).resolve()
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
    ap = argparse.ArgumentParser(description="Serve browser UI for offline SAM2/SAM3 bag inspection")
    ap.add_argument("--host", default="0.0.0.0", help="Host to bind")
    ap.add_argument("--port", default=8765, type=int, help="HTTP port")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    # Allow rebinding to the same port immediately after restart (avoids "Address already in use")
    class ReuseAddrServer(ThreadingHTTPServer):
        allow_reuse_address = True
    try:
        server = ReuseAddrServer((args.host, args.port), AppHandler)
    except OSError as e:
        if e.errno == 98:  # Address already in use
            sys.stderr.write(
                f"Port {args.port} is in use. Free it with: fuser -k {args.port}/tcp\n"
                f"Or use another port: {os.path.basename(__file__)} --port 8766\n"
            )
        raise
    print(f"SAM browser listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
