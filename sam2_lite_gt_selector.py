#!/usr/bin/env python3
"""Simple selector + ground-truth annotator for SAM2 Browser Lite runs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk
from rosbags.highlevel import AnyReader
from rosbags.image import message_to_cvimage

LEFT_RGB_TOPIC = "/group2/Camera_Left/zed_node_B_L/left/image_rect_color"
RIGHT_RGB_TOPIC = "/group2/Camera_Right/zed_node_B_R/left/image_rect_color"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select rows and annotate cube ground truth.")
    parser.add_argument(
        "--report",
        default="batch_sam3_eval_fixed/disagreement_report.json",
        help="Path to disagreement_report.json",
    )
    parser.add_argument(
        "--out",
        default="batch_sam3_eval_fixed/gt_annotations.json",
        help="Where to save row selections + gt counts",
    )
    parser.add_argument(
        "--browser-script",
        default="sam2_browser_lite.py",
        help="Path to SAM2 browser lite script",
    )
    return parser.parse_args()


class App:
    def __init__(self, root: tk.Tk, rows: list[dict], out_path: Path, browser_script: Path):
        self.root = root
        self.rows = rows
        self.out_path = out_path
        self.browser_script = browser_script
        self.current_idx: int | None = None
        self.preview_img: ImageTk.PhotoImage | None = None
        self.raw_img: ImageTk.PhotoImage | None = None
        self.final_img: ImageTk.PhotoImage | None = None
        self.selected_camera = tk.StringVar(value="left")
        self.repo_root = Path(__file__).resolve().parent
        self.preview_cache = self.repo_root / "batch_sam3_eval" / "_rgb_preview_cache"
        self.preview_cache.mkdir(parents=True, exist_ok=True)

        # Persistent edits in-memory.
        for row in self.rows:
            row.setdefault("selected", False)
            row.setdefault("gt_cubes", "")
            row.setdefault("notes", "")

        self._build_ui()
        self._render_rows()

    def _build_ui(self) -> None:
        self.root.title("SAM2 Lite GT Selector")
        self.root.geometry("1480x840")

        container = ttk.Frame(self.root, padding=10)
        container.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(container)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)

        right = ttk.Frame(container)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(12, 0))

        self.tree = ttk.Treeview(
            left,
            columns=("selected", "bag", "left", "right", "delta", "gt"),
            show="headings",
            height=18,
        )
        for col, width in (
            ("selected", 58),
            ("bag", 235),
            ("left", 58),
            ("right", 58),
            ("delta", 58),
            ("gt", 58),
        ):
            self.tree.heading(col, text=col.upper())
            self.tree.column(col, width=width, anchor=tk.CENTER if col != "bag" else tk.W)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=False)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        scroll = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Button(right, text="Open SAM2 Browser Lite", command=self._open_browser).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Open Selected Bag Folder", command=self._open_bag_folder).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Refresh Previews", command=self._refresh_preview_for_selected).pack(fill=tk.X, pady=2)
        ttk.Separator(right, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)

        ttk.Label(right, text="Camera view:").pack(anchor=tk.W)
        cam_row = ttk.Frame(right)
        cam_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Radiobutton(cam_row, text="Left", value="left", variable=self.selected_camera, command=self._refresh_preview_for_selected).pack(side=tk.LEFT)
        ttk.Radiobutton(cam_row, text="Right", value="right", variable=self.selected_camera, command=self._refresh_preview_for_selected).pack(side=tk.LEFT, padx=(10, 0))

        ttk.Label(right, text="RGB preview:").pack(anchor=tk.W)
        self.preview_label = ttk.Label(right, text="(select a row)")
        self.preview_label.pack(anchor=tk.W)
        self.preview_panel = ttk.Label(right)
        self.preview_panel.pack(fill=tk.X, pady=(4, 10), anchor=tk.W)

        ttk.Label(right, text="SAM3 raw API instances:").pack(anchor=tk.W)
        self.raw_label = ttk.Label(right, text="(select a row)")
        self.raw_label.pack(anchor=tk.W)
        self.raw_panel = ttk.Label(right)
        self.raw_panel.pack(fill=tk.X, pady=(4, 10), anchor=tk.W)

        ttk.Label(right, text="SAM3 final processed result:").pack(anchor=tk.W)
        self.processed_label = ttk.Label(right, text="(select a row)")
        self.processed_label.pack(anchor=tk.W)
        self.processed_panel = ttk.Label(right)
        self.processed_panel.pack(fill=tk.X, pady=(4, 10), anchor=tk.W)

        ttk.Label(right, text="GT cubes in scene:").pack(anchor=tk.W)
        self.gt_var = tk.StringVar()
        ttk.Entry(right, textvariable=self.gt_var, width=24).pack(fill=tk.X, pady=2)

        ttk.Label(right, text="Notes:").pack(anchor=tk.W, pady=(8, 0))
        self.notes = tk.Text(right, width=32, height=8)
        self.notes.pack(fill=tk.X, pady=2)

        ttk.Button(right, text="Apply To Selected Row", command=self._apply_current).pack(fill=tk.X, pady=(8, 2))
        ttk.Button(right, text="Toggle Selected Flag", command=self._toggle_selected).pack(fill=tk.X, pady=2)
        ttk.Button(right, text="Save Annotations", command=self._save).pack(fill=tk.X, pady=(12, 2))

        self.status = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status, relief=tk.SUNKEN, anchor=tk.W).pack(fill=tk.X)

    def _row_label(self, row: dict) -> tuple[str, str, str, str, str, str]:
        return (
            "yes" if row.get("selected") else "no",
            row.get("bag", ""),
            str(row.get("left_count", "")),
            str(row.get("right_count", "")),
            str(row.get("count_delta", "")),
            str(row.get("gt_cubes", "")),
        )

    def _render_rows(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for idx, row in enumerate(self.rows):
            self.tree.insert("", tk.END, iid=str(idx), values=self._row_label(row))
        self.status.set(f"Loaded {len(self.rows)} rows.")

    def _selected_row(self) -> dict | None:
        if self.current_idx is None:
            return None
        if self.current_idx < 0 or self.current_idx >= len(self.rows):
            return None
        return self.rows[self.current_idx]

    def _on_select(self, _event: object) -> None:
        sel = self.tree.selection()
        if not sel:
            self.current_idx = None
            return
        self.current_idx = int(sel[0])
        row = self._selected_row()
        if row is None:
            return
        self.gt_var.set(str(row.get("gt_cubes", "")))
        self.notes.delete("1.0", tk.END)
        self.notes.insert("1.0", str(row.get("notes", "")))
        self.status.set(f"Selected: {row.get('bag','')}")
        self._refresh_preview_for_selected()

    def _preview_path_for_row(self, row: dict, camera: str) -> Path:
        bag_name = str(row.get("bag", "unknown.bag"))
        safe = bag_name.replace(".bag", "").replace("/", "_").replace("\\", "_")
        return self.preview_cache / f"{safe}_{camera}_rgb.png"

    def _extract_rgb_preview(self, row: dict, camera: str) -> Path:
        out_path = self._preview_path_for_row(row, camera)
        if out_path.exists():
            return out_path

        bag_name = str(row.get("bag", "")).strip()
        if not bag_name:
            raise RuntimeError("Row has no bag name.")
        bag_path = self.repo_root / "rosbags" / bag_name
        if not bag_path.exists():
            raise RuntimeError(f"Bag not found: {bag_path}")

        topic = LEFT_RGB_TOPIC if camera == "left" else RIGHT_RGB_TOPIC
        with AnyReader([bag_path]) as reader:
            conns = [c for c in reader.connections if c.topic == topic]
            if not conns:
                raise RuntimeError(f"Topic not found: {topic}")

            first_rgb = None
            for conn, _ts, raw in reader.messages(connections=conns):
                msg = reader.deserialize(raw, conn.msgtype)
                # Try common encodings; normalize to RGB.
                for enc in ("rgb8", "bgr8", "bgra8"):
                    try:
                        img = message_to_cvimage(msg, enc)
                        if enc == "bgr8":
                            img = img[:, :, ::-1]
                        elif enc == "bgra8":
                            img = img[:, :, :3][:, :, ::-1]
                        first_rgb = img
                        break
                    except Exception:
                        continue
                if first_rgb is not None:
                    break

        if first_rgb is None:
            raise RuntimeError(f"Could not decode {camera} camera RGB image.")

        Image.fromarray(first_rgb).save(out_path)
        return out_path

    def _raw_api_path_for_camera(self, row: dict, camera: str) -> Path | None:
        key = "left_raw_api_json" if camera == "left" else "right_raw_api_json"
        value = str(row.get(key, "")).strip()
        if value:
            p = Path(value)
            if p.exists():
                return p

            # Some reports contain absolute paths from a different run root
            # (e.g. batch_sam3_eval_fixed). Rebuild a local candidate path.
            try:
                bag_stem = str(row.get("bag", "")).replace(".bag", "")
                filename = p.name
                local_candidate = self.repo_root / "batch_sam3_eval" / bag_stem / f"cam_{camera}" / "frames" / filename
                if local_candidate.exists():
                    return local_candidate
            except Exception:
                pass

        # Last-resort fallback: discover any raw_api json for this bag/camera.
        bag_stem = str(row.get("bag", "")).replace(".bag", "")
        if not bag_stem:
            return None
        frames_dir = self.repo_root / "batch_sam3_eval" / bag_stem / f"cam_{camera}" / "frames"
        if not frames_dir.exists():
            return None
        candidates = sorted(frames_dir.glob("*_raw_api.json"))
        return candidates[0] if candidates else None

    def _processed_preview_path(self, row: dict, camera: str) -> Path | None:
        raw_json = self._raw_api_path_for_camera(row, camera)
        if raw_json is not None:
            stem = raw_json.name.replace("_raw_api.json", "")
            candidates = [
                # Most faithful to final SAM3 post-processed instances.
                raw_json.parent / f"{stem}_table_filtered_instances.png",
                raw_json.parent / f"{stem}_combined_mask.png",
                raw_json.parent / f"{stem}_table_filtered_overlay.png",
                raw_json.parent / f"{stem}_overlay.png",
                raw_json.parent / f"{stem}_boxes.png",
            ]
            for p in candidates:
                if p.exists():
                    return p

            # If the timestamp stem changed, still try generic artifact lookup
            # in the same frames folder.
            folder_candidates = (
                sorted(raw_json.parent.glob("*_table_filtered_instances.png"))
                or sorted(raw_json.parent.glob("*_combined_mask.png"))
                or sorted(raw_json.parent.glob("*_table_filtered_overlay.png"))
                or sorted(raw_json.parent.glob("*_overlay.png"))
                or sorted(raw_json.parent.glob("*_boxes.png"))
            )
            if folder_candidates:
                return folder_candidates[0]

        # Full fallback without raw json path.
        bag_stem = str(row.get("bag", "")).replace(".bag", "")
        if not bag_stem:
            return None
        frames_dir = self.repo_root / "batch_sam3_eval" / bag_stem / f"cam_{camera}" / "frames"
        if not frames_dir.exists():
            return None
        folder_candidates = (
            sorted(frames_dir.glob("*_table_filtered_instances.png"))
            or sorted(frames_dir.glob("*_combined_mask.png"))
            or sorted(frames_dir.glob("*_table_filtered_overlay.png"))
            or sorted(frames_dir.glob("*_overlay.png"))
            or sorted(frames_dir.glob("*_boxes.png"))
        )
        if folder_candidates:
            return folder_candidates[0]
        return None

    def _raw_instances_preview_path(self, row: dict, camera: str) -> Path | None:
        raw_json = self._raw_api_path_for_camera(row, camera)
        if raw_json is not None:
            stem = raw_json.name.replace("_raw_api.json", "")
            candidate = raw_json.parent / f"{stem}_raw_api_instances.png"
            if candidate.exists():
                return candidate
            generic = sorted(raw_json.parent.glob("*_raw_api_instances.png"))
            if generic:
                return generic[0]
        bag_stem = str(row.get("bag", "")).replace(".bag", "")
        if not bag_stem:
            return None
        frames_dir = self.repo_root / "batch_sam3_eval" / bag_stem / f"cam_{camera}" / "frames"
        if not frames_dir.exists():
            return None
        generic = sorted(frames_dir.glob("*_raw_api_instances.png"))
        return generic[0] if generic else None

    def _load_preview_image(self, img_path: Path, max_width: int = 620, max_height: int = 200) -> ImageTk.PhotoImage:
        pil_img = Image.open(img_path).convert("RGB")
        pil_img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(pil_img)

    def _refresh_preview_for_selected(self) -> None:
        row = self._selected_row()
        if row is None:
            return
        camera = self.selected_camera.get().strip().lower() or "left"
        if camera not in ("left", "right"):
            camera = "left"
        try:
            img_path = self._extract_rgb_preview(row, camera)
            self.preview_img = self._load_preview_image(img_path)
            self.preview_panel.configure(image=self.preview_img, text="")
            self.preview_label.configure(text=img_path.name)
        except Exception as exc:
            self.preview_panel.configure(image="", text="Preview unavailable")
            self.preview_label.configure(text=f"Preview error: {exc}")

        try:
            raw_instances_path = self._raw_instances_preview_path(row, camera)
            if raw_instances_path is None:
                raise RuntimeError(f"No raw API instance image found for {camera} camera.")
            self.raw_img = self._load_preview_image(raw_instances_path)
            self.raw_panel.configure(image=self.raw_img, text="")
            self.raw_label.configure(text=raw_instances_path.name)
        except Exception as exc:
            self.raw_panel.configure(image="", text="Raw API preview unavailable")
            self.raw_label.configure(text=f"Raw API preview error: {exc}")

        try:
            processed_path = self._processed_preview_path(row, camera)
            if processed_path is None:
                raise RuntimeError(f"No processed SAM3 image found for {camera} camera.")
            self.final_img = self._load_preview_image(processed_path)
            self.processed_panel.configure(image=self.final_img, text="")
            self.processed_label.configure(text=processed_path.name)
        except Exception as exc:
            self.processed_panel.configure(image="", text="Processed preview unavailable")
            self.processed_label.configure(text=f"Processed preview error: {exc}")

    def _apply_current(self) -> None:
        row = self._selected_row()
        if row is None:
            messagebox.showinfo("No row selected", "Select a row first.")
            return
        gt = self.gt_var.get().strip()
        if gt and not gt.isdigit():
            messagebox.showerror("Invalid GT value", "GT cubes must be an integer.")
            return
        row["gt_cubes"] = int(gt) if gt else ""
        row["notes"] = self.notes.get("1.0", tk.END).strip()
        self.tree.item(str(self.current_idx), values=self._row_label(row))
        self.status.set(f"Updated row: {row.get('bag','')}")

    def _toggle_selected(self) -> None:
        row = self._selected_row()
        if row is None:
            messagebox.showinfo("No row selected", "Select a row first.")
            return
        row["selected"] = not bool(row.get("selected"))
        self.tree.item(str(self.current_idx), values=self._row_label(row))
        self.status.set(f"Selected flag: {'yes' if row['selected'] else 'no'}")

    def _open_browser(self) -> None:
        if not self.browser_script.exists():
            messagebox.showerror("Missing script", f"Not found: {self.browser_script}")
            return
        subprocess.Popen([sys.executable, str(self.browser_script)])
        self.status.set("Opened SAM2 browser lite.")

    def _open_bag_folder(self) -> None:
        row = self._selected_row()
        if row is None:
            messagebox.showinfo("No row selected", "Select a row first.")
            return
        # Use raw_api json path to locate run folder.
        raw = row.get("left_raw_api_json") or row.get("right_raw_api_json") or ""
        if not raw:
            messagebox.showerror("No artifact path", "This row has no artifact path.")
            return
        folder = Path(raw).resolve().parents[2]
        if not folder.exists():
            messagebox.showerror("Folder missing", f"Not found: {folder}")
            return
        os.startfile(str(folder))  # type: ignore[attr-defined]
        self.status.set(f"Opened: {folder}")

    def _save(self) -> None:
        payload = {
            "saved_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
            "rows": self.rows,
        }
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.status.set(f"Saved: {self.out_path}")


def main() -> None:
    args = parse_args()
    report_path = Path(args.report).resolve()
    out_path = Path(args.out).resolve()
    browser_script = Path(args.browser_script).resolve()

    if not report_path.exists():
        raise SystemExit(f"Report not found: {report_path}")

    rows = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit("Expected disagreement_report.json to contain a list.")

    root = tk.Tk()
    App(root=root, rows=rows, out_path=out_path, browser_script=browser_script)
    root.mainloop()


if __name__ == "__main__":
    main()

