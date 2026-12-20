"""Vision layout classifier (Gemini 1-call + YuNet fallback) and cut-aware YOLO/speaker tracker."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ai_providers import call_gemini_vision_json
from .config import get_api_keys

MODELS_DIR = Path(__file__).parent / "models"
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YOLO_CANDIDATES = (MODELS_DIR / "yolo11n.onnx", MODELS_DIR / "yolov8n.onnx")
PANEL_ASPECT = 1080 / 960

# COCO classes worth tracking in gameplay / vlog / podcast clips: person + vehicles
TRACK_CLASSES = {0: 1.4, 2: 1.15, 3: 1.1, 5: 1.0, 7: 1.0}  # class_id -> priority weight

_YOLO_NET: Any = None
_YOLO_LOADED: bool = False


def _load_yolo() -> Any:
    """Load local YOLO ONNX via cv2.dnn once; returns None if model file is missing."""
    global _YOLO_NET, _YOLO_LOADED
    if _YOLO_LOADED:
        return _YOLO_NET
    _YOLO_LOADED = True
    for p in YOLO_CANDIDATES:
        if p.exists() and p.stat().st_size > 1_000_000:
            try:
                _YOLO_NET = cv2.dnn.readNetFromONNX(str(p))
                break
            except Exception:
                _YOLO_NET = None
    return _YOLO_NET


def _facecam_box(cx: float, cy: float, size: float, src_w: int, src_h: int) -> Tuple[int, int, int, int]:
    """Head-and-shoulders crop around the face with the panel's aspect, kept inside the frame."""
    crop_w = min(size * 3.0, src_w, src_h * PANEL_ASPECT)
    crop_h = crop_w / PANEL_ASPECT
    x = min(max(cx - crop_w / 2, 0), src_w - crop_w)
    y = min(max(cy - crop_h * 0.42, 0), src_h - crop_h)
    return int(x), int(y), int(crop_w), int(crop_h)


def _snap_to_overlay(stack: Any, cx: float, cy: float, s: float, box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Tighten the crop to the webcam overlay's persistent border so no gameplay/frame bleeds in."""
    n, H, W = stack.shape
    if n < 2:
        return box
    edge_x = np.median(np.abs(np.diff(stack, axis=2)), axis=0)
    edge_y = np.median(np.abs(np.diff(stack, axis=1)), axis=0)
    rows = slice(int(max(cy - s, 0)), int(min(cy + s, H)))
    cols = slice(int(max(cx - s, 0)), int(min(cx + s, W)))
    col_strength, row_strength = edge_x[rows].mean(axis=0), edge_y[:, cols].mean(axis=1)

    def border(strength: Any, lo: float, hi: float) -> Optional[int]:
        lo_i, hi_i = max(int(lo), 1), min(int(hi), len(strength) - 1)
        if hi_i - lo_i < 3:
            return None
        at = lo_i + int(np.argmax(strength[lo_i:hi_i]))
        return at if strength[at] >= max(12 * float(np.median(strength)), 20) else None

    left = border(col_strength, cx - 3.5 * s, cx - 0.6 * s)
    right = border(col_strength, cx + 0.6 * s, cx + 3.5 * s)
    top = border(row_strength, cy - 3 * s, cy - 0.6 * s)
    bottom = border(row_strength, cy + 0.55 * s, cy + 4 * s)
    if left is None and right is None and top is None and bottom is None:
        return box

    bx, by, bw, bh = box
    inset = 6  # px on 960-wide copy: trim colored border/glow around webcam frame
    x0 = left + 1 + inset if left is not None else bx
    x1 = right + 1 - inset if right is not None else bx + bw
    y0 = top + 1 + inset if top is not None else by
    y1 = bottom + 1 - inset if bottom is not None else by + bh
    w, h = x1 - x0, y1 - y0
    if w < 1.6 * s or h < 1.6 * s:
        return box
    if w / h > PANEL_ASPECT:
        w = h * PANEL_ASPECT
        x0 = min(max(cx - w / 2, x0), x1 - w)
    else:
        h = w / PANEL_ASPECT
        y0 = min(max(cy - h * 0.42, y0), y1 - h)
    return int(x0), int(y0), int(w), int(h)


def _sample_frames(video_path: Path, count: int, width: int = 960) -> Tuple[List[Any], int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: List[Any] = []
    if total <= 0:
        cap.release()
        return frames, src_w, src_h, fps
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / count))
        ok, fr = cap.read()
        if ok:
            h = max(2, int(fr.shape[0] * width / fr.shape[1]))
            frames.append(cv2.resize(fr, (width, h)))
    cap.release()
    return frames, src_w, src_h, fps


def _detect_faces_yunet(frames: Sequence[Any], score_thresh: float = 0.72) -> List[List[Tuple[float, float, float, float]]]:
    """Return list per frame of (x, y, w, h) face boxes in frame pixel coordinates."""
    if not frames or not YUNET_MODEL.exists():
        return [[] for _ in frames]
    h, w = frames[0].shape[:2]
    det = cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (w, h), score_thresh)
    out: List[List[Tuple[float, float, float, float]]] = []
    for fr in frames:
        _, found = det.detect(fr)
        boxes: List[Tuple[float, float, float, float]] = []
        for f in found if found is not None else []:
            boxes.append((float(f[0]), float(f[1]), float(f[2]), float(f[3])))
        out.append(boxes)
    return out


def _detect_local_layout(video_path: Path, samples: int = 10) -> Dict[str, Any]:
    """Local YuNet + overlay-edge layout classifier (used offline or to verify Gemini)."""
    frames, src_w, src_h, _ = _sample_frames(video_path, samples, width=960)
    if not frames:
        return {"layout_type": "gameplay_only", "webcam_box": None, "exclude_zones": [], "source": "local"}

    per_frame = _detect_faces_yunet(frames, score_thresh=0.75)
    all_faces: List[Tuple[float, float, float, int]] = []
    multi_face_frames = 0
    for idx, boxes in enumerate(per_frame):
        if len(boxes) >= 2:
            multi_face_frames += 1
        for x, y, fw, fh in boxes:
            all_faces.append((x + fw / 2, y + fh / 2, fw, idx))

    if not all_faces:
        return {"layout_type": "gameplay_only", "webcam_box": None, "exclude_zones": [], "source": "local"}

    h_s, w_s = frames[0].shape[:2]
    if multi_face_frames >= max(2, len(frames) // 3):
        return {"layout_type": "podcast_two_shot", "webcam_box": None, "exclude_zones": [], "source": "local"}

    def cluster(f: Tuple[float, float, float, int]) -> List[Tuple[float, float, float, int]]:
        return [g for g in all_faces if abs(g[0] - f[0]) < f[2] and abs(g[1] - f[1]) < f[2]]

    best = max(all_faces, key=lambda f: (len({g[3] for g in cluster(f)}), f[2]))
    members = cluster(best)
    if len({g[3] for g in members}) < max(2, samples // 4):
        return {"layout_type": "irl", "webcam_box": None, "exclude_zones": [], "source": "local"}

    med = lambda vals: sorted(vals)[len(vals) // 2]  # noqa: E731
    cx, cy, size = med([g[0] for g in members]), med([g[1] for g in members]), med([g[2] for g in members])
    grays = np.stack([cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) for fr in frames])
    default_box = _facecam_box(cx, cy, size, w_s, h_s)
    snapped = _snap_to_overlay(grays, cx, cy, size, default_box)

    centered = 0.30 * w_s <= cx <= 0.70 * w_s and 0.15 * h_s <= cy <= 0.72 * h_s
    is_overlay = snapped != default_box or not centered or size < 0.16 * w_s
    if not is_overlay:
        return {"layout_type": "talking_head", "webcam_box": None, "exclude_zones": [], "source": "local"}

    k = src_w / 960.0
    cam_px = tuple(int(round(v * k)) for v in snapped)
    return {"layout_type": "streamer_gameplay", "webcam_box": cam_px, "exclude_zones": [], "source": "local"}


def detect_facecam(video_path: Path, samples: int = 12) -> Optional[Tuple[int, int, int, int]]:
    """Backwards-compatible helper returning webcam (x, y, w, h) in source pixels or None."""
    info = _detect_local_layout(video_path, samples=samples)
    return info["webcam_box"]


def classify_clip_layout(
    video_path: Path,
    use_gemini: bool = True,
    gemini_model: str = "gemini-2.5-flash",
) -> Dict[str, Any]:
    """1-call Gemini Vision layout classifier with local YuNet/border verification & fallback."""
    local = _detect_local_layout(video_path, samples=10)
    if not use_gemini or not get_api_keys()["gemini_api_key"]:
        return local

    frames, src_w, src_h, _ = _sample_frames(video_path, 4, width=480)
    if len(frames) < 2:
        return local
    while len(frames) < 4:
        frames.append(frames[-1])
    grid = np.vstack([np.hstack(frames[:2]), np.hstack(frames[2:4])])
    ok, enc = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return local

    prompt = (
        "This 2x2 grid shows 4 frames from the same 16:9 video. Classify the video layout for 9:16 vertical editing.\n"
        "Return strict JSON with keys:\n"
        '- "layout_type": one of "streamer_gameplay" (separate webcam overlay over game/screen), '
        '"podcast_two_shot" (2+ people in a podcast/interview), "talking_head" (single full-frame speaker), '
        '"irl" (real-life vlog/camera following people without a separate corner webcam), or "gameplay_only" (no facecam).\n'
        '- "webcam_box": if layout_type == "streamer_gameplay", [ymin, xmin, ymax, xmax] in 0..1000 coordinates of ONE single frame '
        '(NOT the 2x2 grid), tightly around the streamer webcam overlay excluding chat/counters; otherwise null.\n'
        '- "exclude_zones": optional list of [ymin, xmin, ymax, xmax] boxes in 0..1000 for chat boxes or minimaps.'
    )
    try:
        data, used = call_gemini_vision_json(prompt, enc.tobytes(), "image/jpeg", model=gemini_model)
        if not isinstance(data, dict):
            return local
        ltype = str(data.get("layout_type") or "").strip().lower()
        if ltype not in ("streamer_gameplay", "podcast_two_shot", "talking_head", "irl", "gameplay_only"):
            return local

        cam_box = local["webcam_box"]
        if ltype == "streamer_gameplay":
            if not cam_box:
                raw_box = data.get("webcam_box")
                if isinstance(raw_box, list) and len(raw_box) == 4:
                    y0, x0, y1, x1 = [max(0.0, min(1000.0, float(v))) for v in raw_box]
                    gx, gy = int(round(x0 / 1000.0 * src_w)), int(round(y0 / 1000.0 * src_h))
                    gw, gh = int(round((x1 - x0) / 1000.0 * src_w)), int(round((y1 - y0) / 1000.0 * src_h))
                    aspect_ok = 0.65 <= (gw / max(gh, 1)) <= 2.25
                    if aspect_ok and 0.08 * src_w <= gw <= 0.50 * src_w and 0.08 * src_h <= gh <= 0.55 * src_h:
                        if local.get("layout_type") == "gameplay_only":
                            cam_box = (gx, gy, gw, gh)
            if not cam_box:
                ltype = local.get("layout_type") if local.get("layout_type") in ("talking_head", "podcast_two_shot", "irl") else "gameplay_only"
        else:
            cam_box = None

        excludes: List[Tuple[int, int, int, int]] = []
        for eb in data.get("exclude_zones") or []:
            if isinstance(eb, list) and len(eb) == 4:
                ey0, ex0, ey1, ex1 = [max(0.0, min(1000.0, float(v))) for v in eb]
                excludes.append((
                    int(round(ex0 / 1000.0 * src_w)),
                    int(round(ey0 / 1000.0 * src_h)),
                    int(round((ex1 - ex0) / 1000.0 * src_w)),
                    int(round((ey1 - ey0) / 1000.0 * src_h)),
                ))
        return {"layout_type": ltype, "webcam_box": cam_box, "exclude_zones": excludes, "source": f"gemini:{used}"}
    except Exception:
        return local


def detect_yolo_objects(
    frame: Any,
    conf_thresh: float = 0.28,
    exclude_box: Optional[Tuple[int, int, int, int]] = None,
) -> List[Tuple[float, float, float, float, int, float]]:
    """Run YOLO11n/YOLOv8n ONNX via cv2.dnn; returns [(cx, cy, w, h, cls_id, score), ...] in frame pixels."""
    net = _load_yolo()
    if net is None:
        return []
    H, W = frame.shape[:2]
    size = 640
    scale = min(size / W, size / H)
    nw, nh = int(round(W * scale)), int(round(H * scale))
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(frame, (nw, nh))

    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True, crop=False)
    net.setInput(blob)
    out = net.forward()
    preds = np.squeeze(out)
    if preds.ndim != 2:
        return []
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T
    if preds.shape[1] < 84:
        return []

    boxes_xywh: List[List[int]] = []
    scores: List[float] = []
    cls_ids: List[int] = []
    class_scores = preds[:, 4:84]
    best_cls = np.argmax(class_scores, axis=1)
    best_conf = class_scores[np.arange(len(preds)), best_cls]
    keep = np.nonzero(best_conf >= conf_thresh)[0]

    for idx in keep:
        cid = int(best_cls[idx])
        if cid not in TRACK_CLASSES:
            continue
        cx, cy, bw, bh = preds[idx, :4]
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        rw, rh = bw / scale, bh / scale
        if rw < 12 or rh < 12:
            continue
        boxes_xywh.append([int(x1), int(y1), int(rw), int(rh)])
        scores.append(float(best_conf[idx]))
        cls_ids.append(cid)

    if not boxes_xywh:
        return []
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, 0.45)
    results: List[Tuple[float, float, float, float, int, float]] = []
    for i in np.ravel(idxs) if len(idxs) else []:
        x, y, rw, rh = boxes_xywh[int(i)]
        cx, cy = x + rw / 2.0, y + rh / 2.0
        if exclude_box:
            ex, ey, ew, eh = exclude_box
            if ex - 10 <= cx <= ex + ew + 10 and ey - 10 <= cy <= ey + eh + 10:
                continue
        results.append((cx, cy, float(rw), float(rh), cls_ids[int(i)], scores[int(i)]))
    return results


def detect_shot_cuts(frames: Sequence[Any], thresh: float = 0.62) -> List[int]:
    """Return frame indices where a hard scene cut occurred (HSV histogram drop)."""
    cuts: List[int] = []
    prev_hist = None
    for idx, fr in enumerate(frames):
        hsv = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            if corr < thresh:
                cuts.append(idx)
        prev_hist = hist
    return cuts


def smooth_camera_path(
    targets: Sequence[float],
    cuts: Sequence[int],
    deadband: float = 0.055,
    alpha: float = 0.28,
) -> List[float]:
    """Cut-aware EMA smoothing: snaps immediately on scene cuts, glides smoothly within a shot."""
    if not targets:
        return []
    cut_set = set(cuts)
    smoothed = [float(targets[0])]
    for i in range(1, len(targets)):
        raw = float(targets[i])
        if i in cut_set:
            smoothed.append(raw)
            continue
        prev = smoothed[-1]
        if abs(raw - prev) < deadband:
            smoothed.append(prev)
        else:
            smoothed.append(prev + alpha * (raw - prev))
    return smoothed


def track_subject_path(
    video_path: Path,
    layout: Dict[str, Any],
    sample_fps: float = 2.0,
) -> List[Tuple[float, float]]:
    """Compute cut-aware smoothed horizontal focus keyframes [(t_sec, x_norm in 0..1), ...]."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    if total <= 0 or fps <= 0:
        cap.release()
        return [(0.0, 0.5)]

    dur = total / fps
    step = max(1, int(round(fps / max(0.5, sample_fps))))
    if total // step > 90:
        step = max(1, total // 90)

    times: List[float] = []
    frames: List[Any] = []
    frame_idx = 0
    while frame_idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, fr = cap.read()
        if not ok:
            break
        times.append(round(frame_idx / fps, 3))
        frames.append(cv2.resize(fr, (640, max(2, int(src_h * 640 / src_w)))))
        frame_idx += step
    cap.release()
    if not frames:
        return [(0.0, 0.5)]

    h_s, w_s = frames[0].shape[:2]
    scale_x = w_s / max(src_w, 1)
    scale_y = h_s / max(src_h, 1)
    cam = layout.get("webcam_box")
    cam_scaled = (
        int(cam[0] * scale_x),
        int(cam[1] * scale_y),
        int(cam[2] * scale_x),
        int(cam[3] * scale_y),
    ) if cam else None

    ltype = layout.get("layout_type", "gameplay_only")
    cuts = detect_shot_cuts(frames)
    raw_targets: List[float] = []
    prev_x = 0.5

    if ltype in ("podcast_two_shot", "talking_head", "irl"):
        per_frame_faces = _detect_faces_yunet(frames, score_thresh=0.65)
        grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) for fr in frames]
        speaker_hold = 0
        for i, boxes in enumerate(per_frame_faces):
            if not boxes:
                objs = detect_yolo_objects(frames[i], conf_thresh=0.30)
                if objs:
                    best = max(objs, key=lambda o: (o[2] * o[3]) * (1.2 - abs(o[0] / w_s - prev_x)))
                    prev_x = float(np.clip(best[0] / w_s, 0.15, 0.85))
                raw_targets.append(prev_x)
                continue
            if len(boxes) == 1:
                x, _, fw, _ = boxes[0]
                prev_x = float(np.clip((x + fw / 2) / w_s, 0.15, 0.85))
                raw_targets.append(prev_x)
                continue
            best_score = -1.0
            chosen_x = prev_x
            for x, y, fw, fh in boxes:
                my0, my1 = int(max(0, y + fh * 0.58)), int(min(h_s, y + fh * 1.05))
                mx0, mx1 = int(max(0, x + fw * 0.15)), int(min(w_s, x + fw * 0.85))
                mouth_mot = 0.0
                if i > 0 and i not in cuts and my1 > my0 + 2 and mx1 > mx0 + 2:
                    mouth_mot = float(np.abs(grays[i][my0:my1, mx0:mx1] - grays[i - 1][my0:my1, mx0:mx1]).mean())
                cx_norm = float(np.clip((x + fw / 2) / w_s, 0.15, 0.85))
                stick = 1.8 if (abs(cx_norm - prev_x) < 0.18 and speaker_hold < 4) else 0.0
                score = mouth_mot + stick + (fw / w_s) * 4.0
                if score > best_score:
                    best_score = score
                    chosen_x = cx_norm
            speaker_hold = speaker_hold + 1 if abs(chosen_x - prev_x) < 0.12 else 0
            prev_x = chosen_x
            raw_targets.append(prev_x)
    else:
        grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) for fr in frames]
        xs = np.arange(w_s, dtype=np.float32)
        y_top = int(0.25 * h_s)
        for i, fr in enumerate(frames):
            objs = detect_yolo_objects(fr, conf_thresh=0.28, exclude_box=cam_scaled)
            if objs:
                def obj_rank(o: Tuple[float, float, float, float, int, float]) -> float:
                    cx, cy, bw, bh, cid, conf = o
                    area = (bw * bh) / (w_s * h_s)
                    center_bias = 1.0 - 0.55 * abs(cx / w_s - 0.5)
                    continuity = 1.0 - 0.45 * abs(cx / w_s - prev_x)
                    lower_bias = 1.15 if cy > 0.35 * h_s else 0.85
                    return TRACK_CLASSES.get(cid, 1.0) * conf * (0.04 + area) * center_bias * continuity * lower_bias

                best = max(objs, key=obj_rank)
                prev_x = float(np.clip(best[0] / w_s, 0.18, 0.82))
            elif i in cuts:
                prev_x = 0.5
            elif i > 0:
                diff = np.abs(grays[i] - grays[i - 1])
                if cam_scaled:
                    ex, ey, ew, eh = cam_scaled
                    diff[max(0, ey - 6) : min(h_s, ey + eh + 6), max(0, ex - 6) : min(w_s, ex + ew + 6)] = 0.0
                roi = diff[y_top:, :]
                if roi.size and float(roi.mean()) > 6.0:
                    col_energy = np.maximum(0.0, roi.mean(axis=0) - 5.0)
                    total_e = float(col_energy.sum())
                    if total_e > 1e-3:
                        cx_mot = float((col_energy * xs).sum() / total_e) / max(w_s, 1)
                        prev_x = 0.65 * prev_x + 0.35 * float(np.clip(cx_mot, 0.22, 0.78))
            raw_targets.append(prev_x)

    smoothed = smooth_camera_path(raw_targets, cuts, deadband=0.055, alpha=0.28)
    kfs = list(zip(times, smoothed))
    if kfs[-1][0] < dur:
        kfs.append((round(dur, 3), smoothed[-1]))
    return kfs


def build_pan_crop_expr(
    keyframes: Sequence[Tuple[float, float]],
    crop_w: int,
    src_w: int,
    max_segments: int = 36,
    min_x: Optional[int] = None,
    max_x_override: Optional[int] = None,
) -> str:
    """Convert [(t, x_norm), ...] into a compact FFmpeg crop x='...' piecewise-linear expression."""
    max_x = max(0, src_w - crop_w)
    if max_x == 0 or not keyframes:
        return "0"
    lo_x = max(0, min(max_x, int(min_x))) if min_x is not None else 0
    hi_x = max(lo_x, min(max_x, int(max_x_override))) if max_x_override is not None else max_x

    def to_px(x_norm: float) -> float:
        return round(float(np.clip(x_norm * src_w - crop_w / 2.0, float(lo_x), float(hi_x))), 1)

    pts: List[Tuple[float, float]] = [(float(t), to_px(xn)) for t, xn in keyframes]

    reduced: List[Tuple[float, float]] = [pts[0]]
    for pt in pts[1:-1]:
        if abs(pt[1] - reduced[-1][1]) >= 8.0:
            reduced.append(pt)
    if len(pts) > 1:
        reduced.append(pts[-1])

    if len(reduced) > max_segments + 1:
        idxs = np.linspace(0, len(reduced) - 1, max_segments + 1).round().astype(int)
        reduced = [reduced[int(i)] for i in idxs]

    if len(reduced) == 1 or all(abs(p[1] - reduced[0][1]) < 2.0 for p in reduced):
        return f"{reduced[0][1]:.1f}"

    expr = f"{reduced[-1][1]:.1f}"
    for i in range(len(reduced) - 2, -1, -1):
        t0, x0 = reduced[i]
        t1, x1 = reduced[i + 1]
        dt = max(0.01, t1 - t0)
        if abs(x1 - x0) < 1.5:
            seg = f"{x0:.1f}"
        else:
            seg = f"{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.2f})/{dt:.2f}"
        expr = f"if(lt(t,{t1:.2f}),{seg},{expr})"
    return expr
