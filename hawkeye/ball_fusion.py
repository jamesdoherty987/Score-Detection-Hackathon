"""
Fuse sky motion blobs with YOLO football detections into one pick per frame.

Pipeline:
  1. Motion finds moving regions (sky background model).
  2. YOLO full-frame track proposes football boxes.
  3. Keep YOLO hits that overlap motion (drops static false positives).
  4. For motion blobs without YOLO, run a tight crop re-check at lower conf.
  5. Kalman prediction breaks ties and enables brief motion coast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ultralytics import YOLO

from hawkeye.sky_motion import (
    MotionBlob,
    MotionResult,
    box_overlaps_motion,
    is_significant_motion,
    nearest_motion_blob,
)


MOTION_CROP_CONF = 0.10
MOTION_CROP_PAD_FRAC = 0.65
MOTION_CROP_MAX = 4
MOTION_GATE_OVERLAP = 0.05
MOTION_MATCH_OVERLAP = 0.08
KALMAN_DIST_PENALTY = 2.5
MOTION_OVERLAP_WEIGHT = 900.0
MOTION_DOMINANT_WEIGHT = 400.0
MOTION_MIN_AREA = 45.0
# Motion-only is KEEP-ALIVE after a YOLO lock — never a cold-start as "ball"
MOTION_ONLY_MIN_AREA = 60.0
MOTION_ONLY_MAX_AREA = 16000.0
MOTION_ONLY_MIN_COMPACT = 0.28
MOTION_ONLY_MAX_ASPECT = 2.2


@dataclass(frozen=True)
class FusionPick:
    track_id: int
    cx: float
    cy: float
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    source: str  # yolo+motion | yolo+crop | motion+kalman | yolo


@dataclass
class YoloDet:
    track_id: int | None
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0


def parse_track_boxes(boxes, min_conf: float) -> list[YoloDet]:
    if boxes is None:
        return []

    dets: list[YoloDet] = []
    for box in boxes:
        conf = float(box.conf[0])
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        tid = int(box.id[0]) if box.id is not None else None
        dets.append(YoloDet(tid, conf, x1, y1, x2, y2))
    return dets


def blob_padded_box(blob: MotionBlob, pad_scale: float = 0.5) -> tuple[float, float, float, float]:
    pad = max(4, int(math.sqrt(blob.area) * pad_scale))
    return (
        float(blob.x1 - pad),
        float(blob.y1 - pad),
        float(blob.x2 + pad),
        float(blob.y2 + pad),
    )


def merge_yolo_motion_boxes(
    yolo: YoloDet,
    blob: MotionBlob,
) -> tuple[float, float, float, float]:
    """Prefer YOLO box geometry; expand slightly with motion if YOLO is tiny."""
    x1, y1, x2, y2 = yolo.x1, yolo.y1, yolo.x2, yolo.y2
    yw, yh = x2 - x1, y2 - y1
    if yw < 8 or yh < 8:
        bx1, by1, bx2, by2 = blob_padded_box(blob, pad_scale=0.35)
        x1 = min(x1, bx1)
        y1 = min(y1, by1)
        x2 = max(x2, bx2)
        y2 = max(y2, by2)
    return x1, y1, x2, y2


def best_blob_for_point(blobs: list[MotionBlob], cx: float, cy: float) -> MotionBlob | None:
    best: MotionBlob | None = None
    best_overlap = 0.0
    for blob in blobs:
        overlap = box_overlaps_motion(cx - 1, cy - 1, cx + 1, cy + 1, [blob])
        if overlap > best_overlap:
            best_overlap = overlap
            best = blob
    return best


def motion_blob_score(
    blob: MotionBlob,
    prediction: tuple[float, float] | None,
    search_radius: float,
) -> float:
    score = math.sqrt(blob.area) * blob.compactness
    if prediction is not None:
        dist = math.hypot(blob.cx - prediction[0], blob.cy - prediction[1])
        if dist > search_radius * 1.5:
            return -1.0
        score -= dist * 2.0
    return score


def predict_on_motion_crops(
    model: YOLO,
    frame,
    blobs: list[MotionBlob],
    image_size: int,
    max_crops: int = MOTION_CROP_MAX,
    *,
    device: str | None = None,
) -> list[YoloDet]:
    """Run YOLO on expanded crops around motion blobs (batched — one GPU launch)."""
    if not blobs:
        return []

    h, w = frame.shape[:2]
    ranked = sorted(
        blobs,
        key=lambda b: b.compactness * math.sqrt(b.area),
        reverse=True,
    )
    crops: list = []
    origins: list[tuple[int, int]] = []
    for blob in ranked[:max_crops]:
        bw = blob.x2 - blob.x1
        bh = blob.y2 - blob.y1
        pad_x = int(bw * MOTION_CROP_PAD_FRAC) + 12
        pad_y = int(bh * MOTION_CROP_PAD_FRAC) + 12
        x1 = max(0, blob.x1 - pad_x)
        y1 = max(0, blob.y1 - pad_y)
        x2 = min(w, blob.x2 + pad_x)
        y2 = min(h, blob.y2 + pad_y)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crops.append(frame[y1:y2, x1:x2])
        origins.append((x1, y1))
    if not crops:
        return []

    kw: dict = dict(
        conf=MOTION_CROP_CONF,
        imgsz=image_size,
        verbose=False,
    )
    if device is not None:
        kw["device"] = device
    try:
        results = model.predict(crops, **kw)
    except Exception:  # noqa: BLE001
        return []

    found: list[YoloDet] = []
    for res, (ox, oy) in zip(results, origins):
        if res is None or res.boxes is None:
            continue
        for box in res.boxes:
            conf = float(box.conf[0])
            if conf < MOTION_CROP_CONF:
                continue
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            found.append(
                YoloDet(
                    track_id=None,
                    conf=conf,
                    x1=bx1 + ox,
                    y1=by1 + oy,
                    x2=bx2 + ox,
                    y2=by2 + oy,
                )
            )
    return found


def fuse_ball_detection(
    frame,
    model: YOLO,
    track_boxes,
    motion: MotionResult,
    prediction: tuple[float, float] | None,
    search_radius: float,
    active_track_id: int | None,
    kalman_initialized: bool,
    min_conf: float,
    image_size: int,
    use_motion: bool,
    enable_crop: bool = True,
    crop_max: int = MOTION_CROP_MAX,
    device: str | None = None,
) -> FusionPick | None:
    """
    Return a single fused football pick, or None.

    Motion gates candidates; YOLO confirms identity; Kalman guides search.
    """
    yolo_dets = parse_track_boxes(track_boxes, min_conf)
    motion_blobs = motion.blobs if use_motion and motion.ready else []

    candidates: list[tuple[float, FusionPick]] = []

    def add_candidate(score: float, pick: FusionPick) -> None:
        candidates.append((score, pick))

    def kalman_penalty(cx: float, cy: float, use_gate: bool) -> float | None:
        if not use_gate or prediction is None:
            return 0.0
        dist = math.hypot(cx - prediction[0], cy - prediction[1])
        if dist > search_radius:
            return None
        return dist * KALMAN_DIST_PENALTY

    real_motion = bool(
        use_motion and is_significant_motion(motion, min_area=MOTION_MIN_AREA)
    )
    dominant = None
    if motion_blobs:
        ranked = [
            b for b in motion_blobs
            if float(b.area) >= MOTION_MIN_AREA and float(b.compactness) >= 0.20
        ] or list(motion_blobs)
        dominant = max(
            ranked,
            key=lambda b: math.sqrt(max(float(b.area), 1.0)) * float(b.compactness),
        )

    # --- Stage 1: YOLO boxes that overlap motion (primary path) ---
    for det in yolo_dets:
        overlap = box_overlaps_motion(det.x1, det.y1, det.x2, det.y2, motion_blobs)
        near_pred = False
        if prediction is not None:
            near_pred = (
                math.hypot(det.cx - prediction[0], det.cy - prediction[1])
                <= search_radius * 1.25
            )
        if motion_blobs and overlap < MOTION_GATE_OVERLAP:
            # Blink-keep only when nothing clear is moving (not while ball flies)
            if not (kalman_initialized and near_pred and not real_motion):
                continue
        elif not motion_blobs and use_motion:
            if not (kalman_initialized and near_pred):
                continue

        penalty = kalman_penalty(det.cx, det.cy, kalman_initialized)
        if penalty is None:
            # Re-acquire: allow jump onto the dominant mover
            near_dom = (
                dominant is not None
                and real_motion
                and overlap >= MOTION_GATE_OVERLAP
                and math.hypot(det.cx - dominant.cx, det.cy - dominant.cy) < 280.0
            )
            if not (kalman_initialized and near_dom):
                continue
            penalty = 0.0

        blob = best_blob_for_point(motion_blobs, det.cx, det.cy)
        if blob is not None and overlap >= MOTION_MATCH_OVERLAP:
            x1, y1, x2, y2 = merge_yolo_motion_boxes(det, blob)
            source = "yolo+motion"
            overlap_boost = overlap
        else:
            x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2
            source = "yolo"
            overlap_boost = overlap

        tid = det.track_id if det.track_id is not None else (active_track_id or 0)
        score = (
            det.conf * 700.0
            + overlap_boost * MOTION_OVERLAP_WEIGHT
            - penalty
        )
        if dominant is not None:
            score += max(
                0.0,
                MOTION_DOMINANT_WEIGHT
                - math.hypot(det.cx - dominant.cx, det.cy - dominant.cy) * 2.0,
            )
        add_candidate(
            score,
            FusionPick(tid, det.cx, det.cy, x1, y1, x2, y2, det.conf, source),
        )

    # --- Stage 2: crop YOLO only when full-frame found nothing strong ---
    has_strong_yolo = any(
        p.source in ("yolo+motion", "yolo") and score > 400.0
        for score, p in candidates
    )
    if use_motion and motion_blobs and enable_crop and not has_strong_yolo:
        crop_blobs = motion_blobs
        if prediction is not None and kalman_initialized:
            near = nearest_motion_blob(motion_blobs, prediction, search_radius * 1.5)
            crop_blobs = [near] if near is not None else motion_blobs[:crop_max]
        crop_dets = predict_on_motion_crops(
            model, frame, crop_blobs, image_size, max_crops=crop_max, device=device,
        )
        for det in crop_dets:
            overlap = box_overlaps_motion(det.x1, det.y1, det.x2, det.y2, motion_blobs)
            if overlap < MOTION_GATE_OVERLAP:
                continue

            penalty = kalman_penalty(det.cx, det.cy, kalman_initialized)
            if penalty is None and kalman_initialized:
                continue

            blob = best_blob_for_point(motion_blobs, det.cx, det.cy)
            if blob is not None:
                x1, y1, x2, y2 = merge_yolo_motion_boxes(det, blob)
            else:
                x1, y1, x2, y2 = det.x1, det.y1, det.x2, det.y2

            tid = active_track_id or 0
            score = (
                det.conf * 900.0
                + overlap * MOTION_OVERLAP_WEIGHT
                - (penalty or 0.0)
                + 50.0
            )
            add_candidate(
                score,
                FusionPick(
                    tid, det.cx, det.cy, x1, y1, x2, y2, det.conf, "yolo+crop"
                ),
            )

    # --- Stage 3: motion KEEP only (requires an existing YOLO lock) ---
    # Do NOT cold-start on arbitrary movers — leaves, hands, glare ≠ ball.
    if (
        use_motion
        and motion.ready
        and motion_blobs
        and kalman_initialized
        and prediction is not None
        and active_track_id is not None
        and not any(p.source.startswith("yolo") for _, p in candidates)
    ):
        ranked: list[tuple[float, MotionBlob]] = []
        for blob in motion_blobs:
            if blob.area < MOTION_ONLY_MIN_AREA or blob.area > MOTION_ONLY_MAX_AREA:
                continue
            if blob.compactness < MOTION_ONLY_MIN_COMPACT:
                continue
            bw = max(1.0, float(blob.x2 - blob.x1))
            bh = max(1.0, float(blob.y2 - blob.y1))
            if max(bw / bh, bh / bw) > MOTION_ONLY_MAX_ASPECT:
                continue
            dist = math.hypot(blob.cx - prediction[0], blob.cy - prediction[1])
            if dist > search_radius * 1.35:
                continue
            size = math.sqrt(max(blob.area, 1.0))
            score = blob.compactness * 120.0 + min(size, 80.0) - dist * 2.0
            ranked.append((score, blob))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if ranked and ranked[0][0] > 40.0:
            blob = ranked[0][1]
            x1, y1, x2, y2 = blob_padded_box(blob)
            add_candidate(
                150.0 + ranked[0][0],
                FusionPick(
                    active_track_id,
                    blob.cx,
                    blob.cy,
                    x1,
                    y1,
                    x2,
                    y2,
                    MOTION_CROP_CONF * 0.85,
                    "motion+kalman",
                ),
            )

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def fusion_pick_to_tuple(pick: FusionPick) -> tuple[int, float, float, float, float, float, float, float]:
    return (
        pick.track_id,
        pick.cx,
        pick.cy,
        pick.x1,
        pick.y1,
        pick.x2,
        pick.y2,
        pick.conf,
    )
