#!/usr/bin/env python3
"""
Run decide on known stereo pairs and print expected vs actual Call.

Usage:
  python tools/validate_shots.py
  python tools/validate_shots.py --manifest samples/validation/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hawkeye import event_pipeline as ev  # noqa: E402
from hawkeye import stereo_config as cfg  # noqa: E402
from hawkeye import stereo_plane_calib as plane  # noqa: E402
from hawkeye.cam_orient import orient_from_clip_meta, orient_side  # noqa: E402
from hawkeye.settings import apply_settings, get_settings  # noqa: E402
from hawkeye.stereo_calibrate import make_proj_for_side  # noqa: E402
from hawkeye.ui import format_crossing_summary  # noqa: E402


def _load_pair(
    left: Path, right: Path, meta_path: Path | None, meta: dict | None,
) -> tuple[list, list, float]:
    cap_l = cv2.VideoCapture(str(left))
    cap_r = cv2.VideoCapture(str(right))
    if not cap_l.isOpened() or not cap_r.isOpened():
        raise RuntimeError(f"Could not open {left} / {right}")
    fps = float((meta or {}).get("fps") or cap_l.get(cv2.CAP_PROP_FPS) or 15.0)
    cam_orient = orient_from_clip_meta(meta_path) if meta_path else None
    frames_l: list = []
    frames_r: list = []
    while True:
        ok_l, fl = cap_l.read()
        ok_r, fr = cap_r.read()
        if not ok_l or not ok_r or fl is None or fr is None:
            break
        if cam_orient is not None:
            fl = orient_side(fl, "left", cam_orient)
            fr = orient_side(fr, "right", cam_orient)
        frames_l.append(fl)
        frames_r.append(fr)
    cap_l.release()
    cap_r.release()
    return frames_l, frames_r, max(8.0, fps)


def _resolve(path: str, base: Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = (base / p).resolve()
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate Hawkeye Call on known shots")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "samples" / "validation" / "manifest.json",
    )
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--conf", type=float, default=0.08)
    args = ap.parse_args()

    apply_settings(get_settings())
    man_path = args.manifest.resolve()
    if not man_path.is_file():
        print(f"ERROR: missing manifest {man_path}", file=sys.stderr)
        return 1
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    shots = list(manifest.get("shots") or [])
    if not shots:
        print("No shots in manifest.")
        return 1

    model_path = ROOT / "models" / "football_yolov8n.pt"
    if not model_path.is_file():
        model_path = Path("yolov8n.pt")
    print(f"Loading model {model_path}…")
    model, ball_classes = plane.load_model(str(model_path))
    imgsz = int(args.imgsz or getattr(get_settings(), "quality_imgsz", 800) or 800)

    baseline = float(getattr(cfg, "BASELINE_M", 1.0) or 1.0)
    behind = float(getattr(cfg, "CAM_BEHIND_POST_M", 0.02) or 0.02)
    v_angle = float(getattr(cfg, "V_ANGLE_DEG", 60.0) or 60.0)
    h_left = float(getattr(cfg, "H_ANGLE_DEG", 90.0) or 90.0)
    h_right = -h_left
    xyz_l, xyz_r = cfg.camera_positions(baseline, behind)
    pos_l = np.array(xyz_l, dtype=np.float64)
    pos_r = np.array(xyz_r, dtype=np.float64)

    base = man_path.parent
    passed = failed = skipped = 0
    print(f"\nValidation  baseline={baseline:.2f}m  behind={behind:.3f}m  imgsz={imgsz}\n")

    for shot in shots:
        sid = str(shot.get("id") or "shot")
        left = _resolve(str(shot["left"]), base)
        right = _resolve(str(shot["right"]), base)
        meta_rel = shot.get("meta")
        meta: dict = {}
        mp: Path | None = None
        if meta_rel:
            mp = _resolve(str(meta_rel), base)
            if mp.is_file():
                meta = json.loads(mp.read_text(encoding="utf-8"))
            else:
                mp = None
        expected = str(shot.get("expected_call") or meta.get("expected_call") or "").upper()
        trusted = bool(shot.get("geometry_trusted", meta.get("geometry_trusted", True)))

        print(f"── {sid}  expected={expected or '—'}  trusted={trusted}")
        if not left.is_file() or not right.is_file():
            print(f"  SKIP missing video  {left.name} / {right.name}")
            skipped += 1
            continue
        try:
            frames_l, frames_r, fps = _load_pair(left, right, mp, meta or None)
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIP load failed: {exc}")
            skipped += 1
            continue
        if len(frames_l) < ev.MIN_TRACK_FRAMES:
            print(f"  SKIP too short ({len(frames_l)} frames)")
            skipped += 1
            continue

        h, w = frames_l[0].shape[:2]
        hr, wr = frames_r[0].shape[:2]
        fx_l, _ = cfg.get_focal_px(w)
        fx_r, _ = cfg.get_focal_px(wr)
        P1 = make_proj_for_side("left", pos_l, h_left, v_angle, fx_l, w, h)
        P2 = make_proj_for_side("right", pos_r, h_right, v_angle, fx_r, wr, hr)

        dets, st = ev.track_clip_quality(
            frames_l, frames_r,
            model=model,
            ball_classes=ball_classes,
            imgsz=imgsz,
            conf=float(args.conf),
            device=plane.resolve_yolo_device(),
            P1=P1, P2=P2, pos_l=pos_l, pos_r=pos_r,
            require_stereo=True,
        )
        result = ev.decide_from_dets(
            dets, P1, P2, pos_l, pos_r, baseline, z_plane=0.0,
        )
        got = result.call.value.upper()
        cross = format_crossing_summary(result.crossing_xyz, baseline, call_banner=got)
        print(
            f"  got={got}  stereo={result.n_stereo}/{result.n_frames}  "
            f"hits L/R/both={st.get('hits_l')}/{st.get('hits_r')}/{st.get('hits_both')}"
        )
        print(f"  {cross}")
        print(f"  note: {result.message}")
        if not trusted:
            print("  (geometry_trusted=false — informational only)")
            skipped += 1
            continue
        if expected and got == expected:
            print("  PASS")
            passed += 1
        elif expected:
            print(f"  FAIL  expected {expected}")
            failed += 1
        else:
            print("  OK (no expected_call)")
            passed += 1

    print(f"\nDone  pass={passed}  fail={failed}  skip/info={skipped}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
