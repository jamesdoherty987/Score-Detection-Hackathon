"""
Checkerboard lens calibration (once per camera) + undistort helpers.

Run once when you build / change the rig:
  python -m hawkeye.lens_calib --left 0 --right 1

Saves exports/stereo/lens_calib.json. Align / Play load it automatically.
Does NOT need to run every startup.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from hawkeye import stereo_config as cfg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIB_PATH = PROJECT_ROOT / "exports" / "stereo" / "lens_calib.json"


def _orient(frame: np.ndarray, rotate_deg: int, flip_ud: bool) -> np.ndarray:
    """Lazy import — avoids pulling YOLO when only loading lens JSON."""
    from hawkeye.stereo_plane_calib import orient_frame

    return orient_frame(frame, rotate_deg, flip_ud)

# Inner corners (squares = cols+1 × rows+1). Print a 10×7 board → 9×6 corners.
DEFAULT_COLS = 9
DEFAULT_ROWS = 6
DEFAULT_SQUARE_M = 0.025
MIN_CAPTURES = 12


@dataclass
class CamIntrinsics:
    side: str
    image_width: int
    image_height: int
    camera_matrix: np.ndarray  # 3×3
    dist_coeffs: np.ndarray    # 1×N
    rms: float = 0.0

    def scaled_K(self, width: int, height: int) -> np.ndarray:
        """Scale intrinsics if the live frame size differs from calib size."""
        K = self.camera_matrix.astype(np.float64).copy()
        sx = float(width) / float(max(self.image_width, 1))
        sy = float(height) / float(max(self.image_height, 1))
        if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
            return K
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return K

    def to_dict(self) -> dict:
        return {
            "side": self.side,
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "camera_matrix": self.camera_matrix.astype(float).tolist(),
            "dist_coeffs": self.dist_coeffs.reshape(-1).astype(float).tolist(),
            "rms": float(self.rms),
        }

    @classmethod
    def from_dict(cls, data: dict) -> CamIntrinsics:
        return cls(
            side=str(data.get("side", "")),
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(1, -1),
            rms=float(data.get("rms", 0.0)),
        )


@dataclass
class LensStore:
    left: CamIntrinsics | None = None
    right: CamIntrinsics | None = None
    path: Path | None = None
    _maps: dict = field(default_factory=dict, repr=False)

    def get(self, side: str) -> CamIntrinsics | None:
        s = side.strip().lower()
        if s in ("l", "left"):
            return self.left
        if s in ("r", "right"):
            return self.right
        return None

    def K_for(self, side: str, width: int, height: int) -> np.ndarray | None:
        cam = self.get(side)
        if cam is None:
            return None
        return cam.scaled_K(width, height)

    def undistort(self, frame: np.ndarray, side: str) -> np.ndarray:
        """Undistort one frame; no-op if that side has no calib.

        Uses the same K afterward (alpha=1 maps) so make_proj_matrix stays valid.
        """
        cam = self.get(side)
        if cam is None or frame is None or frame.size == 0:
            return frame
        h, w = frame.shape[:2]
        key = (side.strip().lower()[:1], w, h)
        maps = self._maps.get(key)
        if maps is None:
            K = cam.scaled_K(w, h)
            # Keep the calibrated K — projection math matches the undistorted image.
            map1, map2 = cv2.initUndistortRectifyMap(
                K, cam.dist_coeffs, None, K, (w, h), cv2.CV_16SC2,
            )
            self._maps[key] = (map1, map2)
            maps = self._maps[key]
        map1, map2 = maps
        return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

    def summary(self) -> str:
        bits = []
        for label, cam in (("L", self.left), ("R", self.right)):
            if cam is None:
                bits.append(f"{label}=datasheet")
            else:
                bits.append(
                    f"{label}=calib {cam.image_width}x{cam.image_height} "
                    f"rms={cam.rms:.3f}px"
                )
        return "  ".join(bits)


_STORE: LensStore | None = None


def default_paths() -> list[Path]:
    """Search order for lens_calib.json."""
    return [
        DEFAULT_CALIB_PATH,
        Path(r"C:\HawkeyeShare\lens_calib.json"),
        Path(r"C:\HawkeyeShare\exports\stereo\lens_calib.json"),
        Path("/mnt/share/lens_calib.json"),
        Path("/mnt/share/exports/stereo/lens_calib.json"),
    ]


def load_lens_calib(path: Path | str | None = None, *, reload: bool = False) -> LensStore:
    """Load calib once (cached). Missing file → empty store (datasheet fallback)."""
    global _STORE
    if _STORE is not None and not reload and path is None:
        return _STORE

    store = LensStore()
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    candidates.extend(default_paths())

    chosen: Path | None = None
    data: dict | None = None
    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            chosen = p
            break
        except (OSError, json.JSONDecodeError):
            continue

    if data and chosen is not None:
        store.path = chosen
        if data.get("left"):
            store.left = CamIntrinsics.from_dict(data["left"])
        if data.get("right"):
            store.right = CamIntrinsics.from_dict(data["right"])

    _STORE = store
    return store


def save_lens_calib(store: LensStore, path: Path | str | None = None) -> Path:
    out = Path(path) if path is not None else DEFAULT_CALIB_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 1,
        "note": "Checkerboard intrinsics. Run once per lens; Align is separate.",
        "left": None if store.left is None else store.left.to_dict(),
        "right": None if store.right is None else store.right.to_dict(),
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    store.path = out
    global _STORE
    _STORE = store
    return out


def undistort_pair(
    frame_l: np.ndarray,
    frame_r: np.ndarray,
    store: LensStore | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    s = store if store is not None else load_lens_calib()
    return s.undistort(frame_l, "left"), s.undistort(frame_r, "right")


def prepare_view(
    frame: np.ndarray,
    rotate_deg: int,
    side: str,
    *,
    flip_ud: bool = False,
    store: LensStore | None = None,
) -> np.ndarray:
    """Orient then undistort — use this for Align / detect / decide frames."""
    view = _orient(frame, rotate_deg, flip_ud)
    s = store if store is not None else load_lens_calib()
    return s.undistort(view, side)


def solve_intrinsics(
    frames: list[np.ndarray],
    *,
    side: str,
    cols: int = DEFAULT_COLS,
    rows: int = DEFAULT_ROWS,
    square_m: float = DEFAULT_SQUARE_M,
) -> CamIntrinsics:
    if len(frames) < MIN_CAPTURES:
        raise RuntimeError(f"Need ≥{MIN_CAPTURES} board captures, got {len(frames)}")

    obj_p = np.zeros((cols * rows, 3), np.float32)
    obj_p[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj_p *= float(square_m)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    wh: tuple[int, int] | None = None
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    for fr in frames:
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        wh = (gray.shape[1], gray.shape[0])
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
        if not ok:
            continue
        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        obj_points.append(obj_p)
        img_points.append(corners)

    if len(obj_points) < MIN_CAPTURES:
        raise RuntimeError(
            f"Only {len(obj_points)} frames had a clear board "
            f"(need ≥{MIN_CAPTURES})"
        )

    assert wh is not None
    rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, wh, None, None,
    )
    return CamIntrinsics(
        side=side,
        image_width=wh[0],
        image_height=wh[1],
        camera_matrix=np.asarray(K, dtype=np.float64),
        dist_coeffs=np.asarray(dist, dtype=np.float64).reshape(1, -1),
        rms=float(rms),
    )


def _capture_side(
    cap: cv2.VideoCapture,
    side: str,
    *,
    rotate_deg: int,
    flip_ud: bool,
    cols: int,
    rows: int,
) -> list[np.ndarray]:
    win = f"Lens calib — {side.upper()}  SPACE=capture  C=compute  Q=skip"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 720)
    captures: list[np.ndarray] = []
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    print(
        f"\n  {side.upper()} cam — show the {cols}×{rows} inner-corner board\n"
        f"  SPACE = save pose when corners go green  "
        f"(need ≥{MIN_CAPTURES})  C = compute  Q = skip this cam\n"
    )

    while True:
        ok, raw = cap.read()
        if not ok or raw is None:
            time.sleep(0.02)
            continue
        view = _orient(raw, rotate_deg, flip_ud)
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
        disp = view.copy()
        if found:
            cv2.drawChessboardCorners(disp, (cols, rows), corners, True)
        cv2.putText(
            disp,
            f"{side.upper()}  captures={len(captures)}/{MIN_CAPTURES}  "
            f"{'BOARD OK — SPACE' if found else 'aim board at cam'}",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 220, 0) if found else (80, 80, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(win, disp)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            captures = []
            break
        if key == ord(" ") and found:
            captures.append(view.copy())
            print(f"    captured {len(captures)}")
            time.sleep(0.25)
        if key in (ord("c"), ord("C")):
            if len(captures) >= MIN_CAPTURES:
                break
            print(f"    need ≥{MIN_CAPTURES} captures (have {len(captures)})")

    cv2.destroyWindow(win)
    return captures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One-time checkerboard calibration for Hawkeye cams",
    )
    parser.add_argument("--left", type=str, default="0")
    parser.add_argument("--right", type=str, default="1")
    parser.add_argument("--only", choices=("left", "right", "both"), default="both")
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--square-m", type=float, default=DEFAULT_SQUARE_M)
    parser.add_argument("--rotate", type=int, default=cfg.SIDEWAYS_ROTATE_DEG, choices=(0, 90, 270))
    parser.add_argument(
        "--flip-ud",
        type=int,
        choices=(0, 1),
        default=1 if cfg.FLIP_UD else 0,
        help="1 = upside-down mount (matches stereo_config.FLIP_UD)",
    )
    parser.add_argument("--out", type=str, default=str(DEFAULT_CALIB_PATH))
    args = parser.parse_args(argv)
    flip_ud = bool(args.flip_ud)

    # Keep existing side if only calibrating one cam
    store = (
        load_lens_calib(args.out, reload=True)
        if Path(args.out).is_file()
        else load_lens_calib(reload=True)
    )

    sides: list[tuple[str, str]] = []
    if args.only in ("both", "left"):
        sides.append(("left", args.left))
    if args.only in ("both", "right"):
        sides.append(("right", args.right))

    for side, spec in sides:
        print(f"  Opening {side} cam {spec}…")
        try:
            from hawkeye.stereo_plane_calib import open_one_camera

            # open_one_camera accepts int or path-like
            try:
                idx: int | str = int(spec)
            except ValueError:
                idx = spec
            cap = open_one_camera(idx)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! Could not open {side}: {exc}", file=sys.stderr)
            continue
        try:
            frames = _capture_side(
                cap,
                side,
                rotate_deg=args.rotate,
                flip_ud=flip_ud,
                cols=args.cols,
                rows=args.rows,
            )
        finally:
            cap.release()
        if not frames:
            print(f"  Skipped {side}")
            continue
        try:
            intr = solve_intrinsics(
                frames,
                side=side,
                cols=args.cols,
                rows=args.rows,
                square_m=args.square_m,
            )
        except RuntimeError as exc:
            print(f"  ! {side}: {exc}", file=sys.stderr)
            continue
        if side == "left":
            store.left = intr
        else:
            store.right = intr
        print(
            f"  ✓ {side}: rms={intr.rms:.3f}px  "
            f"fx={intr.camera_matrix[0, 0]:.1f}  "
            f"size={intr.image_width}x{intr.image_height}"
        )

    if store.left is None and store.right is None:
        print("  Nothing saved.")
        return 1

    out = save_lens_calib(store, args.out)
    # Also drop a copy on the Windows share if present (Pi laptop path)
    share = Path(r"C:\HawkeyeShare\lens_calib.json")
    try:
        if share.parent.is_dir():
            save_lens_calib(store, share)
            print(f"  Also wrote {share}")
    except OSError:
        pass
    print(f"\n  Saved → {out}")
    print(f"  {store.summary()}")
    print("  Restart Hawkeye — Align / decide will undistort + use these focals.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
