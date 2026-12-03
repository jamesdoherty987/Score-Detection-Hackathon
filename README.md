# Score Detection (Hackathon)

Stereo goal-line score detection — same stack as Hawkeye: **Pi cameras → laptop YOLO / Call** (GOAL / WIDE / POST / NO GOAL).

## Setup (laptop)

Python **3.11**:

```bash
cd Score-Detection-Hackathon
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Weights are at `models/football_yolov8n.pt` (or train with `training/train_football.py`).

## Ways to run

### 1) Local live (cams on this machine)

```bash
python hawkeye.py              # or: python score.py
python hawkeye.py --list
python hawkeye.py --left 0 --right 2
```

### 2) Offline demo clips

```bash
python tools/run_demo.py --list     # demo_goal, demo_goal_2, demo_no_cross
python tools/run_demo.py            # first GOAL
python tools/run_demo.py goal_2       # second GOAL
python tools/run_demo.py no_goal      # NO GOAL (alias: no_cross)
python tools/run_demo_goal.py         # back-compat → demo_goal
```

Start screen → **Demo clip** (picker when several exist).  
See `samples/README.md`.

### 3) Pi → laptop (usual demo)

**Pi** (Ethernet / share):

```bash
python -m hawkeye.edge
# or
python tools/pi_edge.py
```

**Laptop**:

```bash
python hawkeye.py --from-pi
# or
python score.py --from-pi
```

Config: `hawkeye.toml` (share path, baseline, YOLO, etc.).  
Align once → **D** arms detect on the Pi → motion clip → Call on the laptop.

**Rotate:** **L ⟳** / **R ⟳** saves `exports/stereo/cam_orient.json` (and the Windows share) so Pi LIVE follows in ~1s. Re-Align after big orient changes.

Sync helpers: `scripts/sync_to_pi.ps1`, `scripts/pi_session.sh`, `scripts/apply_on_pi.sh`.  
Pi folder defaults to `~/Hawkeye` (same package layout). Override with `-PiDir` / `DST=` if you keep this repo under another name on the Pi.

**First Align:** `exports/stereo/plane.json` is created when you lock posts — do not reuse an old one from a different mount.

## Flow

1. **Align** — far then near posts on both cams (behind the goal, facing field)  
2. **Play** — WATCH → CHECK → REC → decide  
3. **Call** — GOAL / WIDE / POST / NO GOAL + replay  

Cams must sit **behind** the goal. Field-side mounts break Call Z.

## Layout

| Path | Role |
|------|------|
| `hawkeye/` | App package (live, from-Pi, edge, decide, UI) |
| `hawkeye.py` / `score.py` | Laptop entry points |
| `hawkeye.toml` | Rig / pipeline / share config |
| `tools/pi_edge.py` | Pi edge wrapper |
| `samples/demo_goal/` | Bundled stereo demo |
| `models/` | YOLO weights |
| `capture/` | **Legacy** older all-on-Pi demo (prefer `hawkeye/`) |
| `dataset/` / `training/` | Data + train script |

## Validation

```bash
python tools/validate_shots.py
```
