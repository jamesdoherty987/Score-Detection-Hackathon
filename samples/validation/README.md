# Known-shot validation pack

Offline pairs used by `tools/validate_shots.py` to check Call vs expected.

## Layout

```
samples/validation/
  manifest.json          # list of shots
  <shot_id>/
    left.mp4
    right.mp4
    meta.json            # optional rotate/flip/fps + expected_call
```

## Camera placement

Every shot must be recorded with cams **behind the goal**, facing the field (same as live). Field-side mounts invalidate Z / Call.

## Seeding

Until you add dedicated GOAL / WIDE / NO_CROSS clips, `manifest.json` points at `samples/demo_goal` as a GOAL placeholder (`geometry_trusted: false`).

## Run

```bash
python tools/validate_shots.py
python tools/validate_shots.py --manifest samples/validation/manifest.json
```
