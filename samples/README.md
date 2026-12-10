# Demo clips

Bundled stereo pairs for offline Hawkeye demos. Each folder is:

```
samples/demo_<name>/
  left.mp4
  right.mp4
  meta.json        # capture metadata
  expected.json    # prior call label (goal / no_cross / post / wide)
```

| Folder | Expected call | Source Pi event |
|--------|---------------|-----------------|
| `demo_goal` | GOAL | `event_20261206_194300_380` |
| `demo_goal_2` | GOAL | `event_20261206_200248_656` |
| `demo_no_cross` | NO GOAL | `event_20261206_201800_612` |

## Run

```bash
python tools/run_demo.py --list
python tools/run_demo.py              # demo_goal
python tools/run_demo.py goal_2
python tools/run_demo.py no_goal
```

Or Start → **Demo clip** (picker).

## Add another

Copy a Pi event’s `left.mp4` / `right.mp4` / `meta.json` into `samples/demo_<call>/`,
and save the `DONE` file as `expected.json`.
