#!/bin/bash
# Run on the Pi after every reboot (once Ethernet + laptop are up).
#
#   bash scripts/pi_session.sh
#   bash scripts/pi_session.sh --left 0 --right 2
#
# LIVE + arm/disarm + clip upload use TCP. The Windows share is optional
# (fallback for DETECT_ON / clips if TCP upload fails).
#
set -euo pipefail

SHARE_UNC="//192.168.137.1/HawkeyeShare"
MOUNT="/mnt/share"
CRED="/etc/hawkeye-smb.cred"
HAWKEYE_DIR="${HAWKEYE_DIR:-$HOME/Hawkeye}"
LEFT="${LEFT:-0}"
RIGHT="${RIGHT:-2}"
PREVIEW_FPS="${PREVIEW_FPS:-15}"
OUT_DIR=""

EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --left) LEFT="$2"; shift 2 ;;
    --right) RIGHT="$2"; shift 2 ;;
    --preview-fps) PREVIEW_FPS="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ ! -d "$HAWKEYE_DIR" ]]; then
  echo "Missing $HAWKEYE_DIR"
  exit 1
fi
cd "$HAWKEYE_DIR"

SHARE_OK=0
if [[ -f "$CRED" ]]; then
  sudo mkdir -p "$MOUNT"
  if ! mountpoint -q "$MOUNT"; then
    echo "Mounting Windows share → $MOUNT …"
    if sudo mount -t cifs "$SHARE_UNC" "$MOUNT" \
      -o "credentials=$CRED,uid=$(id -u),gid=$(id -g),file_mode=0666,dir_mode=0777,vers=3.0,sec=ntlmssp"
    then
      SHARE_OK=1
    else
      echo "Share mount failed — continuing with TCP-only (local clip staging)"
    fi
  else
    echo "Share already mounted at $MOUNT"
    SHARE_OK=1
  fi
else
  echo "No $CRED — skipping share mount (TCP-only OK)"
fi

if [[ "$SHARE_OK" -eq 1 && -f "$MOUNT/hawkeye_sync/apply_on_pi.sh" ]]; then
  echo "Syncing code from laptop share …"
  bash "$MOUNT/hawkeye_sync/apply_on_pi.sh" || true
fi

if [[ -z "$OUT_DIR" ]]; then
  if [[ "$SHARE_OK" -eq 1 ]]; then
    OUT_DIR="$MOUNT/pi_events"
  else
    OUT_DIR="$HOME/Hawkeye/pi_events_local"
  fi
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo
echo "LIVE + arm  = TCP :8765"
echo "Clips       = TCP :8767 to laptop (share fallback: $OUT_DIR)"
echo

exec python -m hawkeye.edge \
  --out "$OUT_DIR" \
  --left "$LEFT" \
  --right "$RIGHT" \
  --preview-fps "$PREVIEW_FPS" \
  "${EXTRA[@]}"
