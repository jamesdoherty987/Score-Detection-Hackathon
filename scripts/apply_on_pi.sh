#!/bin/bash
# Run on the Pi after the laptop updates C:\HawkeyeShare\hawkeye_sync
set -e
SRC=/mnt/share/hawkeye_sync
# Same layout as the laptop repo (hawkeye/ + hawkeye.toml). Override if needed:
#   DST=$HOME/Score-Detection-Hackathon bash scripts/apply_on_pi.sh
DST="${DST:-$HOME/Hawkeye}"
if [ ! -d "$SRC/hawkeye" ]; then
  echo "Missing $SRC/hawkeye — is the share mounted?"
  exit 1
fi
mkdir -p "$DST"
if command -v rsync >/dev/null 2>&1; then
  rsync -a --delete "$SRC/hawkeye/" "$DST/hawkeye/"
else
  rm -rf "$DST/hawkeye"
  cp -a "$SRC/hawkeye" "$DST/hawkeye"
fi
cp "$SRC/hawkeye.toml" "$DST/hawkeye.toml"
if [ -d "$SRC/scripts" ]; then
  mkdir -p "$DST/scripts"
  cp -a "$SRC/scripts/." "$DST/scripts/"
fi
echo "Synced to $DST — restart: bash scripts/pi_session.sh"
echo "  (LIVE+arm :8765, clips TCP :8767, share optional)"
