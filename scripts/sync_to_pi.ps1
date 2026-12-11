# Sync hawkeye/ package + toml to the Pi (keeps Pi venv intact).
# Usage:
#   .\scripts\sync_to_pi.ps1
#   .\scripts\sync_to_pi.ps1 -PiHost 192.168.137.147 -PiUser jamesdoherty
#   .\scripts\sync_to_pi.ps1 -PiDir "~/Score-Detection-Hackathon"

param(
    [string]$PiHost = "192.168.137.147",
    [string]$PiUser = "jamesdoherty",
    # Folder on the Pi that contains hawkeye/ + hawkeye.toml
    [string]$PiDir = "~/Hawkeye"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$remote = "${PiUser}@${PiHost}:${PiDir}"

Write-Host "Syncing hawkeye/ + hawkeye.toml → $remote"
scp -r "$root\hawkeye" "${remote}/"
scp "$root\hawkeye.toml" "${remote}/hawkeye.toml"
Write-Host "Done. On the Pi: restart  python -m hawkeye.edge ..."
