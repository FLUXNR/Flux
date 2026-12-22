#!/bin/bash
# Builds Flux.app and packs it into Flux.dmg.
set -euo pipefail
cd "$(dirname "$0")/.."
bash build.sh
python3 -m venv .build/dmg-venv
.build/dmg-venv/bin/pip install --quiet dmgbuild
rm -f Flux.dmg
.build/dmg-venv/bin/dmgbuild -s packaging/dmg_settings.py Flux Flux.dmg
hdiutil verify -quiet Flux.dmg
echo "Built $PWD/Flux.dmg"
