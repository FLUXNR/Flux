#!/bin/bash
# Builds Flux.app in this folder. Needs macOS 26 and Xcode 26 (or its command line tools).
set -euo pipefail
cd "$(dirname "$0")"
swift build -c release --arch arm64
BIN="$(swift build -c release --arch arm64 --show-bin-path)/Flux"
rm -rf Flux.app
mkdir -p Flux.app/Contents/MacOS Flux.app/Contents/Resources
cp "$BIN" Flux.app/Contents/MacOS/Flux
cp Sources/Flux/Info.plist Flux.app/Contents/Info.plist
cp Resources/AppIcon.icns Flux.app/Contents/Resources/AppIcon.icns
if [ -n "${FLUX_VERSION:-}" ]; then
  /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $FLUX_VERSION" Flux.app/Contents/Info.plist
fi
codesign --force --sign - Flux.app
echo "Built $PWD/Flux.app"
