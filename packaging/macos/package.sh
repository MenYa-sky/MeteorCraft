#!/bin/bash
# Package the signed app at a fixed /Applications location.
set -euo pipefail
cd "$(dirname "$0")/../.."
app="$PWD/dist/MeteorCraft.app"
version=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$app/Contents/Info.plist")
pkg="$PWD/dist/MeteorCraft-$version-macOS-arm64.pkg"
codesign --verify "$app"
stage=$(mktemp -d "${TMPDIR:-/tmp}/meteorcraft-pkg.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/root"
ditto "$app" "$stage/root/MeteorCraft.app"
pkgbuild --analyze --root "$stage/root" "$stage/components.plist"
python3 - "$stage/components.plist" <<'PY'
from pathlib import Path
import plistlib
import sys

p = Path(sys.argv[1])
components = plistlib.loads(p.read_bytes())
for component in components:
    component["BundleIsRelocatable"] = False
    component["BundleOverwriteAction"] = "upgrade"
p.write_bytes(plistlib.dumps(components))
PY
pkgbuild --root "$stage/root" --component-plist "$stage/components.plist" \
    --identifier io.github.menh6306-cyber.MeteorCraft.pkg --version "$version" \
    --install-location /Applications --ownership recommended "$stage/MeteorCraft.pkg"
mv "$stage/MeteorCraft.pkg" "$pkg"
