#!/bin/bash
# Build with a relocatable arm64 Python 3.10 distribution containing the locked dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
runtime=${1:?Pass the absolute path of the prepared standalone Python distribution}
hugin=${2:?Pass the extracted arm64 Hugin folder containing tools_mac}
app=${3:-"$PWD/dist/MeteorCraft.app"}
[[ ! -e "$app" ]] || { echo "Destination exists: $app" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
"$runtime/bin/python3.10" -c 'import platform; assert platform.machine() == "arm64"; import PyQt5.QtWidgets, cv2, rawpy, imagecodecs'
"$runtime/bin/python3.10" scripts/prepare_resources.py
contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources"
cp -R "$runtime" "$contents/Resources/runtime"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' \
    launch.py src meteor_align scripts resources licenses LICENSE THIRD_PARTY_NOTICES.md "$contents/Resources/"
mkdir "$contents/Resources/Hugin"
for component in Hugin.app HuginStitchProject.app PTBatcherGUI.app tools_mac; do
    ditto "$hugin/$component" "$contents/Resources/Hugin/$component"
done
"$runtime/bin/python3.10" - "$contents/Info.plist" <<'PY'
from pathlib import Path
import plistlib
import sys

from src.meteorcraft_ui import __version__

info = plistlib.loads(Path("packaging/macos/Info.plist").read_bytes())
info["CFBundleShortVersionString"] = info["CFBundleVersion"] = __version__
Path(sys.argv[1]).write_bytes(plistlib.dumps(info))
PY
QT_QPA_PLATFORM=offscreen "$runtime/bin/python3.10" packaging/macos/icon.py "$contents/Resources/MeteorCraft.icns"
clang -arch arm64 -mmacosx-version-min=14.0 packaging/macos/launcher.c -o "$contents/MacOS/MeteorCraft"
codesign --force --sign - "$app"
codesign --verify "$app"
"$contents/MacOS/MeteorCraft" --check
