<p align="center">
  <img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="116" height="116" alt="MeteorCraft" />
</p>

<h1 align="center">MeteorCraft for macOS</h1>

<p align="center"><strong>Stitch Milky Way panoramas and blend Hα nebulae and meteors</strong></p>
<p align="center">Stitch and blend offline. Your original photos stay on your computer, unchanged.</p>

<p align="center">
  <a href="#whats-new"><img src="https://img.shields.io/badge/macos-1.2.3-5268d9?style=flat-square" alt="macos branch 1.2.3" /></a>
  <a href="#download"><img src="https://img.shields.io/badge/macOS%2014%2B-Apple%20Silicon-5268d9?style=flat-square" alt="macOS 14 or later on Apple Silicon" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL%20v3-5268d9?style=flat-square" alt="GPL v3" /></a>
</p>

<p align="center">
  <a href="#download">Download</a> · <a href="#whats-new">What’s new</a> · <a href="#features">Features</a> · <a href="#screenshots">Screenshots</a> · <a href="#run-from-source">Run from source</a> · <a href="#feedback">Feedback</a>
</p>
<p align="center">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a>
</p>

## Download

**Requires an Apple Silicon Mac running macOS 14 or later.** On [GitHub Releases](https://github.com/MenYa-sky/MeteorCraft/releases), look for a tag ending in `-macos`. Under **Assets**, download the installer ending in `-macOS-arm64.pkg`. For Windows, see the [main branch](https://github.com/MenYa-sky/MeteorCraft/tree/main).

The installer has no Developer ID signature or Apple notarization. Check the SHA-256 for your version before installing.

<details>
<summary>Verify the v1.2.3-macos installer (about 507 MiB)</summary>

```bash
shasum -a 256 ~/Downloads/MeteorCraft-1.2.3-macOS-arm64.pkg
```

SHA-256 `82238e4fdcc23830b53a2ca5061f9ae6bac72d179a7b4dd4d1f44216b6b04a90`

</details>

Double-click the package to install MeteorCraft in Applications. At first launch, you can grant Full Disk Access or continue without it. Double-click a `.mcproj` file in Finder to open a project.

## What's new

**Upgrade directly from 1.2.1 to 1.2.3.** This version includes the changes from the 1.2.2 test build.

- **Meteors behind clouds.** MeteorCraft estimates cloud transmission from the final panorama. Trails fade behind thin clouds and can disappear behind dense clouds. Preview and export use the same mask, keeping panorama and Hα brightness intact. Imported sky masks take priority.
- **Hα export.** Choose a scale or target width and 8- or 16-bit output for Hα alone. With an external panorama TIFF, combined exports use the same dimensions, bit depth and lossless LZW compression for the composite, merged monochrome image and individual aligned frames.
- **Relink originals.** Relink and realign moved meteor frames to restore outlines and review decisions. Relinking Hα keeps manual control points and background samples. Register and adopt affected frames again before exporting.
- **Undo and recovery.** Undo or redo a batch import and automatic classification together. Returning to the last saved state retires outdated recovery snapshots.

## Features

Start with overlapping nightscapes or a stitched TIFF. MeteorCraft uses stars to align meteor trails and Hα exposures taken at different times. If all you need is a Milky Way panorama, export it directly.

| Step | What you can do |
| --- | --- |
| **1 · Organize** | Drag in 8/16-bit TIFFs, including straight or premultiplied alpha. Group panorama, Hα and meteor frames in a `.mcproj` project. Undo edits, recover a session or relink moved originals. Keep the source files. |
| **2 · Stitch** | Build a partial or 360° panorama. Use the suggested projection or choose your own. Adjust framing live, then blend with automatic seams and multiband blending. You can also import a panorama TIFF. |
| **3 · Blend Hα** | Register narrowband frames in batches, blink between images to check star alignment and tune background separation and star protection per frame. Skip this step if you have no Hα data. |
| **4 · Add meteors** | Review candidate trails, keep or reject them, or trace a missed trail by hand. Trails can cross the 360° seam. AI sky segmentation masks the foreground and can use Core ML with a CPU fallback. |
| **5 · Inspect and export** | Zoom in for detail rendered from the original frames. Export a panorama, merged or individually aligned Hα images, a transparent meteor layer and the final composite. Choose 8/16-bit LZW TIFF or BigTIFF for large images. Keep the source ICC profile or convert to sRGB. |

> Hold the mouse button on the panorama for a 50% detail loupe. Press `F` to expand the canvas, `0` to fit, `1` for 100%, or hold `Space` to compare the background or hide annotations.

## Screenshots

### Dunhuang · 360° Milky Way panorama and meteors

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="Milky Way and meteor trails above the stone pillars of Dunhuang, photographed by Roger_Niu" />

*Source photographs by Roger_Niu. The comparisons below show 100% crops.*

| Star alignment and meteor blending | Foreground occlusion |
| --- | --- |
| ![Background on the left, aligned meteor on the right](./docs/images/meteor-blend-100pct.jpg) | ![A foreground mask hides the trail behind a pillar](./docs/images/meteor-occlusion-100pct.jpg) |

### Orion and Barnard’s Loop · Hα blend

<img src="./docs/images/ha-nebula-blend.jpg" width="100%" alt="Winter Milky Way before and after adding registered Hα data around Orion and Barnard’s Loop" />

| Separate nebular emission from the background | Inspect the composite |
| --- | --- |
| ![Hα frames and background separation](./docs/images/workflow-ha-emission.jpg) | ![Hα composite preview and layers](./docs/images/workflow-ha-composite.jpg) |

## Run from source

Install arm64 Python 3.10 and [Hugin for Apple Silicon](./packaging/macos/README.md) with Enblend. Adjust the example path if you extracted Hugin somewhere other than `/Applications/Hugin`. Initial setup downloads dependencies and resources. Photo processing works offline.

```bash
git clone --branch macos https://github.com/MenYa-sky/MeteorCraft.git
cd MeteorCraft
python3.10 -m venv .venv
.venv/bin/python -m pip install -r packaging/macos/requirements-arm64.txt
.venv/bin/python scripts/prepare_resources.py
export HUGIN_BIN="/Applications/Hugin/tools_mac"
export PATH="$HUGIN_BIN:$PATH"
.venv/bin/python launch.py --check
.venv/bin/python launch.py
```

`--check` verifies the startup environment. Stitching also requires Hugin and Enblend. See the [macOS app and PKG build instructions](./packaging/macos/README.md) and [third-party resource manifest](./docs/development/第三方来源与资源清单.md).

## Feedback

Report problems or suggest improvements in [GitHub Issues](https://github.com/MenYa-sky/MeteorCraft/issues). Please include your macOS version, chip, app version and steps to reproduce the problem. You can keep your original photos private.

## License and credits

MeteorCraft is licensed under the [GNU GPL v3](./LICENSE). Thanks to the maintainers of Hugin, Enblend, Qt, PyQt, OpenCV, the sky segmentation model and star catalogues, and to the photographers who shared their work and feedback. See [third-party notices](./THIRD_PARTY_NOTICES.md).
