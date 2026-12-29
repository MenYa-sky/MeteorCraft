<p align="center">
  <img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="116" height="116" alt="MeteorCraft" />
</p>

<h1 align="center">MeteorCraft</h1>

<p align="center"><strong>Stitch Milky Way panoramas and blend Hα nebulae and meteors</strong></p>
<p align="center">Stitch and blend offline. Your original photos stay on your computer, unchanged.</p>

<p align="center">
<!-- installers:badges -->
  <a href="https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3"><img src="https://img.shields.io/badge/Windows-v1.2.3-5268d9?style=flat-square" alt="Windows v1.2.3" /></a>
  <a href="https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3-macos"><img src="https://img.shields.io/badge/macOS-v1.2.3-5268d9?style=flat-square" alt="macOS v1.2.3" /></a>
<!-- /installers:badges -->
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL%20v3-5268d9?style=flat-square" alt="GPL v3" /></a>
</p>

<p align="center">
  <a href="#download">Download</a> · <a href="#features">Features</a> · <a href="#screenshots">Screenshots</a> · <a href="#run-from-source">Run from source</a> · <a href="#roadmap">Roadmap</a>
</p>
<p align="center">
  <a href="./README.md">简体中文</a> · <strong>English</strong>
</p>

## Download

<!-- installers:table -->

| Platform and release notes | Installer | Size | Requirements |
| --- | --- | ---: | --- |
| [Windows v1.2.3](https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3) | [Download EXE](https://github.com/MenYa-sky/MeteorCraft/releases/download/v1.2.3/MeteorCraft-1.2.3-windows-x64.exe) | 430.8 MiB | 64-bit Windows (x64) |
| [macOS v1.2.3](https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3-macos) | [Download PKG](https://github.com/MenYa-sky/MeteorCraft/releases/download/v1.2.3-macos/MeteorCraft-1.2.3-macOS-arm64.pkg) | 506.9 MiB | Apple Silicon, macOS 14 or later |

<!-- /installers:table -->

**Windows** — Open the EXE and choose an installation folder. Python, Qt, Hugin, Enblend, the star catalogue and the sky segmentation model are included. You can skip the source archives.

**macOS** — Open the PKG to install the app. The [macos branch](https://github.com/MenYa-sky/MeteorCraft/tree/macos) is maintained separately.

Versions and features may differ across platforms. Both installers are unsigned and the Mac package has not been notarized by Apple. Verify the SHA-256 before installing.

<details>
<summary>Verify a download</summary>

Run the command for your platform in your downloads folder and compare the result with the installer’s SHA-256.

<!-- installers:checks -->

**Windows v1.2.3**

```powershell
Get-FileHash .\MeteorCraft-1.2.3-windows-x64.exe -Algorithm SHA256
```

SHA-256 `1f912a5c420641c1bbb7ad3f51b6b38b1673e8fbdd37396f88d3ae58383b482a`

**macOS v1.2.3**

```bash
shasum -a 256 MeteorCraft-1.2.3-macOS-arm64.pkg
```

SHA-256 `82238e4fdcc23830b53a2ca5061f9ae6bac72d179a7b4dd4d1f44216b6b04a90`

<!-- /installers:checks -->

</details>

## Features

Start with overlapping nightscapes or a stitched TIFF. MeteorCraft uses stars to align meteor trails and Hα exposures taken at different times. If all you need is a Milky Way panorama, export it directly.

**Automatic cloud occlusion in Windows 1.2.3.** Meteor trails fade behind thin clouds and can disappear behind dense clouds. MeteorCraft estimates cloud transmission from the final panorama you select. It attenuates only the meteor layer, leaving the panorama and Hα brightness intact. There are no extra controls. Manually imported sky masks take priority. [See all changes since 1.2.1](./docs/releases/v1.2.3.md)

| Step | What you can do |
| --- | --- |
| **1 · Organize** | Drag in 8/16-bit TIFFs, including straight or premultiplied alpha. Group panorama, Hα and meteor frames in a `.mcproj` project. Undo edits, recover a session or relink moved originals. Keep the source files. |
| **2 · Stitch** | Build a partial or 360° panorama. Use the suggested projection or choose your own. Adjust framing live, then blend with automatic seams and multiband blending. You can also import a panorama TIFF. |
| **3 · Blend Hα** | Register narrowband frames in batches, blink between images to check star alignment and tune background separation and star protection per frame. Skip this step if you have no Hα data. |
| **4 · Add meteors** | Review candidate trails, keep or reject them, or trace a missed trail by hand. Trails can cross the 360° seam. AI sky segmentation masks the foreground and uses DirectML with a CPU fallback. |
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

The `main` branch targets Windows x64. Install 64-bit Python 3.12 (Qt 6 is installed with the locked dependencies) and Hugin 2026 with Enblend. The source tree excludes these binaries. If MeteorCraft cannot find Hugin, set `HUGIN_BIN` to its `bin` directory or add that directory to `PATH`.

Run these PowerShell commands from the repository root. Initial setup downloads dependencies and resources. Photo processing works offline.

```powershell
py -3.12-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts/prepare_resources.py
.\.venv\Scripts\python.exe -I -B scripts/prepare_stitch_runtime.py
.\.venv\Scripts\python.exe launch.py --check
.\.venv\Scripts\python.exe launch.py
```

If your installer skipped bytecode compilation (for example, when using uv), run the precompilation step above once after installing or updating dependencies. It only processes stitching libraries in the project virtual environment so each worker can reuse them.

`--check` verifies the startup environment. Stitching also requires Hugin and Enblend. See the [Windows EXE build instructions](./packaging/windows/README.md) and [third-party resource manifest](./docs/development/第三方来源与资源清单.md).

## Roadmap

The [Windows 1.2.3 release notes](./docs/releases/v1.2.3.md) cover all changes since 1.2.1. Follow or suggest improvements in [GitHub Issues](https://github.com/MenYa-sky/MeteorCraft/issues). Please include your OS, app version and steps to reproduce a problem. You can keep your original photos private.

## License and credits

MeteorCraft is licensed under the [GNU GPL v3](./LICENSE). Thanks to the maintainers of Hugin, Enblend, Qt, PyQt, OpenCV, the sky segmentation model and star catalogues, and to the photographers who shared their work and feedback. See [third-party notices](./THIRD_PARTY_NOTICES.md).
