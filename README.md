<p align="center"><img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="72" height="72" alt="MeteorCraft" /></p>
<h1 align="center">MeteorCraft</h1>

<p align="center">Milky Way Panorama Stitching, Hα Nebula Blending &amp; Meteor Compositing for Windows &amp; macOS</p>
<p align="center">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a>
</p>

MeteorCraft is an offline desktop tool for astrophotographers on Windows and macOS. Stitch Milky Way panoramas (or import an external panorama TIFF), star-align multi-panel Hα narrowband nebulae and meteors captured across different times onto the same sky, and export 8/16-bit lossless layered TIFFs. Source files stay strictly read-only, with both dark and light themes included.

## Showcase

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="360-degree Milky Way panorama and meteor composite over Dunhuang" />

*360° Milky Way panorama with multi-frame star-aligned meteors (source photography: Roger_Niu)*

| 100% Detail · Star Alignment &amp; Blending (Before / After) | 100% Detail · Foreground Sky Mask Occlusion (Before / After) |
| --- | --- |
| <img src="./docs/images/meteor-blend-100pct.jpg" width="456" alt="100% meteor alignment and blending comparison" /> | <img src="./docs/images/meteor-occlusion-100pct.jpg" width="456" alt="100% foreground sky mask occlusion comparison" /> |

### Hα Nebula Alignment &amp; Blending

<img src="./docs/images/ha-nebula-blend.jpg" width="100%" alt="Barnard's Loop and Orion H-alpha before and after comparison" />

*Barnard's Loop &amp; Orion region: base winter Milky Way panorama (left) vs. star-aligned Hα nebula blend (right), preserving stars and foreground*

### Workspace Preview

| Source &amp; Nebula (Thumbnail Strip &amp; Background Separation) | Composite Preview (Blending &amp; Active Layer Count) |
| --- | --- |
| ![H-alpha source and nebula workspace](./docs/images/workflow-ha-emission.jpg) | ![H-alpha composite preview workspace](./docs/images/workflow-ha-composite.jpg) |

## Download &amp; Install

| Platform | Requirements | Installer &amp; Release | Notes |
| --- | --- | --- | --- |
| **Windows** | Windows 64-bit (x64) | [**MeteorCraft-1.2.1-windows-x64.msi**](https://github.com/menh6306-cyber/MeteorCraft/releases/tag/v1.2.1) | Standalone bundle (Python, Qt, stitching tools &amp; models); unsigned; registers `.mcproj` file association |
| **macOS** | Apple Silicon (M-series), macOS 14+ | [**MeteorCraft-1.2.1-macOS-arm64.pkg**](https://github.com/menh6306-cyber/MeteorCraft/releases/tag/v1.2.1-macos) | Standalone `.pkg` installer; not Developer ID signed or Apple notarized, so macOS may show a Gatekeeper prompt (source on the [`macos`](https://github.com/menh6306-cyber/MeteorCraft/tree/macos) branch) |

Verify SHA-256 against the checksum on the corresponding release page:

```powershell
# Windows (PowerShell)
Get-FileHash .\MeteorCraft-1.2.1-windows-x64.msi -Algorithm SHA256
```

```bash
# macOS (Terminal)
shasum -a 256 MeteorCraft-1.2.1-macOS-arm64.pkg
```

## Key Features

- **Panorama Base (Stitch or Import)**: Local multi-projection and 360° stitching with direct-TIFF star alignment, 16-bit faint-star matching, and live framing/rotation—or import an external stitched panorama TIFF directly.
- **Hα Narrowband Alignment &amp; Blending**: Batch star registration with local warp correction and pixel-level blink verification; per-layer **Background Separation** (`0%–100%`), star protection, live auto-refresh preview, and hold `Space` to compare against the base.
- **Meteor Detection &amp; AI Sky Mask**: Automatic projection recognition and spherical star alignment (including ±180° seam-crossing 360° meteors), bright/faint trail review with manual polygon tools, and AI foreground occlusion masking (DirectML GPU with CPU fallback).
- **Single-File Projects &amp; Transparent TIFFs**: Self-contained `.mcproj` projects (Save As, Undo/Redo, crash recovery), drag-and-drop import with purpose selection from any workspace page, and full 8/16-bit RGB, grayscale, and transparent TIFF support (straight &amp; premultiplied alpha).
- **Lossless Layered 16-Bit Export**: Export panorama base, merged or per-panel aligned Hα layers, transparent meteor layer, and final composite in one pass (8/16-bit LZW BigTIFF, preserving source ICC or converting to sRGB).

## 5-Step Workflow

| Step | Action |
| --- | --- |
| **1. Materials** | Create a `.mcproj` project and import or drag-and-drop base, Hα (optional), and meteor (optional) TIFFs. |
| **2. Panorama** | Stitch a local or 360° panorama and refine framing, or import an external panorama TIFF. |
| **3. Hα Align &amp; Blend** | Batch-register Hα panels, blink-check stars, tune per-layer background separation &amp; blending, then adopt (skipped automatically if no Hα). |
| **4. Meteors** | Run spherical star alignment and trail detection, review/refine meteors, and inspect the AI foreground mask. |
| **5. Review &amp; Export** | Select desired panorama, Hα, and meteor outputs, pick bit depth and resolution, and export in one pass. |

> Shortcuts: `F` expand/collapse canvas · `0` fit to window · `1` 100% pixels · `Space` hide overlays or compare base · `Ctrl+Z / Ctrl+Y` undo &amp; redo.

## Run from Source

Requires Windows x64, Python 3.10, and Hugin 2026 / Enblend (automatically resolved via `HUGIN_BIN` → `PATH` → `Program Files\Hugin\bin` when not bundled):

```powershell
py -3.10-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts/prepare_resources.py
.\.venv\Scripts\python.exe launch.py
```

For MSI packaging and dependency provenance, see [packaging/windows/README.md](packaging/windows/README.md) and [docs/development/第三方来源与资源清单.md](docs/development/第三方来源与资源清单.md).

## Acknowledgments

Thanks to the authors and maintainers of Hugin, Enblend, Qt, PyQt, OpenCV, sky segmentation, and star catalog projects, as well as community contributors. License summaries are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
