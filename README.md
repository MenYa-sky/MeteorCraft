<p align="center"><img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="72" height="72" alt="MeteorCraft" /></p>
<h1 align="center">MeteorCraft</h1>

<p align="center">Milky Way panoramas, Hα nebula blending, and meteor compositing</p>
<p align="center">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a>
</p>

MeteorCraft is a Windows desktop application for nightscape and astrophotographers. You can stitch Milky Way panoramas (or import an external stitched panorama TIFF), accurately align Hα emission frames and meteors captured across different times onto the same sky, and export the panorama base, Hα layers, transparent meteor layer, and final composite in one place. The workspace defaults to dark mode, with a light theme available under **Settings & Help → Appearance → Theme**. Original files remain strictly read-only, and the entire workflow runs locally offline.

## Showcase

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="Milky Way and meteor trails above the stone pillars in Dunhuang" />

*A real 360° Milky Way panorama with meteors aligned and composited in MeteorCraft (sample footage courtesy of Roger_Niu).*

| 100% Detail · Star Alignment & Blending (Before / After) | 100% Detail · Foreground Sky Mask Occlusion (Before / After) |
| --- | --- |
| ![Base star field on the left and aligned meteor composite on the right](./docs/images/meteor-blend-100pct.jpg) | ![Two meteor trails crossing foreground pillars on the left and masked by the pillars on the right](./docs/images/meteor-occlusion-100pct.jpg) |

## Download & Install (Recommended)

Download the standalone Windows 64-bit installer **`MeteorCraft-1.2.0-windows-x64.msi`** from the **[Releases](https://github.com/menh6306-cyber/MeteorCraft/releases)** page. Double-click the installer to install **MeteorCraft 1.2.0** with its bundled Python, Qt, stitching tools, and runtime resources. Setup creates Start menu and Desktop shortcuts and registers `.mcproj` project file association. This release is unsigned.

Open PowerShell in your download folder and run the following command to verify the SHA-256 hash against the value published on the Release page:

```powershell
Get-FileHash .\MeteorCraft-1.2.0-windows-x64.msi -Algorithm SHA256
```

## Key Features

1. **Single-File Projects & Three Asset Roles**: Uses a dedicated `.mcproj` single-file project package with custom Save, **Save As** (`Ctrl+Shift+S`), and **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`). Import via buttons or drag-and-drop for 8/16-bit RGB TIFFs (panorama base & meteor frames) and 8/16-bit grayscale or RGB TIFFs (Hα frames). Original files remain read-only and can be relinked anytime; project snapshots and task checkpoints support safe recovery.
2. **Nightscape Panorama Base (Stitch or External Import)**: Supports partial and 360° panoramas, reading original TIFFs directly during initial alignment with 16-bit faint-star matching, automatic or manual projection selection, real-time framing/rotation, automatic seam finding, and multiband blending. You can also import an external stitched panorama TIFF directly as the shared project base and switch freely between stitching and external panorama modes.
3. **Hα Alignment & Nebula Blending**: Batch-register Hα frames from different sky regions using neighborhood star verification, native-resolution refinement, manual star pairs, and local warp correction—without pre-rendering a full-resolution base during registration or adoption. Verify alignment with native-pixel blinking, tune nebula strength and star protection with sky masking, and pass the adopted Hα effect directly into meteor processing and final export.
4. **Meteor Alignment & Compositing**: Automatic projection identification and spherical star solving for both stitched panoramas and external panorama TIFFs (including 360° equirectangular / cylindrical / Mercator ±180° seam-crossing inverse projection). Review bright and faint trail candidates, bulk-keep or reject, draw manual polygons, and apply AI foreground sky masking with DirectML GPU acceleration and automatic CPU fallback.
5. **High-Resolution Detail Inspection & Shortcuts**: Smoothly displays the preview while zooming with the mouse wheel, then renders full-resolution patches directly from original files once settled; hold on the panorama canvas to inspect native 50% detail. Canvas shortcuts: `F` (expand/collapse), `0` (fit to window), `1` (100% pixels), hold `Space` on meteor source frames to hide overlays, or hold `Space` in Hα composite preview to compare against the original base.
6. **Lossless Layered Export**: Inspect and deliver everything from **Check & Export** as 8/16-bit LZW BigTIFF (preserving source ICC or converting to sRGB, with optional NVIDIA OpenCL acceleration): panorama base (preserving transparent gaps), merged 16-bit monochrome Hα TIFF, per-frame aligned 16-bit Hα TIFFs (red channel + coverage alpha), Hα RGB composite, transparent meteor layer, and full combined composite.

## 5-Step Workflow

Projects record source paths, framing, frozen Hα recipes, and meteor review decisions; uncovered areas remain transparent. Panorama-only users can export directly at Step 2, and projects without Hα assets automatically route from Step 2 to Step 4.

| Step | Action |
| --- | --- |
| 1. Materials | Create a `.mcproj` project and import or drag-and-drop base, Hα (optional), and meteor (optional) TIFFs. |
| 2. Panorama Base | Stitch a partial or 360° panorama and refine framing, or import an external panorama TIFF directly as the shared base. |
| 3. Hα Alignment & Blending *(optional)* | Batch-register and refine Hα frames, step through source/nebula views, blink-check stars, tune blending, and adopt the effect. |
| 4. Meteors | Solve star alignment and detect trails, review or manually add selections, and inspect sky masking and group composite preview. |
| 5. Check & Export | Select the desired panorama base, Hα layers, and meteor outputs, configure bit depth/scale/destination, and export in one pass. |

## Hα Alignment & Blending Details

- **Shared Canvas & Supported Inputs**: Shares the adopted stitched panorama or external panorama TIFF from the **Panorama Base** page. Accepts 8-bit and 16-bit integer TIFFs. Hα frames may be grayscale (monochrome channel) or RGB (red channel). Both support straight and premultiplied alpha.
- **Registration, Native Refinement & Verification**: Click **Process Pending Hα** to register each frame individually using neighborhood star verification and compare initial geometry against local warp correction with held-out star P95 error. For stitched project panoramas, refinement and adoption use a frozen native-grid recipe (`panorama_recipe_v1`) without pre-rendering a full-resolution RGB panorama. Step through frames with `Previous / Next` to inspect raw Hα images before registration or aligned nebula signal afterward, use **Native-Pixel Blink** to verify star stability, add manual star pairs for ambiguous frames, or mark pre-aligned frames as identity-mapped.
- **Blending & Delivery**: Tune nebula strength, star protection, overlap mode, and advanced region/mask options in the right inspector, and hold `Space` in **Composite Preview** to compare with the original base. Adopted Hα effects flow automatically into meteor processing and are rendered in a single RGB base pass during **Check & Export**, alongside optional merged 16-bit monochrome Hα TIFF, per-frame 16-bit aligned Hα TIFFs (red channel intensity, zero green/blue, straight alpha coverage for in-place Photoshop layering), and Hα RGB composite output.

## Running from Source & Packaging

Prepare 64-bit Python 3.10 on Windows x64, then run the following from the repository root:

```powershell
py -3.10-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe launch.py --check
.\.venv\Scripts\python.exe launch.py
```

`--check` verifies the Python interpreter, Qt bindings, and backend entry points. Star catalogs and models for source runs are prepared separately: run `.\.venv\Scripts\python.exe scripts/prepare_resources.py` once with internet access to download and verify them against the manifest. Stitching also requires Hugin 2026 and Enblend—see the [Resources & Sources Manifest](docs/development/第三方来源与资源清单.md) and [Windows Build Guide](packaging/windows/README.md) for tool paths and frozen dependencies.

To build the MSI installer, use the designated 64-bit CPython 3.10.20 environment to freeze inputs with `packaging/windows/freeze.py`, then run `packaging/windows/make_msi.py` to build the installer.

## Third-Party Projects & Acknowledgments

Thanks to the authors and maintainers of Hugin, Enblend, Qt, PyQt, OpenCV, sky segmentation, and star catalog projects, as well as our community contributors. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for a license summary, and the [Detailed Manifest](docs/development/第三方来源与资源清单.md) for component versions, data sources, and resource checksums.
