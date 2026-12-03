<p align="center"><img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="72" height="72" alt="MeteorCraft" /></p>
<h1 align="center">MeteorCraft</h1>

<p align="center">Milky Way panoramas, Hα nebula blending, and meteor compositing</p>
<p align="center">
  <strong>English</strong> · <a href="./README.zh-CN.md">简体中文</a>
</p>

MeteorCraft is a Windows desktop application for nightscape and astrophotographers. You can stitch Milky Way panoramas (or import an external stitched panorama TIFF), accurately align Hα emission frames and meteors captured across different times onto the same sky, and export the panorama base, Hα layers, transparent meteor layer, and final composite in one place. The workspace defaults to dark mode, with a light theme available under **Settings & Help → Appearance → Theme**. Original files remain strictly read-only, and the entire workflow runs locally offline.

## Showcase

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="Milky Way and meteor trails above the stone pillars in Dunhuang" />

*A real 360° Milky Way panorama with meteors aligned and composited in MeteorCraft (source photos courtesy of Roger_Niu).*

| 100% Detail · Star Alignment & Blending (Before / After) | 100% Detail · Foreground Sky Mask Occlusion (Before / After) |
| --- | --- |
| <img src="./docs/images/meteor-blend-100pct.jpg" width="456" alt="Base star field on the left and star-aligned meteor blend on the right" /> | <img src="./docs/images/meteor-occlusion-100pct.jpg" width="456" alt="Two meteor trails crossing foreground pillars on the left and masked by the pillars on the right" /> |

### Hα Nebula Alignment & Blending

<img src="./docs/images/ha-nebula-blend.jpg" width="100%" alt="Winter Milky Way before Hα on the left and after star-aligned Barnard’s Loop blending on the right" />

*Left shows the winter Milky Way at Xingchenshan before Hα blending. Right shows the same view after star-aligned Hα blending brings out Barnard’s Loop while preserving the stars and foreground.*

### Workspace Workflow Preview

| Source & Nebula | Composite Preview |
| --- | --- |
| ![Hα signal and its coverage outline on the canvas, with the thumbnail strip and Background Separation slider](./docs/images/workflow-ha-emission.jpg) | ![Hα-blended panorama, frame count, and blending sliders](./docs/images/workflow-ha-composite.jpg) |
| Inspect the extracted signal and its coverage. Select a frame in the thumbnail strip and adjust its background separation. | Review the blended panorama, included frame count, and blending controls. |

## Download & Install (Recommended)

Download the standalone Windows 64-bit installer **`MeteorCraft-1.2.1-windows-x64.msi`** from the **[v1.2.1 release](https://github.com/menh6306-cyber/MeteorCraft/releases/tag/v1.2.1)**. Double-click the installer to install **MeteorCraft 1.2.1** with its bundled Python, Qt, stitching tools, and runtime resources. Setup creates Start menu and Desktop shortcuts and registers the `.mcproj` file association. This release is unsigned.

Open PowerShell in your download folder and run the following command to verify the SHA-256 hash against the value published on the Release page:

```powershell
Get-FileHash .\MeteorCraft-1.2.1-windows-x64.msi -Algorithm SHA256
```

## Key Features

1. **Single-File Projects & Workspace Import**. Save a `.mcproj` project to a custom path, use **Save As** (`Ctrl+Shift+S`), or undo and redo edits (`Ctrl+Z` / `Ctrl+Y`). Drop TIFF files or folders onto any of the five project workflow pages and choose a role in the import dialog (base, Hα, or meteor). Original files stay read-only and can be relinked. Project snapshots and task checkpoints support recovery.
2. **Nightscape Panorama Base (Stitch or External Import)**: Supports partial and 360° panoramas, reading original TIFFs directly during initial alignment with 16-bit faint-star matching, automatic or manual projection selection, real-time framing/rotation, automatic seam finding, and multiband blending. You can also import an external stitched panorama TIFF directly as the shared project base and switch freely between stitching and external panorama modes.
3. **Hα Alignment & Nebula Blending**. Batch-register Hα frames with neighborhood star verification, native-resolution refinement, manual star pairs, and local warp correction. Inspect coverage and verify alignment with native-pixel blinking. Select frames in the bottom thumbnail strip, adjust per-frame background separation, and see blending changes refresh automatically. The adopted Hα effect carries into meteor processing and final export.
4. **Meteor Alignment & Compositing**: Automatic projection identification and spherical star solving for both stitched panoramas and external panorama TIFFs (including 360° equirectangular / cylindrical / Mercator ±180° seam-crossing inverse projection). Review bright and faint trail candidates, bulk-keep or reject, draw manual polygons, and apply AI foreground sky masking with DirectML GPU acceleration and automatic CPU fallback.
5. **High-Resolution Detail Inspection & Shortcuts**: Smoothly displays the preview while zooming with the mouse wheel, then renders full-resolution patches directly from original files once settled; hold on the panorama canvas to inspect native 50% detail. Canvas shortcuts: `F` (expand/collapse), `0` (fit to window), `1` (100% pixels), hold `Space` on meteor source frames to hide overlays, or hold `Space` in Hα composite preview to compare against the original base.
6. **Lossless Layered Export**: Inspect and deliver everything from **Check & Export** as 8/16-bit LZW BigTIFF (preserving source ICC or converting to sRGB, with optional NVIDIA OpenCL acceleration): panorama base (preserving transparent gaps), merged 16-bit monochrome Hα TIFF, per-frame aligned 16-bit Hα TIFFs (red channel + coverage alpha), Hα RGB composite, transparent meteor layer, and full combined composite.
7. **Transparent TIFF Throughout the Workflow**. Supports 8- and 16-bit RGBA and grayscale-plus-alpha TIFFs with straight (`UNASSALPHA`) or premultiplied (`ASSOCALPHA`) alpha across import, panorama bases, Hα, and meteor processing. Base and meteor frames also accept RGB TIFFs, and Hα accepts grayscale or RGB TIFFs.
8. **Desktop Workspace**. A launch brand animation, smooth sidebar indicator, animated collapsible inspector cards, and hover and press feedback follow Windows reduced-motion settings. The header has mirrored undo and redo icons, and the four image-processing canvases align with a 0 px shift when switching pages.

## 5-Step Workflow

Projects record source paths, framing, frozen Hα recipes, and meteor review decisions; uncovered areas remain transparent. Panorama-only users can export directly at Step 2, and projects without Hα assets automatically route from Step 2 to Step 4.

| Step | Action |
| --- | --- |
| 1. Materials | Create a `.mcproj` project and import base, Hα (optional), and meteor (optional) TIFFs. When dropping files or folders on a project workflow page, pick their role in the dialog. |
| 2. Panorama Base | Stitch a partial or 360° panorama and refine framing, or import an external panorama TIFF directly as the shared base. |
| 3. Hα Alignment & Blending *(optional)* | Follow the inspector to register and refine the frames. Use the thumbnails and native-pixel blink to check alignment, tune background separation per frame, then review the live composite and included count before adopting it. |
| 4. Meteors | Solve star alignment and detect trails, review or manually add selections, and inspect sky masking and group composite preview. |
| 5. Check & Export | Select the desired panorama base, Hα layers, and meteor outputs, configure bit depth/scale/destination, and export in one pass. |

## Hα Alignment & Blending Details

- **Shared Canvas & Supported Inputs**. Hα uses the adopted stitched panorama or external panorama TIFF from **Panorama Base**. For 8- and 16-bit Hα TIFFs, it uses the monochrome channel of grayscale inputs or the red channel of RGB inputs, with support for straight and premultiplied alpha.
- **Registration, Refinement & Verification**. The right inspector gives seven stages of contextual guidance from panorama setup to adopting the result. Process pending frames using neighborhood star verification, and compare initial geometry with local warp correction using held-out star P95 error. Stitched panoramas use a frozen native-grid recipe (`panorama_recipe_v1`) for refinement and adoption without pre-rendering a full-size RGB panorama. In **Source & Nebula**, use the bottom thumbnail strip or **Previous / Next** to inspect raw frames before registration or extracted signal and coverage afterward. Verify stars with **Native-Pixel Blink**, supply manual star pairs for ambiguous matches, or mark pre-aligned frames as already registered.
- **Per-Frame Separation & Live Preview**. In **Source & Nebula**, enable **Extract Nebula Signal** and adjust **Background Separation** from `0%–100%` for the selected registered frame. At `0%` the full signal and background are retained, `50%` applies automatic separation, and `100%` removes that frame’s contribution. Changes to separation, nebula strength, star protection, overlap mode, and signal extraction trigger an automatic refresh after a short debounce. A floating status pill on the canvas shows progress and completion while the controls stay usable.
- **Composite & Delivery**. **Composite Preview** shows the blended panorama and how many Hα frames contribute out of the total. The single-frame outline is shown in **Source & Nebula**. Hold `Space` to compare with the original base, and use the advanced region and mask controls as needed. The adopted effect carries into meteor processing and is rendered in a single RGB base pass during **Check & Export**, with optional merged 16-bit monochrome Hα TIFF, per-frame aligned 16-bit Hα TIFFs (red-channel intensity, zero green and blue, and straight coverage alpha for in-place Photoshop layering), and an Hα RGB composite.

## Running from Source & Packaging

Prepare 64-bit Python 3.10 on Windows x64, then run the following from the repository root:

```powershell
py -3.10-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe launch.py --check
.\.venv\Scripts\python.exe launch.py
```

`--check` verifies the Python interpreter, Qt bindings, and backend entry points. Run `.\.venv\Scripts\python.exe scripts/prepare_resources.py` once with internet access to download and verify the star catalogs and models. Stitching also requires Hugin 2026 and Enblend. If the bundled Hugin tools are absent, source runs look for them automatically in `HUGIN_BIN`, then `PATH`, then `Program Files\Hugin\bin` (including `Program Files (x86)\Hugin\bin`). For tool paths and frozen dependencies, see the [Resources & Sources Manifest](docs/development/第三方来源与资源清单.md) and [Windows Build Guide](packaging/windows/README.md).

To build the MSI installer, use the designated 64-bit CPython 3.10.20 environment to freeze inputs with `packaging/windows/freeze.py`, then run `packaging/windows/make_msi.py` to build the installer.

## Third-Party Projects & Acknowledgments

Thanks to the authors and maintainers of Hugin, Enblend, Qt, PyQt, OpenCV, sky segmentation, and star catalog projects, as well as our community contributors. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for a license summary, and the [Detailed Manifest](docs/development/第三方来源与资源清单.md) for component versions, data sources, and resource checksums.
