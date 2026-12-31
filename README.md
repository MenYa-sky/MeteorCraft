<p align="center">
  <img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="116" height="116" alt="MeteorCraft" />
</p>

<h1 align="center">MeteorCraft</h1>

> 本分支为 1.4.0 桌面集成版。构建与验证请使用 [Windows 集成说明](packaging/windows/README.md)。下文 1.3.1 的安装及启动命令仅适用于 v1.3.1 标签。

<p align="center"><strong>银河全景拼接、Hα 星云叠加与流星合成工具</strong></p>
<p align="center">原片只读，照片留在本机，离线完成拼接与合成</p>

<p align="center">
<!-- installers:badges -->
  <a href="https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3"><img src="https://img.shields.io/badge/Windows-v1.2.3-5268d9?style=flat-square" alt="Windows v1.2.3" /></a>
  <a href="https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3-macos"><img src="https://img.shields.io/badge/macOS-v1.2.3-5268d9?style=flat-square" alt="macOS v1.2.3" /></a>
<!-- /installers:badges -->
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL%20v3-5268d9?style=flat-square" alt="GPL v3" /></a>
</p>

<p align="center">
  <a href="#下载">下载</a> · <a href="#功能">功能</a> · <a href="#截图">截图</a> · <a href="#从源码运行">从源码运行</a> · <a href="#路线图">路线图</a>
</p>
<p align="center">
  <strong>简体中文</strong> · <a href="./README.en.md">English</a>
</p>

## 下载

<!-- installers:table -->

| 平台与版本说明 | 安装包 | 大小 | 系统要求 |
| --- | --- | ---: | --- |
| [Windows v1.2.3](https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3) | [下载 EXE](https://github.com/MenYa-sky/MeteorCraft/releases/download/v1.2.3/MeteorCraft-1.2.3-windows-x64.exe) | 430.8 MiB | Windows 64 位（x64） |
| [macOS v1.2.3](https://github.com/MenYa-sky/MeteorCraft/releases/tag/v1.2.3-macos) | [下载 PKG](https://github.com/MenYa-sky/MeteorCraft/releases/download/v1.2.3-macos/MeteorCraft-1.2.3-macOS-arm64.pkg) | 506.9 MiB | Apple Silicon，macOS 14 或更高版本 |

<!-- /installers:table -->

**Windows**　双击 EXE 启动向导，按提示选择安装位置。安装包内置 Python、Qt、Hugin、Enblend、星表和天空分割模型，无需另外安装或下载源码。

**macOS**　双击 PKG 安装。Mac 版由 [macos 分支](https://github.com/MenYa-sky/MeteorCraft/tree/macos) 单独维护。

两个平台独立发布，版本和功能可能不同。Windows 安装包未签名，macOS 安装包未经 Developer ID 签名和 Apple 公证。安装前请核对 SHA-256。

<details>
<summary>查看校验命令</summary>

在下载目录中运行对应平台的命令，将结果与安装包的 SHA-256 比对。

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

## 功能

将多张照片拼成一幅银河全景，或从已拼好的 TIFF 开始。MeteorCraft 用星点把不同时刻拍到的流星和 Hα 星云对齐到同一片天空。只拍了银河，也可以单独导出全景。

**Windows 1.2.3 支持自动云层遮挡。** 流星穿过薄云时会逐渐变暗，进入厚云时可被遮住。程序依据已采用的最终底图在后台估算透过率，只调整流星层，保留底图和 Hα 的亮度。无需调节参数。手动导入的天空遮罩优先。[查看自 1.2.1 以来的更新](./docs/releases/v1.2.3.md)

| 工作步骤 | 可以做什么 |
| --- | --- |
| **1 · 导入素材** | 按底图、Hα 和流星分组，支持拖放和 8/16 位 TIFF，兼容直通和预乘 Alpha。保存为 `.mcproj` 工程，支持撤销、恢复和移动原片后的重新关联。请保留原片。 |
| **2 · 拼接全景** | 选择局部接片或 360° 全景。自动推荐或手动选择投影，实时调整构图，自动选缝并进行多频段融合。也可导入外部全景 TIFF。 |
| **3 · 叠加 Hα** | 批量对齐窄带素材，闪烁对比星点，逐张调节背景分离和恒星保护。没有 Hα 素材可跳过。 |
| **4 · 合成流星** | 逐条保留、排除或手工补选轨迹，支持跨越 360° 接缝的流星。AI 天空遮罩隔开前景，支持 DirectML 加速，设备不可用时回退到 CPU。 |
| **5 · 检查与导出** | 滚轮放大后查看原片局部细节。按需输出全景底图、合并或逐张对齐的 Hα 图、透明流星层和完整合成图，支持 8/16 位 LZW TIFF 和大幅 BigTIFF，可保留源 ICC 或转为 sRGB。 |

> 在全景底图上按住鼠标可查看 50% 原片细节。常用快捷键有 `F` 展开画布、`0` 适应窗口、`1` 还原 100%、`Space` 对比底图或暂时隐藏标记。

## 截图

### 敦煌 · 360° 银河与流星

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="敦煌石柱上空的银河全景与多帧流星合成，摄影 Roger_Niu" />

*原始摄影素材由 Roger_Niu 提供。下图为 100% 局部对照。*

| 星点对齐与流星融合 | 石柱等前景的遮挡效果 |
| --- | --- |
| ![左侧是底图，右侧是对齐后的流星](./docs/images/meteor-blend-100pct.jpg) | ![前景遮罩生效前后，流星在石柱处被遮住](./docs/images/meteor-occlusion-100pct.jpg) |

### 猎户座与巴纳德环 · Hα 叠加

<img src="./docs/images/ha-nebula-blend.jpg" width="100%" alt="左侧为冬季银河底图，右侧为对齐并叠加 Hα 后的巴纳德环与猎户座" />

| 逐张分离星云与背景 | 在同一画布检查合成 |
| --- | --- |
| ![Hα 原片缩略图与背景分离](./docs/images/workflow-ha-emission.jpg) | ![Hα 合成预览与参与图层数](./docs/images/workflow-ha-composite.jpg) |

## 从源码运行

`main` 分支面向 Windows x64。准备 64 位 Python 3.12（Qt 6 由依赖清单安装）及 Hugin 2026（含 Enblend）。源码仓库不包含这些工具的二进制文件。若程序无法找到 Hugin，可将 `HUGIN_BIN` 指向它的 `bin` 目录，或把该目录加入 `PATH`。

在仓库根目录运行以下 PowerShell 命令。首次安装依赖和准备资源需要联网，处理照片时可以离线运行。

```powershell
py -3.12-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts/prepare_resources.py
.\.venv\Scripts\python.exe -I -B scripts/prepare_stitch_runtime.py
.\.venv\Scripts\python.exe launch.py --check
.\.venv\Scripts\python.exe launch.py
```

若用 uv 等工具安装时跳过了字节码编译，请在安装或更新依赖后执行一次上述预编译命令。它仅处理项目虚拟环境里的拼接依赖，避免每次拼接都重新编译。

`--check` 检查启动环境。实际拼接还需要 Hugin 和 Enblend。详情见 [Windows EXE 构建说明](./packaging/windows/README.md) 和 [第三方来源与资源清单](./docs/development/第三方来源与资源清单.md)。

## 路线图

[Windows 1.2.3 更新记录](./docs/releases/v1.2.3.md) 汇总了自 1.2.1 以来的变化。想了解后续方向或提出需求，可查看 [GitHub Issues](https://github.com/MenYa-sky/MeteorCraft/issues)。反馈时请注明系统、软件版本和复现步骤，无需公开原片。

## 许可与致谢

项目采用 [GNU GPL v3](./LICENSE)。感谢 Hugin、Enblend、Qt、PyQt、OpenCV、天空分割与星表项目的维护者，以及提供实拍素材和反馈的摄影师。详见[第三方声明](./THIRD_PARTY_NOTICES.md)。
