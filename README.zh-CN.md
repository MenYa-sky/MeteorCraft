<p align="center"><img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="72" height="72" alt="MeteorCraft" /></p>
<h1 align="center">MeteorCraft</h1>

<p align="center">银河全景拼接、Hα 星云叠加与流星合成（Windows / macOS 桌面端）</p>
<p align="center">
  <a href="./README.md">English</a> · <strong>简体中文</strong>
</p>

MeteorCraft 面向星空摄影师，支持 Windows 与 macOS，可在本地离线完成银河全景拼接（或导入外部全景 TIFF）、Hα 窄带星云对齐叠加与多帧流星合成，并统一导出 8/16 位无损分层成片。原片全程只读，支持深色／浅色双主题切换。

## 实片与界面展示

<img src="./docs/images/panorama-meteor-composite.jpg" width="100%" alt="敦煌石柱上空的银河与流星轨迹" />

*360° 银河全景与多帧流星对齐合成实片效果（素材来源：Roger_Niu）*

| 100% 局部 · 星点对齐与流星融合（左：底图 / 右：合成后） | 100% 局部 · 前景天空遮罩遮挡（左：遮罩前 / 右：遮罩后） |
| --- | --- |
| <img src="./docs/images/meteor-blend-100pct.jpg" width="456" alt="星点对齐与流星融合 100% 对照" /> | <img src="./docs/images/meteor-occlusion-100pct.jpg" width="456" alt="前景天空遮罩 100% 对照" /> |

### Hα 星云对齐与叠加对照

<img src="./docs/images/ha-nebula-blend.jpg" width="100%" alt="巴纳德环与猎户座天区 Hα 叠加前后对照" />

*星辰山冬季银河巴纳德环天区：左为原底图，右为星点对齐并叠加 Hα 星云后（星点与地景完好保留）*

### 工作台预览

| 原图与星云（选片、覆盖范围与背景分离） | 合成预览（星云融合与参数调节） |
| --- | --- |
| ![原图与星云界面](./docs/images/workflow-ha-emission.jpg) | ![合成预览界面](./docs/images/workflow-ha-composite.jpg) |

## 下载安装

| 平台 | 适用环境 | 安装包与发布页 | 说明 |
| --- | --- | --- | --- |
| **Windows** | Windows 64 位（x64） | [**MeteorCraft-1.2.1-windows-x64.msi**](https://github.com/menh6306-cyber/MeteorCraft/releases/tag/v1.2.1) | 内置全部运行环境与拼接工具，未做数字签名，支持双击 `.mcproj` 打开工程 |
| **macOS** | Apple Silicon（M 系列），macOS 14+ | [**MeteorCraft-1.2.1-macOS-arm64.pkg**](https://github.com/menh6306-cyber/MeteorCraft/releases/tag/v1.2.1-macos) | 独立安装包，未经 Developer ID 签名及 Apple 公证，首次打开可能出现系统安全提示（源码见 [`macos`](https://github.com/menh6306-cyber/MeteorCraft/tree/macos) 分支） |

SHA-256 校验（对照对应发布页公布的校验值）：

```powershell
# Windows (PowerShell)
Get-FileHash .\MeteorCraft-1.2.1-windows-x64.msi -Algorithm SHA256
```

```bash
# macOS (Terminal)
shasum -a 256 MeteorCraft-1.2.1-macOS-arm64.pkg
```

## 核心特性

- **全景底图（自拼或外部导入）**：支持局部多投影接片与 360° 全景，直读原 TIFF 对齐与 16 位暗星补配，实时调节构图与旋转；也支持直接导入外部全景 TIFF 作为统一底图。
- **Hα 窄带对齐与叠加**：批量自动星点配准、局部形变校正与「原像素闪烁」核验；支持逐张调节「背景分离」（`0%–100%`）、底图星点保护与实时自动预览，长按 `Space` 对比原底图。
- **流星检测与 AI 前景遮罩**：自动识别投影并按球面星点对齐（支持 360° 跨缝流星），逐条审阅亮／弱轨迹或手工补选，内置 AI 天空遮罩自动处理前景遮挡（DirectML GPU + CPU 回退）。
- **单文件工程与全格式 TIFF**：采用 `.mcproj` 单文件工程（支持另存为、撤销／重做与中断恢复），任意页面拖拽即可弹窗分类导入，全流程兼容 8/16 位 RGB、灰度及透明 TIFF（直通／预乘 Alpha）。
- **16 位无损分层统一导出**：一次输出全景底图、合并／独立对齐 Hα 图层、透明流星层与完整合成图（8/16 位 LZW BigTIFF，保留源 ICC 或转 sRGB）。

## 五步工作流

| 步骤 | 说明 |
| --- | --- |
| **1. 素材** | 新建 `.mcproj` 工程，点击或拖入底图、Hα（可选）与流星（可选）TIFF。 |
| **2. 全景底图** | 拼接局部或 360° 全景并调构图，或直接导入外部全景 TIFF。 |
| **3. Hα 对齐与叠加** | 批量自动配准与闪烁核验，逐张调节背景分离与融合参数后采用（无 Hα 时自动跳过）。 |
| **4. 流星处理** | 自动星点对齐与轨迹检测，审阅／补选流星并核验 AI 天空遮罩。 |
| **5. 检查与导出** | 按需勾选全景、Hα 与流星分层输出，统一设置位深与尺寸一次导出。 |

> 常用快捷键：`F` 展开／收起画布 · `0` 适应窗口 · `1` 查看 100% · `Space` 临时隐藏标记或对比原底图 · `Ctrl+Z / Ctrl+Y` 撤销与重做。

## 开发者源码运行

需要 Windows x64、Python 3.10 与 Hugin 2026 / Enblend（未内置时自动按 `HUGIN_BIN` → `PATH` → `Program Files\Hugin\bin` 查找）：

```powershell
py -3.10-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe scripts/prepare_resources.py
.\.venv\Scripts\python.exe launch.py
```

构建 MSI 请参考 [Windows 构建说明](packaging/windows/README.md) 与 [第三方来源与资源清单](docs/development/第三方来源与资源清单.md)。

## 致谢

感谢 Hugin、Enblend、Qt、PyQt、OpenCV、天空分割与星表项目作者，以及所有社区贡献者。许可摘要见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
