<p align="center">
  <img src="./src/meteorcraft_ui/assets/meteorcraft-icon.svg" width="116" height="116" alt="MeteorCraft" />
</p>

<h1 align="center">MeteorCraft for macOS</h1>

<p align="center"><strong>银河全景拼接、Hα 星云叠加与流星合成工具</strong></p>
<p align="center">原片只读，照片留在本机，离线完成拼接与合成</p>

<p align="center">
  <a href="#版本更新"><img src="https://img.shields.io/badge/macos-1.2.3-5268d9?style=flat-square" alt="macos 分支 1.2.3" /></a>
  <a href="#下载"><img src="https://img.shields.io/badge/macOS%2014%2B-Apple%20Silicon-5268d9?style=flat-square" alt="macOS 14 或更高版本，Apple Silicon" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL%20v3-5268d9?style=flat-square" alt="GPL v3" /></a>
</p>

<p align="center">
  <a href="#下载">下载</a> · <a href="#版本更新">版本更新</a> · <a href="#功能">功能</a> · <a href="#截图">截图</a> · <a href="#从源码运行">从源码运行</a> · <a href="#反馈">反馈</a>
</p>
<p align="center">
  <a href="./README.md">English</a> · <strong>简体中文</strong>
</p>

## 下载

**Apple Silicon（M 系列）Mac，macOS 14 或更高版本。** 在 [GitHub Releases](https://github.com/MenYa-sky/MeteorCraft/releases) 中选择带有 `-macos` 标签的版本，在 **Assets** 下下载以 `-macOS-arm64.pkg` 结尾的安装包。Windows 用户请前往 [main 分支](https://github.com/MenYa-sky/MeteorCraft/tree/main)。

安装包未经 Developer ID 签名和 Apple 公证。安装前请核对所下载版本的 SHA-256。

<details>
<summary>校验 v1.2.3-macos 安装包（约 507 MiB）</summary>

```bash
shasum -a 256 ~/Downloads/MeteorCraft-1.2.3-macOS-arm64.pkg
```

SHA-256 `82238e4fdcc23830b53a2ca5061f9ae6bac72d179a7b4dd4d1f44216b6b04a90`

</details>

双击安装包，按提示安装到「应用程序」。首次启动时可按需开启「完全磁盘访问权限」，也可选择稍后继续。安装后可在 Finder 中双击 `.mcproj` 工程打开。

## 版本更新

**从 1.2.1 到 1.2.3**，包含 1.2.2 测试版的更新，可直接升级。

- **流星穿云**。根据最终底图自动估算云层透光率。薄云使流星变暗，厚云可遮住轨迹。预览和导出使用同一遮罩，底图和 Hα 亮度保持不变。手动导入的天空遮罩优先。
- **Hα 导出**。单独导出时可指定比例或宽度，选择 8 位或 16 位。使用外部全景 TIFF 联合导出时，合成图、合并单通道图和逐张对齐图采用统一的尺寸与位深，使用 LZW 无损压缩。
- **找回移动的原片**。重新关联并定位流星原片后可恢复轮廓和审核结果。重新关联 Hα 原片时保留手工匹配点和背景采样点，请重新配准并采用后再导出。
- **撤销与恢复**。批量导入流星和自动分类可一起撤销或重做。撤销到上次保存状态后，过期的恢复快照会自动失效。

## 功能

将多张照片拼成一幅银河全景，或从已拼好的 TIFF 开始。MeteorCraft 用星点把不同时刻拍到的流星和 Hα 星云对齐到同一片天空。只拍了银河，也可以单独导出全景。

| 工作步骤 | 可以做什么 |
| --- | --- |
| **1 · 导入素材** | 按底图、Hα 和流星分组，支持拖放和 8/16 位 TIFF，兼容直通和预乘 Alpha。保存为 `.mcproj` 工程，支持撤销、恢复和移动原片后的重新关联。请保留原片。 |
| **2 · 拼接全景** | 选择局部接片或 360° 全景。自动推荐或手动选择投影，实时调整构图，自动选缝并进行多频段融合。也可导入外部全景 TIFF。 |
| **3 · 叠加 Hα** | 批量对齐窄带素材，闪烁对比星点，逐张调节背景分离和恒星保护。没有 Hα 素材可跳过。 |
| **4 · 合成流星** | 逐条保留、排除或手工补选轨迹，支持跨越 360° 接缝的流星。AI 天空分割可使用 Core ML 加速，不可用时回退到 CPU。 |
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

准备 arm64 Python 3.10 和包含 Enblend 的 [Apple Silicon 版 Hugin](./packaging/macos/README.md)。下例假设解压后的 Hugin 目录位于 `/Applications/Hugin`，请按实际路径修改。首次安装依赖和准备资源需要联网，处理照片时可离线运行。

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

`--check` 检查启动环境。实际拼接还需要 Hugin 和 Enblend。详见 [macOS 应用与 PKG 构建说明](./packaging/macos/README.md) 和 [第三方来源与资源清单](./docs/development/第三方来源与资源清单.md)。

## 反馈

欢迎在 [GitHub Issues](https://github.com/MenYa-sky/MeteorCraft/issues) 反馈问题或提出需求。请注明 macOS 版本、芯片型号、软件版本和复现步骤，无需公开原片。

## 许可与致谢

项目采用 [GNU GPL v3](./LICENSE)。感谢 Hugin、Enblend、Qt、PyQt、OpenCV、天空分割与星表项目的维护者，以及提供实拍素材和反馈的摄影师。详见[第三方声明](./THIRD_PARTY_NOTICES.md)。
