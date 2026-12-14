# Apple Silicon 本地构建

此构建沿用 MeteorCraft 的 PyQt5 界面，应用与安装包版本取自 `src/meteorcraft_ui/__init__.py`，最低系统版本为 macOS 14。需要 Xcode Command Line Tools，以及包含 `lib/libpython3.10.dylib` 的可移动 arm64 CPython 3.10 发行目录。已验证 Astral python-build-standalone 3.10.22。

1. 将本目录的 requirements-arm64.txt 安装至独立 Python 发行目录。
2. 准备上游 resources 清单中的三个文件。构建脚本用上游 SHA-256 核验已有文件，也可从原始地址下载。
3. 从 [dannephoto 的 Hugin 发行页](https://github.com/dannephoto/hugin/releases/tag/hugin) 获取 Apple Silicon 社区构建 Hugin-2024.0.1.dmg。已验证的镜像 SHA-256 为 ba9e4eb862fec4042a02414007d138034069344a31e12a1c35f529e7311e7213。解开镜像并保留 Hugin 文件夹内的相对符号链接。
4. 在仓库中执行以下命令。第三个参数可指定新的目标应用路径。

```sh
packaging/macos/build.sh /absolute/path/to/python /absolute/path/to/Hugin
```

在 Finder 中双击 dist/MeteorCraft.app 启动，或双击 .mcproj 工程文件直接打开工程。配置保存在 ~/Library/Application Support/MeteorCraft，缓存保存在 ~/Library/Caches/MeteorCraft。此配方生成本地应用，不包含 Apple Developer ID 公证流程。

运行 `packaging/macos/package.sh` 可将 dist 中的应用制作为安装到 /Applications 的 .pkg。每个用户首次打开应用时会看到一次完全磁盘访问权限引导，可前往系统设置授权，或选择稍后继续。
