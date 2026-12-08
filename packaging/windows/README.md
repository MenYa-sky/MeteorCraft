# Windows x64 本地安装包

双击 `MeteorCraft-1.2.1-windows-x64.exe` 打开安装向导。点击「下一步」，输入安装路径或点「浏览」选择本地文件夹，再点击「安装」。向导会显示安装进度。若同一版本已安装，向导可在原位置修复。移动同一版本时，请先在 Windows「已安装的应用」中卸载。

使用项目锁定的 64 位 CPython 3.10.20。在项目根目录运行以下命令，每次冻结和构建均指定全新的输出路径。先用官方 Hugin 2026.0.0 MSI 的管理解包功能将原始文件展开至 `.cache/release-1.0-hugin-proof`，冻结程序会核对官方介质的 SHA-256 及所采用的每个 Hugin 文件。

```powershell
.\.venv\Scripts\python.exe -B packaging/windows/freeze.py dist/MeteorCraft-1.2.1
.\.venv\Scripts\python.exe -B dist/MeteorCraft-1.2.1/recipe/make_setup.py dist/MeteorCraft-1.2.1 dist/MeteorCraft-1.2.1-windows-x64.exe
```

冻结清单覆盖已验收的工作区应用代码、运行资源、第三方依赖、独立解释器、启动程序和构建配方。EXE 将 MSI 作为资源嵌入。也可从已冻结目录复用同版本的 MSI，运行 `packaging/windows/make_setup.py` 并附加 `--msi <已有 MSI 路径>`。构建使用 Windows Installer、64 位 CPython 3.10 标准库和 .NET Framework 自带的 C# 编译器。

安装向导默认推荐当前用户的 Programs 目录。程序可在 Windows「已安装的应用」中卸载。运行数据存放在当前用户的 LocalAppData/MeteorCraft/Data 目录。
