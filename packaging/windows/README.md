# Windows x64 本地安装包

使用项目锁定的 64 位 CPython 3.10.20。在项目根目录运行以下命令，每次冻结和构建均指定全新的输出路径。先用官方 Hugin 2026.0.0 MSI 的管理解包功能将原始文件展开至 `.cache/release-1.0-hugin-proof`，冻结程序会核对官方介质的 SHA-256 及所采用的每个 Hugin 文件。

```powershell
.\.venv\Scripts\python.exe -B packaging/windows/freeze.py dist/MeteorCraft-1.2.1
.\.venv\Scripts\python.exe -B dist/MeteorCraft-1.2.1/recipe/make_msi.py dist/MeteorCraft-1.2.1 dist/MeteorCraft-1.2.1-windows-x64.msi
```

冻结清单覆盖已验收的工作区应用代码、运行资源、第三方依赖、独立解释器、启动程序和构建配方。冻结目录中 `recipe/MeteorCraft.ico` 从 SVG 生成，供启动程序、开始菜单、桌面快捷方式和 Windows 已安装应用列表使用。可用另一台具有 Windows Installer 和 64 位 CPython 3.10 标准库的 Windows 电脑对同一份冻结目录重建安装包。MSI 使用独立的包代码，重建的文件哈希可能不同。安装包默认安装到当前用户的 Programs 目录，在开始菜单创建「MeteorCraft 1.2.1」快捷方式，在桌面创建「MeteorCraft」快捷方式，可在 Windows 的已安装应用中卸载。运行数据位于当前用户的 LocalAppData/MeteorCraft/Data 目录。
