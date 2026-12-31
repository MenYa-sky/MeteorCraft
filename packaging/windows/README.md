# MeteorCraft 1.4.0 Windows x64 集成验证

此分支只构建便携运行目录。保留整个 `payload`，从其中的 `MeteorCraft.exe` 启动。当前不安装、不注册文件关联。后续安装向导仅采用 EXE。仓库历史安装器脚本不参与此构建。

在仓库根目录使用 PowerShell 7.2+、CPython 3.12.13 x64（Astral 20260325）、MSVC x64 和 Windows SDK。先将进程环境变量 `AI_STUDIO_DEVTOOLS` 指向已准备的工具根目录，其下的 `Hugin/2026.0.0` 由冻结脚本按 hugin-files.json 校验。离线时预先按 docs/development 中的资源清单放置两份星表和天空分割模型。resources.py 会尝试下载缺失文件并验证摘要。

```powershell
python -m venv .local/venv
$py = Resolve-Path .local/venv/Scripts/python.exe
& $py -m pip install -r requirements-lock.txt
& $py -B desktop/resources.py
& ./desktop/Build.ps1
& $py -B packaging/windows/freeze.py dist/MeteorCraft-1.4.0-win64
$exe = Resolve-Path dist/MeteorCraft-1.4.0-win64/payload/MeteorCraft.exe
$p = Start-Process $exe -WindowStyle Hidden -ArgumentList '--self-test' -Wait -PassThru
if ($p.ExitCode) { throw "Self-test failed: $($p.ExitCode)" }
```

每次冻结需新目录。清单 manifest.json 记录源码提交和文件摘要。自检在 `%LOCALAPPDATA%/MeteorCraft/Data/1.4/diagnostics/self-test.json` 写出结果。可追加 `--warp` 测试软件绘制。工程参数可直接使用带引号的 .mcproj 路径，也可用 `--project` 指定。普通开发运行数据在 .cache/profile，冻结版独立保存至上述 1.4 用户目录。

1.3.1 原工程按只读输入处理，首次保存另选新工程。兼容副本只传递旧版支持的信息，完整编辑应另存 1.4。回退时单独打开原工程或兼容副本。保留素材与原有用户目录。

使用真实素材回归时，先在独立空目录复制旧工程，将进程 LOCALAPPDATA 指向该目录下新的 profile 子目录，用 payload/runtime/python.exe -I -B -X utf8 desktop/verify_integration.py <旧工程副本路径> 验证。禁止使用原工程作为测试副本。可用 `& $py -B desktop/verify_suite.py <流星实测结果JSON>` 运行集成单元测试。

---

## v1.3.1 历史说明（仅在旧标签使用）

# Windows x64 本地安装包

双击 `MeteorCraft-1.3.1-windows-x64.exe` 打开安装向导。点击「下一步」，输入安装路径或点「浏览」选择本地文件夹，再点击「安装」。向导会显示安装进度。若同一版本已安装，向导可在原位置修复。移动同一版本时，请先在 Windows「已安装的应用」中卸载。

使用项目锁定的 64 位 CPython 3.12.13（Astral 20260325）及 requirements-lock.txt 中的 PyQt6 和 Qt 6。在项目根目录运行以下命令，每次冻结和构建均指定全新的输出路径。先用官方 Hugin 2026.0.0 MSI 的管理解包功能将原始文件展开至 `.cache/release-1.0-hugin-proof`，冻结程序会核对官方介质的 SHA-256 及所采用的每个 Hugin 文件。

```powershell
# 可直接指定按 README 创建的 3.12 解释器。以下为共享解释器与项目独立环境的首次准备步骤。
$tools = if ($env:AI_STUDIO_DEVTOOLS) { $env:AI_STUDIO_DEVTOOLS } else { (Resolve-Path ..\DevTools).Path }
$python = ".\.local\venvs\py312\Scripts\python.exe"
$env:UV_CACHE_DIR = Join-Path $PWD ".cache\uv"
if (!(Test-Path $python)) {
    uv --no-config venv --no-python-downloads --python "$tools\Python\3.12.13\python.exe" .local\venvs\py312
}
uv --no-config pip install --python $python --link-mode copy -r requirements-lock.txt
& $python -B -m pip check
# 本机开发环境只需在安装或更新依赖后预编译一次，冻结时另用独立运行时预编译所需依赖，不复制本机缓存。
& $python -I -B scripts/prepare_stitch_runtime.py
& $python -B launch.py --check
& $python -B packaging/windows/freeze.py dist/MeteorCraft-1.3.1
& $python -B dist/MeteorCraft-1.3.1/recipe/make_setup.py dist/MeteorCraft-1.3.1 dist/MeteorCraft-1.3.1-windows-x64.exe
```

冻结清单覆盖已验收的工作区应用代码、运行资源、第三方依赖、独立解释器、启动程序和构建配方。EXE 将 MSI 作为资源嵌入。也可从已冻结目录复用同版本的 MSI，运行 `packaging/windows/make_setup.py` 并附加 `--msi <已有 MSI 路径>`。构建使用 Windows Installer、64 位 CPython 3.12 标准库和 .NET Framework 自带的 C# 编译器。

安装向导默认推荐当前用户的 Programs 目录。程序可在 Windows「已安装的应用」中卸载。运行数据存放在当前用户的 LocalAppData/MeteorCraft/Data 目录。
