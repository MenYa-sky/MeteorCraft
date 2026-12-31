#requires -Version 7.2
# Child process only. A prepared x64 MSVC developer shell is also supported.
param([string]$Tools=$env:AI_STUDIO_DEVTOOLS)
$ErrorActionPreference='Stop'
if (!$Tools){throw 'Specify AI_STUDIO_DEVTOOLS'}
$v=Get-Content -LiteralPath "$PSScriptRoot/versions.json" -Raw | ConvertFrom-Json
$vc=Join-Path $Tools $v.msvc
$sdk=Join-Path $Tools $v.winSdk
$inc="$sdk/microsoft.windows.sdk.cpp/c"
$libs="$sdk/microsoft.windows.sdk.cpp.x64/c"
$ver=$v.winSdkVersion
$cl="$vc/bin/Hostx64/x64/cl.exe"
if ((Test-Path -LiteralPath $cl) -and (Test-Path -LiteralPath "$inc/Include/$ver/um/d3d11.h") -and (Test-Path -LiteralPath "$libs/um/x64/d3d11.lib")){
  $env:CXX=$cl
  $env:INCLUDE=(@("$vc/include")+@('ucrt','shared','um','winrt','cppwinrt' | ForEach-Object {"$inc/Include/$ver/$_"})) -join ';'
  $env:LIB="$vc/lib/x64;$libs/ucrt/x64;$libs/um/x64"
  $env:PATH="$(Split-Path -Parent $cl);$inc/bin/$ver/x64;$env:PATH"
} elseif ($env:VSCMD_ARG_TGT_ARCH -eq 'x64' -and $env:INCLUDE -and $env:LIB){
  $env:CXX=(Get-Command cl.exe -CommandType Application).Source
} else {throw 'Missing MSVC and Windows SDK. See toolchains/README.md or run in an x64 MSVC developer PowerShell.'}
$version=(Get-Item -LiteralPath $env:CXX).VersionInfo.FileVersion
if (!$version.StartsWith($v.compiler+'.')){ Write-Warning "MSVC $version differs from recorded $($v.compiler)" }
if (!$env:QTDIR) { $env:QTDIR=Join-Path $Tools $v.qt }
Write-Output "MSVC $version"
