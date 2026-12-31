#requires -Version 7.2
$ErrorActionPreference = 'Stop'
$root=[IO.Path]::GetFullPath("$PSScriptRoot/..")
if(!$env:AI_STUDIO_DEVTOOLS){$env:AI_STUDIO_DEVTOOLS=[IO.Path]::GetFullPath("$root/../DevTools")}
if($env:VSCMD_ARG_TGT_ARCH -ne 'x64'){
    $vswhere=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
    if(Test-Path $vswhere){
        $vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if($vs){
            Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
            Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
        }
    }
}
& "$root/toolchains/Use-Compiler.ps1"
$out=[IO.Directory]::CreateDirectory("$root/.cache/desktop").FullName
$env:TEMP=$env:TMP=$out
Push-Location -LiteralPath $out
try {
    & $env:CXX /nologo /std:c++20 /permissive- /utf-8 /EHsc /W4 /WX /O2 /MT /guard:cf /LD "$PSScriptRoot/native/Viewer.cpp" /Fe:MeteorCraftViewer.dll /link /INCREMENTAL:NO /DYNAMICBASE /NXCOMPAT /GUARD:CF d3d11.lib dxgi.lib d3dcompiler.lib
    if ($LASTEXITCODE){throw 'D3D11 viewer build failed'}
}finally{Pop-Location}
