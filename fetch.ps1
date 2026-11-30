# 把雲端主機上的作品庫（每次生成一個資料夾，含原圖、去背圖、模型）下載到 img-to-3d\outputs\。停機前跑一次。
#   .\fetch.ps1 -Ssh "root@203.0.113.5 -p 22045"
#   .\fetch.ps1 -Ssh "root@203.0.113.5 -p 22045" -Bundle   # 只下載紀錄包（自動去掉權杖、金鑰、密碼）：出問題時傳回來的就是它
#   .\fetch.ps1 -Ssh "..." -DryRun                         # 不連線，只印出會執行的 scp／ssh
# 紀錄包存在 %USERPROFILE%\.img-to-3d\bundles\（不在專案資料夾裡）。
param(
    [Parameter(Mandatory = $true)][string]$Ssh,
    [string]$KeyFile = "$env:USERPROFILE\.ssh\runpod_duck",
    [string]$RemoteRoot = '/workspace',
    [switch]$Bundle,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

if ($Ssh -notmatch '([\w\-]+)@([\w\.\-]+)') { throw "看不懂 -Ssh：要有 使用者@IP，例如 root@203.0.113.5 -p 22045" }
$sshUser = $Matches[1]
$podIp = $Matches[2]
$podPort = 22
if ($Ssh -match '-p\s+(\d+)') { $podPort = [int]$Matches[1] }
if (-not (Test-Path $KeyFile)) { throw "找不到 SSH 金鑰 $KeyFile（用 -KeyFile 指定）" }
if ($RemoteRoot -notmatch '^/[\w\./\-]+$') { throw "-RemoteRoot 要是 / 開頭、沒有空白的路徑（預設 /workspace）" }
$RemoteRoot = $RemoteRoot.TrimEnd('/')
$appDir = "$RemoteRoot/img-to-3d"
$target = "$sshUser@$podIp"
if ($DryRun) { Write-Host "（-DryRun：不會連線、不會下載，只印出會做什麼）" -ForegroundColor Cyan }

# 每次跑都用新的 known_hosts（RunPod 每次 Start 都會換主機金鑰）；LogLevel=ERROR 不印「Permanently added」
$khFile = Join-Path $env:USERPROFILE '.img-to-3d\known_hosts'
if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path (Split-Path $khFile -Parent) | Out-Null
    if (Test-Path $khFile) { Remove-Item -Force $khFile }
}
if ($khFile -match '\s') { $khOpts = @('-o', 'UserKnownHostsFile=NUL', '-o', 'StrictHostKeyChecking=no') }
else { $khOpts = @('-o', "UserKnownHostsFile=$khFile", '-o', 'StrictHostKeyChecking=accept-new') }
$common = @('-i', $KeyFile) + $khOpts + @('-o', 'ServerAliveInterval=30', '-o', 'LogLevel=ERROR')

function Invoke-Remote([string[]]$argv, [string]$stdinText = '') {
    # 所有 ssh／scp 都走這裡：-DryRun 只印出來；回傳結束代碼（輸出直接給主控台）
    $exe = $argv[0]
    $rest = @($argv | Select-Object -Skip 1)
    if ($DryRun) {
        $shown = @($argv | ForEach-Object { if ($_ -match '\s') { "'" + $_ + "'" } else { $_ } }) -join ' '
        Write-Host "[dry] $shown" -ForegroundColor Cyan
        return 0
    }
    $oldPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        if ($stdinText) { $stdinText | & $exe @rest | Out-Host }
        else { & $exe @rest | Out-Host }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $oldPref
    }
}

if ($Bundle) {
    # 雲端打包到一個空的資料夾，整個資料夾裡的 .tar.gz 抓回來
    $remoteOut = "$appDir/bundle-out"
    $remoteCmd = 'rm -rf {0} && bash {1}/doctor.sh bundle --out {0}' -f $remoteOut, $appDir
    $rc = Invoke-Remote (@('ssh') + $common + @('-p', $podPort, $target, $remoteCmd))
    if ($rc -ne 0) { throw "雲端打包紀錄失敗：SSH 連不上，或 doctor.sh 不在（先跑一次 start.ps1）" }
    $bundleDir = Join-Path $env:USERPROFILE '.img-to-3d\bundles'
    $full = [IO.Path]::GetFullPath($bundleDir)
    # 跟 start.ps1 同一個規則：紀錄包不能落在會被同步／提交出去的資料夾裡
    $parentDir = [IO.Path]::GetFullPath((Split-Path $PSScriptRoot -Parent))
    $syncRoot = [IO.Path]::GetFullPath($PSScriptRoot)
    foreach ($marker in @('.git', 'CLAUDE.md', 'paper-trading')) {
        if (Test-Path (Join-Path $parentDir $marker)) { $syncRoot = $parentDir; break }
    }
    $syncPrefix = $syncRoot.TrimEnd('\') + '\'
    if ($full.StartsWith($syncPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw "紀錄包資料夾 $full 在專案（會同步／提交出去）的資料夾裡，不行" }
    if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $bundleDir | Out-Null }
    $rc = Invoke-Remote (@('scp') + $common + @('-P', $podPort, "${target}:$remoteOut/*.tar.gz", $bundleDir))
    if ($rc -ne 0) { throw "下載紀錄包失敗" }
    if ($DryRun) { Write-Host "（-DryRun 完成）" -ForegroundColor Cyan; return }
    $newest = Get-ChildItem $bundleDir -Filter 'img3d-bundle-*.tar.gz' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    Write-Host "紀錄包：$($newest.FullName)" -ForegroundColor Green
    Write-Host "把這個檔案傳回來就好（權杖、金鑰、密碼都已經去掉）。" -ForegroundColor Yellow
    return
}

$localDir = $PSScriptRoot
if (-not $DryRun) { New-Item -ItemType Directory -Force -Path (Join-Path $localDir 'outputs') | Out-Null }

$rc = Invoke-Remote (@('scp') + $common + @('-P', $podPort, '-r', "${target}:$appDir/outputs", "$localDir"))
if ($rc -ne 0) { throw "下載失敗：雲端還沒有任何成果，或 SSH 連不上（Pod 開了嗎？IP 和埠號是不是這次的？）" }
if ($DryRun) { Write-Host "（-DryRun 完成）" -ForegroundColor Cyan; return }

$outDir = Join-Path $localDir 'outputs'
$nFiles = @(Get-ChildItem $outDir -File -Recurse).Count
$nItems = @(Get-ChildItem $outDir -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'meta.json') }).Count
Write-Host "完成：img-to-3d\outputs\ 共 $nItems 件作品、$nFiles 個檔案（每件一個資料夾）" -ForegroundColor Green
Write-Host "現在可以到 RunPod 網站 Stop（保留安裝和作品庫，下次快）或 Terminate（完全不再收費，作品庫也會刪掉，下次要重裝）。" -ForegroundColor Yellow
