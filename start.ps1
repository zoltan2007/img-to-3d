# 把圖片轉 3D 裝到 RunPod 上並啟動網頁介面（第一次安裝、或改了程式要更新時才需要）。
# 用法（引號內貼上 RunPod 網站 Connect 頁的 SSH 指令，含 -p 埠號那段即可）：
#   .\start.ps1 -Ssh "root@203.0.113.5 -p 22045"
#   .\start.ps1 -Ssh "root@203.0.113.5 -p 22045" -HfToken hf_xxx   # 第一次給 Hugging Face 權杖（TRELLIS.2 要用）
#   .\start.ps1 -Ssh "..." -IdleMinutes 60                         # 閒置 60 分鐘才自動停機（0 = 不自動停機；會記住）
#   .\start.ps1 -Ssh "..." -RunpodKey rpa_xxx                      # 只有網頁說「自動停機失敗」才需要
#   .\start.ps1 -Ssh "..." -TelegramToken 123456:AAxxx             # Telegram 通知（建議另開一個 bot；先在 bot 按「開始」）
#   .\start.ps1 -Ssh "..." -TelegramImport                         # 或直接沿用模擬盤那個 bot（paper-trading\notify.json）
#   .\start.ps1 -Ssh "..." -DryRun                                 # 不連線：只檢查參數、金鑰、權杖，印出會執行的 ssh／scp
#   .\start.ps1 -Ssh "..." -Doctor quick                           # 只跑自我檢查（pre／quick／load／gen／all），不安裝
#   .\start.ps1 -Ssh "..." -SkipSelfTest                           # 第一次安裝後不要自動用顯卡測一輪（省約 10 分鐘）
# 權杖／金鑰會存在這台電腦的 %USERPROFILE%\.img-to-3d\（不在專案資料夾裡，不會被同步或提交出去），之後自動帶上。
# 第一次約 30–60 分鐘（裝套件、編譯、下載約 60GB 權重），再加約 10 分鐘的自我測試。
# 安裝在雲端背景跑：視窗關掉或網路斷了，再跑一次同樣的指令就會接上。
# 之後開機網頁會自己起來（RunPod 範本，見使用手冊 docs\manual.md），不用再跑這支；改了 pod\ 裡的程式才要再跑。
param(
    [Parameter(Mandatory = $true)][string]$Ssh,
    [string]$KeyFile = "$env:USERPROFILE\.ssh\runpod_duck",
    [string]$HfToken = '',
    [string]$HfTokenFile = "$env:USERPROFILE\.img-to-3d\hf_token.txt",
    [string]$RunpodKey = '',
    [string]$RunpodKeyFile = "$env:USERPROFILE\.img-to-3d\runpod_key.txt",
    [double]$IdleMinutes = 30,
    [string]$TelegramToken = '',
    [string]$TelegramChat = '',
    [switch]$TelegramImport,
    [string]$TelegramFile = "$env:USERPROFILE\.img-to-3d\telegram.json",
    [string]$RemoteRoot = '/workspace',
    [ValidateSet('pre', 'quick', 'load', 'gen', 'all')][string]$Doctor,
    [switch]$SkipSelfTest,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ($Ssh -notmatch '([\w\-]+)@([\w\.\-]+)') { throw "看不懂 -Ssh：要有 使用者@IP，例如 root@203.0.113.5 -p 22045" }
$sshUser = $Matches[1]
$podIp = $Matches[2]
$podPort = 22
if ($Ssh -match '-p\s+(\d+)') { $podPort = [int]$Matches[1] }
if (-not (Test-Path $KeyFile)) { throw "找不到 SSH 金鑰 $KeyFile（用 -KeyFile 指定）" }
if ($IdleMinutes -lt 0) { throw "-IdleMinutes 不能是負的（0 = 不自動停機）" }
if ($RemoteRoot -notmatch '^/[\w\./\-]+$') { throw "-RemoteRoot 要是 / 開頭、沒有空白的路徑（預設 /workspace）" }
$RemoteRoot = $RemoteRoot.TrimEnd('/')
$appDir = "$RemoteRoot/img-to-3d"
if ($DryRun) { Write-Host "（-DryRun：不會連線、不會上傳、不會存檔，只印出會做什麼）" -ForegroundColor Cyan }

# 權杖、金鑰絕對不能放進「會被同步或提交出去」的資料夾。
# 這個專案自己的資料夾一定算；如果它是放在一個更大的同步／版本控制資料夾裡（上一層有 .git、CLAUDE.md 或 paper-trading），
# 就連上一層一起算。直接 clone 這個儲存庫來用的話，上一層通常是你的家目錄，那不能算（%USERPROFILE%\.img-to-3d 就在裡面）。
$parentDir = [IO.Path]::GetFullPath((Split-Path $PSScriptRoot -Parent))
$syncRoot = [IO.Path]::GetFullPath($PSScriptRoot)
foreach ($marker in @('.git', 'CLAUDE.md', 'paper-trading')) {
    if (Test-Path (Join-Path $parentDir $marker)) { $syncRoot = $parentDir; break }
}
$syncPrefix = $syncRoot.TrimEnd('\') + '\'
$utf8 = New-Object Text.UTF8Encoding($false)

function Assert-NotSynced([string]$file, [string]$what) {
    $full = [IO.Path]::GetFullPath($file)
    if ($full.StartsWith($syncPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "$what 檔 $full 在專案（會同步／提交出去）的資料夾 $syncRoot 裡，換到 %USERPROFILE%\.img-to-3d\ 之類的地方"
    }
    return $full
}

function Get-Secret([string]$given, [string]$file, [string]$what, [string]$pattern) {
    # 有給就存到 file（下次不用再給）；沒給就讀 file；都沒有回傳空字串
    $full = Assert-NotSynced $file $what
    if ($given) {
        $txt = $given.Trim()
        if ($txt -notmatch $pattern) { Write-Warning "這看起來不像 $what" }
        if ($DryRun) { Write-Host "[dry] $what 會存到 $full"; return $txt }
        New-Item -ItemType Directory -Force -Path (Split-Path $full -Parent) | Out-Null
        [IO.File]::WriteAllText($full, $txt)
        Write-Host "$what 已存到 $full（下次不用再給）"
        return $txt
    }
    if (Test-Path $full) { return ([IO.File]::ReadAllText($full)).Trim() }
    return ''
}

$tokenText = Get-Secret $HfToken $HfTokenFile 'Hugging Face 權杖' '^hf_[A-Za-z0-9]+$'
$rpKeyText = Get-Secret $RunpodKey $RunpodKeyFile 'RunPod API 金鑰' '^[A-Za-z0-9_\-]{20,}$'

# ── Telegram（選用）：權杖＋聊天室編號，存在 %USERPROFILE%\.img-to-3d\telegram.json ──
function Find-TelegramChat([string]$botToken) {
    # 跟 paper-trading\telegram-setup.ps1 一樣：使用者先在 bot 按「開始」，getUpdates 才看得到聊天室
    if ($DryRun) { Write-Host "[dry] 會用 Telegram getMe／getUpdates 找聊天室（這次不連）"; return '' }
    $tgApi = "https://api.telegram.org/bot$botToken"
    try { $me = Invoke-RestMethod -Uri "$tgApi/getMe" -TimeoutSec 30 }
    catch { Write-Warning "Telegram 權杖無效或連不上 Telegram：$($_.Exception.Message)"; return $null }
    try { $upd = Invoke-RestMethod -Uri "$tgApi/getUpdates" -TimeoutSec 30 }
    catch { Write-Warning "Telegram getUpdates 失敗：$($_.Exception.Message)"; return $null }
    $found = ''
    foreach ($r in $upd.result) {
        $msg = $r.message
        if (-not $msg) { $msg = $r.edited_message }
        if ($msg -and $msg.chat -and $msg.chat.id) { $found = [string]$msg.chat.id }
    }
    if (-not $found) {
        Write-Host "Telegram：還沒收到你的訊息。到 Telegram 打開 @$($me.result.username)，按「開始」（或傳一句話），再跑一次 start.ps1。這次先不傳通知。" -ForegroundColor Yellow
    } else {
        Write-Host "Telegram：bot @$($me.result.username)，聊天室 $found"
    }
    return $found
}

$tgFile = Assert-NotSynced $TelegramFile 'Telegram 設定'
$tgToken = ''
$tgChat = ''
if (Test-Path $tgFile) {
    try {
        $saved = [IO.File]::ReadAllText($tgFile) | ConvertFrom-Json
        $tgToken = [string]$saved.token
        $tgChat = [string]$saved.chat_id
    } catch { Write-Warning "讀不懂 $tgFile，當作沒有 Telegram 設定" }
}
$tgChanged = $false
if ($TelegramImport) {
    $ptFile = Join-Path $parentDir 'paper-trading\notify.json'
    if (-not (Test-Path $ptFile)) { throw "找不到 $ptFile（模擬盤還沒設定 Telegram）" }
    $pt = [IO.File]::ReadAllText($ptFile) | ConvertFrom-Json
    $tgToken = [string]$pt.telegram.token
    $tgChat = [string]$pt.telegram.chatId
    $tgChanged = $true
    Write-Host "Telegram：沿用模擬盤的 bot（建議之後另開一個，見使用手冊）"
}
if ($TelegramToken) { $tgToken = $TelegramToken.Trim(); $tgChat = ''; $tgChanged = $true }
if ($TelegramChat) { $tgChat = $TelegramChat.Trim(); $tgChanged = $true }
if ($tgToken -and $tgToken -notmatch '^\d+:[A-Za-z0-9_\-]{20,}$') { Write-Warning "這看起來不像 Telegram bot 權杖（數字:英數字）" }
if ($tgToken -and -not $tgChat) {
    $c = Find-TelegramChat $tgToken
    if ($c) { $tgChat = $c; $tgChanged = $true }
} elseif ($TelegramToken -and -not $DryRun) {
    try { $me = Invoke-RestMethod -Uri "https://api.telegram.org/bot$tgToken/getMe" -TimeoutSec 30; Write-Host "Telegram：bot @$($me.result.username)" }
    catch { Write-Warning "Telegram 權杖無效或連不上 Telegram：$($_.Exception.Message)" }
}
if ($tgChanged -and $tgToken) {
    if ($DryRun) {
        Write-Host "[dry] Telegram 設定會存到 $tgFile"
    } else {
        New-Item -ItemType Directory -Force -Path (Split-Path $tgFile -Parent) | Out-Null
        $tgJson = @{ token = $tgToken; chat_id = $tgChat } | ConvertTo-Json -Compress
        [IO.File]::WriteAllText($tgFile, $tgJson, $utf8)
        Write-Host "Telegram 設定已存到 $tgFile（下次不用再給）"
    }
}

# ── SSH：每次跑都用一個新的 known_hosts（RunPod 每次 Start 都會換主機金鑰，舊的會讓 ssh 拒絕連線） ──
$khFile = Join-Path $env:USERPROFILE '.img-to-3d\known_hosts'
if (-not $DryRun) {
    New-Item -ItemType Directory -Force -Path (Split-Path $khFile -Parent) | Out-Null
    if (Test-Path $khFile) { Remove-Item -Force $khFile }
}
if ($khFile -match '\s') { $khOpts = @('-o', 'UserKnownHostsFile=NUL', '-o', 'StrictHostKeyChecking=no') }   # 路徑有空白時 ssh 的 -o 不好帶引號
else { $khOpts = @('-o', "UserKnownHostsFile=$khFile", '-o', 'StrictHostKeyChecking=accept-new') }
$common = @('-i', $KeyFile) + $khOpts + @('-o', 'ServerAliveInterval=30', '-o', 'LogLevel=ERROR')
$target = "$sshUser@$podIp"
$src = Join-Path $PSScriptRoot 'pod'

function Invoke-Remote([string[]]$argv, [string]$stdinText = '') {
    # 所有 ssh／scp 都走這裡：-DryRun 只印出來；回傳結束代碼。
    # 輸出直接給主控台（不進 pipeline），stderr 也不會因為 $ErrorActionPreference = 'Stop' 變成例外。
    $exe = $argv[0]
    $rest = @($argv | Select-Object -Skip 1)
    if ($DryRun) {
        $shown = @($argv | ForEach-Object { if ($_ -match '\s') { "'" + $_ + "'" } else { $_ } }) -join ' '
        Write-Host "[dry] $shown" -ForegroundColor Cyan
        if ($stdinText) { Write-Host "[dry]   （從標準輸入送 $($stdinText.Length) 個字，內容不顯示）" -ForegroundColor Cyan }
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

Write-Host "連線 $target 埠 $podPort ..."
$rc = Invoke-Remote (@('ssh') + $common + @('-p', $podPort, $target, "mkdir -p $appDir/data"))
if ($rc -ne 0) { throw "SSH 連不上：Pod 開了嗎？IP 和埠號是不是這次的（每次 Start 可能會換）？金鑰有加到 RunPod 嗎？" }

# 只傳程式（*.py、*.sh）和資料檔；雲端的 prefs.json、作品庫、密碼不會被蓋掉
$podFiles = @(Get-ChildItem $src -File | Where-Object { $_.Extension -in '.py', '.sh' } | ForEach-Object { $_.FullName })
$rc = Invoke-Remote (@('scp') + $common + @('-P', $podPort) + $podFiles + @("${target}:$appDir/"))
if ($rc -ne 0) { throw "上傳檔案失敗" }
# 資料檔（pod\data\：找臉用的分類器）放在雲端的 data/ 裡
$dataFiles = @(Get-ChildItem (Join-Path $src 'data') -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
if ($dataFiles.Count -gt 0) {
    $rc = Invoke-Remote (@('scp') + $common + @('-P', $podPort) + $dataFiles + @("${target}:$appDir/data/"))
    if ($rc -ne 0) { throw "上傳資料檔失敗" }
}

function Send-Secret([string]$text, [string]$name, [string]$what) {
    # 從標準輸入送過去，內容不會出現在指令列；雲端只有這個使用者讀得到（chmod 600）
    $remote = 'umask 077; cat > {0}/{1}; chmod 600 {0}/{1}' -f $appDir, $name
    $rc = Invoke-Remote (@('ssh') + $common + @('-p', $podPort, $target, $remote)) $text
    if ($rc -ne 0) { throw "上傳 $what 失敗" }
    Write-Host "已上傳 $what"
}

if ($tokenText) {
    Send-Secret $tokenText 'hf_token.txt' 'Hugging Face 權杖（TRELLIS.2 用）'
} else {
    Write-Host "沒有 Hugging Face 權杖：TRELLIS.2 會跳過，其他模型照常（使用手冊 docs\manual.md 有申請步驟）" -ForegroundColor Yellow
}
if ($rpKeyText) {
    Send-Secret $rpKeyText 'runpod_key.txt' 'RunPod API 金鑰（自動停機的備用金鑰）'
}
if ($tgToken -and $tgChat) {
    Send-Secret (@{ token = $tgToken; chat_id = $tgChat } | ConvertTo-Json -Compress) 'telegram.json' 'Telegram 設定（通知用）'
} else {
    Write-Host "沒有 Telegram 設定：不會傳通知，其他照常（使用手冊「Telegram 通知」）" -ForegroundColor Yellow
}

# 閒置分鐘數：有明講才寫進雲端的 settings.env，開機自動啟動時也會沿用；沒講就照上次的（預設 30）
$minutes = $IdleMinutes.ToString([Globalization.CultureInfo]::InvariantCulture)
if ($PSBoundParameters.ContainsKey('IdleMinutes')) {
    Send-Secret "IMG3D_IDLE_MINUTES=$minutes" 'settings.env' "閒置自動停機設定（$minutes 分鐘）"
}

# Windows 換行（CRLF）會讓 bash 出錯，先在雲端轉成 LF。指令裡只用單引號（PowerShell 5.1 會吃掉雙引號）
$fixEol = 'sed -i ''s/\r$//'' {0}/*.sh' -f $appDir
if ($Doctor) {
    # load／gen／all 要用顯卡：--takeover = 先停網頁（它佔著顯示記憶體），測完再啟動（由 doctor.sh 做）
    $takeover = ''
    if ($Doctor -in 'load', 'gen', 'all') { $takeover = ' --takeover' }
    $remoteCmd = '{0} && bash {1}/doctor.sh {2}{3}' -f $fixEol, $appDir, $Doctor, $takeover
    Write-Host "自我檢查（$Doctor）…"
    $rc = Invoke-Remote (@('ssh') + $common + @('-p', $podPort, $target, $remoteCmd))
    Write-Host ""
    Write-Host "有 ✘ 或 ⚠ 的話：.\fetch.ps1 -Ssh `"$Ssh`" -Bundle，把下載的檔案傳回來。" -ForegroundColor Yellow
    if ($rc -ne 0) { throw "自我檢查沒有跑完（代碼 $rc），看上面的訊息" }
    return
}

# install.sh：安裝在雲端背景跑、輸出寫進 setup.log；這邊只是跟著看。斷線了再跑一次這支就會接上
$prefix = ''
if ($SkipSelfTest) { $prefix = 'IMG3D_SKIP_SELFTEST=1 ' }
$remoteCmd = '{0} && {1}bash {2}/install.sh' -f $fixEol, $prefix, $appDir
$rc = Invoke-Remote (@('ssh') + $common + @('-p', $podPort, $target, $remoteCmd))
if ($rc -ne 0) {
    Write-Host ""
    Write-Host "安裝或啟動沒有成功（代碼 $rc）。要回報的話：.\fetch.ps1 -Ssh `"$Ssh`" -Bundle，把下載的檔案傳回來。" -ForegroundColor Yellow
    Write-Host "（只是網路斷了的話，再跑一次同樣的 start.ps1 會接上正在跑的安裝。）" -ForegroundColor Yellow
    throw "安裝或啟動失敗，看上面的訊息"
}

Write-Host ""
if ($DryRun) {
    Write-Host "（-DryRun 完成：上面是會執行的指令，都沒有真的跑。）" -ForegroundColor Cyan
    return
}
Write-Host "最上面的表（✔／⚠／✘）是自我檢查的結果；有 ⚠ 或 ✘ 就跑 .\fetch.ps1 -Ssh `"$Ssh`" -Bundle 把紀錄包傳回來。" -ForegroundColor Yellow
Write-Host "網頁最上面有閒置自動停機的倒數和「延長」（Stop，作品庫保留；不會 Terminate）。" -ForegroundColor Yellow
Write-Host "之後不用再跑這支：在 RunPod 按 Start（或用 img-to-3d 範本重新 Deploy），網頁會自己起來，Telegram 會傳網址。" -ForegroundColor Yellow
Write-Host "（範本還沒建的話見使用手冊「開機自動啟動」。改了 pod\ 裡的程式才要再跑 start.ps1。）"
