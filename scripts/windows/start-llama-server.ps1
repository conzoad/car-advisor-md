#Requires -Version 5.1
<#
.SYNOPSIS
    Локальная модель Qwen3.6-35B-A3B на llama.cpp (CUDA) для AI-агента Car Advisor MD.

.DESCRIPTION
    Рассчитан на ПК с NVIDIA 8 ГБ (RTX 4060) и 16 ГБ RAM. При первом запуске:
      1. скачивает свежую сборку llama.cpp под CUDA 12.4;
      2. скачивает модель GGUF с Hugging Face (если загрузка прервётся, повторный запуск её продолжит);
      3. создаёт API-ключ и открывает порт в брандмауэре только для домашней сети;
      4. запускает llama-server и печатает строки LOCAL_LLM_URL и LOCAL_LLM_API_KEY для .env проекта.
    При следующих запусках сразу стартует сервер. Остановка — Ctrl+C или закрыть окно.

    Модель целиком в 8 ГБ видеопамяти не помещается: llama.cpp сам кладёт на GPU всё, что влезает,
    а остальные эксперты MoE держит в оперативной памяти.

.PARAMETER Quant
    Вариант квантизации. UD-Q3_K_XL (15,7 ГБ) — лучшее качество, которое влезает в 8 ГБ VRAM + 16 ГБ RAM.
    UD-IQ3_XXS (12,3 ГБ) — если системе не хватает памяти (тормозит, много пишет на диск).

.PARAMETER Thinking
    Включить режим размышлений модели (точнее, но заметно медленнее). Экспериментально.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\start-llama-server.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\start-llama-server.ps1 -Quant UD-IQ3_XXS
#>
[CmdletBinding()]
param(
    [ValidateSet("UD-Q3_K_XL", "UD-IQ3_XXS", "UD-Q2_K_XL", "UD-IQ4_XS")]
    [string]$Quant = "UD-Q3_K_XL",
    [int]$Port = 8080,
    [int]$Context = 32768,
    [switch]$Thinking,
    [switch]$Update,  # скачать свежую сборку llama.cpp
    [string]$InstallDir = "C:\car-advisor-llm"  # без кириллицы и пробелов в пути: так надёжнее для llama.cpp
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$HfRepo = "unsloth/Qwen3.6-35B-A3B-GGUF"
$Alias = "qwen3.6-35b-a3b"
$ModelSizeGB = @{ "UD-Q3_K_XL" = 15.7; "UD-IQ3_XXS" = 12.3; "UD-Q2_K_XL" = 11.5; "UD-IQ4_XS" = 16.5 }
$Cuda = "cuda-12.4"  # работает с драйверами NVIDIA от 528 и новее

function Write-Step([string]$Text) { Write-Host ""; Write-Host "==> $Text" -ForegroundColor Cyan }
function Stop-WithError([string]$Text) {
    Write-Host ""
    Write-Host "ОШИБКА: $Text" -ForegroundColor Red
    exit 1
}
function Invoke-Download([string]$Url, [string]$OutFile) {
    # curl.exe встроен в Windows 10/11; -C - продолжает прерванную загрузку
    & curl.exe -L --fail --retry 5 --retry-delay 5 -C - --progress-bar -o $OutFile $Url
    if ($LASTEXITCODE -ne 0) { Stop-WithError "не удалось скачать $Url (код curl $LASTEXITCODE). Запустите скрипт ещё раз." }
}
function Expand-Zip([string]$Zip, [string]$Destination) {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    # tar.exe (Windows 10 1803+) распаковывает zip намного быстрее Expand-Archive
    if (Get-Command tar.exe -ErrorAction SilentlyContinue) { & tar.exe -xf $Zip -C $Destination }
    if (-not (Get-Command tar.exe -ErrorAction SilentlyContinue) -or $LASTEXITCODE -ne 0) {
        Expand-Archive -Path $Zip -DestinationPath $Destination -Force
    }
}

# ---------- 0. Проверки ----------
Write-Step "Проверка видеокарты и памяти"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Stop-WithError "nvidia-smi не найден. Установите драйвер NVIDIA: https://www.nvidia.com/Download/index.aspx"
}
$gpu = (& nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader,nounits |
        Select-Object -First 1).Split(",") | ForEach-Object { $_.Trim() }
$vramFreeGB = ([double]$gpu[2] - [double]$gpu[3]) / 1024
Write-Host ("GPU: {0}, драйвер {1}, видеопамять {2:N1} ГБ, свободно {3:N1} ГБ" -f $gpu[0], $gpu[1], ([double]$gpu[2] / 1024), $vramFreeGB)
if ([double]$gpu[1] -lt 528) { Stop-WithError "драйвер NVIDIA $($gpu[1]) слишком старый для CUDA 12.4. Обновите драйвер." }

$os = Get-CimInstance Win32_OperatingSystem
$ramFreeGB = $os.FreePhysicalMemory / 1MB  # значения в КБ
$ramNeedGB = [math]::Max(0, $ModelSizeGB[$Quant] - ($vramFreeGB - 1.5)) + 1.5
Write-Host ("RAM: всего {0:N1} ГБ, свободно {1:N1} ГБ; модели {2} понадобится около {3:N1} ГБ RAM" -f ($os.TotalVisibleMemorySize / 1MB), $ramFreeGB, $Quant, $ramNeedGB)
if ($ramFreeGB -lt $ramNeedGB) {
    Write-Warning "Свободной памяти мало: закройте браузер и игры или запустите с параметром -Quant UD-IQ3_XXS (12,3 ГБ)."
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$diskFreeGB = (Get-PSDrive -Name $InstallDir.Substring(0, 1)).Free / 1GB

if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Stop-WithError "порт $Port уже занят — возможно, сервер уже запущен в другом окне. Закройте его или укажите -Port 8081."
}

# ---------- 1. llama.cpp ----------
$BinDir = Join-Path $InstallDir "llama.cpp"
$server = Get-ChildItem -Path $BinDir -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $server -or $Update) {
    Write-Step "Загрузка llama.cpp ($Cuda)"
    $mainPattern = "llama-*-bin-win-$Cuda-x64.zip"
    $cudartPattern = "cudart-llama-bin-win-$Cuda-x64.zip"
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20" -Headers @{ "User-Agent" = "car-advisor-llm" }
    $release = $releases | Where-Object {
        ($_.assets | Where-Object { $_.name -like $mainPattern }) -and ($_.assets | Where-Object { $_.name -like $cudartPattern })
    } | Select-Object -First 1
    if (-not $release) { Stop-WithError "в последних релизах llama.cpp нет сборки $Cuda для Windows." }
    Write-Host "Версия: $($release.tag_name)"

    if (Test-Path $BinDir) { Remove-Item -Recurse -Force $BinDir }
    $unpacked = @{}
    foreach ($pattern in @($mainPattern, $cudartPattern)) {
        $asset = $release.assets | Where-Object { $_.name -like $pattern } | Select-Object -First 1
        Write-Host ("{0} ({1:N0} МБ)" -f $asset.name, ($asset.size / 1MB))
        $zip = Join-Path $InstallDir $asset.name
        Invoke-Download $asset.browser_download_url $zip
        $target = Join-Path $InstallDir ("unpack-" + $unpacked.Count)
        Expand-Zip $zip $target
        Remove-Item $zip
        $unpacked[$pattern] = $target
    }
    # исполняемые файлы llama.cpp и библиотеки CUDA должны лежать в одной папке
    $mainExe = Get-ChildItem -Path $unpacked[$mainPattern] -Recurse -Filter "llama-server.exe" | Select-Object -First 1
    if (-not $mainExe) { Stop-WithError "в архиве llama.cpp нет llama-server.exe." }
    Move-Item -Path $mainExe.DirectoryName -Destination $BinDir
    Get-ChildItem -Path $unpacked[$cudartPattern] -Recurse -Filter "*.dll" | Copy-Item -Destination $BinDir -Force
    $unpacked.Values | Where-Object { Test-Path $_ } | ForEach-Object { Remove-Item -Recurse -Force $_ }
    Set-Content -Path (Join-Path $BinDir "VERSION.txt") -Value $release.tag_name
    $server = Get-Item (Join-Path $BinDir "llama-server.exe")
}
Write-Host "llama.cpp: $($server.FullName) ($((Get-Content (Join-Path $BinDir 'VERSION.txt') -ErrorAction SilentlyContinue)))"

# ---------- 2. Модель ----------
$ModelDir = Join-Path $InstallDir "models"
$modelFile = "Qwen3.6-35B-A3B-$Quant.gguf"
$modelPath = Join-Path $ModelDir $modelFile
if (-not (Test-Path $modelPath)) {
    New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
    $part = "$modelPath.part"
    $doneGB = 0
    if (Test-Path $part) { $doneGB = (Get-Item $part).Length / 1GB }
    if ($diskFreeGB -lt ($ModelSizeGB[$Quant] - $doneGB + 1)) {
        Stop-WithError ("на диске {0} свободно {1:N1} ГБ, а нужно около {2:N1} ГБ. Укажите другую папку: -InstallDir D:\car-advisor-llm" -f $InstallDir.Substring(0, 1), $diskFreeGB, ($ModelSizeGB[$Quant] - $doneGB + 1))
    }
    Write-Step ("Загрузка модели {0} ({1} ГБ). Если загрузка прервётся, запустите скрипт снова — она продолжится" -f $modelFile, $ModelSizeGB[$Quant])
    Invoke-Download "https://huggingface.co/$HfRepo/resolve/main/$modelFile" $part
    Move-Item -Path $part -Destination $modelPath
}
Write-Host "Модель: $modelPath"

# ---------- 3. Ключ и брандмауэр ----------
$keyFile = Join-Path $InstallDir "api-key.txt"
if (-not (Test-Path $keyFile)) {
    $bytes = New-Object byte[] 24
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    Set-Content -Path $keyFile -Value (-join ($bytes | ForEach-Object { $_.ToString("x2") })) -Encoding ASCII
}
$apiKey = (Get-Content $keyFile -Raw).Trim()

$ruleName = "Car Advisor LLM llama-server $Port"
if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
    Write-Step "Открываю порт $Port в брандмауэре для домашней сети (Windows спросит права администратора)"
    $ruleCmd = "New-NetFirewallRule -DisplayName '$ruleName' -Direction Inbound -Protocol TCP -LocalPort $Port " +
               "-Action Allow -Profile Private -RemoteAddress LocalSubnet | Out-Null"
    try {
        Start-Process powershell.exe -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList "-NoProfile", "-Command", $ruleCmd
    } catch {
        Write-Warning "Правило не создано (запрос прав отклонён). С ноутбука сервер может быть недоступен."
    }
}
$publicNet = Get-NetConnectionProfile -ErrorAction SilentlyContinue | Where-Object { $_.NetworkCategory -eq "Public" } | Select-Object -First 1
if ($publicNet) {
    Write-Warning ("Сеть «{0}» помечена как общедоступная, правило брандмауэра на ней не действует. " +
                   "Параметры → Сеть и Интернет → Ethernet/Wi-Fi → тип профиля сети: «Частная»." -f $publicNet.Name)
}
$ips = @(Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway -and $_.NetAdapter.Status -eq "Up" } |
         ForEach-Object { $_.IPv4Address.IPAddress })
if (-not $ips) { $ips = @("<IP-адрес-ПК>") }

# ---------- 4. Запуск ----------
if ($Thinking) {
    $mode = "--reasoning on --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0"
} else {
    # рекомендованные Qwen параметры для режима без размышлений
    $mode = "--reasoning off --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5"
}
# -ngl и выгрузку экспертов MoE не задаём: --fit (по умолчанию включён) сам раскладывает модель по VRAM и RAM
$argLine = "-m `"$modelPath`" --alias $Alias --host 0.0.0.0 --port $Port --api-key $apiKey " +
           "-c $Context -np 1 --jinja $mode"

Write-Step "Запуск llama-server (загрузка модели в память занимает 1–3 минуты)"
$proc = Start-Process -FilePath $server.FullName -ArgumentList $argLine -NoNewWindow -PassThru
$null = $proc.Handle  # чтобы прочитать код выхода, если процесс упадёт
$headers = @{ Authorization = "Bearer $apiKey" }
$ready = $false
for ($i = 0; $i -lt 600; $i++) {
    if ($proc.HasExited) {
        Stop-WithError ("llama-server завершился с кодом {0}. Причина — в сообщениях выше. При нехватке памяти " +
                        "запустите с -Quant UD-IQ3_XXS или -Context 16384." -f $proc.ExitCode)
    }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -Headers $headers -TimeoutSec 2
        if ($health.status -eq "ok") { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 1
}
if (-not $ready) { Stop-WithError "сервер не ответил за 10 минут." }

Write-Step "Проверочный запрос к модели"
$body = @{
    model = $Alias; max_tokens = 64
    messages = @(@{ role = "user"; content = "Ответь одним предложением: какая столица Молдовы?" })
} | ConvertTo-Json -Depth 5
try {
    $reply = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -Headers $headers `
        -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300
    Write-Host ("Ответ: {0}" -f $reply.choices[0].message.content.Trim())
    if ($reply.timings) {
        Write-Host ("Скорость генерации: {0:N1} токенов/с" -f $reply.timings.predicted_per_second) -ForegroundColor Green
    }
} catch {
    Write-Warning "Проверочный запрос не прошёл: $($_.Exception.Message)"
}

$envLines = "LOCAL_LLM_URL=http://$($ips[0]):$Port`r`nLOCAL_LLM_API_KEY=$apiKey"
try { Set-Clipboard -Value $envLines } catch { }
Write-Host ""
Write-Host "Сервер работает. Впишите в файл .env проекта на ноутбуке (строки уже скопированы в буфер обмена):" -ForegroundColor Green
Write-Host ""
Write-Host $envLines -ForegroundColor Yellow
if ($ips.Count -gt 1) { Write-Host "Другие адреса этого ПК: $($ips[1..($ips.Count - 1)] -join ', ')" }
Write-Host ""
Write-Host "Если проект запущен на этом же ПК, используйте LOCAL_LLM_URL=http://127.0.0.1:$Port"
Write-Host "Не закрывайте это окно, пока работаете с агентом. Остановить сервер: Ctrl+C."
Wait-Process -Id $proc.Id
