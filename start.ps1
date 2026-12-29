<#
.SYNOPSIS
    一键启动企业级多租户 RAG 控制台（Qdrant + FastAPI + 浏览器）。

.DESCRIPTION
    默认按“启动”语义执行，重复运行不会反复重启服务：
    1. 检查 .env；缺失时从 .env.example 复制并提示填写；
    2. 检查 .venv，缺失时自动创建并安装 requirements.txt（首次运行较慢）；
    3. 启动本地 Qdrant（已在运行则只做就绪检查）；
    4. 若 FastAPI 已在运行，直接打开控制台；否则调用 scripts\restart.ps1 启动；
    5. 等待 /health 就绪后打开浏览器。

.PARAMETER Port
    FastAPI 监听端口，默认 8000。

.PARAMETER Restart
    强制重启 FastAPI（代码改动后使用）。Qdrant 不会重启。

.PARAMETER SkipQdrant
    跳过 Qdrant 检查与启动（Qdrant 已在别处运行时使用）。

.PARAMETER NoBrowser
    启动完成后不自动打开浏览器。

.EXAMPLE
    .\start.bat

.EXAMPLE
    .\start.bat -Restart
#>
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [switch]$Restart,
    [switch]$SkipQdrant,
    [switch]$NoBrowser
)

$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$venvDir = Join-Path $root ".venv"
$envFile = Join-Path $root ".env"
$envExample = Join-Path $root ".env.example"
$restartScript = Join-Path $root "scripts\restart.ps1"
$qdrantScript = Join-Path $root "scripts\qdrant.ps1"

Set-Location $root
# 本机回环请求绕过系统代理，避免 httpx / Invoke-RestMethod 被代理劫持
$env:NO_PROXY = "127.0.0.1,localhost,::1"
$env:no_proxy = $env:NO_PROXY

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host ">>> $Message" -ForegroundColor Cyan
}

function Fail {
    param([string]$Message)
    Write-Host ""
    Write-Host "启动失败：$Message" -ForegroundColor Red
    Write-Host "日志位置：tools\uvicorn.err.log / tools\qdrant\qdrant.err.log" -ForegroundColor DarkGray
    exit 1
}

function Test-ApiReady {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        return ($null -ne $health)
    } catch {
        return $false
    }
}

function Open-Console {
    if ($NoBrowser) {
        Write-Host "已跳过自动打开浏览器（-NoBrowser）。" -ForegroundColor DarkGray
        return
    }
    Start-Process "http://127.0.0.1:$Port/"
}

try {
    Write-Host "=== 企业级多租户 RAG · 一键启动 ===" -ForegroundColor Green
    Write-Host "项目目录：$root"

    # ---------- 1. 配置文件 ----------
    Write-Step "[1/5] 检查配置文件"
    if (-not (Test-Path $envFile)) {
        if (-not (Test-Path $envExample)) {
            Fail "未找到 .env 或 .env.example，请先准备环境变量文件。"
        }
        Copy-Item $envExample $envFile
        Fail "未找到 .env，已从 .env.example 复制。请填写 LLM_API_KEY 等配置后重新运行。"
    }
    Write-Host ".env 已就绪"

    # ---------- 2. 虚拟环境 ----------
    Write-Step "[2/5] 检查 Python 虚拟环境"
    if (-not (Test-Path $python)) {
        Write-Host "未找到 .venv，正在创建并安装依赖（首次运行可能需要几分钟）…"
        $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($pyLauncher) {
            & $pyLauncher.Source -3 -m venv $venvDir
        } else {
            $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
            if (-not $pythonCmd) {
                Fail "未找到 Python，请先安装 Python 3.12+ 并加入 PATH。"
            }
            & $pythonCmd.Source -m venv $venvDir
        }

        if (-not (Test-Path $python)) {
            Fail "虚拟环境创建失败，请确认 Python 已正确安装。"
        }

        & $python -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { Fail "pip 升级失败，请检查网络或代理设置。" }

        & $python -m pip install -r (Join-Path $root "requirements.txt")
        if ($LASTEXITCODE -ne 0) { Fail "依赖安装失败，请检查网络后重试。" }
    } else {
        Write-Host "虚拟环境已就绪：$python"
    }

    # ---------- 3. Qdrant ----------
    if ($SkipQdrant) {
        Write-Step "[3/5] 跳过 Qdrant（-SkipQdrant）"
    } else {
        Write-Step "[3/5] 启动本地 Qdrant"
        if (-not (Test-Path $qdrantScript)) {
            Fail "未找到 scripts\qdrant.ps1"
        }
        & $qdrantScript start
        if (-not $?) {
            Fail "Qdrant 启动失败，请查看 tools\qdrant\qdrant.err.log"
        }
    }

    # ---------- 4. FastAPI ----------
    Write-Step "[4/5] 检查 FastAPI 服务"
    $alreadyRunning = Test-ApiReady

    if ($alreadyRunning -and (-not $Restart)) {
        Write-Host "服务已在运行（http://127.0.0.1:$Port/），直接打开控制台。"
        Write-Host "如需让代码改动生效，请使用：start.bat -Restart" -ForegroundColor DarkGray
        Open-Console
        Write-Host ""
        Write-Host "完成。" -ForegroundColor Green
        exit 0
    }

    if (-not (Test-Path $restartScript)) {
        Fail "未找到 scripts\restart.ps1"
    }

    if ($Restart) {
        Write-Host "按要求重启 FastAPI…"
    } else {
        Write-Host "FastAPI 未运行，开始启动…"
    }

    & $restartScript -SkipQdrant -Port $Port -TimeoutSeconds 120
    if (-not $?) {
        Fail "FastAPI 启动失败，请查看 tools\uvicorn.err.log"
    }

    # ---------- 5. 打开控制台 ----------
    Write-Step "[5/5] 打开控制台"
    Open-Console

    Write-Host ""
    Write-Host "全部服务已就绪。" -ForegroundColor Green
    Write-Host "  控制台   : http://127.0.0.1:$Port/"
    Write-Host "  健康检查 : http://127.0.0.1:$Port/health"
    Write-Host "  API 文档（仅开发和测试） http://127.0.0.1:$Port/docs"
    Write-Host "  运行日志 : tools\uvicorn.out.log / tools\uvicorn.err.log"
    Write-Host "服务在后台运行，关闭本窗口不会停止服务。" -ForegroundColor DarkGray
} catch {
    Write-Host ""
    Write-Host "启动失败：$($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
