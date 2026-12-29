<#
.SYNOPSIS
    一键重启本项目全部本地服务（Qdrant + FastAPI），让代码改动立即生效。

.DESCRIPTION
    执行流程：
    1. 停止当前 uvicorn（优先按 8000 端口定位，其次参考 tools/uvicorn.pid）；
    2. 重启本地 Qdrant（数据目录 tools/qdrant/storage 保持不变）；
    3. 使用最新代码启动 uvicorn，自动设置 NO_PROXY，日志与 pid 写入 tools/；
    4. 轮询 /health，等待 agent_ready=true 后输出访问地址。

.PARAMETER SkipQdrant
    只重启 FastAPI，不重启 Qdrant。Qdrant 无代码改动时可用它加快重启。

.PARAMETER Port
    FastAPI 监听端口，默认 8000。

.PARAMETER TimeoutSeconds
    等待服务就绪的超时时间（秒），默认 60。

.EXAMPLE
    .\scripts\restart.ps1

.EXAMPLE
    .\scripts\restart.ps1 -SkipQdrant
#>
param(
    [switch]$SkipQdrant,
    [ValidateRange(1, 65535)]
    [int]$Port = 8000,
    [ValidateRange(10, 600)]
    [int]$TimeoutSeconds = 60
)

$root = Split-Path -Parent $PSScriptRoot
$toolsDir = Join-Path $root "tools"
$pidFile = Join-Path $toolsDir "uvicorn.pid"
$outLog = Join-Path $toolsDir "uvicorn.out.log"
$errLog = Join-Path $toolsDir "uvicorn.err.log"
$python = Join-Path $root ".venv\Scripts\python.exe"
$venvPythonDir = Split-Path -Parent $python
$qdrantScript = Join-Path $PSScriptRoot "qdrant.ps1"

Set-Location $root
$env:NO_PROXY = "127.0.0.1,localhost,::1"
$env:no_proxy = $env:NO_PROXY

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host ">>> $Message" -ForegroundColor Cyan
}

function Get-ListeningProcessIds {
    # 返回监听指定端口的进程 ID；Get-NetTCPConnection 不可用时退回 netstat。
    $ids = @()

    try {
        $connections = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop
        foreach ($connection in $connections) {
            if ($connection.OwningProcess) {
                $ids += [int]$connection.OwningProcess
            }
        }
    } catch {
        $lines = netstat -ano | Select-String -Pattern ":$Port\s"
        foreach ($line in $lines) {
            $text = $line.ToString().Trim()
            if ($text -match "LISTENING") {
                $fields = $text -split "\s+"
                if ($fields.Length -ge 5) {
                    $ids += [int]$fields[-1]
                }
            }
        }
    }

    return $ids | Sort-Object -Unique
}

function Test-PortInUse {
    return ((Get-ListeningProcessIds).Count -gt 0)
}

function Test-TcpPortListening {
    param([int]$TargetPort)

    try {
        $connections = @(Get-NetTCPConnection -LocalPort $TargetPort -State Listen -ErrorAction Stop)
        return ($connections.Count -gt 0)
    } catch {
        return $false
    }
}

function Show-ServerLogTail {
    if (Test-Path $errLog) {
        Write-Host "--- tools\uvicorn.err.log（最后 25 行）---" -ForegroundColor DarkGray
        Get-Content $errLog -Tail 25 -Encoding UTF8
    }
    if (Test-Path $outLog) {
        Write-Host "--- tools\uvicorn.out.log（最后 10 行）---" -ForegroundColor DarkGray
        Get-Content $outLog -Tail 10 -Encoding UTF8
    }
}

function Get-ProcessCommandLine {
    param([int]$ProcessId)

    try {
        return [string](Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction Stop).CommandLine
    } catch {
        # 权限不足或进程已退出
        return ""
    }
}

function Test-ProjectProcess {
    # 判断进程是否由本项目启动。
    # Windows 下 .venv\Scripts\python.exe 只是一个启动器，它会再拉起 uv 管理的
    # 真实解释器；监听端口的是子进程，父进程的命令行里同样带 uvicorn 参数。
    param(
        [int]$ProcessId,
        [int[]]$ListeningIds
    )

    $process = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if (-not $process -or $process.ProcessName -notmatch "python") {
        return $false
    }

    # 正在监听本端口的 python 进程就是服务本体
    if ($ListeningIds -contains $ProcessId) {
        return $true
    }

    # 解释器路径位于本项目 .venv 内（包括 venv 启动器）
    $exePath = ""
    try {
        $exePath = [string]$process.Path
    } catch {
        # 进程已退出或无权读取
    }
    if ($exePath -and $exePath.StartsWith($venvPythonDir, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }

    # 命令行兜底：包含 uvicorn 且加载 app.main
    $cmdLine = Get-ProcessCommandLine -ProcessId $ProcessId
    if ($cmdLine -match "uvicorn" -and $cmdLine -match "app\.main") {
        return $true
    }

    return $false
}

function Stop-ExistingServer {
    # 停止当前占用端口的 uvicorn；只结束可确认属于本项目的进程。
    if (-not (Test-Path $toolsDir)) {
        New-Item -ItemType Directory -Force $toolsDir | Out-Null
    }

    $listeningIds = @(Get-ListeningProcessIds)
    $candidates = @()
    $candidates += $listeningIds

    if (Test-Path $pidFile) {
        $rawPid = Get-Content $pidFile -Raw -ErrorAction SilentlyContinue
        if ($rawPid) {
            $rawPid = $rawPid.Trim()
            if ($rawPid -match "^\d+$") {
                $candidates += [int]$rawPid
            }
        }
    }

    # venv 启动器的子进程才是真正监听端口的解释器；端口检测不可用时
    # 仍能通过父子关系找到它。
    foreach ($candidateId in @($candidates)) {
        try {
            $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $candidateId" -ErrorAction Stop
            foreach ($child in $children) {
                if ($child.Name -match "python") {
                    $candidates += [int]$child.ProcessId
                }
            }
        } catch {
            # 权限不足或进程已退出
        }
    }

    $candidates = @($candidates | Sort-Object -Unique)

    if ($candidates.Count -eq 0) {
        Write-Host "未发现运行中的 uvicorn（端口 $Port 空闲）"
        return
    }

    $stoppedCount = 0
    foreach ($processId in $candidates) {
        $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
        if (-not $process) {
            continue
        }

        if (Test-ProjectProcess -ProcessId $processId -ListeningIds $listeningIds) {
            Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
            $stoppedCount++
            Write-Host "已停止进程 $processId（$($process.ProcessName)）"
        } elseif ($listeningIds -contains $processId) {
            # 端口被外部程序占用，不能误杀，后面等待端口释放时会报错
            Write-Warning "端口 $Port 被非本项目进程 $processId（$($process.ProcessName)）占用，未结束它"
        } else {
            # pid 文件可能是上一次异常退出留下的无效记录
            Write-Host "pid 文件中的进程 $processId 已退出或不属于本项目，已忽略"
        }
    }

    if ($stoppedCount -eq 0 -and $listeningIds.Count -eq 0) {
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    }

    for ($i = 0; $i -lt 40; $i++) {
        if (-not (Test-PortInUse)) {
            return
        }
        Start-Sleep -Milliseconds 250
    }

    throw "端口 $Port 仍被占用，请手动结束占用进程后重试"
}

function Restart-Qdrant {
    if (-not (Test-Path $qdrantScript)) {
        throw "未找到 scripts\qdrant.ps1"
    }

    Write-Output "停止 Qdrant…"
    & $qdrantScript stop

    # 等待 6333 端口释放，避免新进程因端口仍被占用而启动失败
    for ($i = 0; $i -lt 40; $i++) {
        if (-not (Test-TcpPortListening -TargetPort 6333)) {
            break
        }
        Start-Sleep -Milliseconds 250
    }

    Write-Output "启动 Qdrant…"
    & $qdrantScript start
    $started = $?

    if (-not $started) {
        throw "Qdrant 启动失败，请查看 tools\qdrant\qdrant.err.log"
    }
}

function Start-ApiServer {
    if (-not (Test-Path $python)) {
        throw "未找到虚拟环境解释器：$python。请先按 README 3.2 安装依赖"
    }

    if (Test-Path $pidFile) {
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    }

    Write-Host "使用解释器：$python"
    $arguments = @(
        "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1",
        "--port", "$Port"
    )

    $process = Start-Process `
        -FilePath $python `
        -ArgumentList $arguments `
        -WorkingDirectory $root `
        -WindowStyle Hidden `
        -RedirectStandardOutput $outLog `
        -RedirectStandardError $errLog `
        -PassThru

    # 这里记录的是 venv 启动器 PID；服务就绪后会改写为真实监听进程的 PID
    [System.IO.File]::WriteAllText($pidFile, [string]$process.Id)
    Write-Host "已启动 uvicorn（启动器 pid=$($process.Id)）"
    return $process
}

function Wait-ApiReady {
    param($Process)

    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $lastError = "尚未收到 /health 响应"
    $launcherExitedAt = $null

    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            if ($null -eq $launcherExitedAt) {
                $launcherExitedAt = Get-Date
            }
            # venv 启动器可能先拉起真实解释器再自己退出，
            # 因此不能立刻判定失败；给它 15 秒完成端口绑定。
            if (
                ((Get-Date) - $launcherExitedAt).TotalSeconds -ge 15 -and
                -not (Test-PortInUse)
            ) {
                Write-Host "uvicorn 启动器已退出，且端口 $Port 仍未被监听（exit code=$($Process.ExitCode)）" -ForegroundColor Red
                Show-ServerLogTail
                return $false
            }
        }

        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($health.agent_ready) {
                # 把 pid 文件改成真正监听端口的进程，下一次重启无需再猜启动器
                $listeningIds = @(Get-ListeningProcessIds)
                if ($listeningIds.Count -gt 0) {
                    [System.IO.File]::WriteAllText($pidFile, [string]$listeningIds[0])
                    Write-Host "服务就绪：agent_ready=true（监听进程 pid=$($listeningIds[0])）"
                } else {
                    Write-Host "服务就绪：agent_ready=true"
                }
                return $true
            }
            $lastError = "health 已响应，但 agent_ready=false（Qdrant 或模型尚未就绪）"
        } catch {
            $lastError = $_.Exception.Message
        }

        Start-Sleep -Milliseconds 700
    }

    Write-Host "等待服务就绪超时（$TimeoutSeconds 秒）：$lastError" -ForegroundColor Red
    Show-ServerLogTail
    return $false
}

try {
    Write-Host "=== 重启全部本地服务 ===" -ForegroundColor Green
    Write-Output "项目目录：$root"

    Write-Step "[1/4] 停止现有 uvicorn"
    Stop-ExistingServer

    if ($SkipQdrant) {
        Write-Step "[2/4] 跳过 Qdrant 重启（-SkipQdrant）"
    } else {
        Write-Step "[2/4] 重启 Qdrant"
        Restart-Qdrant
    }

    Write-Step "[3/4] 启动 uvicorn"
    $serverProcess = Start-ApiServer

    Write-Step "[4/4] 等待服务就绪"
    if (-not (Wait-ApiReady -Process $serverProcess)) {
        exit 1
    }

    Write-Host ""
    Write-Host "全部服务已重启，代码改动已生效。" -ForegroundColor Green
    Write-Output "  控制台   : http://127.0.0.1:$Port/"
    Write-Output "  健康检查 : http://127.0.0.1:$Port/health"
    Write-Output "  API 文档（仅开发和测试） http://127.0.0.1:$Port/docs"
    Write-Output "  SSE 调试（仅开发和测试） http://127.0.0.1:$Port/demo"
    Write-Output "  运行日志 : tools\uvicorn.out.log / tools\uvicorn.err.log"
    Write-Output "  进程号   : tools\uvicorn.pid"
} catch {
    Write-Host ""
    Write-Host "重启失败：$($_.Exception.Message)" -ForegroundColor Red
    Show-ServerLogTail
    exit 1
}
