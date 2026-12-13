param([switch]$Install)

$ErrorActionPreference = 'Stop'
$repoPath = 'C:\work\embedder-training-v2'
$taskName = 'SPLADE-5070-Followup-Keep-WSL'
$statePath = Join-Path $repoPath 'logs\mlm-followup-20261111-state.json'
$eventPath = Join-Path $repoPath 'logs\mlm-followup-20261111-windows-keeper.jsonl'

function Write-KeeperEvent([string]$Kind, [object]$Details) {
    [PSCustomObject]@{ time = (Get-Date).ToString('o'); event = $Kind; details = $Details } |
        ConvertTo-Json -Compress -Depth 4 | Add-Content -LiteralPath $eventPath -Encoding UTF8
}

if ($Install) {
    $actionArgs = '-NoProfile -NonInteractive -WindowStyle Hidden -File "' + $PSCommandPath + '"'
    $action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument $actionArgs -WorkingDirectory $repoPath
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $identity
    $settings = New-ScheduledTaskSettingsSet -Hidden -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Trigger $trigger -Settings $settings -Description 'Keep the authorized SPLADE follow-up queue alive independently of the chat process; stops after completion.' -Force | Out-Null
    Write-KeeperEvent 'installed' @{ task = $taskName; user = $identity }
    Start-ScheduledTask -TaskName $taskName
    Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
    return
}

Write-KeeperEvent 'started' @{ pid = $PID; windows_boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('o') }
while ($true) {
    if (Test-Path -LiteralPath $statePath) {
        try {
            $currentState = Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json
            if ($currentState.status -eq 'completed') {
                Write-KeeperEvent 'completed' @{ state = $currentState.status }
                Disable-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue | Out-Null
                break
            }
        } catch {
            Write-KeeperEvent 'state_read_failed' $_.Exception.Message
        }
    }
    Write-KeeperEvent 'launch_wsl_holder' @{ distribution = 'Ubuntu' }
    & "$env:SystemRoot\System32\wsl.exe" -d Ubuntu --exec /usr/bin/python3 /mnt/c/work/embedder-training-v2/experiments/polish-splade-2026-10/queues/queue_5070_followup.py --hold-wsl
    $holderExitCode = $LASTEXITCODE
    Write-KeeperEvent 'wsl_holder_exited' @{ exit_code = $holderExitCode }
    Start-Sleep -Seconds 15
}
