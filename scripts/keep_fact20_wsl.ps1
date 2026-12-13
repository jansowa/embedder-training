param([switch]$Install)
$ErrorActionPreference='Stop'
$taskRepo='C:\work\embedder-training-v2'
$taskName='SPLADE-Fact20-20261128'
$taskState=Join-Path $taskRepo 'logs\fact20-20261128-state.json'
$taskEvents=Join-Path $taskRepo 'logs\fact20-windows-keeper.jsonl'
function Write-TaskEvent([string]$Kind,[object]$Details) {
    [pscustomobject]@{time=(Get-Date).ToString('o');event=$Kind;details=$Details} |
        ConvertTo-Json -Compress -Depth 4 | Add-Content -LiteralPath $taskEvents -Encoding UTF8
}
if($Install) {
    $taskAction=New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument '-NoProfile -NonInteractive -WindowStyle Hidden -File "C:\work\embedder-training-v2\scripts\keep_fact20_wsl.ps1"' -WorkingDirectory $taskRepo
    $taskIdentity=[Security.Principal.WindowsIdentity]::GetCurrent().Name
    $taskPrincipal=New-ScheduledTaskPrincipal -UserId $taskIdentity -LogonType Interactive -RunLevel Limited
    $taskSettings=New-ScheduledTaskSettingsSet -Hidden -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    Register-ScheduledTask -TaskName $taskName -Action $taskAction -Principal $taskPrincipal -Settings $taskSettings -Trigger (New-ScheduledTaskTrigger -AtLogOn -User $taskIdentity) -Description 'Run authorized fact20 evaluation independently of the chat and resume after unexpected WSL termination.' -Force | Out-Null
    Start-ScheduledTask -TaskName $taskName
    Get-ScheduledTask -TaskName $taskName | Select-Object TaskName,State | ConvertTo-Json
    exit
}
Write-TaskEvent 'keeper_started' @{pid=$PID}
while($true) {
    if(Test-Path -LiteralPath $taskState) {
        $taskCurrent=Get-Content -LiteralPath $taskState -Raw | ConvertFrom-Json
        if($taskCurrent.status -in @('complete','failed','waiting_disk','paused')) {
            Write-TaskEvent 'stopped_for_state' @{status=$taskCurrent.status}
            break
        }
    }
    Write-TaskEvent 'launch' @{}
    $taskStamp=Get-Date -Format 'yyyyMMdd-HHmmss'
    $taskChild=Start-Process -FilePath "$env:SystemRoot\System32\wsl.exe" -ArgumentList '-d Ubuntu --exec /mnt/c/work/embedder-training-v2/.venv/bin/python -u /mnt/c/work/embedder-training-v2/experiments/polish-splade-2026-10/queues/queue_5070_fact20.py' -WorkingDirectory $taskRepo -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput "$taskRepo\logs\fact20-keeper-$taskStamp.stdout.log" -RedirectStandardError "$taskRepo\logs\fact20-keeper-$taskStamp.stderr.log"
    Write-TaskEvent 'wsl_exit' @{code=$taskChild.ExitCode}
    Start-Sleep -Seconds 15
}
