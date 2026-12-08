# Shared code for the final-run queues (queue_ethan.ps1, queue_aiden.ps1).
#
# A queue trains its runs one after another with the curriculum driver and
# evaluates each seed as soon as it finishes, so no run waits for a person.
# It only reads and starts things; it never deletes anything.
#
#   - A run whose manifest says "done" is not trained again, and a seed that
#     already has its maps.csv is not evaluated again, so the same script can
#     be started again after a crash or a reboot and carries on where it was.
#     (The driver restarts the stage that was cut short from that stage's
#     start, and moves the half-finished folder aside.)
#   - A run that fails is tried again (3 tries in all), then the queue moves
#     on to the next run and says so in the log.
#   - To stop after the current run: create the file
#     outputs\final-queue\STOP_<pc>.
#   - To drop a run that has not started: put its id (one per line) in
#     outputs\final-queue\skip_<pc>.txt.
#
# The scripts sit in the repo root. Everything they write (the queue log, one
# log per run, the STOP and skip files) is in outputs\final-queue\, which Git
# ignores, so a running queue never makes the working tree dirty.
#
# configs/curriculum/README.md has the run list and the day-to-day steps.
#
# Windows PowerShell 5.1. Plain ASCII only.

Set-StrictMode -Version 2

$script:Repo = $PSScriptRoot
$script:QueueDir = Join-Path $script:Repo 'outputs\final-queue'
$script:MaxAttempts = 3
$script:RetryWaitSeconds = 60
if ($env:HEIST_QUEUE_RETRY_WAIT) { $script:RetryWaitSeconds = [int]$env:HEIST_QUEUE_RETRY_WAIT }  # for testing

function New-HeistRun {
    # One run: a curriculum file (its name without .yaml, which is also the
    # curriculum's name), an algorithm and a seed. Hours is the estimate used
    # for the finish times in the plan.
    param(
        [string]$Id,
        [string]$Algorithm,
        [string]$Config,
        [int]$Seed,
        [double]$Hours
    )
    [pscustomobject]@{
        Id = $Id; Algorithm = $Algorithm; Config = $Config; Seed = $Seed; Hours = $Hours
    }
}

function Get-RunPaths {
    param($Run)
    $seedDir = "outputs\curriculum\$($Run.Config)\$($Run.Algorithm)\seed$($Run.Seed)"
    $evalDir = "outputs\eval\$($Run.Config)\$($Run.Algorithm)\seed$($Run.Seed)"
    [pscustomobject]@{
        ConfigFile = "configs/curriculum/$($Run.Config).yaml"
        SeedDir    = $seedDir
        Manifest   = "$seedDir\manifest.json"
        EvalDir    = $evalDir
        Episodes   = "$evalDir\episodes.csv"
        Maps       = "$evalDir\maps.csv"
        Label      = "$($Run.Config) / $($Run.Algorithm) / seed $($Run.Seed)"
    }
}

function Get-RunState {
    # What the seed's manifest says. Reads files only, so it is safe to call
    # while that seed is training.
    param($Run)
    $paths = Get-RunPaths $Run
    $state = [pscustomobject]@{
        Status = 'not started'; Stages = 0; StageCount = 0; Steps = 0.0
        TotalSteps = 0.0; LastFolder = $null; LastStage = $null
        Passed = ''; Evaluated = (Test-Path $paths.Maps)
    }
    if (-not (Test-Path $paths.Manifest)) { return $state }
    try {
        $manifest = Get-Content -Raw -Path $paths.Manifest | ConvertFrom-Json
    } catch {
        $state.Status = 'manifest unreadable'
        return $state
    }
    $state.Status = [string]$manifest.status
    if ($state.Status -eq 'running') { $state.Status = 'unfinished' }  # training now, or cut short
    $state.TotalSteps = [double]$manifest.config.total_steps
    $state.StageCount = @($manifest.config.stages).Count
    $marks = @()
    foreach ($entry in @($manifest.stages)) {
        $state.Stages += 1
        $state.Steps += [double]$entry.steps_used
        $state.LastFolder = [string]$entry.folder
        $state.LastStage = [string]$entry.stage
        if ($entry.passed -eq $true) { $marks += 'P' }
        elseif ($entry.passed -eq $false) { $marks += 'f' }
        else { $marks += '-' }
    }
    $state.Passed = ($marks -join '')
    if ($state.Status -ne 'done') {
        # Add the steps of the stage that is training now, from its log.
        $next = $state.Stages + 1
        $logs = @(Get-ChildItem -Path $paths.SeedDir -Filter "${next}_*" -Directory -ErrorAction SilentlyContinue |
            ForEach-Object { Join-Path $_.FullName 'run.log' } | Where-Object { Test-Path $_ })
        foreach ($log in $logs) {
            try {
                $tail = Get-Content -Path $log -Tail 40 -ErrorAction Stop
                $hits = @($tail | Select-String -Pattern 'Environment timesteps (\d+)')
                if ($hits.Count -gt 0) {
                    $state.Steps += [double]$hits[-1].Matches[0].Groups[1].Value
                    break
                }
            } catch { }
        }
    }
    return $state
}

function Get-EvalWin {
    # Mean win rate over the evaluation maps other than baseline, or $null.
    param($Run)
    $paths = Get-RunPaths $Run
    if (-not (Test-Path $paths.Maps)) { return $null }
    try {
        $rows = @(Import-Csv -Path $paths.Maps | Where-Object { $_.map -ne 'baseline' })
        if ($rows.Count -eq 0) { return $null }
        $sum = 0.0
        foreach ($row in $rows) { $sum += [double]$row.mean_win }
        return $sum / $rows.Count
    } catch { return $null }
}

function Get-SkipIds {
    param([string]$Pc)
    $file = Join-Path $script:QueueDir "skip_$Pc.txt"
    if (-not (Test-Path $file)) { return @() }
    return @(Get-Content -Path $file | ForEach-Object { $_.Trim() } |
        Where-Object { $_ -ne '' -and -not $_.StartsWith('#') })
}

function Show-HeistQueue {
    # Print the queue: each run's state and when it should finish, counting
    # from $StartAt (default: now). Reads files only.
    param([string]$Pc, $Runs, [datetime]$StartAt = (Get-Date))
    Set-Location $script:Repo
    $skip = Get-SkipIds $Pc
    $clock = $StartAt
    $rows = @()
    foreach ($run in $Runs) {
        $paths = Get-RunPaths $run
        $state = Get-RunState $run
        $note = ''
        $finish = ''
        if ($skip -contains $run.Id) {
            $note = 'skipped (skip file)'
        } elseif (-not (Test-Path $paths.ConfigFile)) {
            $note = 'CONFIG FILE MISSING: will be skipped'
        } elseif ($state.Status -eq 'done') {
            $win = Get-EvalWin $run
            if ($null -ne $win) { $note = ('eval win {0:P1}' -f $win) }
            else { $note = 'trained, evaluation still to do' }
            $finish = 'done'
        } else {
            $left = 1.0
            if ($state.TotalSteps -gt 0) {
                $left = [math]::Max(0.0, 1.0 - $state.Steps / $state.TotalSteps)
            }
            $clock = $clock.AddHours($run.Hours * $left)
            $finish = $clock.ToString('ddd HH:mm')
        }
        $stages = ''
        if ($state.Stages -gt 0) { $stages = "$($state.Stages)/$($state.StageCount) $($state.Passed)" }
        $rows += [pscustomobject]@{
            Id = $run.Id; Run = $paths.Label; Status = $state.Status
            Stages = $stages; 'Steps(M)' = ('{0:N1}' -f ($state.Steps / 1e6))
            Finish = $finish; Note = $note
        }
    }
    Write-Host ""
    Write-Host "Queue for ${Pc}: finish times count from $($StartAt.ToString('ddd MMM d HH:mm'))"
    Write-Host "Stages column: stages finished, then one mark each (P gate passed, f gate failed, - no gate)."
    ($rows | Format-Table -AutoSize | Out-String -Width 220).TrimEnd() | Write-Host
    Write-Host ""
}

function Write-QueueLog {
    param([string]$Message)
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    Write-Host $line
    Add-Content -Path $script:QueueLog -Value $line -Encoding utf8
}

function Get-PythonCommand {
    if ($env:HEIST_QUEUE_PYTHON) { return $env:HEIST_QUEUE_PYTHON }
    if (Test-Path '.venv\Scripts\python.exe') { return '.venv\Scripts\python.exe' }
    return 'python'
}

function Get-TrainingProcesses {
    # Training already running on this PC (the driver or the codebase's run.py).
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.CommandLine -like '*heist_env.curriculum*' -or $_.CommandLine -like '*marlbase/run.py*' -or
            $_.CommandLine -like '*marlbase\run.py*'
        })
}

function Invoke-Logged {
    # Run one command line through cmd.exe with everything it prints appended
    # to a log file. Returns the exit code.
    param([string]$CommandLine, [string]$LogFile)
    Add-Content -Path $LogFile -Value "===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $CommandLine" -Encoding ascii
    & cmd.exe /d /s /c "$CommandLine >> `"$LogFile`" 2>&1"
    return $LASTEXITCODE
}

function Set-KeepAwake {
    # Stop Windows from going to sleep while the queue runs (the screen may
    # still turn off). Undone when the script ends.
    param([bool]$On)
    try {
        if (-not ('HeistQueue.Power' -as [type])) {
            Add-Type -Namespace HeistQueue -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
        }
        if ($On) { [void][HeistQueue.Power]::SetThreadExecutionState([uint32]2147483649) }  # CONTINUOUS | SYSTEM_REQUIRED
        else { [void][HeistQueue.Power]::SetThreadExecutionState([uint32]2147483648) }      # CONTINUOUS
    } catch {
        Write-QueueLog "WARNING: could not set keep-awake ($($_.Exception.Message)). Check the PC's sleep setting."
    }
}

function Write-StageSummary {
    param($Run)
    $paths = Get-RunPaths $Run
    try {
        $manifest = Get-Content -Raw -Path $paths.Manifest | ConvertFrom-Json
        $index = 0
        foreach ($entry in @($manifest.stages)) {
            $index += 1
            $win = ''
            if ($null -ne $entry.means) {
                $value = $entry.means.'heist/win'
                if ($null -ne $value) { $win = (' win {0:P1}' -f [double]$value) }
            }
            $passed = 'no gate'
            if ($entry.passed -eq $true) { $passed = 'gate passed' }
            elseif ($entry.passed -eq $false) { $passed = 'gate FAILED' }
            Write-QueueLog ("    {0}_{1}: {2:N1}M steps, {3}{4}" -f $index, $entry.stage, ($entry.steps_used / 1e6), $passed, $win)
        }
    } catch {
        Write-QueueLog "    (could not read $($paths.Manifest))"
    }
}

function Start-HeistQueue {
    param([string]$Pc, $Runs, [switch]$Force)

    Set-Location $script:Repo
    $logDir = 'outputs\final-queue\logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $script:QueueLog = Join-Path $script:QueueDir "queue_$Pc.log"
    $stopFile = Join-Path $script:QueueDir "STOP_$Pc"
    $python = Get-PythonCommand
    $env:PYTHONUNBUFFERED = '1'

    Write-QueueLog "===== queue for $Pc starting: $(@($Runs).Count) runs, repo $($script:Repo)"

    # --- checks before anything trains ---
    $busy = @(Get-TrainingProcesses)
    if ($busy.Count -gt 0 -and -not $Force) {
        Write-QueueLog "STOPPED: training is already running on this PC (process $(($busy | ForEach-Object { $_.ProcessId }) -join ', ')). Two runs at once run out of Windows paging file. Wait for it, or pass -Force."
        return
    }
    if (Test-Path $stopFile) {
        Write-QueueLog "STOPPED: $stopFile exists. Delete it to start the queue."
        return
    }
    $commit = (& git rev-parse --short HEAD 2>$null)
    $branch = (& git rev-parse --abbrev-ref HEAD 2>$null)
    $dirty = @(& git status --porcelain 2>$null)
    Write-QueueLog "git: branch $branch, commit $commit (both PCs must show the same commit)"
    if ($dirty.Count -gt 0) {
        Write-QueueLog "WARNING: the working tree has $($dirty.Count) uncommitted change(s); every manifest will record dirty: true."
    }
    $version = (& cmd.exe /d /s /c "`"$python`" --version 2>&1")
    Write-QueueLog "python: $python ($version)"
    if ($LASTEXITCODE -ne 0) {
        Write-QueueLog "STOPPED: could not run python. Set HEIST_QUEUE_PYTHON to the interpreter to use."
        return
    }
    try {
        $drive = Get-PSDrive -Name ((Get-Item $script:Repo).PSDrive.Name)
        $freeGb = [math]::Round($drive.Free / 1GB, 1)
        Write-QueueLog "disk: $freeGb GB free"
        if ($freeGb -lt 20) { Write-QueueLog "WARNING: under 20 GB free." }
    } catch { }
    if (-not (Test-Path 'configs/eval/final.yaml')) {
        Write-QueueLog "STOPPED: configs/eval/final.yaml is missing (wrong branch?)."
        return
    }

    Set-KeepAwake $true
    $failed = @()
    try {
        foreach ($run in $Runs) {
            $paths = Get-RunPaths $run
            if (Test-Path $stopFile) {
                Write-QueueLog "STOP file found: stopping before $($run.Id). Delete $stopFile and start the script again to carry on."
                break
            }
            if ((Get-SkipIds $Pc) -contains $run.Id) {
                Write-QueueLog "$($run.Id) [$($paths.Label)]: skipped (listed in skip_$Pc.txt)"
                continue
            }
            if (-not (Test-Path $paths.ConfigFile)) {
                Write-QueueLog "$($run.Id) [$($paths.Label)]: SKIPPED, $($paths.ConfigFile) does not exist"
                continue
            }

            # --- train ---
            $runLog = Join-Path $logDir "$($run.Id)_$($run.Config)_$($run.Algorithm)_seed$($run.Seed).log"
            $state = Get-RunState $run
            if ($state.Status -eq 'done') {
                Write-QueueLog "$($run.Id) [$($paths.Label)]: already trained"
            } else {
                $train = "`"$python`" -m heist_env.curriculum --algorithm $($run.Algorithm) --config $($paths.ConfigFile) --seeds $($run.Seed)"
                $started = Get-Date
                $attempt = 0
                while ($true) {
                    $attempt += 1
                    Write-QueueLog "$($run.Id) [$($paths.Label)]: training, try $attempt of $($script:MaxAttempts) (was: $($state.Status), $($state.Stages) stage(s) finished). Log: $runLog"
                    $code = Invoke-Logged $train $runLog
                    $state = Get-RunState $run
                    if ($code -eq 0 -and $state.Status -eq 'done') { break }
                    Write-QueueLog "$($run.Id): the driver ended with exit code $code and manifest status '$($state.Status)'. Last lines of its log:"
                    Get-Content -Path $runLog -Tail 8 -ErrorAction SilentlyContinue | ForEach-Object { Write-QueueLog "      | $_" }
                    if ($code -eq 0 -or $attempt -ge $script:MaxAttempts) { break }
                    Start-Sleep -Seconds $script:RetryWaitSeconds
                }
                $hours = ((Get-Date) - $started).TotalHours
                if ($state.Status -ne 'done') {
                    Write-QueueLog "$($run.Id) [$($paths.Label)]: NOT FINISHED after $attempt try(s), $('{0:N2}' -f $hours) h. Moving on to the next run."
                    $failed += $run.Id
                    continue
                }
                Write-QueueLog "$($run.Id) [$($paths.Label)]: trained in $('{0:N2}' -f $hours) h"
            }
            Write-StageSummary $run

            # --- evaluate the last stage ---
            if (Test-Path $paths.Maps) {
                Write-QueueLog "$($run.Id): already evaluated ($($paths.Maps))"
            } elseif ($state.LastStage -ne 'full' -or -not $state.LastFolder) {
                Write-QueueLog "$($run.Id): NOT EVALUATED, the manifest's last stage is '$($state.LastStage)', not 'full'"
                $failed += "$($run.Id) (eval)"
                continue
            } else {
                New-Item -ItemType Directory -Force -Path $paths.EvalDir | Out-Null
                $evaluate = "`"$python`" -m heist_env.evaluate $($state.LastFolder) --config configs/eval/final.yaml --out $($paths.Episodes -replace '\\', '/') --summary $($paths.Maps -replace '\\', '/')"
                $started = Get-Date
                $code = Invoke-Logged $evaluate $runLog
                if ($code -ne 0 -or -not (Test-Path $paths.Maps)) {
                    Write-QueueLog "$($run.Id): EVALUATION FAILED (exit code $code). The training is kept; start the script again to retry the evaluation. Last lines of its log:"
                    Get-Content -Path $runLog -Tail 8 -ErrorAction SilentlyContinue | ForEach-Object { Write-QueueLog "      | $_" }
                    $failed += "$($run.Id) (eval)"
                    continue
                }
                Write-QueueLog "$($run.Id): evaluated in $('{0:N1}' -f ((Get-Date) - $started).TotalMinutes) min -> $($paths.Maps)"
            }
            $win = Get-EvalWin $run
            if ($null -ne $win) { Write-QueueLog ("$($run.Id): mean win over the evaluation maps (baseline left out): {0:P1}" -f $win) }
        }
    } finally {
        Set-KeepAwake $false
    }

    if ($failed.Count -gt 0) { Write-QueueLog "===== queue for $Pc ended. NOT finished: $($failed -join ', ')" }
    else { Write-QueueLog "===== queue for $Pc ended. Nothing failed." }
    Show-HeistQueue -Pc $Pc -Runs $Runs
}
