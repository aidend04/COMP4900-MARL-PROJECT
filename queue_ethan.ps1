# The final-run queue for Ethan's PC (11 runs, about 94 hours, then 3 IPPO
# runs, about 25 hours more).
#
# Start it from the repo root, in a PowerShell window that stays open:
#
#     powershell -ExecutionPolicy Bypass -File queue_ethan.ps1
#
# See the plan and finish times without running anything:
#
#     powershell -ExecutionPolicy Bypass -File queue_ethan.ps1 -List
#     powershell -ExecutionPolicy Bypass -File queue_ethan.ps1 -List -StartAt "2026-11-24 22:00"
#
# -List is also the check-in command: it only reads manifests and logs, so it
# is safe in a second window while the queue trains.
#
# Stop after the current run: create outputs\final-queue\STOP_ethan.
# Drop a run that has not started: put its id (E01 ...) in
# outputs\final-queue\skip_ethan.txt, one per line.
# After a crash or reboot: start the same command again.
param(
    [switch]$List,
    [string]$StartAt,
    [switch]$Force
)

. (Join-Path $PSScriptRoot 'queue_common.ps1')

# Hours per seed: MAPPO runs 150M steps at about 18-20M steps an hour here.
$mappo = 8.5

$runs = @(
    # Main result first: seed 1 is the first run ever made with final.yaml.
    (New-HeistRun 'E01' 'heist_mappo' 'final' 1 $mappo),
    (New-HeistRun 'E02' 'heist_mappo' 'final' 2 $mappo),
    (New-HeistRun 'E03' 'heist_mappo' 'final' 3 $mappo),
    # No communication (research question 2).
    (New-HeistRun 'E04' 'heist_mappo' 'final_no_communication' 1 $mappo),
    (New-HeistRun 'E05' 'heist_mappo' 'final_no_communication' 2 $mappo),
    (New-HeistRun 'E06' 'heist_mappo' 'final_no_communication' 3 $mappo),
    # One-seed ablations.
    (New-HeistRun 'E07' 'heist_mappo_memoryless' 'final' 1 $mappo),
    (New-HeistRun 'E08' 'heist_mappo' 'final_no_alarm_penalty' 1 $mappo),
    # Full-duplex, moved here from Aiden's PC to even out the two queues.
    (New-HeistRun 'E09' 'heist_mappo' 'final_full_duplex' 1 $mappo),
    (New-HeistRun 'E10' 'heist_mappo' 'final_full_duplex' 2 $mappo),
    (New-HeistRun 'E11' 'heist_mappo' 'final_full_duplex' 3 $mappo),
    # IPPO, added Sunday Nov 29 after the first queue ended: MAPPO with each
    # agent's critic on its own history only, the PPO counterpart of IA2C.
    (New-HeistRun 'E12' 'heist_ippo' 'final' 1 $mappo),
    (New-HeistRun 'E13' 'heist_ippo' 'final' 2 $mappo),
    (New-HeistRun 'E14' 'heist_ippo' 'final' 3 $mappo)
)

if ($List) {
    if ($StartAt) { Show-HeistQueue -Pc 'ethan' -Runs $runs -StartAt ([datetime]$StartAt) }
    else { Show-HeistQueue -Pc 'ethan' -Runs $runs }
} else {
    Start-HeistQueue -Pc 'ethan' -Runs $runs -Force:$Force
}
