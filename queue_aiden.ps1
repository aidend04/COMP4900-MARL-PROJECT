# The final-run queue for Aiden's PC (6 runs, about 72 hours, then 3 extras,
# about 29 hours more).
#
# Start it from the repo root, in a PowerShell window that stays open:
#
#     powershell -ExecutionPolicy Bypass -File queue_aiden.ps1
#
# See the plan and finish times without running anything:
#
#     powershell -ExecutionPolicy Bypass -File queue_aiden.ps1 -List
#     powershell -ExecutionPolicy Bypass -File queue_aiden.ps1 -List -StartAt "2026-11-24 22:00"
#
# -List is also the check-in command: it only reads manifests and logs, so it
# is safe in a second window while the queue trains.
#
# Stop after the current run: create outputs\final-queue\STOP_aiden.
# Drop a run that has not started: put its id (A01 ...) in
# outputs\final-queue\skip_aiden.txt, one per line. That is how to drop the
# second and third IA2C and MAA2C seeds (A03 A04 A05 A06) if both first seeds
# end at 0% wins.
# After a crash or reboot: start the same command again.
param(
    [switch]$List,
    [string]$StartAt,
    [switch]$Force
)

. (Join-Path $PSScriptRoot 'queue_common.ps1')

# Hours per seed on this PC: IA2C and MAA2C ran at about 13M steps an hour
# since the n-step fix (baseline map only, so this is the least sure number);
# MAPPO at 16-18M.
$a2c = 12.0
$mappo = 9.5

$runs = @(
    # One seed of each first: neither has run with a curriculum or on random
    # maps before, so these two are the pilot.
    (New-HeistRun 'A01' 'heist_maa2c' 'final' 1 $a2c),
    (New-HeistRun 'A02' 'heist_ia2c' 'final' 1 $a2c),
    (New-HeistRun 'A03' 'heist_maa2c' 'final' 2 $a2c),
    (New-HeistRun 'A04' 'heist_ia2c' 'final' 2 $a2c),
    (New-HeistRun 'A05' 'heist_maa2c' 'final' 3 $a2c),
    (New-HeistRun 'A06' 'heist_ia2c' 'final' 3 $a2c),
    # Extras, in the time full-duplex left free: the single-exit-reward
    # ablation the TA asked about, then seeds 4 and 5, which take MAPPO to the
    # 5 seeds of the proposal.
    (New-HeistRun 'A07' 'heist_mappo' 'final_single_exit_reward' 1 $mappo),
    (New-HeistRun 'A08' 'heist_mappo' 'final' 4 $mappo),
    (New-HeistRun 'A09' 'heist_mappo' 'final' 5 $mappo)
)

if ($List) {
    if ($StartAt) { Show-HeistQueue -Pc 'aiden' -Runs $runs -StartAt ([datetime]$StartAt) }
    else { Show-HeistQueue -Pc 'aiden' -Runs $runs }
} else {
    Start-HeistQueue -Pc 'aiden' -Runs $runs -Force:$Force
}
