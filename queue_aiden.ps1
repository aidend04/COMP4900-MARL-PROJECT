# The final-run queue for Aiden's PC (9 runs, about 101 hours): MAPPO seeds 4
# and 5, then 3 seeds each of MAA2C and IA2C, then single exit reward; then IPPO
# seeds 4 and 5, about 19 hours more.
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
    # MAPPO seeds 4 and 5 first since the Nov 25 restart: they take the main
    # result to the 5 seeds of the proposal. The ids keep their first numbers.
    (New-HeistRun 'A08' 'heist_mappo' 'final' 4 $mappo),
    (New-HeistRun 'A09' 'heist_mappo' 'final' 5 $mappo),
    # MAA2C and IA2C, one seed of each at a time.
    (New-HeistRun 'A01' 'heist_maa2c' 'final' 1 $a2c),
    (New-HeistRun 'A02' 'heist_ia2c' 'final' 1 $a2c),
    (New-HeistRun 'A03' 'heist_maa2c' 'final' 2 $a2c),
    (New-HeistRun 'A04' 'heist_ia2c' 'final' 2 $a2c),
    (New-HeistRun 'A05' 'heist_maa2c' 'final' 3 $a2c),
    (New-HeistRun 'A06' 'heist_ia2c' 'final' 3 $a2c),
    # The single-exit-reward ablation the TA asked about.
    (New-HeistRun 'A07' 'heist_mappo' 'final_single_exit_reward' 1 $mappo),
    # IPPO seeds 4 and 5, added Sunday Nov 29 (seeds 1 to 3 run on Ethan's PC).
    (New-HeistRun 'A10' 'heist_ippo' 'final' 4 $mappo),
    (New-HeistRun 'A11' 'heist_ippo' 'final' 5 $mappo)
)

if ($List) {
    if ($StartAt) { Show-HeistQueue -Pc 'aiden' -Runs $runs -StartAt ([datetime]$StartAt) }
    else { Show-HeistQueue -Pc 'aiden' -Runs $runs }
} else {
    Start-HeistQueue -Pc 'aiden' -Runs $runs -Force:$Force
}
