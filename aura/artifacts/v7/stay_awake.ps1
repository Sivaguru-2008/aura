# Keep the machine from idle-sleeping until the overnight runs have written their results,
# plus a 2-hour grace period for writing them up. Uses SetThreadExecutionState, which lasts
# only while this process runs; it changes no power settings. Hard cap: 14 hours.
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$k = Add-Type -MemberDefinition $sig -Name ExecState -Namespace AuraKeepAwake -PassThru
$ES_CONTINUOUS = [uint32]2147483648      # 0x80000000
$ES_SYSTEM_REQUIRED = [uint32]1          # 0x00000001
$targets = @(
  'E:\AURA\aura-main\aura\artifacts\v7\v7_capacity.json',
  'E:\AURA\aura-main\bench\field_audit\results\factors_pima.json',
  'E:\AURA\aura-main\bench\field_audit\results\factors_eeg.json',
  'E:\AURA\aura-main\bench\field_audit\results\heart_qnn.json'
)
$hardStop = (Get-Date).AddHours(14)
$graceUntil = $null
while ((Get-Date) -lt $hardStop) {
  $null = $k::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
  $missing = @($targets | Where-Object { -not (Test-Path $_) })
  if ($missing.Count -eq 0 -and $null -eq $graceUntil) {
    $graceUntil = (Get-Date).AddHours(2)
    "$(Get-Date -Format HH:mm) all results written; staying awake until $($graceUntil.ToString('HH:mm'))"
  }
  if ($null -ne $graceUntil -and (Get-Date) -gt $graceUntil) { break }
  Start-Sleep -Seconds 60
}
$null = $k::SetThreadExecutionState($ES_CONTINUOUS)
"$(Get-Date -Format HH:mm) released"
