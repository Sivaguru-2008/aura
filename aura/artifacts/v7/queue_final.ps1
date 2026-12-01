# Final sequential queue, CPU only (sustained GPU load hard-crashed this laptop twice on
# 2026-11-23). One job at a time; before every attempt it waits until RDR2 is closed and at
# least 6 GB of commit is free. Independent of the Claude app; keeps the machine awake;
# retries a failed step twice; skips steps whose result exists.
# Log: E:\AURA\aura-main\aura\artifacts\v7\queue_final.log
$ROOT = 'E:\AURA\aura-main'
$PY   = 'E:\AURA\venv\Scripts\python.exe'
$V7   = "$ROOT\aura\artifacts\v7"
$V6   = "$ROOT\aura\artifacts\v6"
$RES  = "$ROOT\bench\field_audit\results"
$LOG  = "$V7\queue_final.log"
function Say($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $LOG }

$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$k = Add-Type -MemberDefinition $sig -Name ExecState -Namespace AuraQueueFinal -PassThru
$null = $k::SetThreadExecutionState([uint32]2147483649)     # CONTINUOUS | SYSTEM_REQUIRED

function WaitForClearance($name) {
  $said = $false
  while ($true) {
    $game = Get-Process -Name RDR2 -ErrorAction SilentlyContinue
    $freeGB = (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB
    if (-not $game -and $freeGB -ge 6) {
      if ($said) { Say "${name}: clear, starting" }
      return
    }
    if (-not $said) {
      Say ("${name}: waiting (game running: {0}, commit free {1:N1} GB)" -f [bool]$game, $freeGB)
      $said = $true
    }
    Start-Sleep -Seconds 60
  }
}

function RunStep($name, $done, $cmdTail, $logFile, $envSet) {
  for ($try = 1; $try -le 3; $try++) {
    if (& $done) { Say "${name}: result present, skipping"; return $true }
    WaitForClearance $name
    Say "${name}: start (attempt $try)"
    $cmd = "/c cd /d $ROOT && $envSet `"$PY`" -u -m $cmdTail >> `"$logFile`" 2>&1"
    $p = Start-Process -FilePath cmd.exe -ArgumentList $cmd -WindowStyle Hidden -PassThru -Wait
    Say "${name}: exited with code $($p.ExitCode)"
    if (& $done) { Say "${name}: done"; return $true }
    Start-Sleep -Seconds 30
  }
  Say "${name}: FAILED after 3 attempts"
  return $false
}

Say "final queue started"
$fitOk = RunStep 'v7 fit (context arms)' { Select-String -Path "$V7\fit.log" -Pattern '^\[fit\] done' -Quiet } `
  'aura.ml.evaluation.v7_capacity fit' "$V7\fit.log" 'set V7_DEVICE=cpu&&'
if ($fitOk) {
  $null = RunStep 'v7 score (test set, once)' { Test-Path "$V7\v7_capacity.json" } `
    'aura.ml.evaluation.v7_capacity score' "$V7\score.log" 'set V7_DEVICE=cpu&&'
}
$null = RunStep 'EEG factorial' { Test-Path "$RES\factors_eeg.json" } `
  'bench.field_audit.factors eeg' "$V6\factors_eeg_final.log" 'set FA_JOBS=4&&'
$null = RunStep 'heart re-test' { Test-Path "$RES\heart_qnn.json" } `
  'bench.field_audit.run_heart_10pct 2' "$V6\heart_qnn_final.log" 'set OMP_NUM_THREADS=1&& set MKL_NUM_THREADS=1&&'

Say "generating tables"
& $PY 'E:\AURA\manuscript\make_table2.py' *> "$V7\queue_tables.log"
if (Test-Path "$V7\v7_capacity.json") { & $PY 'E:\AURA\manuscript\make_table5.py' *>> "$V7\queue_tables.log" }
$null = $k::SetThreadExecutionState([uint32]2147483648)
Say "final queue finished"
