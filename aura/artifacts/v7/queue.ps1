# Sequential experiment queue (one heavy job at a time: running three in parallel exhausted
# this 15 GB laptop's memory and crashed it on 2026-11-23). Independent of the Claude app.
# Keeps the machine awake, runs each step hidden, retries a failed step twice, skips steps
# whose result already exists. Log: E:\AURA\aura-main\aura\artifacts\v7\queue.log
$ROOT = 'E:\AURA\aura-main'
$PY   = 'E:\AURA\venv\Scripts\python.exe'
$V7   = "$ROOT\aura\artifacts\v7"
$V6   = "$ROOT\aura\artifacts\v6"
$RES  = "$ROOT\bench\field_audit\results"
$LOG  = "$V7\queue.log"
function Say($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $LOG }

$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$k = Add-Type -MemberDefinition $sig -Name ExecState -Namespace AuraQueue -PassThru
$null = $k::SetThreadExecutionState([uint32]2147483649)     # CONTINUOUS | SYSTEM_REQUIRED

function RunStep($name, $done, $cmdTail, $logFile, $envSet) {
  for ($try = 1; $try -le 3; $try++) {
    if (& $done) { Say "${name}: result present, skipping"; return $true }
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

Say "queue started"
$fitOk = RunStep 'v7 fit' { Select-String -Path "$V7\fit.log" -Pattern '^\[fit\] done' -Quiet } `
  'aura.ml.evaluation.v7_capacity fit' "$V7\fit.log" 'set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True&&'
if ($fitOk) {
  $null = RunStep 'v7 score' { Test-Path "$V7\v7_capacity.json" } `
    'aura.ml.evaluation.v7_capacity score' "$V7\score.log" ''
}
$null = RunStep 'EEG factorial' { Test-Path "$RES\factors_eeg.json" } `
  'bench.field_audit.factors eeg' "$V6\factors_eeg_queue.log" 'set FA_JOBS=1&&'
$null = RunStep 'heart re-test' { Test-Path "$RES\heart_qnn.json" } `
  'bench.field_audit.run_heart_10pct 2' "$V6\heart_qnn_queue.log" ''

if ((Test-Path "$V7\v7_capacity.json") -and (Test-Path "$RES\factors_eeg.json")) {
  Say "generating tables"
  & $PY 'E:\AURA\manuscript\make_table2.py' *> "$V7\queue_tables.log"
  & $PY 'E:\AURA\manuscript\make_table5.py' *>> "$V7\queue_tables.log"
}
$null = $k::SetThreadExecutionState([uint32]2147483648)
Say "queue finished"
