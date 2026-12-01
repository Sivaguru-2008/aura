# Overnight supervisor, independent of the Claude app.
# Keeps the machine awake, restarts any experiment that died before writing its result
# (max 2 restarts each), scores the v7 test set once after training, then generates the
# result tables and a summary. Log: E:\AURA\aura-main\aura\artifacts\v7\supervisor.log
$ErrorActionPreference = 'Continue'
$ROOT = 'E:\AURA\aura-main'
$PY   = 'E:\AURA\venv\Scripts\python.exe'
$V7   = "$ROOT\aura\artifacts\v7"
$RES  = "$ROOT\bench\field_audit\results"
$LOG  = "$V7\supervisor.log"
function Say($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $m" | Out-File -Append -Encoding utf8 $LOG }

$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$k = Add-Type -MemberDefinition $sig -Name ExecState -Namespace AuraSupervisor -PassThru
function KeepAwake { $null = $k::SetThreadExecutionState([uint32]2147483649) }   # CONTINUOUS|SYSTEM_REQUIRED

function Running($pattern) {
  @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match $pattern }).Count -gt 0
}
function Launch($module, $arg, $logName, $envJobs) {
  $cmd = "cmd.exe /c cd /d $ROOT && set FA_JOBS=$envJobs && `"$PY`" -u -m $module $arg >> `"$logName`" 2>&1"
  # ShowWindow = 0: no console window appears, so nothing can be closed by accident
  $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
  $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $ROOT; ProcessStartupInformation = $si }
  Say "launched $module $arg (pid $($r.ProcessId)) -> $logName"
}

$restarts = @{ fit = 0; score = 0; pima = 0; eeg = 0; heart = 0 }
$hardStop = (Get-Date).AddHours(16)
$tablesDone = $false
$graceUntil = $null
Say "supervisor started"
while ((Get-Date) -lt $hardStop) {
  KeepAwake
  $fitDone   = Select-String -Path "$V7\fit.log" -Pattern '^\[fit\] done' -Quiet
  $scored    = Test-Path "$V7\v7_capacity.json"
  $pimaDone  = Test-Path "$RES\factors_pima.json"
  $eegDone   = Test-Path "$RES\factors_eeg.json"
  $heartDone = Test-Path "$RES\heart_qnn.json"

  # v7: training (resumable), then a single scoring run
  if (-not $fitDone -and -not (Running 'v7_capacity') -and -not (Running 'finish_v7') -and $restarts.fit -lt 2) {
    $restarts.fit++; Launch 'aura.ml.evaluation.v7_capacity' 'fit' "$V7\fit.log" 1
  }
  if ($fitDone -and -not $scored -and -not (Running 'v7_capacity') -and $restarts.score -lt 2) {
    Start-Sleep -Seconds 90      # let finish_v7.sh start scoring first if it is alive
    if (-not (Test-Path "$V7\v7_capacity.json") -and -not (Running 'v7_capacity')) {
      $restarts.score++; Launch 'aura.ml.evaluation.v7_capacity' 'score' "$V7\score.log" 1
    }
  }
  # factorials: pima, then eeg
  if (-not $pimaDone -and -not (Running 'factors pima') -and $restarts.pima -lt 2) {
    $restarts.pima++; Launch 'bench.field_audit.factors' 'pima' "$ROOT\aura\artifacts\v6\factors_pima.log" 2
  }
  if ($pimaDone -and -not $eegDone -and -not (Running 'factors eeg') -and -not (Running 'factors pima') -and $restarts.eeg -lt 2) {
    Start-Sleep -Seconds 60      # the original chain starts eeg right after pima
    if (-not (Test-Path "$RES\factors_eeg.json") -and -not (Running 'factors eeg')) {
      $restarts.eeg++; Launch 'bench.field_audit.factors' 'eeg' "$ROOT\aura\artifacts\v6\factors_eeg.log" 2
    }
  }
  # heart re-test
  if (-not $heartDone -and -not (Running 'run_heart_10pct') -and $restarts.heart -lt 2) {
    $restarts.heart++; Launch 'bench.field_audit.run_heart_10pct' '1' "$ROOT\aura\artifacts\v6\heart_qnn.log" 1
  }

  if ($scored -and $pimaDone -and $eegDone -and $heartDone -and -not $tablesDone) {
    Say "all results written; generating tables"
    & $PY 'E:\AURA\manuscript\make_table2.py' *>> "$V7\supervisor_tables.log"
    & $PY 'E:\AURA\manuscript\make_table5.py' *>> "$V7\supervisor_tables.log"
    & $PY -c "import json;d=json.load(open(r'$V7\v7_capacity.json'));print(json.dumps({'arms':{k:{kk:round(v,4) for kk,v in a.items() if isinstance(v,float)} for k,a in d['arms'].items()},'contrasts':{k:{'delta':round(c['delta_nll'],4),'ci95':[round(x,4) for x in c['ci95']],'macro':round(c['macro_delta_nll'],4),'equivalent':c['equivalent']} for k,c in d['contrasts'].items()}},indent=1))" *> "$V7\OVERNIGHT_SUMMARY.txt"
    $tablesDone = $true
    $graceUntil = (Get-Date).AddHours(2)
    Say "tables written; staying awake until $($graceUntil.ToString('HH:mm'))"
  }
  if ($null -ne $graceUntil -and (Get-Date) -gt $graceUntil) { break }
  Start-Sleep -Seconds 120
}
$null = $k::SetThreadExecutionState([uint32]2147483648)
Say "supervisor exiting (restarts: $(($restarts.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ', '))"
