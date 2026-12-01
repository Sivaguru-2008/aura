#!/usr/bin/env bash
# Wait for the running v7 fit to end; if it crashed, resume it (up to 3 retries); then score
# the test set once. All output goes to fit.log / score.log next to this file.
cd /e/AURA/aura-main || exit 1
PY=/e/AURA/venv/Scripts/python.exe
LOG=aura/artifacts/v7/fit.log
start_lines=$(wc -l < "$LOG")
# 1. wait for the fit already running in the background to finish or crash
while true; do
  if grep -q "^\[fit\] done" "$LOG"; then break; fi
  if tail -n +"$start_lines" "$LOG" | grep -q "Traceback"; then break; fi
  sleep 30
done
# 2. resume on crash
for attempt in 1 2 3; do
  grep -q "^\[fit\] done" "$LOG" && break
  echo "[finish_v7] fit not done; resume attempt $attempt at $(date +%H:%M)" >> "$LOG"
  "$PY" -u -m aura.ml.evaluation.v7_capacity fit >> "$LOG" 2>&1
done
if ! grep -q "^\[fit\] done" "$LOG"; then
  echo "[finish_v7] fit still failing after retries; not scoring" >> "$LOG"
  exit 2
fi
# 3. score the test set once
"$PY" -u -m aura.ml.evaluation.v7_capacity score > aura/artifacts/v7/score.log 2>&1
echo "[finish_v7] score exit $? at $(date +%H:%M)" >> "$LOG"
