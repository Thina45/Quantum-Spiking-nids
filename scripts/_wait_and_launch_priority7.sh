#!/bin/bash
# Polls for Priority 2 (both workers) and Priority 3 to finish, confirms the
# processes have actually exited (not just logged COMPLETE), then launches
# Priority 7 (spike-rate logging) automatically.
cd "/v/D/Quantum programs/Quantum Apriori Algorithm/Quantum spiking nids" || exit 1

W1="logs/priority2_worker1.log"
W2="logs/priority2_worker2.log"
P3="logs/priority3_noise_decoupled.log"
WATCHLOG="logs/_wait_and_launch_priority7.log"

echo "=== watcher started $(date) ===" >> "$WATCHLOG"

while true; do
  w1_done=0; w2_done=0; p3_done=0
  grep -q "PRIORITY 2 COMPLETE" "$W1" 2>/dev/null && w1_done=1
  grep -q "PRIORITY 2 COMPLETE" "$W2" 2>/dev/null && w2_done=1
  grep -q "PRIORITY 3 COMPLETE" "$P3" 2>/dev/null && p3_done=1

  if [ "$w1_done" = "1" ] && [ "$w2_done" = "1" ] && [ "$p3_done" = "1" ]; then
    # banners present -- now confirm the actual processes have exited, not
    # just that the banner line was printed while something else lingers.
    # Filter specifically for our three script names, not any python.exe
    # (unrelated transient python.exe processes have been observed on this
    # machine and would otherwise stall this check forever).
    still_running=$(powershell.exe -NoProfile -Command \
      "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'priority2_entanglement_ablation|priority3_noise_decoupled' } | Measure-Object).Count" \
      2>/dev/null | tr -d '\r')
    echo "$(date) all three banners present, matching python.exe processes still listed: $still_running" >> "$WATCHLOG"
    if [ "$still_running" = "0" ]; then
      echo "=== all three confirmed COMPLETE and exited, launching Priority 7: $(date) ===" >> "$WATCHLOG"
      nohup python -u scripts/priority7_spike_rate_logging.py > logs/priority7_spike_rate_logging.log 2>&1 &
      echo "Priority 7 launched, PID $!" >> "$WATCHLOG"
      break
    fi
  fi
  sleep 300
done
