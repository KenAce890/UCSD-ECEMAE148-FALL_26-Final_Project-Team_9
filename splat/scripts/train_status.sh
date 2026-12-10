# Print training progress: last log lines, memory and GPU use.
EXP=${EXP:-dataset1}
LOG=~/splat/train_$EXP.log
for i in $(seq 1 12); do
  grep -qE "Step|Error|Killed|Traceback" "$LOG" 2>/dev/null && break
  sleep 10
done
grep -vE 'Warning|custom_|^\s*$' "$LOG" | tail -n 6
free -g | head -n 2
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
