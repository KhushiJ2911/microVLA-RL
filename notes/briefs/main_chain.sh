#!/bin/bash
# Runs after workflow has reviewed smoke: approve smoke, then every remaining phase back to back.
cd /workspace/microVLA-RL-stage2 || exit 1
export PYTHONPATH= MICROVLA_ROOT=$PWD/../Mujuco MUJOCO_GL=egl CAP=240 PY=$PWD/../Mujuco/.venv/bin/python V1=$PWD/../Mujuco/.worktrees/infer/runs/libero_tiny/latest.pt DEMOS=$PWD/../Mujuco/.worktrees/infer/runs/libero_cache_96
S1="--max-containers 64 --stage1-run /workspace/stage1-snapshot/runs/stage1"
R="setsid -w systemd-inhibit --what=sleep:idle:handle-lid-switch bash scripts/stage2_run.sh"
printf 'reviewed\n' | $R smoke --max-parallel 10 $S1 > runs/stage2-smoke-approve.log 2>&1; echo "smoke-approve $?"
for ph in pilot freeze seeds admission final analysis; do
  case $ph in pilot) N=${PILOT_N:-18};; seeds) N=${SEEDS_N:-24};; *) N=10;; esac
  echo "$(date +%H:%M) start $ph (max-parallel $N)"
  $R $ph --max-parallel $N $S1 < /dev/null > runs/stage2-$ph.log 2>&1; rc=$?
  echo "$(date +%H:%M) $ph EXIT $rc; disk $(df -h / | awk 'NR==2{print $4}') free"
  [ $rc -eq 0 ] || { tail -15 runs/stage2-$ph.log | cut -c1-250; cat runs/stage2/failure.json 2>/dev/null | head -14; exit $rc; }
done
echo ALL DONE
