#!/usr/bin/env bash
cd /home/user/simulation
until grep -q ALL_DONE runs/run_all.out 2>/dev/null || ! pgrep -f run_all.sh >/dev/null; do sleep 30; done
if grep -q ALL_DONE runs/run_all.out; then ./run_reps.sh > runs/run_reps.out 2>&1; echo "reps exit $?" >> runs/run_reps.out
else echo "run_all did not finish cleanly" > runs/run_reps.out; fi
