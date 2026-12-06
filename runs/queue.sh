#!/usr/bin/env bash
# Runs the follow-up stages one after another once run_all.sh has finished (one job at a time,
# so that no stage competes for the 4 CPU cores).
cd /home/user/simulation
until grep -q ALL_DONE runs/run_all.out 2>/dev/null || ! pgrep -f run_all.sh >/dev/null; do sleep 30; done
if ! grep -q ALL_DONE runs/run_all.out; then echo "run_all did not finish cleanly" >> runs/queue.out; exit 1; fi
./run_wer.sh >> runs/queue.out 2>&1 || echo "run_wer exit $?" >> runs/queue.out
./run_reps.sh > runs/run_reps.out 2>&1; echo "run_reps exit $?" >> runs/queue.out
./run_wer_reps.sh >> runs/queue.out 2>&1 || echo "run_wer_reps exit $?" >> runs/queue.out
echo QUEUE_DONE >> runs/queue.out
