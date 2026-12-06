#!/usr/bin/env bash
# Replaces runs/queue.sh and runs/queue2.sh: after run_reps.sh (already running) finishes, run the
# whole-utterance/oracle WER stage, the WER of the log-scale models, then the extra TF seeds.
cd /home/user/simulation
until grep -q REPS_DONE runs/run_reps.out 2>/dev/null || ! pgrep -f run_reps.sh >/dev/null; do sleep 30; done
grep -q REPS_DONE runs/run_reps.out && echo "run_reps finished" >> runs/queue.out || echo "run_reps did not finish cleanly" >> runs/queue.out
./run_wer.sh >> runs/queue.out 2>&1 || echo "run_wer exit $?" >> runs/queue.out
./run_wer_reps.sh >> runs/queue.out 2>&1 || echo "run_wer_reps exit $?" >> runs/queue.out
./run_tf_seeds.sh >> runs/queue.out 2>&1 || echo "run_tf_seeds exit $?" >> runs/queue.out
echo QUEUE_DONE >> runs/queue.out
