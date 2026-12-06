#!/usr/bin/env bash
# Starts run_tf_seeds.sh once runs/queue.sh has finished all its stages.
cd /home/user/simulation
until grep -q QUEUE_DONE runs/queue.out 2>/dev/null || ! pgrep -f runs/queue.sh >/dev/null; do sleep 60; done
./run_tf_seeds.sh >> runs/queue.out 2>&1 || echo "run_tf_seeds exit $?" >> runs/queue.out
echo QUEUE2_DONE >> runs/queue.out
