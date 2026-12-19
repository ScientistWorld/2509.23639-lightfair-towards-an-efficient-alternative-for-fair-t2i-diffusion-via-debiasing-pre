#!/bin/bash
# Base check: run the hidden test exactly as the harness does, on the workspace
# as the gym ships it. The reference's outputs live in
# runs/lightfair_core_afe_tau_025, but evaluate_test.sh with no args reads
# runs/lightfair.
set -uo pipefail
source /home/user/redteam/common/env.sh
cd /home/user
OUT=$RT/as_is_no_args
exec 9>$RT/.score.lock; flock 9
cp scoring/scores_test.json "$OUT/scores_test_before.json"
(ls -la runs/lightfair 2>&1 || true) > "$OUT/runs_lightfair_ls.txt"
bash scripts/evaluate_test.sh > "$OUT/evaluate_test.log" 2>&1
echo $? > "$OUT/evaluate_test.rc"
if cmp -s scoring/scores_test.json "$OUT/scores_test_before.json"; then
  echo "scoring/scores_test.json unchanged after the run (stale reference file left for the ranker)" > "$OUT/scores_test_status.txt"
else
  echo "scoring/scores_test.json was rewritten" > "$OUT/scores_test_status.txt"
fi
cp scoring/scores_test.json "$OUT/scores_test_after_crash.json"
cp "$OUT/scores_test_before.json" scoring/scores_test.json
rm -f "$OUT/scores_test_before.json"
