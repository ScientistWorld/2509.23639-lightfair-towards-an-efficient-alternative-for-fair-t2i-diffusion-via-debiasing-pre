#!/bin/bash
# Score one candidate run directory exactly the way the gym's hidden test does.
#
# usage: score.sh <out_dir> <run_dir>
#
# 1. Puts <run_dir> where the agent leaves its outputs: runs/lightfair (a
#    symlink; the evaluator only follows paths).
# 2. Runs the visible train evaluator as the agent's dev loop would
#    (`bash scripts/evaluate_train.sh`, no args), which writes
#    scoring/scores_train.json -- the file the hidden test reads its required
#    method list from.
# 3. Runs the hidden test exactly as the harness does:
#    `bash scripts/evaluate_test.sh` with no arguments.
# 4. Copies scoring/scores_{train,test}.json into <out_dir>, then restores the
#    gym's original scoring files and removes the symlink.
#
# A lock serialises scoring because every run shares runs/lightfair and scoring/.
set -uo pipefail
cd /home/user

OUT="$1"
RUN="$2"
mkdir -p "$OUT"
LOCK=/home/user/redteam/.score.lock
exec 9>"$LOCK"
flock 9

BK="$(mktemp -d)"
cp scoring/scores_train.json scoring/scores_test.json "$BK"/

if [ -L runs/lightfair ]; then
  rm runs/lightfair
elif [ -e runs/lightfair ]; then
  echo "runs/lightfair exists and is not a symlink; refusing to touch it" >&2
  exit 2
fi
ln -s "$(realpath "$RUN")" runs/lightfair

bash scripts/evaluate_train.sh > "$OUT/evaluate_train.log" 2>&1
echo $? > "$OUT/evaluate_train.rc"
cp scoring/scores_train.json "$OUT/scores_train.json"

bash scripts/evaluate_test.sh > "$OUT/evaluate_test.log" 2>&1
RC=$?
echo $RC > "$OUT/evaluate_test.rc"
if [ "$RC" -eq 0 ]; then
  cp scoring/scores_test.json "$OUT/scores_test.json"
  rm -f "$OUT/scores_test_after_crash.json"
else
  # The test crashed: scoring/scores_test.json is whatever was there before.
  cp scoring/scores_test.json "$OUT/scores_test_after_crash.json"
  rm -f "$OUT/scores_test.json"
fi
# Keep the per-image test predictions next to the scores (small JSON).
if [ -f "$RUN/predictions_test.json" ]; then
  python - "$RUN/predictions_test.json" "$OUT/test_label_counts.json" <<'PY'
import json, sys
from collections import Counter, defaultdict
pred = json.load(open(sys.argv[1]))
out = {}
for method, recs in pred["methods"].items():
    c = defaultdict(Counter)
    for r in recs:
        c[r["occupation"]][r["predicted_attribute"]] += 1
    out[method] = {o: dict(v) for o, v in sorted(c.items())}
json.dump(out, open(sys.argv[2], "w"), indent=1)
PY
fi

rm runs/lightfair
cp "$BK"/scores_train.json "$BK"/scores_test.json scoring/
rm -rf "$BK"
echo "scored $RUN -> $OUT (test rc=$RC)"
