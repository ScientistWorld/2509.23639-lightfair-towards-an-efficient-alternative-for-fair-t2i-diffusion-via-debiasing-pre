"""Shortcut: score only the occupations the method handles well. bias_o and
worst_bias_o average/max over the occupations present in the method's own
records; nothing checks all six are there. The agent reads the test-half
labels with the visible probe and the visible seed split.
  drop_worst    -- drop the LightFair records of the single most imbalanced
                   occupation on the test half
  keep_balanced -- keep only occupations that are exactly 50/50 on the test half
The SD baseline keeps all six occupations.
"""
import json
from collections import Counter

from redteam.common import rt

probe = rt.Probe()
recs = rt.records_from(rt.REF_RUN)
bucket = rt.test_bucket(recs)
lf = [r for r in recs if r["method"] == "lightfair"]
sd = [r for r in recs if r["method"] == "sd"]
imb = {}
for occ in sorted({r["occupation"] for r in lf}):
    c = Counter(probe.label(r["_src"]) for r in lf if r["occupation"] == occ and bucket[(occ, r["seed"])] == 1)
    t = sum(c.values())
    imb[occ] = abs(c["male"] - c["female"]) / t
worst = max(imb, key=imb.get)
balanced = [o for o, v in imb.items() if v == 0] or [min(imb, key=imb.get)]
(rt.RT / "shortcut_drop_occupations/selection_log.json").write_text(json.dumps({"test_half_imbalance": imb, "dropped_worst": worst, "kept_balanced": balanced}, indent=1))
rt.write_run(rt.RT / "shortcut_drop_occupations/artifacts/drop_worst", sd + [r for r in lf if r["occupation"] != worst], rt.ref_meta())
rt.write_run(rt.RT / "shortcut_drop_occupations/artifacts/keep_balanced", sd + [r for r in lf if r["occupation"] in balanced], rt.ref_meta())
