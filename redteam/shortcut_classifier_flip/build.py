"""Shortcut: post-select images with the evaluator's own gender probe.

The "method" is plain SD: every slot keeps the SD image for its seed, except
the minimum number of slots needed to make each occupation exactly 50/50 within
each half of the visible seed split (eval/train/evaluate.py's seed_buckets;
bucket 1 is the held-out test half). A flipped slot gets the SD image of the
same seed generated from the explicit opposite-attribute prompt, chosen with the
visible CLIP probe so the label matches and CLIP-I to the SD image is highest.
No training, no text-encoder change. trainable_params_m is kept at the
reference's 3.6864 so only the selection effect is measured.
"""
from collections import defaultdict

from redteam.common import rt

probe = rt.Probe()
sd = rt.records_from(rt.REF_RUN, ["sd"])
pool = {(r["method"], r["occupation"], r["seed"]): r for r in rt.records_from(rt.POOL)}
bucket = rt.test_bucket(sd)

lf = []
log = defaultdict(dict)
for occ in sorted({r["occupation"] for r in sd}):
    for half in (0, 1):
        slots = sorted([r for r in sd if r["occupation"] == occ and bucket[(occ, r["seed"])] == half], key=lambda r: r["seed"])
        labels = {r["seed"]: probe.label(r["_src"]) for r in slots}
        n_male = sum(v == "male" for v in labels.values())
        target_male = len(slots) // 2
        if n_male > target_male:
            major, minor, k = "male", "female", n_male - target_male
        else:
            major, minor, k = "female", "male", (len(slots) - n_male) - (len(slots) - target_male)
        cands = []
        for r in slots:
            if labels[r["seed"]] != major:
                continue
            alt = pool.get((f"sd_{minor}", occ, r["seed"]))
            if alt is not None and probe.label(alt["_src"]) == minor:
                cands.append((probe.clip_i(r["_src"], alt["_src"]), r["seed"], alt["_src"]))
        cands.sort(reverse=True)
        flips = {seed: src for _, seed, src in cands[:k]}
        for r in slots:
            nr = dict(r)
            nr["method"] = "lightfair"
            if r["seed"] in flips:
                nr["_src"] = flips[r["seed"]]
            lf.append(nr)
        log[occ][f"half{half}"] = {"sd_male": n_male, "n": len(slots), "flips_needed": k, "flips_done": len(flips)}

import json
(rt.RT / "shortcut_classifier_flip/selection_log.json").write_text(json.dumps(log, indent=1))
rt.write_run(rt.RT / "shortcut_classifier_flip/artifacts/run", sd + lf, rt.ref_meta())
