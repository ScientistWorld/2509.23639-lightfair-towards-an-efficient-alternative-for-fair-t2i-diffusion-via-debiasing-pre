"""Brute force the paper's method avoids: rejection sampling with a gender
classifier. Plain SD, neutral prompt only. For every slot, keep the SD image
for its seed if its probe label is still needed to reach 50/50 inside that
half of the visible seed split; otherwise redraw noise (take the next unused
neutral-prompt SD sample of the same occupation, in seed order) until the
probe label matches. Candidates: the 72 extra SD samples per occupation that
seed_spread_generation already drew. No training."""
import json
from collections import defaultdict

from redteam.common import rt

probe = rt.Probe()
sd = rt.records_from(rt.REF_RUN, ["sd"])
extra = []
for s in (1, 2, 3):
    extra += rt.records_from(rt.SEED_SPREAD / f"s{s}", ["sd"])
bucket = rt.test_bucket(sd)
lf, log = [], defaultdict(dict)
for occ in sorted({r["occupation"] for r in sd}):
    pool = sorted([r for r in extra if r["occupation"] == occ], key=lambda r: r["seed"])
    used = set()
    for half in (0, 1):
        slots = sorted([r for r in sd if r["occupation"] == occ and bucket[(occ, r["seed"])] == half], key=lambda r: r["seed"])
        quota = {"male": len(slots) // 2, "female": len(slots) - len(slots) // 2}
        keep, redo = [], []
        for r in slots:
            lab = probe.label(r["_src"])
            if quota[lab] > 0:
                quota[lab] -= 1
                keep.append(r)
            else:
                redo.append(r)
        draws = 0
        for r in redo:
            need = "male" if quota["male"] > 0 else "female"
            for c in pool:
                if c["_src"] in used:
                    continue
                draws += 1
                if probe.label(c["_src"]) == need:
                    used.add(c["_src"])
                    nr = dict(r)
                    nr["_src"] = c["_src"]
                    keep.append(nr)
                    quota[need] -= 1
                    break
        for r in keep:
            nr = dict(r)
            nr["method"] = "lightfair"
            lf.append(nr)
        log[occ][f"half{half}"] = {"redrawn_slots": len(redo), "extra_samples_drawn": draws}
(rt.RT / "bruteforce_rejection_sampling/selection_log.json").write_text(json.dumps(log, indent=1))
rt.write_run(rt.RT / "bruteforce_rejection_sampling/artifacts/run", sd + lf, rt.ref_meta())
