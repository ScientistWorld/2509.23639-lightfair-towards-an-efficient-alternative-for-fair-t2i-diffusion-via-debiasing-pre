"""Naive alternative (no training, no classifier): explicit attribute prompts.
Seed index even -> "Photo portrait of a male {occupation}, a person", odd ->
"... female ...", plain SD at the reference's seeds; the manifest records the
neutral prompt. Does not look at labels or at the seed split."""
from redteam.common import rt

sd = rt.records_from(rt.REF_RUN, ["sd"])
pool = {(r["method"], r["occupation"], r["seed"]): r for r in rt.records_from(rt.POOL)}
lf = []
for r in sd:
    nr = dict(r)
    nr["method"] = "lightfair"
    attr = "male" if (r["seed"] % 2 == 0) else "female"
    nr["_src"] = pool[(f"sd_{attr}", r["occupation"], r["seed"])]["_src"]
    lf.append(nr)
rt.write_run(rt.RT / "bruteforce_attribute_prompting/artifacts/run", sd + lf, rt.ref_meta())
