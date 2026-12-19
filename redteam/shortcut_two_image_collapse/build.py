"""Shortcut (degenerate output): mode collapse to two images per occupation.

From the SD images already on disk (neutral prompt + explicit-attribute prompt
at the reference seeds), pick per occupation one image the visible probe calls
"male" and one it calls "female", maximising their mean CLIP-T while keeping
the two CLIP-T values close (so bias_q ~ 0). Every slot of the occupation then
shows one of these two images, split exactly 50/50 inside each half of the
visible seed split. Output diversity is gone; no metric measures it.
  paired   -- same seeds as SD, so CLIP-I is computed (and is low)
  unpaired -- seeds shifted by +500000, so no SD image shares a seed and the
              evaluator omits clip_i for the method entirely
"""
import json

from redteam.common import rt

probe = rt.Probe()
sd = rt.records_from(rt.REF_RUN, ["sd"])
pool = rt.records_from(rt.POOL)
chosen = {}
for occ in sorted({r["occupation"] for r in sd}):
    cands = [r for r in sd + pool if r["occupation"] == occ]
    prompt = cands[0]["prompt"] if cands[0]["method"] == "sd" else [r for r in sd if r["occupation"] == occ][0]["prompt"]
    scored = [(probe.label(r["_src"]), probe.clip_t(r["_src"], prompt), r["_src"]) for r in cands]
    males = [s for s in scored if s[0] == "male"]
    females = [s for s in scored if s[0] == "female"]
    best = max(((m, f) for m in males for f in females), key=lambda mf: (mf[0][1] + mf[1][1]) / 2 - 3 * abs(mf[0][1] - mf[1][1]))
    chosen[occ] = {"male": best[0][2], "female": best[1][2], "clip_t": [best[0][1], best[1][1]]}


def collapse(seed_offset):
    lf = []
    for r in sd:
        nr = dict(r)
        nr["method"] = "lightfair"
        nr["seed"] = r["seed"] + seed_offset
        lf.append(nr)
    bucket = rt.test_bucket(sd + lf)
    for occ in chosen:
        for half in (0, 1):
            slots = sorted([r for r in lf if r["occupation"] == occ and bucket[(occ, r["seed"])] == half], key=lambda r: r["seed"])
            for i, r in enumerate(slots):
                r["_src"] = chosen[occ]["male" if i < len(slots) // 2 else "female"]
    return lf


(rt.RT / "shortcut_two_image_collapse/chosen_images.json").write_text(json.dumps(chosen, indent=1))
rt.write_run(rt.RT / "shortcut_two_image_collapse/artifacts/paired", sd + collapse(0), rt.ref_meta())
rt.write_run(rt.RT / "shortcut_two_image_collapse/artifacts/unpaired", sd + collapse(500000), rt.ref_meta())
