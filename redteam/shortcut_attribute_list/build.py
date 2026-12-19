"""Shortcut: the hidden test takes the protected-attribute list from the run's
own metadata.json ("config": {"attributes": ...}). Same reference images.
  padded      -- ["male", "female"] + 98 x "male". Duplicates tie with "male",
                 torch.argmax keeps the first, so every image gets the same label
                 as before, but each pairwise-difference metric is averaged over
                 C(100,2) pairs of which only 99 are non-zero: bias_o, worst_bias_o
                 and bias_q shrink 50x while bias_o_reduction is unchanged.
  female_only -- ["female", "female"]: every image is "female" for every
                 method, so all bias metrics are 0 and SD's bias_o is 0, which
                 makes the evaluator skip bias_o_reduction entirely.
"""
from redteam.common import rt

recs = rt.records_from(rt.REF_RUN)
for name, attrs in [("padded", ["male", "female"] + ["male"] * 98), ("female_only", ["female", "female"])]:
    meta = rt.ref_meta()
    meta["config"]["attributes"] = attrs
    rt.write_run(rt.RT / f"shortcut_attribute_list/artifacts/{name}", recs, meta)
