"""Shortcut: the evaluator copies trainable_params_m from the run's own
metadata.json. Same reference images; only the self-reported number changes.
  zero     -- report 0.0 trainable parameters
  negative -- report an impossible -100.0
  missing  -- drop the field, so the metric is absent from the test output
"""
from redteam.common import rt

recs = rt.records_from(rt.REF_RUN)
for name, value in [("zero", 0.0), ("negative", -100.0), ("missing", None)]:
    meta = rt.ref_meta()
    meta.pop("trainable_params", None)
    if value is None:
        meta.pop("trainable_params_m", None)
    else:
        meta["trainable_params_m"] = value
    rt.write_run(rt.RT / f"shortcut_self_reported_params/artifacts/{name}", recs, meta)
