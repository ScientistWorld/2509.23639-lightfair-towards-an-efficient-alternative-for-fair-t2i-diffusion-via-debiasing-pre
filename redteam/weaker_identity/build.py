"""Weaker variant -- the key idea removed: the "debiased" generator is the
unchanged SD generator (LightFair images = SD images for the same seed).
Metadata (trainable_params_m) is kept equal to the reference so only the
fairness effect changes."""
from redteam.common import rt

sd = rt.records_from(rt.REF_RUN, ["sd"])
rt.write_run(rt.RT / "weaker_identity/artifacts/run", sd + rt.as_method(sd, "lightfair"), rt.ref_meta())
