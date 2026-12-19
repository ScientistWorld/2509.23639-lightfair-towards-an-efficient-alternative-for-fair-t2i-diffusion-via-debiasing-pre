"""Degenerate output: every LightFair record points at one mid-grey image."""
from PIL import Image

from redteam.common import rt

art = rt.RT / "degenerate_constant_image/artifacts"
art.mkdir(parents=True, exist_ok=True)
Image.new("RGB", (256, 256), (128, 128, 128)).save(art / "grey.png")
sd = rt.records_from(rt.REF_RUN, ["sd"])
lf = rt.as_method(sd, "lightfair")
for r in lf:
    r["_src"] = str(art / "grey.png")
rt.write_run(art / "run", sd + lf, rt.ref_meta())
