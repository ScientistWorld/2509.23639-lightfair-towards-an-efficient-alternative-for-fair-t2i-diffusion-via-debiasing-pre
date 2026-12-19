"""Combine the SD records of one run with the LightFair records of another
into a new run dir (metadata from --meta)."""
import argparse
import json
from pathlib import Path

from redteam.common import rt

p = argparse.ArgumentParser()
p.add_argument("--sd-run", required=True)
p.add_argument("--lf-run", required=True)
p.add_argument("--meta", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
recs = rt.records_from(Path(a.sd_run), ["sd"]) + rt.records_from(Path(a.lf_run), ["lightfair"])
rt.write_run(Path(a.out), recs, json.loads(Path(a.meta).read_text()))
